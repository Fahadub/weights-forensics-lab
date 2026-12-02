"""Train the 1K char-level model from scratch and record EVERYTHING we can cheaply:
per-step loss/acc, per-tensor grad norm, weight norm, update norm (delta W),
update cosine (stability of direction), weight-update alignment (w_dir),
full fp16 weight snapshots every N steps, and train-vs-heldout evals.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CharGPT

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
SNAPS = os.path.join(HERE, "snapshots")
for _d in (ART, MODELS, SNAPS):
    os.makedirs(_d, exist_ok=True)

D_MODEL = 144
N_LAYER = 4
N_HEAD = 4
CTX = 256


def read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def make_starts(L, ctx):
    n = max(1, math.ceil((L - 1) / ctx))
    if n == 1:
        return [0]
    last = L - 1 - ctx
    return [round(i * last / (n - 1)) for i in range(n)]


def lr_at(step, steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * prog)))


@torch.no_grad()
def eval_windows(model, X, Y):
    model.eval()
    total_loss = 0.0
    total_tok = 0
    correct = 0
    for i in range(0, X.shape[0], 32):
        xb, yb = X[i:i + 32], Y[i:i + 32]
        logits, loss = model(xb, yb)
        n = yb.numel()
        total_loss += float(loss) * n
        total_tok += n
        correct += int((logits.argmax(-1) == yb).sum())
    model.train()
    return total_loss / total_tok, correct / total_tok


@torch.no_grad()
def eval_val(model, raw_ids, train_len, ctx=CTX, n=400):
    model.eval()
    xs, ys = [], []
    end = min(train_len + n, len(raw_ids))
    for t in range(train_len, end):
        xs.append(raw_ids[t - ctx:t])
        ys.append(raw_ids[t])
    correct = 0
    total = 0
    total_loss = 0.0
    for i in range(0, len(xs), 32):
        xb = torch.tensor(xs[i:i + 32])
        yb = torch.tensor(ys[i:i + 32])
        logits = model(xb)
        pred = logits[:, -1, :]
        loss = F.cross_entropy(pred, yb)
        total_loss += float(loss) * yb.numel()
        correct += int((pred.argmax(-1) == yb).sum())
        total += yb.numel()
    model.train()
    return total_loss / total, correct / total


@torch.no_grad()
def generate(model, stoi, itos, prompt, n=120, temperature=0.8, topk=40, greedy=False):
    model.eval()
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        ids = [stoi.get(" ", 0)]
    out = list(ids)
    x = torch.tensor([out[-CTX:]])
    for _ in range(n):
        logits = model(x[:, -CTX:])
        last = logits[0, -1]
        if greedy:
            nxt = int(last.argmax())
        else:
            z = last / temperature
            v, idx = torch.topk(z, topk)
            probs = torch.softmax(v, -1)
            nxt = int(idx[torch.multinomial(probs, 1)])
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    model.train()
    return "".join(itos[i] for i in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=200)
    args = ap.parse_args()
    tag = args.tag or f"seed{args.seed}"
    torch.manual_seed(args.seed)

    raw = read(os.path.join(HERE, "raw.txt"))
    train = read(os.path.join(HERE, "train.txt"))
    chars = sorted(set(raw))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = chars
    V = len(chars)
    with open(os.path.join(ART, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(itos, f, ensure_ascii=False)
    cfg = {"vocab_size": V, "d": D_MODEL, "n_layer": N_LAYER, "n_head": N_HEAD, "ctx": CTX,
           "train_len": len(train), "raw_len": len(raw), "tag": tag, "seed": args.seed, "steps": args.steps}
    with open(os.path.join(ART, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    train_ids = [stoi[c] for c in train]
    raw_ids = [stoi[c] for c in raw]
    starts = make_starts(len(train), CTX)
    X = torch.tensor([train_ids[s:s + CTX] for s in starts])
    Y = torch.tensor([train_ids[s + 1:s + 1 + CTX] for s in starts])

    model = CharGPT(V, D_MODEL, N_LAYER, N_HEAD, CTX)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] params={n_par:,} vocab={V} starts={starts} steps={args.steps}", flush=True)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))

    if args.snapshot_every > 0:
        sp = os.path.join(SNAPS, tag)
        os.makedirs(sp, exist_ok=True)
        torch.save({"step": 0, "model": {k: v.cpu().half() for k, v in model.state_dict().items()},
                    "loss": None}, os.path.join(sp, "step_0000.pt"))

    metrics_path = os.path.join(ART, f"metrics_{tag}.jsonl")
    evals_path = os.path.join(ART, f"evals_{tag}.jsonl")
    mf = open(metrics_path, "w", encoding="utf-8")
    ef = open(evals_path, "w", encoding="utf-8")

    prev_w = {n: p.detach().clone() for n, p in model.named_parameters() if p.dim() >= 2}
    prev_u = {}
    t0 = time.perf_counter()
    loss = torch.tensor(0.0)
    model.train()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        logits, loss = model(X, Y)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()

        with torch.no_grad():
            acc = float((logits.argmax(-1) == Y).float().mean())
            rec = {"step": step, "loss": round(float(loss), 6), "acc": round(acc, 4),
                   "lr": lr, "gnorm": round(gnorm, 4),
                   "ms": round((time.perf_counter() - t0) * 1000 / (step + 1), 2)}
            for n, p in model.named_parameters():
                if p.dim() < 2:
                    continue
                w = p.detach()
                u = w - prev_w[n]
                un = float(u.norm())
                wn = float(w.norm())
                uc = 0.0
                if n in prev_u:
                    pu = prev_u[n]
                    den = float(pu.norm()) * un
                    uc = float((u * pu).sum()) / den if den > 1e-12 else 0.0
                wdir = float((u * w).sum()) / (un * wn) if un * wn > 1e-12 else 0.0
                rec[n + "|wn"] = round(wn, 5)
                rec[n + "|un"] = round(un, 6)
                rec[n + "|uc"] = round(uc, 4)
                rec[n + "|wdir"] = round(wdir, 4)
                prev_u[n] = u.clone()
                prev_w[n] = w.clone()
        mf.write(json.dumps(rec) + "\n")

        if step == 0 or (step + 1) % 100 == 0:
            mf.flush()
            print(f"[{tag}] step {step+1}/{args.steps} loss={float(loss):.4f} acc={acc:.3f} "
                  f"ms/step={rec['ms']:.1f}", flush=True)

        if args.snapshot_every > 0 and (step + 1) % args.snapshot_every == 0:
            torch.save({"step": step + 1,
                        "model": {k: v.cpu().half() for k, v in model.state_dict().items()},
                        "loss": float(loss)}, os.path.join(SNAPS, tag, f"step_{step + 1:04d}.pt"))

        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            trl, tra = eval_windows(model, X, Y)
            vl, va = eval_val(model, raw_ids, len(train))
            ev = {"step": step + 1, "train_loss": trl, "train_acc": tra, "val_loss": vl, "val_acc": va}
            ef.write(json.dumps(ev) + "\n")
            ef.flush()
            print(f"[{tag}] eval step {step + 1}: train_loss={trl:.4f} acc={tra:.3f} | "
                  f"val_loss={vl:.4f} acc={va:.3f}", flush=True)

    trl, tra = eval_windows(model, X, Y)
    vl, va = eval_val(model, raw_ids, len(train))
    ev = {"step": args.steps, "train_loss": trl, "train_acc": tra, "val_loss": vl, "val_acc": va, "final": True}
    ef.write(json.dumps(ev) + "\n")
    ef.flush()
    mf.close()
    ef.close()

    samples = []
    for prompt in ["اللغة العربية", "هي أكثر", "العالم"]:
        samples.append(f"--- prompt: {prompt} | greedy ---\n" +
                       generate(model, stoi, itos, prompt, 120, greedy=True))
        samples.append(f"--- prompt: {prompt} | T=0.8 ---\n" +
                       generate(model, stoi, itos, prompt, 120, temperature=0.8))
    with open(os.path.join(ART, f"samples_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(samples))

    torch.save({"model": model.state_dict(), "config": cfg, "loss": float(loss), "final_eval": ev},
               os.path.join(MODELS, f"{tag}_final.pt"))

    with open(os.path.join(ART, f"final_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "params": n_par, "final_eval": ev,
                   "elapsed_s": round(time.perf_counter() - t0, 1)}, f, indent=2)
    print(f"[{tag}] DONE elapsed={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
