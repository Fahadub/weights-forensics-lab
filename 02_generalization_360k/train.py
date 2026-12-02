"""exp_gen training: random-offset windows (fixing the positional-memorization flaw),
200K chars, ~340K params, weight_decay=0.1."""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
os.makedirs(ART, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)


def read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def lr_at(step, steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))


@torch.no_grad()
def eval_rand(model, ids, ctx, batch=63, seed=123):
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - ctx - 1, (batch,), generator=g)
    X = torch.stack([ids[s:s + ctx] for s in starts])
    Y = torch.stack([ids[s + 1:s + 1 + ctx] for s in starts])
    model.eval()
    tot, cnt, corr = 0.0, 0, 0
    for i in range(0, batch, 21):
        xb, yb = X[i:i + 21], Y[i:i + 21]
        logits, loss = model(xb, yb)
        tot += float(loss) * yb.numel()
        cnt += yb.numel()
        corr += int((logits.argmax(-1) == yb).sum())
    model.train()
    return tot / cnt, corr / cnt


@torch.no_grad()
def generate(model, stoi, itos, prompt, n=120, temperature=0.8, topk=40):
    model.eval()
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        ids = [stoi.get(" ", 0)]
    x = torch.tensor([ids[-model.ctx:]])
    out = list(ids)
    for _ in range(n):
        logits = model(x[:, -model.ctx:])[0, -1]
        z = logits / temperature
        v, idx = torch.topk(z, topk)
        probs = torch.softmax(v, -1)
        nxt = int(idx[torch.multinomial(probs, 1)])
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    model.train()
    return "".join(itos[i] for i in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="gen_final")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
    train, val = read(os.path.join(HERE, "train.txt")), read(os.path.join(HERE, "val.txt"))
    vocab = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = vocab
    train_ids = torch.tensor([stoi[c] for c in train])
    val_ids = torch.tensor([stoi[c] for c in val])
    ctx = cfg["ctx"]
    torch.manual_seed(args.seed)

    model = CharGPT(len(vocab), cfg["d"], cfg["n_layer"], cfg["n_head"], ctx)
    npar = sum(p.numel() for p in model.parameters())
    print(f"params={npar:,} vocab={len(vocab)} train={len(train)} val={len(val)} steps={args.steps}", flush=True)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))

    mf = open(os.path.join(ART, "metrics.jsonl"), "w", encoding="utf-8")
    ef = open(os.path.join(ART, "evals.jsonl"), "w", encoding="utf-8")
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(args.seed + 1)
    model.train()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, 100)
        for grp in opt.param_groups:
            grp["lr"] = lr
        starts = torch.randint(0, len(train_ids) - ctx - 1, (args.batch,), generator=g)
        X = torch.stack([train_ids[s:s + ctx] for s in starts])
        Y = torch.stack([train_ids[s + 1:s + 1 + ctx] for s in starts])
        opt.zero_grad(set_to_none=True)
        logits, loss = model(X, Y)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        with torch.no_grad():
            acc = float((logits.argmax(-1) == Y).float().mean())
        mf.write(json.dumps({"step": step, "loss": round(float(loss), 5), "acc": round(acc, 4),
                             "lr": lr, "gnorm": round(gn, 3),
                             "ms": round((time.perf_counter() - t0) * 1000 / (step + 1), 2)}) + "\n")
        if step == 0 or (step + 1) % 100 == 0:
            mf.flush()
            print(f"step {step + 1}/{args.steps} loss={float(loss):.4f} acc={acc:.3f} "
                  f"ms/step={(time.perf_counter() - t0) * 1000 / (step + 1):.1f}", flush=True)
        if (step + 1) % 200 == 0:
            trl, tra = eval_rand(model, train_ids, ctx)
            vl, va = eval_rand(model, val_ids, ctx, seed=999)
            ef.write(json.dumps({"step": step + 1, "train_loss": trl, "train_acc": tra,
                                 "val_loss": vl, "val_acc": va}) + "\n")
            ef.flush()
            print(f"eval {step + 1}: train {trl:.3f}/{tra:.3f} | val {vl:.3f}/{va:.3f}", flush=True)

    trl, tra = eval_rand(model, train_ids, ctx)
    vl, va = eval_rand(model, val_ids, ctx, seed=999)
    ef.write(json.dumps({"step": args.steps, "train_loss": trl, "train_acc": tra,
                         "val_loss": vl, "val_acc": va, "final": True}) + "\n")
    mf.close()
    ef.close()

    samples = []
    for prompt in ["اللغة العربية", "الرياضيات"]:
        samples.append(f"--- {prompt} ---\n" + generate(model, stoi, itos, prompt, 150))
    open(os.path.join(ART, "samples.txt"), "w", encoding="utf-8").write("\n\n".join(samples))

    torch.save({"model": model.state_dict(), "config": cfg, "npar": npar,
                "final": {"train_loss": trl, "train_acc": tra, "val_loss": vl, "val_acc": va}},
               os.path.join(MODELS, args.tag + ".pt"))
    print(f"DONE elapsed={time.perf_counter() - t0:.0f}s val_acc={va:.3f}", flush=True)


if __name__ == "__main__":
    main()
