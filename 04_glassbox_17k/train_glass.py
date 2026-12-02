"""Build the 17.7K GlassGPT dataset from the REAL local Arabic corpus and train
two seeds with random-offset windows."""
import os
import sys
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import GlassGPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
os.makedirs(ART, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
CORPUS = os.path.join(os.path.dirname(HERE), "03_arabic_bpe_1m", "corpus.txt")


def build_data(ctx):
    corpus = open(CORPUS, encoding="utf-8").read()
    import re
    corpus = re.sub(r"\s+", " ", corpus).strip()
    n = len(corpus)
    cut = int(n * 0.9)
    train_text, val_text = corpus[:cut], corpus[cut:]
    from collections import Counter
    cnt = Counter(corpus)
    keep = [c for c, _ in cnt.most_common(55)]
    stoi = {c: i for i, c in enumerate(keep)}
    stoi["<UNK>"] = 55
    itos = keep + ["<UNK>"]
    V = 56
    unk = 55
    tr = np.array([stoi.get(c, unk) for c in train_text], dtype=np.int64)
    va = np.array([stoi.get(c, unk) for c in val_text], dtype=np.int64)
    coverage = 1.0 - float((tr == unk).mean())
    print(f"corpus {n} | train {len(tr)} | val {len(va)} | vocab {V} | coverage {coverage:.4f}",
          flush=True)
    return train_text, val_text, tr, va, itos, int(unk)


def lr_at(s, steps, base=3e-3, warmup=100):
    if s < warmup:
        return base * (s + 1) / warmup
    prog = (s - warmup) / max(1, steps - warmup)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))


def eval_windows(model, arr, ctx, n=128, seed=999):
    g = np.random.RandomState(seed)
    starts = g.randint(0, len(arr) - ctx - 1, n)
    X = torch.tensor([arr[s:s + ctx] for s in starts])
    Y = torch.tensor([arr[s + 1:s + 1 + ctx] for s in starts])
    model.eval()
    tot, cnt, corr = 0.0, 0, 0
    with torch.no_grad():
        for i in range(0, n, 32):
            lg, loss = model(X[i:i + 32], Y[i:i + 32])
            tot += float(loss) * Y[i:i + 32].numel()
            cnt += Y[i:i + 32].numel()
            corr += int((lg.argmax(-1) == Y[i:i + 32]).sum())
    model.train()
    return tot / cnt, corr / cnt


def main():
    ctx = 96
    train_text, val_text, tr, va, itos, unk = build_data(ctx)
    json.dump({"itos": itos, "unk": unk, "ctx": ctx, "n_train": len(tr), "n_val": len(va)},
              open(os.path.join(ART, "data_config.json"), "w", encoding="utf-8"), ensure_ascii=False)
    np.save(os.path.join(ART, "train_ids.npy"), tr)
    np.save(os.path.join(ART, "val_ids.npy"), va)

    for seed in (0, 1):
        torch.manual_seed(seed)
        model = GlassGPT(56, d=24, n_layer=2, n_head=2, ctx=ctx)
        npar = sum(p.numel() for p in model.parameters())
        print(f"seed{seed}: params={npar}", flush=True)
        assert npar <= 20000
        decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
        no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=3e-3, betas=(0.9, 0.95))
        steps, batch = 4000, 64
        g = torch.Generator().manual_seed(seed + 1)
        train_t = torch.tensor(tr)
        mf = open(os.path.join(ART, f"metrics_seed{seed}.jsonl"), "w", encoding="utf-8")
        ef = open(os.path.join(ART, f"evals_seed{seed}.jsonl"), "w", encoding="utf-8")
        t0 = time.perf_counter()
        model.train()
        for step in range(steps):
            lr = lr_at(step, steps)
            for grp in opt.param_groups:
                grp["lr"] = lr
            starts = torch.randint(0, len(train_t) - ctx - 1, (batch,), generator=g)
            X = torch.stack([train_t[s:s + ctx] for s in starts])
            Y = torch.stack([train_t[s + 1:s + 1 + ctx] for s in starts])
            opt.zero_grad(set_to_none=True)
            logits, loss = model(X, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                acc = float((logits.argmax(-1) == Y).float().mean())
            mf.write(json.dumps({"step": step, "loss": round(float(loss), 5), "acc": round(acc, 4),
                                 "lr": lr}) + "\n")
            if step == 0 or (step + 1) % 250 == 0:
                mf.flush()
                vloss, vacc = eval_windows(model, va, ctx)
                tloss, tacc = eval_windows(model, tr, ctx, seed=7)
                ef.write(json.dumps({"step": step + 1, "train_loss": tloss, "train_acc": tacc,
                                     "val_loss": vloss, "val_acc": vacc}) + "\n")
                ef.flush()
                print(f"seed{seed} {step + 1}/{steps} loss={float(loss):.4f} "
                      f"train={tacc:.3f} val={vacc:.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        mf.close()
        ef.close()
        vloss, vacc = eval_windows(model, va, ctx)
        tloss, tacc = eval_windows(model, tr, ctx, seed=7)

        # free generation
        model.eval()
        prompt = [i for i in [1, 2, 3] if i < 56]
        g2 = torch.Generator().manual_seed(seed)
        x = torch.tensor([[i for i in range(4)]])
        out = list(x[0].tolist())
        with torch.no_grad():
            for _ in range(160):
                logits = model(x[:, -ctx:])[0, -1] / 0.9
                v, idx = torch.topk(logits, 20)
                probs = torch.softmax(v, -1)
                nxt = int(idx[torch.multinomial(probs, 1, generator=g2)])
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
        sample = "".join(itos[i] for i in out)
        open(os.path.join(ART, f"sample_seed{seed}.txt"), "w", encoding="utf-8").write(sample)
        print(f"seed{seed} SAMPLE: {sample[:200]}", flush=True)
        torch.save({"model": model.state_dict(),
                    "config": {"vocab_size": 56, "d": 24, "n_layer": 2, "n_head": 2, "ctx": ctx},
                    "npar": npar, "seed": seed,
                    "final": {"train_loss": tloss, "train_acc": tacc,
                              "val_loss": vloss, "val_acc": vacc},
                    "sample": sample},
                   os.path.join(MODELS, f"glass_seed{seed}.pt"))
        print(f"seed{seed} DONE params={npar} val_acc={vacc:.4f} val_loss={vloss:.4f}", flush=True)
    print("GLASS_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
