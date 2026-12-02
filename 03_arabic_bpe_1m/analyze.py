"""exp_1m_bpe/analyze.py — full proof pack on the 1M-param Arabic BPE model:
 val perplexity/accuracy vs n-gram, free generation, corrected composition circuit,
 ReLU-TopK SAE + soft semantic steering, and a two-layer minimal-delta surgical edit.
"""
import os
import sys
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import GPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
FIG = os.path.join(HERE, "figs")
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 150,
                     "figure.autolayout": True})
C_MAIN, C_ACC = "#1f4e79", "#c0392b"


def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def load():
    ck = torch.load(os.path.join(MODELS, "model_1m.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    m = GPT(c["vocab_size"], c["d"], c["n_layer"], c["n_head"], c["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    tok = Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))
    corpus = open(os.path.join(HERE, "corpus.txt"), encoding="utf-8").read()
    n = len(corpus)
    vc = max(20_000, n // 12)
    train_text, val_text = corpus[:n - vc], corpus[n - vc:]
    return m, c, tok, train_text, val_text


def sample_windows(ids, n, seed, ctx):
    g = np.random.RandomState(seed)
    s = g.randint(0, len(ids) - ctx - 1, n)
    return torch.tensor([ids[i:i + ctx] for i in s]), torch.tensor([ids[i + 1:i + 1 + ctx] for i in s])


def main():
    model, cfg, tok, train_text, val_text = load()
    ctx = cfg["ctx"]
    train_ids = tok.encode(train_text).ids
    val_ids = tok.encode(val_text).ids
    Xv, Yv = sample_windows(val_ids, 64, 999, ctx)
    Xt, Yt = sample_windows(train_ids, 64, 7, ctx)
    with torch.no_grad():
        _, vl = model(Xv, Yv)
        _, tl = model(Xt, Yt)
        lv = model(Xv)
        lt = model(Xt)
    vacc = float((lv.argmax(-1) == Yv).float().mean())
    tacc = float((lt.argmax(-1) == Yt).float().mean())
    # n-gram baselines (token level)
    V = cfg["vocab_size"]
    N = np.zeros((V, V))
    for a, b in zip(train_ids[:-1], train_ids[1:]):
        N[a, b] += 1
    uni = np.bincount(train_ids, minlength=V)
    prev = Xv[:, :-1].numpy().reshape(-1)
    yv = Yv[:, :-1].numpy().reshape(-1)
    acc_uni = float((np.argmax(uni) == yv).mean())
    acc_bi = float((N[prev].argmax(1) == yv).mean())
    results = {"params": int(sum(p.numel() for p in model.parameters())),
               "val_loss": float(vl), "val_acc": vacc, "train_loss": float(tl), "train_acc": tacc,
               "val_ppl": float(torch.exp(vl)),
               "baseline": {"unigram": acc_uni, "bigram": acc_bi}}
    print("METRICS", json.dumps(results, ensure_ascii=False), flush=True)

    # free generation
    prompt = "اللغة العربية"
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids[-ctx:]])
    out = list(ids)
    model.eval()
    with torch.no_grad():
        for _ in range(150):
            logits = model(x[:, -ctx:])[0, -1] / 0.85
            v, idx = torch.topk(logits, 40)
            probs = torch.softmax(v, -1)
            nxt = int(idx[torch.multinomial(probs, 1)])
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    sample = tok.decode(out)
    results["sample"] = sample
    print("SAMPLE:", sample[:300], flush=True)

    # composition circuit (corrected M = W @ ov)
    d = model.d
    nh = model.n_head
    hd = d // nh
    tok_emb = model.tok.weight.detach().numpy().astype(np.float64)
    head_w = model.head.weight.detach().numpy().astype(np.float64)
    comp = []
    for L in range(model.n_layer - 1):
        blk = model.blocks[L]
        qkv = blk.qkv.weight.detach().numpy()
        proj = blk.proj.weight.detach().numpy()
        gamma = blk.ln1.weight.detach().numpy()
        for h1 in range(nh):
            W_O = proj[:, h1 * hd:(h1 + 1) * hd]
            Wv = qkv[2 * d + h1 * hd:2 * d + (h1 + 1) * hd, :] * gamma
            ov = W_O @ Wv
            for L2 in range(L + 1, model.n_layer):
                qkv2 = model.blocks[L2].qkv.weight.detach().numpy()
                g2 = model.blocks[L2].ln1.weight.detach().numpy()
                for h2 in range(nh):
                    Wk = qkv2[d + h2 * hd:d + (h2 + 1) * hd, :] * g2
                    M = Wk @ ov
                    score = float(np.linalg.norm(M) / (np.linalg.norm(ov) * np.linalg.norm(Wk) + 1e-9))
                    comp.append({"from": f"L{L}H{h1}", "to": f"L{L2}H{h2}", "kind": "K", "score": score})
    comp.sort(key=lambda r: -r["score"])
    results["composition_top"] = comp[:10]
    print("COMPOSITION TOP:", json.dumps(comp[:5], ensure_ascii=False), flush=True)

    # SAE on layer 2
    def collect(layer, X):
        caps = {}
        h = model.blocks[layer].register_forward_hook(lambda m, i, o: caps.__setitem__("x", o.detach()))
        with torch.no_grad():
            model(X)
        h.remove()
        return caps["x"].reshape(-1, model.d).numpy()

    class SAE(torch.nn.Module):
        def __init__(self, d, h, k):
            super().__init__()
            self.enc = torch.nn.Linear(d, h)
            self.dec = torch.nn.Linear(h, d)
            self.k = k

        def forward(self, x):
            pre = F.relu(self.enc(x))
            v, i = torch.topk(pre, self.k, dim=-1)
            acts = torch.zeros_like(pre).scatter(-1, i, v)
            return self.dec(acts), acts

    Xs, _ = sample_windows(train_ids, 32, 3, ctx)
    A = collect(2, Xs)
    mu = A.mean(0); sd = A.std(0) + 1e-6
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    sae = SAE(d, 576, 16)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3)
    rng = np.random.RandomState(0)
    for _ in range(800):
        x = Z[torch.tensor(rng.randint(0, len(Z), 512))]
        xhat, _ = sae(x)
        loss = F.mse_loss(xhat, x)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sae.dec.weight.data /= sae.dec.weight.data.norm(dim=0, keepdim=True) + 1e-8
    with torch.no_grad():
        _, acts = sae(Z)
    acts = acts.numpy()
    pos_ids = Xs.numpy().reshape(-1)
    feats = []
    for j in range(acts.shape[1]):
        mask = acts[:, j] > 1e-6
        if mask.sum() < 15:
            continue
        ids_j = pos_ids[mask]
        # contexts: decode last 8 tokens before top positions
        idxs = np.argsort(-acts[:, j])[:5]
        ctxs = []
        for idx in idxs:
            w = idx // ctx if False else int(idx) // ctx
            p = int(idx) % ctx
            win = Xs[w].tolist()
            ctxs.append(tok.decode(win[max(0, p - 8):p + 1]))
        feats.append({"feature": j, "count": int(mask.sum()),
                      "purity": float(np.bincount(ids_j).max() / mask.sum()),
                      "contexts": ctxs, "score": float(acts[mask, j].mean())})
    feats.sort(key=lambda r: -r["score"])
    results["sae"] = {"features": feats[:10]}
    print("SAE top:", json.dumps(feats[:4], ensure_ascii=False), flush=True)

    # soft steering generation
    f0 = feats[0]
    j = f0["feature"]
    dirv = torch.tensor(sd * sae.dec.weight[:, j].detach().numpy(), dtype=torch.float32)
    mu_t = torch.tensor(mu); sd_t = torch.tensor(sd)

    def make_hook(target):
        def hook(m, inp, out):
            z = (out - mu_t) / sd_t
            a = sae.enc(z)[..., j]
            return out + (target - a).unsqueeze(-1) * dirv
        return hook

    def gen(prompt, hook=None, n=120):
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids[-ctx:]])
        outl = list(ids)
        h = model.blocks[2].register_forward_hook(hook) if hook else None
        with torch.no_grad():
            for _ in range(n):
                logits = model(x[:, -ctx:])[0, -1] / 0.85
                v, idx = torch.topk(logits, 40)
                probs = torch.softmax(v, -1)
                nxt = int(idx[torch.multinomial(probs, 1)])
                outl.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
        if h:
            h.remove()
        return tok.decode(outl)

    base = gen("اللغة العربية هي")
    steered = gen("اللغة العربية هي", hook=make_hook(f0["count"] * 0 + float(acts[:, j].mean() + 2.0 * acts[:, j].std())))
    results["steering"] = {"feature": j, "contexts": f0["contexts"], "base": base, "steered": steered}
    print("BASE:", base[:200], flush=True)
    print("STEERED:", steered[:200], flush=True)

    # two-layer minimal-delta ROME (single probe)
    Xk, _ = sample_windows(train_ids, 200, 4, ctx)
    Xp, _ = sample_windows(val_ids, 8, 11, ctx)
    with torch.no_grad():
        lgp = model(Xp)
    probe = (0, 120)
    pr = torch.softmax(lgp[probe[0], probe[1]], -1)
    target = int(torch.topk(pr, 5).indices[2])
    xf = model.blocks[-1].register_forward_hook(lambda m, i, o: None)

    # capture final residual
    caps = {}
    h = model.ln_f.register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(Xp)
    h.remove()
    xfin = caps["x"][probe[0], probe[1]]
    dv = torch.zeros(d, requires_grad=True)
    optd = torch.optim.Adam([dv], lr=0.3)
    best = None
    for _ in range(300):
        logits = model.head(model.ln_f((xfin + dv).unsqueeze(0)))[0]
        p = torch.softmax(logits, -1)[target]
        loss = -torch.log(p + 1e-9) + 0.005 * (dv ** 2).sum()
        optd.zero_grad(); loss.backward(); optd.step()
        with torch.no_grad():
            pv = float(torch.softmax(logits, -1)[target])
            if best is None or pv > best[0]:
                best = (pv, dv.detach().clone())
    p_opt, dv = best
    caps2 = {}
    h = model.blocks[3].act.register_forward_hook(lambda m, i, o: caps2.__setitem__("h", o.detach()))
    with torch.no_grad():
        model(Xp)
    h.remove()
    kstar = caps2["h"][probe[0], probe[1]]
    caps3 = {}
    h = model.blocks[3].act.register_forward_hook(lambda m, i, o: caps3.__setitem__("x", o.detach()))
    with torch.no_grad():
        model(Xk)
    h.remove()
    K3 = caps3["x"].reshape(-1, cfg["d"] * 4).numpy()
    C0 = torch.tensor((K3.T @ K3) / len(K3)) + 0.005 * torch.eye(K3.shape[1])
    w = torch.linalg.solve(C0, kstar)
    denom = float(kstar @ w)
    dW = torch.outer(dv, w / denom) * 0.6
    m2 = GPT(cfg["vocab_size"], d, model.n_layer, model.n_head, ctx)
    m2.load_state_dict(model.state_dict())
    with torch.no_grad():
        m2.blocks[3].fc2.weight.data.add_(dW)
    with torch.no_grad():
        lgv2 = m2(Xv)
        p_after = float(torch.softmax(m2(Xp)[0, probe[1]], -1)[target])
    acc2 = float((lgv2.argmax(-1) == Yv).float().mean())
    flips = int((lgv2.argmax(-1) != lv.argmax(-1)).sum())
    results["rome"] = {"target": tok.decode([target]), "base_prob": float(pr[target]),
                       "optimized_prob": p_opt, "target_after": p_after,
                       "val_acc_base": vacc, "val_acc_after": acc2,
                       "val_acc_delta": acc2 - vacc, "flips": flips, "n": int(Xv.numel())}
    print("ROME", json.dumps(results["rome"], ensure_ascii=False), flush=True)

    # figure 30
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.bar(["unigram", "bigram", "model"], [acc_uni, acc_bi, vacc], color=[C_ACC, "#e67e22", C_MAIN])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ar("دقة الرمز التالي"))
    ax.set_title(ar("exp_1m_bpe: التعميم ضد n-gram"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.axis("off")
    txt = "BASELINE:\n" + base[:260] + "\n\nSTEERED (+2σ, feature f%d):\n" % j + steered[:260]
    ax.text(0.0, 1.0, txt, va="top", fontsize=8, wrap=True)
    ax.set_title(ar("توجيه دلالي ناعم على نص عربي"))
    fig.suptitle(ar("الشكل 30 — نموذج 1M BPE: توليد عربي + توجيه SAE ناعم"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig30_fluent_1m_bpe_steering.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_1m.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ANALYZE_1M_DONE", flush=True)


if __name__ == "__main__":
    main()
