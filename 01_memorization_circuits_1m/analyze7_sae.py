"""analyze7_sae.py — Phase 1c: train Top-K Sparse Autoencoders on layer-0 and
layer-3 residual activations of exp1k, extract monosemantic features and test
causal clamping (steering a single feature changes the output)."""
import os
import sys
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze1 import ar, load_json, read_texts, load_final, make_windows
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
FIG = os.path.join(HERE, "figs")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
C_MAIN, C_ACC = "#1f4e79", "#c0392b"


class SAE(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.enc = nn.Linear(d, h)
        self.dec = nn.Linear(h, d)
        self.k = k

    def forward(self, x):
        pre = self.enc(x)
        v, i = pre.topk(self.k, dim=-1)
        acts = torch.zeros_like(pre).scatter(-1, i, v)
        return self.dec(acts), acts


def collect(model, X, layer):
    caps = {}

    def hook(m, inp, out):
        caps["x"] = out.detach()
    h = model.blocks[layer].register_forward_hook(hook)
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"].reshape(-1, model.d).numpy()


def train_sae(A, d, h=576, k=16, steps=1200, seed=0):
    torch.manual_seed(seed)
    mu = A.mean(0)
    sd = A.std(0) + 1e-6
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    sae = SAE(d, h, k)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3)
    rng = np.random.RandomState(seed)
    final = 0.0
    for step in range(steps):
        idx = torch.tensor(rng.randint(0, len(Z), 256))
        x = Z[idx]
        xhat, acts = sae(x)
        loss = F.mse_loss(xhat, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        final = float(loss)
    return sae, mu, sd, final


def feature_report(sae, mu, sd, A, ids, vocab, min_count=5, top=8):
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        _, acts = sae(Z)
    acts = acts.numpy()
    V = len(vocab)
    feats = []
    for j in range(acts.shape[1]):
        mask = acts[:, j] > 1e-6
        n = int(mask.sum())
        if n < min_count:
            continue
        chars = np.bincount(ids[mask], minlength=V)
        purity = float(chars.max() / n)
        top_chars = [vocab[int(i)] for i in np.argsort(-chars)[:4] if chars[i] > 0]
        feats.append({"feature": j, "count": n, "frac": float(n / len(ids)),
                      "mean_act": float(acts[mask, j].mean()), "max_act": float(acts[:, j].max()),
                      "purity": purity, "top_chars": top_chars,
                      "score": float(acts[mask, j].mean() * purity)})
    feats.sort(key=lambda r: -r["score"])
    return feats[:top], acts


def clamp_effect(model, sae, mu, sd, acts, layer, j, target_mode, base_pred, X):
    """hook that clamps feature j to `target` at every position, returns flip metrics."""
    mu_t = torch.tensor(mu, dtype=torch.float32)
    sd_t = torch.tensor(sd, dtype=torch.float32)
    dirv = torch.tensor((sd * sae.dec.weight[:, j].detach().numpy()), dtype=torch.float32)
    cur = acts[:, j]

    def hook(m, inp, out):
        z = (out - mu_t) / sd_t
        pre = sae.enc(z)
        a = pre[..., j]
        tgt = torch.zeros_like(a) if target_mode == "zero" else a.detach() * 0 + 3 * float(cur.max())
        return out + (tgt - a).unsqueeze(-1) * dirv

    h = model.blocks[layer].register_forward_hook(hook)
    with torch.no_grad():
        lg = model(X)
    h.remove()
    pred = lg.argmax(-1)
    changed = (pred != base_pred)
    return {"flip_pct": float(changed.float().mean() * 100), "changed": int(changed.sum()),
            "edit_norm": float((float(cur.max()) * 3) * float(dirv.norm()))}


def random_direction_effect(model, layer, X, base_pred, edit_norm, seed=0):
    d = model.d
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, generator=g)
    v = v / v.norm()
    delta = v * edit_norm

    def hook(m, inp, out):
        return out + delta

    h = model.blocks[layer].register_forward_hook(hook)
    with torch.no_grad():
        lg = model(X)
    h.remove()
    changed = (lg.argmax(-1) != base_pred)
    return float(changed.float().mean() * 100)


def main():
    vocab = load_json("vocab.json")
    model, cfg, _ = load_final("seed0")
    train, _ = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])
    ids_np = np.array(ids).reshape(-1)  # positions of windows = X flatten
    pos_ids = X.numpy().reshape(-1)
    with torch.no_grad():
        base_pred = model(X).argmax(-1)

    results = {}
    figdata = {}
    for layer in (0, 3):
        A = collect(model, X, layer)
        sae, mu, sd, loss = train_sae(A, model.d)
        feats, acts = feature_report(sae, mu, sd, A, pos_ids, vocab)
        # causal clamp + random control
        base_flick = None
        clamp_res = []
        for f in feats[:4]:
            j = f["feature"]
            zero_eff = clamp_effect(model, sae, mu, sd, acts, layer, j, "zero", base_pred, X)
            amp_eff = clamp_effect(model, sae, mu, sd, acts, layer, j, "amp", base_pred, X)
            clamp_res.append({"feature": j, "top_chars": f["top_chars"], "purity": f["purity"],
                              "clamp_zero_flip_pct": zero_eff["flip_pct"],
                              "clamp_amp_flip_pct": amp_eff["flip_pct"]})
        # random-direction control with the same edit magnitude
        rng = np.random.RandomState(0)
        used = {f["feature"] for f in feats}
        jr = next(j for j in range(sae.enc.out_features) if j not in used)
        rnd_eff = clamp_effect(model, sae, mu, sd, acts, layer, jr, "amp", base_pred, X)
        rnd_pct = random_direction_effect(model, layer, X, base_pred, rnd_eff["edit_norm"])
        results[f"layer{layer}"] = {"sae_loss": loss, "features": feats,
                                    "clamp": clamp_res,
                                    "random_feature_flip_pct": rnd_eff["flip_pct"],
                                    "random_direction_same_norm_flip_pct": rnd_pct}
        figdata[f"layer{layer}"] = {"acts": acts, "ids": pos_ids, "feats": feats}
        print(f"layer {layer}: SAE loss={loss:.4f} feats={len(feats)} "
              f"random-feature flip={rnd_eff['flip_pct']:.1f}% "
              f"random-direction flip={rnd_pct:.1f}%", flush=True)
        for c in clamp_res:
            print("  feat", c["feature"], c["top_chars"], f"purity={c['purity']:.2f}",
                  f"zero={c['clamp_zero_flip_pct']:.1f}% amp={c['clamp_amp_flip_pct']:.1f}%", flush=True)

    # figure: feature examples + clamp effects
    L = 0
    feats = figdata[f"layer{L}"]["feats"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.bar(range(len(feats)), [f["purity"] for f in feats], color=C_MAIN)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([f"f{f['feature']}: {''.join(f['top_chars'][:2])}" for f in feats],
                       rotation=30, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar("نقاء الميزة (نسبة أكثر رمز يشغّلها)"))
    ax.set_title(ar("SAE طبقة 0: ميزات أحادية المعنى (أمثلة أفضل 8)"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    cl = results["layer0"]["clamp"]
    labels = [f"f{c['feature']}" for c in cl] + ["random dir"]
    vals = [c["clamp_amp_flip_pct"] for c in cl] + [results["layer0"]["random_direction_same_norm_flip_pct"]]
    ax.bar(range(len(vals)), vals, color=[C_ACC] * len(cl) + ["gray"])
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(ar("% المواضع التي تغيّر تنبؤها بعد clamp"))
    ax.set_title(ar("التوجيه السببي: clamp ميزة واحدة يغيّر المخرج"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 22 — تفكيك التراكب بـ Sparse Autoencoder + توجيه سببي"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig22_sae.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results7_sae.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ANALYZE7_DONE", flush=True)


if __name__ == "__main__":
    main()
