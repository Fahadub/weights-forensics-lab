"""exp_gen/clean_memit.py — Wall 3: reduce ROME/MEMIT side effects on the
generalizing model by (a) a wide background covariance (>=50K activations) and
(b) distributing the edit over blocks[2].fc2 + blocks[3].fc2.
"""
import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
FIG = os.path.join(HERE, "figs")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
VOCAB = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))
STOI = {c: i for i, c in enumerate(VOCAB)}
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
CTX = CFG["ctx"]
C_MAIN, C_ACC = "#1f4e79", "#c0392b"


def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def load_model(tag="gen_final"):
    ck = torch.load(os.path.join(MODELS, f"{tag}.pt"), map_location="cpu", weights_only=False)
    m = CharGPT(ck["config"]["vocab_size"], ck["config"]["d"], ck["config"]["n_layer"],
                ck["config"]["n_head"], ck["config"]["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def sample_windows(ids, n, seed):
    g = np.random.RandomState(seed)
    s = g.randint(0, len(ids) - CTX - 1, n)
    X = torch.tensor([ids[i:i + CTX] for i in s])
    Y = torch.tensor([ids[i + 1:i + 1 + CTX] for i in s])
    return X, Y


def capture_mlp(model, X, layer):
    caps = {}

    def pre(m, inp):
        caps["xb"] = inp[0].detach()

    def post(m, inp, out):
        caps["xa"] = out.detach()

    def act(m, i, o):
        caps["h"] = o.detach()

    hs = [model.blocks[layer].register_forward_pre_hook(pre),
          model.blocks[layer].register_forward_hook(post),
          model.blocks[layer].act.register_forward_hook(act)]
    with torch.no_grad():
        model(X)
    for h in hs:
        h.remove()
    return caps["xb"], caps["xa"], caps["h"]


def grad_dir(model, xb, xa, layer, probe, target):
    b, t = probe
    m_leaf = (xa - xb)[b, t].detach().clone().requires_grad_(True)
    x = xb[b, t].detach() + m_leaf
    if layer < model.n_layer - 1:
        x = x.unsqueeze(0).unsqueeze(0)
        for L in range(layer + 1, model.n_layer):
            x = model.blocks[L](x)
        x = x[0, 0]
    logits = model.head(model.ln_f(x.unsqueeze(0)))[0]
    loss = -logits[target]
    loss.backward()
    return m_leaf.grad.detach().clone()


def apply_rome(model, layer, probe, target, margin, C, lam_rel=0.02):
    xb, xa, h = get_caps(layer)
    K = h.reshape(-1, h.shape[-1])
    Cmat = (K.T @ K) / len(K) + lam_rel * float(torch.diag((K.T @ K) / len(K)).mean()) * torch.eye(K.shape[1])
    Cinv = torch.linalg.inv(Cmat)
    k_star = h[probe[0], probe[1]].detach()
    g = grad_dir(model, xb, xa, layer, probe, target)
    v = -g / (g.norm() + 1e-12)
    alpha = margin / max(float(g.norm()), 1e-9)
    w = Cinv.double() @ k_star.double()
    denom = float(k_star.double() @ w)
    dW = (alpha * torch.outer(v.double(), w) / max(denom, 1e-10)).float()
    with torch.no_grad():
        model.blocks[layer].fc2.weight.data.add_(dW)
    return model


Xkeys_global = None
model_global = None
CAPS = {}


def get_caps(layer):
    if layer not in CAPS:
        CAPS[layer] = capture_mlp(model_global, Xkeys_global, layer)
    return CAPS[layer]


def evaluate(model, Xv, Yv, base_v, probes):
    with torch.no_grad():
        lg = model(Xv)
    pred = lg.argmax(-1)
    changed = (pred != base_v)
    total = int(changed.numel())
    rows = []
    for probe, target in probes:
        pr = torch.softmax(lg[probe[0], probe[1]], -1)
        rows.append({"probe": list(probe), "target": VOCAB[target],
                     "prob_after": float(pr[target])})
    return rows, int(changed.sum()), total


def main():
    global Xkeys_global, model_global
    model = load_model("gen_final")
    model_global = model
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    Xk, _ = sample_windows(train_ids, 200, seed=3)   # 51,200 activations
    Xkeys_global = Xk
    Xv, _ = sample_windows(val_ids, 64, seed=99)     # 16,384 side-effect positions
    with torch.no_grad():
        base_v = model(Xv).argmax(-1)

    # probes from held-out windows
    Xp, _ = sample_windows(val_ids, 8, seed=11)
    with torch.no_grad():
        lgp = model(Xp)
    probes = []
    for b in range(3):
        for t in [60, 150]:
            pr = torch.softmax(lgp[b, t], -1)
            top = int(lgp[b, t].argmax())
            alt = int(torch.topk(pr, 3).indices[1])   # strong alternative (near logit)
            if alt != top:
                probes.append(((b, t), alt))
    probes = probes[:5]
    base_probs = []
    for probe, target in probes:
        base_probs.append(float(torch.softmax(lgp[probe[0], probe[1]], -1)[target]))
    print("probes", [(list(p), VOCAB[t]) for p, t in probes], flush=True)

    results = {"probes": [{"probe": list(p), "target": VOCAB[t], "base_prob": b}
                          for (p, t), b in zip(probes, base_probs)],
               "side_effect_positions": int(Xv.numel()), "trials": []}

    # ---- single-layer (layer 3) sweep
    for lam in [0.01, 0.02, 0.05]:
        for margin in [6, 8, 10, 12, 14]:
            m2 = load_model("gen_final")
            for probe, target in probes:
                apply_rome(m2, 3, probe, target, margin, None, lam_rel=lam)
            rows, side, total = evaluate(m2, Xv, None, base_v, probes)
            minp = min(r["prob_after"] for r in rows)
            row = {"mode": "single_L3", "lam": lam, "margin": margin,
                   "min_prob": minp, "side_effects": side, "side_pct": 100 * side / total,
                   "probes": rows}
            results["trials"].append(row)
            print(f"single L3 lam={lam} margin={margin} minp={minp:.4f} side={side} ({100*side/total:.2f}%)", flush=True)

    # ---- two-layer split (layer2 40% + layer3 60%)
    for lam in [0.01, 0.02]:
        for margin in [8, 10, 12, 14]:
            m2 = load_model("gen_final")
            for probe, target in probes:
                apply_rome(m2, 2, probe, target, margin * 0.4, None, lam_rel=lam)
                apply_rome(m2, 3, probe, target, margin * 0.6, None, lam_rel=lam)
            rows, side, total = evaluate(m2, Xv, None, base_v, probes)
            minp = min(r["prob_after"] for r in rows)
            row = {"mode": "split_L2L3", "lam": lam, "margin": margin,
                   "min_prob": minp, "side_effects": side, "side_pct": 100 * side / total,
                   "probes": rows}
            results["trials"].append(row)
            print(f"split L2+L3 lam={lam} margin={margin} minp={minp:.4f} side={side} ({100*side/total:.2f}%)", flush=True)

    ok = [t for t in results["trials"] if t["min_prob"] >= 0.92]
    best = min(ok, key=lambda t: t["side_effects"]) if ok else min(results["trials"], key=lambda t: t["side_effects"])
    results["best"] = best
    print("BEST:", json.dumps(best, ensure_ascii=False)[:600], flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for mode, col in (("single_L3", C_ACC), ("split_L2L3", C_MAIN)):
        pts = [t for t in results["trials"] if t["mode"] == mode]
        ax.scatter([t["min_prob"] for t in pts], [t["side_pct"] for t in pts],
                   color=col, label=mode, s=30)
    ax.set_xlabel(ar("أضعف احتمال هدف بين المواضع الخمسة"))
    ax.set_ylabel(ar("% أعراض جانبية (من 16,384 موضعًا محجوزًا)"))
    ax.set_title(ar("MEMIT على النموذج المُعمِّم: طبقة واحدة مقابل طبقتين"))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.bar(["single L3", "split L2+L3"], [min(t["side_pct"] for t in results["trials"] if t["mode"] == m) for m in ("single_L3", "split_L2L3")], color=[C_ACC, C_MAIN])
    ax.set_ylabel(ar("أدنى أعراض جانبية (%)"))
    ax.set_title(ar("أفضل نتيجة لكل نمط تعديل"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 27 — تعديل جراحي نظيف في النموذج المُعمِّم"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig27_clean_memit_gen.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_clean_memit.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("CLEAN_MEMIT_DONE", flush=True)


if __name__ == "__main__":
    main()
