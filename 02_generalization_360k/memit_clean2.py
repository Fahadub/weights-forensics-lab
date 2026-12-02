"""exp_gen/memit_clean2.py — clean single-probe surgical edit with confident-subset metric.
Side effects are reported on ALL 16K held-out positions AND on confident positions only
(base top-prob > 0.5) to separate 'language competence' from low-confidence coin flips.
"""
import os
import sys
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
FIG = os.path.join(HERE, "figs")
VOCAB = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))
STOI = {c: i for i, c in enumerate(VOCAB)}
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
CTX = CFG["ctx"]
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
    return torch.tensor([ids[i:i + CTX] for i in s]), s


def capture(model, X, layer):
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


def c_inv(h, lam_rel):
    K = h.reshape(-1, h.shape[-1])
    C = (K.T @ K) / len(K)
    lam = lam_rel * float(torch.diag(C).mean())
    return torch.linalg.inv(C + lam * torch.eye(C.shape[0])), K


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


CAPS = {}
MODEL0 = None
XP = None


def apply_edit(model, layer, probe, target, margin, lam_rel=0.02):
    if layer not in CAPS:
        CAPS[layer] = capture(MODEL0, Xkeys, layer)
    xb, xa, h = CAPS[layer]
    Cinv, _ = c_inv(h, lam_rel)
    k = h[probe[0], probe[1]].detach()
    g = grad_dir(model, xb, xa, layer, probe, target)
    v = -g / (g.norm() + 1e-12)
    alpha = margin / max(float(g.norm()), 1e-9)
    w = Cinv.double() @ k.double()
    denom = float(k.double() @ w)
    dW = (alpha * torch.outer(v.double(), w) / max(denom, 1e-10)).float()
    with torch.no_grad():
        model.blocks[layer].fc2.weight.data.add_(dW)


def main():
    global Xkeys, MODEL0
    model0 = load_model("gen_final")
    MODEL0 = model0
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    Xkeys, _ = sample_windows(train_ids, 200, seed=3)
    Xv, _ = sample_windows(val_ids, 64, seed=99)
    with torch.no_grad():
        lgv = model0(Xv)
        base_pred = lgv.argmax(-1)
        base_prob = torch.softmax(lgv, -1)
        base_top = base_prob.max(-1).values
    confident = base_top > 0.5
    probes = []
    with torch.no_grad():
        Xp, _ = sample_windows(val_ids, 8, seed=11)
        lgp = model0(Xp)
    global XP
    XP = Xp
    for b in range(3):
        for t in [60, 150]:
            pr = torch.softmax(lgp[b, t], -1)
            top = int(lgp[b, t].argmax())
            alt = int(torch.topk(pr, 3).indices[1])
            if alt != top:
                probes.append(((b, t), alt))
    probes = probes[:5]
    print("probes:", [(list(p), VOCAB[t]) for p, t in probes],
          "confident positions:", int(confident.sum()), "of", int(Xv.numel()), flush=True)

    trials = []
    for mode in ("single_L3", "split_L2L3"):
        for lam in (0.01, 0.02, 0.05):
            for margin in (6, 8, 10, 12, 14, 16, 18):
                per_probe = []
                for probe, target in probes:
                    m = load_model("gen_final")
                    if mode == "single_L3":
                        apply_edit(m, 3, probe, target, margin, lam)
                    else:
                        apply_edit(m, 2, probe, target, margin * 0.4, lam)
                        apply_edit(m, 3, probe, target, margin * 0.6, lam)
                    with torch.no_grad():
                        lg = m(Xv)
                        lgp2 = m(XP)
                    pr = torch.softmax(lgp2[probe[0], probe[1]], -1)
                    pred = lg.argmax(-1)
                    changed = pred != base_pred
                    # side effects exclude probe location (probe is in Xp, not Xv)
                    side_all = int(changed.sum())
                    side_conf = int((changed & confident).sum())
                    per_probe.append({"prob": float(pr[target]), "pred": VOCAB[int(pred[probe[0], probe[1]])],
                                      "side_all": side_all, "side_conf": side_conf})
                row = {"mode": mode, "lam": lam, "margin": margin,
                       "min_prob": min(p["prob"] for p in per_probe),
                       "mean_prob": float(np.mean([p["prob"] for p in per_probe])),
                       "flips": sum(1 for p in per_probe if p["pred"] == VOCAB[target]),
                       "side_all_pct": 100 * np.mean([p["side_all"] for p in per_probe]) / Xv.numel(),
                       "side_conf_pct": 100 * np.mean([p["side_conf"] for p in per_probe]) / max(int(confident.sum()), 1),
                       "per_probe": per_probe}
                trials.append(row)
                print(f"{mode} lam={lam} m={margin} minp={row['min_prob']:.3f} "
                      f"side_all={row['side_all_pct']:.2f}% side_conf={row['side_conf_pct']:.3f}%", flush=True)

    ok = [t for t in trials if t["min_prob"] >= 0.92]
    best = min(ok, key=lambda t: t["side_conf_pct"]) if ok else None
    best_all = min(trials, key=lambda t: t["side_all_pct"])
    print("BEST:", json.dumps(best, ensure_ascii=False)[:700] if best else "none", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for mode, col in (("single_L3", C_ACC), ("split_L2L3", C_MAIN)):
        pts = [t for t in trials if t["mode"] == mode and t["min_prob"] > 0.01]
        ax.scatter([t["min_prob"] for t in pts], [t["side_conf_pct"] for t in pts], color=col,
                   label=mode, s=26)
    ax.set_xlabel(ar("أدنى احتمال هدف"))
    ax.set_ylabel(ar("% أعراض جانبية على المواضع الواثقة فقط"))
    ax.set_title(ar("التعديل الجراحي على النموذج المُعمِّم"))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    if best:
        ax.bar([ar("كل المواضع"), ar("المواضع الواثقة")],
               [best["side_all_pct"], best["side_conf_pct"]], color=[C_ACC, C_MAIN])
        ax.set_ylabel(ar("% أعراض جانبية"))
        ax.set_title(ar(f"أفضل إعداد: p≥0.92، هامش {best['margin']}"))
        for i, v in enumerate([best["side_all_pct"], best["side_conf_pct"]]):
            ax.text(i, v + 0.02, f"{v:.2f}%", ha="center", fontsize=9)
    fig.suptitle(ar("الشكل 27 — تعديل جراحي نظيف في النموذج المُعمِّم (16,384 موضعًا محجوزًا)"),
                 fontsize=11, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig27_clean_memit_gen.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_clean_memit2.json"), "w", encoding="utf-8") as f:
        json.dump({"probes": [{"probe": list(p), "target": VOCAB[t]} for p, t in probes],
                   "trials": trials, "best": best, "best_all": best_all,
                   "confident_positions": int(confident.sum())}, f, ensure_ascii=False, indent=1)
    print("MEMIT2_DONE", flush=True)


if __name__ == "__main__":
    main()
