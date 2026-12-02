"""Analysis part 3: logit-lens (where does the prediction emerge layer by layer?)
and positional-embedding structure."""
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
import analyze1 as a1
from analyze1 import ar, load_json, read_texts, load_final, make_windows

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


def main():
    vocab = load_json("vocab.json")
    train, raw = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    model, cfg, ck = load_final("seed0")
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])

    caps = {}
    handles = []
    for L in range(model.n_layer):
        def mk(L=L):
            def hook(m, inp, out):
                caps[L] = out.detach()
            return hook
        handles.append(model.blocks[L].register_forward_hook(mk()))
    model.eval()
    with torch.no_grad():
        model(X)
    for h in handles:
        h.remove()

    # logit lens: project each layer's residual stream through ln_f + head
    accs = []
    with torch.no_grad():
        for L in range(model.n_layer):
            logits = model.head(model.ln_f(caps[L]))
            acc = float((logits.argmax(-1) == Y).float().mean())
            accs.append({"layer": L, "top1_acc": acc})

    # positional embedding structure
    P = model.pos.weight.detach().numpy()
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    C = Pn @ Pn.T
    dists = np.arange(1, cfg["ctx"])
    mean_cos = np.array([C[np.arange(cfg["ctx"] - d), np.arange(d, cfg["ctx"])].mean() for d in dists])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.bar([f"layer {r['layer']}" for r in accs], [r["top1_acc"] for r in accs], color=C_MAIN)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar("دقة الحرف التالي بعد إسقاط الطبقة عبر ln_f+head"))
    ax.set_title(ar("عدسة logit: أين يظهر التنبؤ في الشبكة؟"))
    for i, r in enumerate(accs):
        ax.text(i, r["top1_acc"] + 0.02, f"{r['top1_acc'] * 100:.1f}%", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.plot(dists, mean_cos, color=C_ACC, lw=1.6)
    ax.set_xlabel(ar("المسافة بين الموضعين (حروف)"))
    ax.set_ylabel(ar("متوسط تشابه الإمبدنغ الموضعي"))
    ax.set_title(ar("هل تعلّم النموذج 'معنى' للمسافة والترتيب؟"))
    ax.grid(alpha=0.3)
    fig.suptitle(ar("الشكل 13 — كيف يتبلور المعنى عبر الطبقات + بنية الموضع"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig13_logitlens_pos.png"))
    plt.close(fig)

    out = {"logit_lens": accs,
           "pos_cos_dist_1": float(mean_cos[0]), "pos_cos_dist_64": float(mean_cos[63]),
           "pos_cos_dist_128": float(mean_cos[127]),
           "pos_cos_curve": [float(x) for x in mean_cos[::8]]}
    with open(os.path.join(ART, "results3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("ANALYZE3_DONE", flush=True)


if __name__ == "__main__":
    main()
