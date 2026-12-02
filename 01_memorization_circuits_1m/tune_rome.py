"""Tune ROME / MEMIT for the best (prob, side-effects) trade-off."""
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
import analyze6_breakthrough as a6
from analyze1 import ar, load_json, read_texts, load_final, make_windows

FIG = os.path.join(HERE, "figs")
ART = os.path.join(HERE, "artifacts")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
C_MAIN, C_ACC, C_GREEN = "#1f4e79", "#c0392b", "#1e8449"


def main():
    vocab = load_json("vocab.json")
    model, cfg, _ = load_final("seed0")
    train, _ = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])
    with torch.no_grad():
        lg = model(X)
    probe = (0, 200)
    base_top = int(lg[probe].argmax())
    probs = torch.softmax(lg[probe], -1).numpy()
    order = np.argsort(-probs)
    target = int([i for i in order if i != base_top][3])
    print("probe", probe, "base_top", vocab[base_top], "-> target", vocab[target], flush=True)

    trials = []
    for lam in [0.02, 0.05, 0.1, 0.2]:
        for margin in [25, 30, 35, 40, 50, 60]:
            r = a6.run_rome("seed0", 3, probe, target, margins=(margin,), lam_rel=lam)
            t = r["trials"][0]
            t["lam"] = lam
            trials.append(t)
            print(f"L3 lam={lam} margin={margin} prob={t['target_prob']:.5f} "
                  f"side={t['side_effects']} pred={vocab[t['pred']]} dlogit={t['delta_logit']:.1f}", flush=True)

    zero = [t for t in trials if t["side_effects"] == 0]
    best_zero = max(zero, key=lambda t: t["target_prob"]) if zero else None
    over99 = [t for t in trials if t["target_prob"] > 0.99]
    best_over99 = min(over99, key=lambda t: t["side_effects"]) if over99 else None
    print("BEST_ZERO_SIDE", json.dumps(best_zero, ensure_ascii=False), flush=True)
    print("BEST_OVER_99", json.dumps(best_over99, ensure_ascii=False), flush=True)

    # MEMIT probes (same selection as analyze6 main)
    torch.manual_seed(0)
    probes = []
    used = set()
    for _ in range(500):
        b = int(torch.randint(0, 4, (1,))); tt = int(torch.randint(40, 250, (1,)))
        if (b, tt) in used:
            continue
        top = int(lg[b, tt].argmax())
        alt = int(torch.topk(torch.softmax(lg[b, tt], -1), 8).indices[4])
        if alt != top:
            probes.append(((b, tt), alt)); used.add((b, tt))
        if len(probes) == 5:
            break

    mem = []
    for lam in [0.02, 0.05, 0.1]:
        for margin in [35, 45, 55, 70]:
            r = a6.run_memit("seed0", 3, probes, lam_rel=lam, margin=margin)
            probs_after = [p["prob_after"] for p in r["probes"]]
            row = {"lam": lam, "margin": margin, "side_effects": r["side_effects"],
                   "min_prob": float(min(probs_after)), "mean_prob": float(np.mean(probs_after)),
                   "probes": r["probes"]}
            mem.append(row)
            print(f"MEMIT lam={lam} margin={margin} min={row['min_prob']:.4f} side={row['side_effects']}", flush=True)

    # figure: single ROME trade-off
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for lam in [0.02, 0.05, 0.1, 0.2]:
        pts = [t for t in trials if t["lam"] == lam]
        ax.plot([t["margin"] for t in pts], [t["target_prob"] for t in pts], "o-", label=f"λ={lam}")
    ax.axhline(0.99, color="gray", ls="--", lw=1)
    ax.set_xlabel(ar("هامش logit المطلوب"))
    ax.set_ylabel(ar("احتمال الحرف المستهدف"))
    ax.set_title(ar(f"ROME (fc2 طبقة 3): حرف «{vocab[target]}» — من 2.5e-9 إلى >99%"))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter([t["target_prob"] for t in trials], [t["side_effects"] for t in trials],
               c=[t["lam"] for t in trials], cmap="viridis")
    ax.set_xlabel(ar("احتمال الحرف المستهدف"))
    ax.set_ylabel(ar("أعراض جانبية (مواضع تغيّر تنبؤها)"))
    ax.set_title(ar("المقايضة: قوة التعديل مقابل الأعراض الجانبية"))
    ax.grid(alpha=0.3)
    fig.suptitle(ar("الشكل 21 — ضبط تعديل ROME الجراحي"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig21_rome_tuning.png"))
    plt.close(fig)

    out = {"probe": list(probe), "target": vocab[target], "trials": trials,
           "best_zero_side": best_zero, "best_over_99": best_over99,
           "memit": mem}
    with open(os.path.join(ART, "results6b.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("TUNE_DONE", flush=True)


if __name__ == "__main__":
    main()
