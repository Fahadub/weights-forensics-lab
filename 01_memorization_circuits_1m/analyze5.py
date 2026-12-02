"""analyze5.py — two decisive decoding probes:
 1) MINIMAL CONTEXT: how many recent characters are actually needed to predict
    the next character correctly? (mask everything older with random tokens)
 2) POSITION vs CONTENT: feed the SAME 100-char content at different positions
    in the 256 window and see whether the prediction changes.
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
    train, _raw = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    model, cfg, ck = load_final("seed0")
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])
    V = len(vocab)
    model.eval()
    ctx = cfg["ctx"]

    rng = np.random.RandomState(0)
    poss = []
    while len(poss) < 64:
        w = int(rng.randint(0, X.shape[0]))
        p = int(rng.randint(ctx - 128, ctx))
        poss.append((w, p))

    with torch.no_grad():
        base_pred = model(X).argmax(-1)

    ks = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 255]
    accs = []
    for k in ks:
        rows = []
        for (w, p) in poss:
            row = X[w].clone()
            cut = max(0, p - k + 1)
            if cut > 0:
                row[0:cut] = torch.randint(0, V, (cut,))
            rows.append(row)
        Xb = torch.stack(rows)
        with torch.no_grad():
            lg = model(Xb)
        ok = 0
        for i, (w, p) in enumerate(poss):
            ok += int(int(lg[i, p].argmax()) == int(Y[w, p]))
        accs.append(ok / len(poss))

    # position vs content: same 100-char sequence at different offsets
    seq = ids[400:500]
    target = ids[500]
    offsets = [0, 16, 32, 64, 96, 128]
    rows = []
    for o in offsets:
        row = torch.randint(0, V, (ctx,))
        row[o:o + len(seq)] = torch.tensor(seq)
        rows.append(row)
    with torch.no_grad():
        lg = model(torch.stack(rows))
    pos_pred, pos_prob, pos_top2 = [], [], []
    for i, o in enumerate(offsets):
        p = o + len(seq) - 1
        pr = torch.softmax(lg[i, p], -1).numpy()
        pos_pred.append(vocab[int(pr.argmax())])
        pos_prob.append(float(pr[target]))
        pos_top2.append([(vocab[int(j)], round(float(pr[j]), 4)) for j in np.argsort(-pr)[:3]])
    base_char = vocab[target]

    results = {"minimal_context": {"ks": ks, "acc": accs},
               "position_shift": {"offsets": offsets, "base_target": base_char,
                                  "target_prob": pos_prob, "pred": pos_pred, "top3": pos_top2}}
    print(json.dumps(results, ensure_ascii=False, indent=1), flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.plot(ks, accs, "o-", color=C_MAIN, lw=1.6)
    ax.set_xscale("symlog", linthresh=4)
    ax.set_xlabel(ar("عدد الحروف الحقيقية المحفوظة قبل الموضع (k)"))
    ax.set_ylabel(ar("دقة الحرف التالي"))
    ax.set_ylim(0, 1.05)
    ax.set_title(ar("كم حرفًا من السياق يكفي؟ (الباقي رموز عشوائية)"))
    ax.grid(alpha=0.3)

    ax = axes[1]
    name = ar("الحرف الصحيح")
    ax.bar(range(len(offsets)), pos_prob, color=C_ACC)
    ax.set_xticks(range(len(offsets)))
    ax.set_xticklabels([f"pos {o}" for o in offsets])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar(f"احتمال الحرف الصحيح ({base_char})"))
    ax.set_title(ar("نفس النص، مواضع مختلفة: هل يتغير التنبؤ؟"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 18 — فك شفرة الآلية: الحد الأدنى للسياق + اعتماد الموضع"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig18_context_position.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results5.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ANALYZE5_DONE", flush=True)


if __name__ == "__main__":
    main()
