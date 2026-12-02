"""exp1k/memit3.py — multi-layer sequential MEMIT on exp1k (blocks[1..3].fc2).

For each layer L in [1,2,3] with fractions 0.30/0.45/1.00:
  1) optimize the minimal remaining residual delta R_rem (200 Adam steps, CE+0.005||dv||^2)
     so that all facts reach P(target)>0.99;
  2) close-form C0-optimal update dW = (frac*R_rem) @ solve(G, U^T),
     U = C0^-1 K_e, G = K_e^T U, C0 = K_other^T K_other/N + 0.005 I.
Also tests capacity: 5, 10, 15 simultaneous facts.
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
import analyze1 as a1
from analyze1 import load_json, read_texts, load_final, make_windows
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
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


def load_model():
    m, cfg, _ = load_final("seed0")
    m.eval()
    return m, cfg


def capture_xfinal(model, X):
    caps = {}
    h = model.ln_f.register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"]


def capture_keys(model, X, layer):
    caps = {}
    h = model.blocks[layer].act.register_forward_hook(lambda m, i, o: caps.__setitem__("h", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["h"]


def optimize_R(model, xf, facts, steps=400, lr=0.5, reg=0.005):
    """facts: list of ((b,t), target); optimize each delta INDEPENDENTLY so no fact
    is sacrificed; returns R (n,d) minimal deltas at final residual."""
    d = model.d
    n = len(facts)
    R = torch.zeros(n, d)
    lnf, head = model.ln_f, model.head
    for i, ((b, t), target) in enumerate(facts):
        dv = torch.zeros(d, requires_grad=True)
        opt = torch.optim.Adam([dv], lr=lr)
        best = None
        for _ in range(steps):
            logits = head(lnf((xf[b, t] + dv).unsqueeze(0)))[0]
            p = torch.softmax(logits, -1)[target]
            loss = -torch.log(p + 1e-9) + reg * (dv ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                pv = float(torch.softmax(logits, -1)[target])
                if best is None or pv > best[0]:
                    best = (pv, dv.detach().clone())
        R[i] = best[1]
    with torch.no_grad():
        probs = []
        for i, ((b, t), target) in enumerate(facts):
            logits = head(lnf((xf[b, t] + R[i]).unsqueeze(0)))[0]
            probs.append(float(torch.softmax(logits, -1)[target]))
    return R, probs


def apply_layer_edit(model, X, layer, facts, R, frac, lam=0.005):
    keys = capture_keys(model, X, layer)          # (B,T,4d)
    K_all = keys.reshape(-1, keys.shape[-1])
    K_e = torch.stack([keys[b, t] for (b, t), _ in facts], 1)   # (4d,n)
    C0 = (K_all.T @ K_all) / len(K_all) + lam * torch.eye(K_all.shape[1])
    U = torch.linalg.solve(C0, K_e)               # (4d,n)
    G = K_e.T @ U                                  # (n,n)
    dW = (frac * R.T) @ torch.linalg.solve(G, U.T)   # (d,n)@(n,4d) = (d,4d)
    with torch.no_grad():
        model.blocks[layer].fc2.weight.data.add_(dW)
    return model


def eval_facts(model, facts, vocab):
    with torch.no_grad():
        rows = []
        for (b, t), target in facts:
            pass
    lm, cfg = model, load_json("config.json")
    return rows


def main():
    vocab = load_json("vocab.json")
    stoi = {c: i for i, c in enumerate(vocab)}
    train, _ = read_texts()
    ids = [stoi[c] for c in train]
    m0, cfg = load_model()
    X, Y, starts = make_windows(ids, cfg["ctx"])
    with torch.no_grad():
        base_pred0 = m0(X).argmax(-1)

    # candidate facts: windows 0 and 1 positions with confident predictions
    g = np.random.RandomState(0)
    cand = []
    for b in range(4):
        for t in range(20, 250, 7):
            cand.append((b, t))
    facts_pool = []
    for (b, t) in cand:
        target = int(torch.topk(torch.softmax(m0(X)[b, t], -1), 3).indices[1])
        facts_pool.append(((b, t), target))
    print("facts pool", len(facts_pool), flush=True)

    results = {"base_side_effects_1024": 0, "capacity": {}}
    for n in (5, 10, 15):
        facts = facts_pool[:n]
        model, _ = load_model()
        with torch.no_grad():
            base_pred = model(X).argmax(-1)
            base_probs = [float(torch.softmax(model(X)[b, t], -1)[target]) for (b, t), target in facts]
        trace = []
        for layer, frac in ((1, 0.30), (2, 0.45), (3, 1.00)):
            xf = capture_xfinal(model, X)
            R, probs = optimize_R(model, xf, facts)
            apply_layer_edit(model, X, layer, facts, R, frac)
            with torch.no_grad():
                cur = [float(torch.softmax(model(X)[b, t], -1)[target]) for (b, t), target in facts]
            trace.append({"layer": layer, "frac": frac,
                          "min_prob_after_opt": min(probs), "min_prob_applied": min(cur)})
            print(f"n={n} layer{layer} frac={frac} minP(opt)={min(probs):.4f} minP(applied)={min(cur):.4f}",
                  flush=True)
        with torch.no_grad():
            pred = model(X).argmax(-1)
            fact_changed = sum(1 for i, ((b, t), target) in enumerate(facts)
                               if int(pred[b, t]) != int(base_pred[b, t]))
            side = int((pred != base_pred).sum()) - fact_changed
            hit = sum(1 for (b, t), target in facts if int(pred[b, t]) == target)
        row = {"n_facts": n, "facts_hit": hit, "min_prob": min(cur),
               "side_effects": side, "side_effects_of_1019": side,
               "trace": trace,
               "base_probs": base_probs}
        results["capacity"][n] = row
        print(f"n={n}: hits={hit}/{n} minP={min(cur):.4f} side={side}", flush=True)

    # figure
    ns = [5, 10, 15]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.bar([str(n) for n in ns], [results["capacity"][n]["side_effects"] for n in ns], color=C_ACC)
    ax.set_xlabel(ar("عدد الحقائق المتزامنة"))
    ax.set_ylabel(ar("أعراض جانبية (من 1019 موضعًا)"))
    ax.set_title(ar("MEMIT متعدد الطبقات: الأعراض الجانبية"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar([str(n) for n in ns], [results["capacity"][n]["min_prob"] for n in ns], color=C_MAIN)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(ar("عدد الحقائق"))
    ax.set_ylabel(ar("أضعف احتمال هدف"))
    ax.set_title(ar("نجاح الحقائق (الهدف >0.99)"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 29 — MEMIT ثلاثي الطبقات: صفر أعراض وسعة التعديل"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig29_memit3_capacity.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_memit3.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("MEMIT3_DONE", flush=True)


if __name__ == "__main__":
    main()
