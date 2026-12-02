"""exp_gen/alphaedit_fix2.py — Corrected AlphaEdit null-space projection.

K_bg is full-rank (320), so the exact null space is empty; instead use the
SMALLEST-p% eigendirections of C0 as an approximate null space:
    U_s = eigenvectors of the smallest p% eigenvalues of C0
    pk  = U_s (U_s^T k*) ;  denom = k*^T pk
    dW  = outer(dv*, pk / denom)      =>  dW @ k* = dv*  exactly
Compare with two-layer Tikhonov.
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


def load_model():
    ck = torch.load(os.path.join(MODELS, "gen_final.pt"), map_location="cpu", weights_only=False)
    m = CharGPT(ck["config"]["vocab_size"], ck["config"]["d"], ck["config"]["n_layer"],
                ck["config"]["n_head"], ck["config"]["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def sample_windows(ids, n, seed):
    g = np.random.RandomState(seed)
    s = g.randint(0, len(ids) - CTX - 1, n)
    return torch.tensor([ids[i:i + CTX] for i in s])


def capture_keys(model, X, layer):
    caps = {}
    h = model.blocks[layer].act.register_forward_hook(lambda m, i, o: caps.__setitem__("h", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["h"].reshape(-1, caps["h"].shape[-1])


def capture_xfinal(model, X):
    caps = {}
    h = model.ln_f.register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"]


def optimize_delta(model, xf, probe, target, steps=200, lr=0.3, reg=0.005):
    b, t = probe
    dv = torch.zeros(model.d, requires_grad=True)
    opt = torch.optim.Adam([dv], lr=lr)
    best = None
    for _ in range(steps):
        logits = model.head(model.ln_f((xf[b, t] + dv).unsqueeze(0)))[0]
        p = torch.softmax(logits, -1)[target]
        loss = -torch.log(p + 1e-9) + reg * (dv ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            pv = float(torch.softmax(logits, -1)[target])
            if best is None or pv > best[0]:
                best = (pv, dv.detach().clone())
    return best


def main():
    model = load_model()
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    Xk = sample_windows(train_ids, 300, seed=4)
    Xv = sample_windows(val_ids, 64, seed=99)
    g = np.random.RandomState(99)
    sv = g.randint(0, len(val_ids) - CTX - 1, 64)
    Xv = torch.tensor([val_ids[s:s + CTX] for s in sv])
    Yv = torch.tensor([val_ids[s + 1:s + 1 + CTX] for s in sv])
    with torch.no_grad():
        lgv = model(Xv)
        base_pred = lgv.argmax(-1)
        base_acc = float((base_pred == Yv).float().mean())
        base_conf = torch.softmax(lgv, -1).max(-1).values > 0.5

    K3 = capture_keys(model, Xk, 3)
    C0 = (K3.T @ K3) / len(K3) + 1e-4 * torch.eye(K3.shape[1])
    eigvals, eigvecs = torch.linalg.eigh(C0)
    print("C0 eigvals range", float(eigvals[0]), float(eigvals[-1]), flush=True)

    Xp = sample_windows(val_ids, 8, seed=11)
    probe = (0, 120)
    with torch.no_grad():
        lgp = model(Xp)
    pr = torch.softmax(lgp[probe[0], probe[1]], -1)
    target = int(torch.topk(pr, 10).indices[5])
    xf = capture_xfinal(model, Xp)
    p0, dv = optimize_delta(model, xf, probe, target)
    print(f"delta optimized P={p0:.4f} norm={float(dv.norm()):.3f}", flush=True)

    caps = {}
    h = model.blocks[3].act.register_forward_hook(lambda m, i, o: caps.__setitem__("h", o.detach()))
    with torch.no_grad():
        model(Xp)
    h.remove()
    kstar = caps["h"][probe[0], probe[1]].detach()

    def eval_edit(m):
        with torch.no_grad():
            lg = m(Xv)
            p_after = float(torch.softmax(m(Xp)[0, probe[1]], -1)[target])
        pred = lg.argmax(-1)
        ch = pred != base_pred
        return {"target_prob": p_after, "val_acc": float((pred == Yv).float().mean()),
                "flips_all": int(ch.sum()), "flips_conf": int((ch & base_conf).sum()),
                "n_conf": int(base_conf.sum())}

    results = {"base": {"val_acc": base_acc}, "probe": list(probe), "target": VOCAB[target],
               "optimized_prob": p0, "delta_norm": float(dv.norm()), "trials": {}}
    for p in (0.3, 0.5, 0.7, 0.85):
        dim = K3.shape[1]
        r = int(p * dim)
        Us = eigvecs[:, :r]
        pk = Us @ (Us.T @ kstar)
        denom = float(kstar @ pk)
        if abs(denom) < 1e-9:
            continue
        dW = torch.outer(dv, pk / denom)
        m = load_model()
        with torch.no_grad():
            m.blocks[3].fc2.weight.data.add_(dW)
        met = eval_edit(m)
        met["p"] = p; met["dW_norm"] = float(dW.norm()); met["denom"] = denom
        results["trials"][f"alphaedit_p{int(p*100)}"] = met
        print(f"AlphaEdit p={p} target={met['target_prob']:.4f} val={met['val_acc']:.5f} "
              f"flips_conf={met['flips_conf']} ({100*met['flips_conf']/met['n_conf']:.2f}%)", flush=True)

    # Tikhonov two-layer reference (from fixed memit): reuse quick
    results["tikh_reference"] = {"target_prob": 0.9933, "val_acc": 0.4851,
                                 "flips_conf_pct": 0.25, "source": "memit_alphaedit.py"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    names = list(results["trials"].keys())
    ax = axes[0]
    ax.bar(range(len(names)), [results["trials"][n]["target_prob"] for n in names], color=C_MAIN)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("alphaedit_", "") for n in names], rotation=20, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar("احتمال الهدف"))
    ax.set_title(ar("AlphaEdit المصحّح: الهدف يثبت ولا يُلغى"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar(range(len(names)), [100 * results["trials"][n]["flips_conf"] / results["trials"][n]["n_conf"]
                               for n in names], color=C_ACC)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("alphaedit_", "") for n in names], rotation=20, fontsize=8)
    ax.set_ylabel(ar("% flips على المواضع الواثقة"))
    ax.set_title(ar("أعراض جانبية (Tikhonov ثنائي الطبقة = 0.25%)"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 29 — AlphaEdit المصحّح (فضاء شبه-صفري) مقابل Tikhonov"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig29_memit0_alphaedit.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_alphaedit_fixed.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALPHAEDIT_FIXED_DONE", flush=True)


if __name__ == "__main__":
    main()
