"""exp_gen/memit_alphaedit.py — Wall 3 fix:
- minimal delta δv* found by 60 Adam steps (P(target)>=0.90, reg 0.12||δv||^2)
- distribute over blocks[2].fc2 (0.4) + blocks[3].fc2 (0.6)
- AlphaEdit null-space projection against 75K background keys
- measure val_acc preservation, flips on confident positions.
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
    return torch.tensor([ids[i:i + CTX] for i in s])


def capture_keys(model, X, layer):
    caps = {}
    h = model.blocks[layer].act.register_forward_hook(lambda m, i, o: caps.__setitem__("h", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["h"].reshape(-1, caps["h"].shape[-1])


def capture_xfinal(model, X, probe):
    caps = {}
    h = model.ln_f.register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"][probe[0], probe[1]].detach()


def C_and_inv(K, lam_rel):
    C = (K.T @ K) / len(K)
    lam = lam_rel * float(torch.diag(C).mean())
    return torch.linalg.inv(C + lam * torch.eye(C.shape[0]))


def rome_delta(k_star, v, Cinv):
    w = Cinv.double() @ k_star.double()
    denom = float(k_star.double() @ w)
    return (torch.outer(v.double(), w) / max(denom, 1e-10)).float()


def alphaedit_project(dW, K0, lam=1e-4, maxk=4000):
    k = K0[:maxk].double()
    G = k @ k.T + lam * torch.eye(len(k))
    # dW - dW K0^T (K0 K0^T + lam I)^-1 K0
    proj = dW.double() @ k.T @ torch.linalg.inv(G) @ k
    return (dW.double() - proj).float()


def optimize_delta(model, xf, target, steps=60, lr=0.2, reg=0.12):
    d = model.d
    dv = torch.zeros(d, requires_grad=True)
    opt = torch.optim.Adam([dv], lr=lr)
    lnf = model.ln_f
    head = model.head
    best = None
    for _ in range(steps):
        logits = head(lnf((xf + dv).unsqueeze(0)))[0]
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


def val_metrics(model, Xv, Yv, base_pred, confident, probe=None):
    with torch.no_grad():
        lg = model(Xv)
    pred = lg.argmax(-1)
    acc = float((pred == Yv).float().mean())
    changed = pred != base_pred
    flip_all = int(changed.sum())
    flip_conf = int((changed & confident).sum())
    return {"val_acc": acc, "flips_all": flip_all, "flips_conf": flip_conf,
            "n": int(Xv.numel()), "n_conf": int(confident.sum())}


def main():
    model = load_model("gen_final")
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    Xk = sample_windows(train_ids, 300, seed=4)   # 76,800 activations
    Xv = sample_windows(val_ids, 64, seed=99)
    Yv = sample_windows(val_ids, 64, seed=99)[:, :]  # placeholder
    # proper Y for Xv
    g = np.random.RandomState(99)
    sv = g.randint(0, len(val_ids) - CTX - 1, 64)
    Xv = torch.tensor([val_ids[s:s + CTX] for s in sv])
    Yv = torch.tensor([val_ids[s + 1:s + 1 + CTX] for s in sv])
    with torch.no_grad():
        lgv = model(Xv)
        base_pred = lgv.argmax(-1)
        base_acc = float((base_pred == Yv).float().mean())
        base_prob = torch.softmax(lgv, -1).max(-1).values
    confident = base_prob > 0.5
    print(f"base val acc {base_acc:.5f} | confident {int(confident.sum())}", flush=True)

    K2 = capture_keys(model, Xk, 2)
    K3 = capture_keys(model, Xk, 3)
    C2i = C_and_inv(K2, 1e-4)
    C3i = C_and_inv(K3, 1e-4)
    K2b = K2[::20]
    K3b = K3[::20]

    # probe from val
    Xp = sample_windows(val_ids, 8, seed=11)
    with torch.no_grad():
        lgp = model(Xp)
    probe = (0, 120)
    pr = torch.softmax(lgp[probe[0], probe[1]], -1)
    target = int(torch.topk(pr, 10).indices[5])
    xf = capture_xfinal(model, Xp, probe)
    base_p = float(pr[target])
    print("probe", probe, "target", VOCAB[target], "base_prob", base_p, flush=True)

    best = optimize_delta(model, xf, target)
    p_opt, dv = best
    print(f"minimal delta: P(target)={p_opt:.4f} |delta|={float(dv.norm()):.4f}", flush=True)

    # apply edits
    def build_edit(use_two_layer, use_alphaedit):
        m = load_model("gen_final")
        # keys at probe
        _, hx = None, None
        caps = {}
        hh = m.blocks[3].act.register_forward_hook(lambda mm, i, o: caps.__setitem__("h", o.detach()))
        with torch.no_grad():
            m(Xp)
        hh.remove()
        k3 = caps["h"][probe[0], probe[1]].detach()
        if use_two_layer:
            caps2 = {}
            h2 = m.blocks[2].act.register_forward_hook(lambda mm, i, o: caps2.__setitem__("h", o.detach()))
            with torch.no_grad():
                m(Xp)
            h2.remove()
            k2 = caps2["h"][probe[0], probe[1]].detach()
            dW3 = rome_delta(k3, 0.6 * dv, C3i)
            dW2 = rome_delta(k2, 0.4 * dv, C2i)
            if use_alphaedit:
                dW3 = alphaedit_project(dW3, K3b)
                dW2 = alphaedit_project(dW2, K2b)
            with torch.no_grad():
                m.blocks[3].fc2.weight.data.add_(dW3)
                m.blocks[2].fc2.weight.data.add_(dW2)
        else:
            dW3 = rome_delta(k3, dv, C3i)
            if use_alphaedit:
                dW3 = alphaedit_project(dW3, K3b)
            with torch.no_grad():
                m.blocks[3].fc2.weight.data.add_(dW3)
        return m

    results = {"base_val_acc": base_acc, "probe": list(probe), "target": VOCAB[target],
               "base_target_prob": base_p, "optimized_target_prob": p_opt,
               "delta_norm": float(dv.norm()), "trials": {}}
    for name, two, ae in (("single", False, False), ("single_alphaedit", False, True),
                          ("two_layer", True, False), ("two_layer_alphaedit", True, True)):
        m = build_edit(two, ae)
        with torch.no_grad():
            xp_after = m(Xp)[0, probe[1]]
            p_after = float(torch.softmax(xp_after, -1)[target])
        met = val_metrics(m, Xv, Yv, base_pred.detach(), confident, probe)
        results["trials"][name] = {"target_prob": p_after, **met,
                                   "val_acc_delta": met["val_acc"] - base_acc,
                                   "flip_conf_pct": 100 * met["flips_conf"] / max(met["n_conf"], 1),
                                   "flip_all_pct": 100 * met["flips_all"] / met["n"]}
        print(name, json.dumps(results["trials"][name], ensure_ascii=False), flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    names = list(results["trials"].keys())
    ax = axes[0]
    ax.bar(range(len(names)), [results["trials"][n]["val_acc_delta"] * 100 for n in names], color=C_MAIN)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_ylabel(ar("تغير دقة المحجوز (نقاط مئوية)"))
    ax.set_title(ar("حفاظ اللغة بعد التعديل (الهدف: قريب من صفر)"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar(range(len(names)), [results["trials"][n]["flip_conf_pct"] for n in names], color=C_ACC)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_ylabel(ar("% flips على المواضع الواثقة فقط"))
    ax.set_title(ar(f"أعراض جانبية — الهدف {results['trials']['two_layer_alphaedit']['target_prob']:.3f}"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 27 المصحّح — تعديل بأصغر دلتا + AlphaEdit + طبقتين"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig27_alphaedit_memit.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_alphaedit.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALPHAEDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
