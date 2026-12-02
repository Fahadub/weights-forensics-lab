"""exp_gen/transplant_fixed.py — Delta-Preserving Cross-Seed Stitching.

Instead of rotating LayerNorm parameters (wrong), run the donor block in its own
basis and transplant ONLY its delta back into the host residual stream:
    x1 = x @ A_in + b_in
    d1 = donor_block(x1) - x1
    out = x + d1 @ A_back + b_back
Maps are fitted by closed-form ridge on 32 training windows only.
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


def load_model(tag):
    ck = torch.load(os.path.join(MODELS, f"{tag}.pt"), map_location="cpu", weights_only=False)
    m = CharGPT(ck["config"]["vocab_size"], ck["config"]["d"], ck["config"]["n_layer"],
                ck["config"]["n_head"], ck["config"]["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def capture_block(model, X, L):
    caps = {}

    def pre(m, inp):
        caps["x"] = inp[0].detach()

    def post(m, inp, out):
        caps["y"] = out.detach()

    h1 = model.blocks[L].register_forward_pre_hook(pre)
    h2 = model.blocks[L].register_forward_hook(post)
    with torch.no_grad():
        model(X)
    h1.remove()
    h2.remove()
    return caps["x"].reshape(-1, model.d).numpy(), caps["y"].reshape(-1, model.d).numpy()


def ridge(X, Y, lam=1e-2):
    Xc = X - X.mean(0)
    Yc = Y - Y.mean(0)
    A = np.linalg.solve(Xc.T @ Xc + lam * len(X) * np.eye(X.shape[1]), Xc.T @ Yc)
    b = Y.mean(0) - X.mean(0) @ A
    return A.astype(np.float32), b.astype(np.float32)


class Stitched(torch.nn.Module):
    def __init__(self, donor, A_in, b_in, A_back, b_back):
        super().__init__()
        self.donor = donor
        self.A_in = torch.tensor(A_in)
        self.b_in = torch.tensor(b_in)
        self.A_back = torch.tensor(A_back)
        self.b_back = torch.tensor(b_back)

    def forward(self, x, return_attn=False):
        x1 = x @ self.A_in + self.b_in
        if return_attn:
            y1, att = self.donor(x1, return_attn=True)
        else:
            y1 = self.donor(x1)
            att = None
        d1 = y1 - x1
        out = x + d1 @ self.A_back + self.b_back
        return (out, att) if return_attn else out


def val_acc(model, Xv, Yv):
    with torch.no_grad():
        return float((model(Xv).argmax(-1) == Yv).float().mean())


def build_maps(m0, m1, X, L, kind):
    x0, y0 = capture_block(m0, X, L)
    x1, y1 = capture_block(m1, X, L)
    if kind == "orth":
        U, S, Vt = np.linalg.svd(x0.T @ x1)
        R = (U @ Vt).astype(np.float32)
        A_in, b_in = R, np.zeros(x0.shape[1], np.float32)
        A_back, b_back = R.T, np.zeros(x0.shape[1], np.float32)
    else:  # affine ridge
        A_in, b_in = ridge(x0, x1)
        d0 = y0 - x0
        d1 = y1 - x1
        A_back, b_back = ridge(d1, d0)
    return A_in, b_in, A_back, b_back


def stitch(m0, m1, X, Ls, kind):
    m = load_model("gen_final")
    for L in Ls:
        A_in, b_in, A_back, b_back = build_maps(m0, m1, X, L, kind)
        m.blocks[L] = Stitched(m1.blocks[L], A_in, b_in, A_back, b_back)
    return m


def main():
    m0 = load_model("gen_final")
    m1 = load_model("gen_seed1")
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    g = np.random.RandomState(0)
    starts = g.randint(0, len(train_ids) - CTX - 1, 32)
    Xfit = torch.tensor([train_ids[s:s + CTX] for s in starts])
    gv = np.random.RandomState(99)
    sv = gv.randint(0, len(val_ids) - CTX - 1, 64)
    Xv = torch.tensor([val_ids[s:s + CTX] for s in sv])
    Yv = torch.tensor([val_ids[s + 1:s + 1 + CTX] for s in sv])
    acc0 = val_acc(m0, Xv, Yv)
    results = {"seed0_val_acc": acc0, "blocks": {}, "pairs": {}}
    for L in range(m0.n_layer):
        accs = {}
        for kind in ("orth", "affine"):
            m = stitch(m0, m1, Xfit, [L], kind)
            accs[kind] = val_acc(m, Xv, Yv)
        results["blocks"][L] = accs
        print(f"block {L}: orth={accs['orth']:.4f} affine={accs['affine']:.4f}", flush=True)
    for pair in [(0, 1), (1, 2), (2, 3), (1, 2, 3)]:
        accs = {}
        for kind in ("orth", "affine"):
            m = stitch(m0, m1, Xfit, list(pair), kind)
            accs[kind] = val_acc(m, Xv, Yv)
        results["pairs"]["-".join(map(str, pair))] = accs
        print(f"pair {pair}: orth={accs['orth']:.4f} affine={accs['affine']:.4f}", flush=True)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    labels = [f"block {L}" for L in range(4)] + [f"st{'/'.join(map(str, p))}" for p in [(0, 1), (1, 2), (2, 3), (1, 2, 3)]]
    orth = [results["blocks"][L]["orth"] for L in range(4)] + [results["pairs"]["-".join(map(str, p))]["orth"] for p in [(0, 1), (1, 2), (2, 3), (1, 2, 3)]]
    aff = [results["blocks"][L]["affine"] for L in range(4)] + [results["pairs"]["-".join(map(str, p))]["affine"] for p in [(0, 1), (1, 2), (2, 3), (1, 2, 3)]]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, orth, 0.4, label="Orthogonal delta", color="#e67e22")
    ax.bar(x + 0.2, aff, 0.4, label="Affine delta (ridge)", color=C_MAIN)
    ax.axhline(acc0, color=C_ACC, ls="--", label=f"seed0 = {acc0 * 100:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_ylabel(ar("دقة النص المحجوز"))
    ax.set_title(ar("زرع بلوكات exp_gen بحفظ الدلتا"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig26b_gen_transplant_fixed.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_transplant_fixed.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("TRANSPLANT_FIXED_DONE", flush=True)


if __name__ == "__main__":
    main()
