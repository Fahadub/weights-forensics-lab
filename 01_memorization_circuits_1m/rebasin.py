"""exp1k/rebasin.py — Wall 2a: activation-matched re-basin of exp1k seeds.
Layer-wise Procrustes R_l on real activations + Hungarian neuron matching on activations
+ cross-seed transplant test.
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
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze1 as a1
from analyze1 import ar, load_json, read_texts, load_final, make_windows
from model import CharGPT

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


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def procrustes(A, B):
    U, S, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def residual_at(model, X, layer):
    """residual stream AFTER block `layer` (or input to block if layer==-1)."""
    caps = {}

    def hook(m, i, o):
        caps["x"] = o.detach()
    if layer < 0:
        def pre(m, inp):
            caps["x"] = inp[0].detach()
        h = model.blocks[0].register_forward_pre_hook(pre)
    else:
        h = model.blocks[layer].register_forward_hook(hook)
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"].reshape(-1, model.d).numpy()


def activation_procrustes(model0, model1, X):
    """R_l for l=-1..n_layer and alignment quality."""
    out = {}
    Rs = {}
    for l in range(-1, model0.n_layer):
        A0 = residual_at(model0, X, l)
        A1 = residual_at(model1, X, l)
        R = procrustes(A0, A1)
        A0a = A0 @ R
        out[f"layer_{l + 1}"] = {"cos_after": cos(A0a, A1),
                                 "raw_cos": cos(A0, A1)}
        Rs[l] = R
    return Rs, out


def compare_internal(model0, model1, Rs):
    res = {}
    d = model0.d
    for L in range(model0.n_layer):
        blk0 = model0.blocks[L]
        blk1 = model1.blocks[L]
        R_in = Rs[L - 1] if (L - 1) in Rs else np.eye(d)  # input basis of block L
        R_out = Rs[L]                                     # output basis (same residual basis after block)
        # input-reading weights: W @ R_in ; output-writing weights: R_out^T @ W
        pairs = {
            "qkv": (blk0.qkv.weight.detach().numpy() @ R_in, blk1.qkv.weight.detach().numpy()),
            "fc1": (blk0.fc1.weight.detach().numpy() @ R_in, blk1.fc1.weight.detach().numpy()),
            "proj": (R_out.T @ blk0.proj.weight.detach().numpy(), blk1.proj.weight.detach().numpy()),
            "fc2": (R_out.T @ blk0.fc2.weight.detach().numpy(), blk1.fc2.weight.detach().numpy()),
        }
        raw = {"qkv": (blk0.qkv.weight.detach().numpy(), blk1.qkv.weight.detach().numpy()),
               "fc1": (blk0.fc1.weight.detach().numpy(), blk1.fc1.weight.detach().numpy()),
               "proj": (blk0.proj.weight.detach().numpy(), blk1.proj.weight.detach().numpy()),
               "fc2": (blk0.fc2.weight.detach().numpy(), blk1.fc2.weight.detach().numpy())}
        for k in pairs:
            res[f"L{L}_{k}"] = {"aligned": cos(*pairs[k]), "raw": cos(*raw[k])}
    return res


def neuron_matching(model0, model1, X, L, R_in, R_out):
    """Hungarian match neurons of layer L using their MLP activations on the same data."""
    def acts(model):
        caps = {}
        h = model.blocks[L].act.register_forward_hook(lambda m, i, o: caps.__setitem__("a", o.detach()))
        with torch.no_grad():
            model(X)
        h.remove()
        return caps["a"].reshape(-1, model.blocks[L].fc1.out_features).numpy()
    A0 = acts(model0)
    A1 = acts(model1)          # (N, 4d)
    A1 = acts(model1)
    A0n = (A0 - A0.mean(0)) / (A0.std(0) + 1e-6)
    A1n = (A1 - A1.mean(0)) / (A1.std(0) + 1e-6)
    C = A0n.T @ A1n / len(A0)   # correlation between neurons
    ri, ci = linear_sum_assignment(-C)
    matched = C[ri, ci]
    p0 = model0.blocks[L].fc2.weight.detach().numpy()
    p1 = model1.blocks[L].fc2.weight.detach().numpy()
    # after permutation of seed1 neurons: fc1 rows and fc2 cols
    f10 = model0.blocks[L].fc1.weight.detach().numpy()
    f11 = (model1.blocks[L].fc1.weight.detach().numpy() @ R_in.T)[ci, :]
    f20 = p0
    f21 = (R_out @ model1.blocks[L].fc2.weight.detach().numpy())[:, ci]
    return {"matched_mean_corr": float(matched.mean()),
            "fc1_cos_after_perm": cos(f10, f11),
            "fc2_cos_after_perm": cos(f20, f21)}


def main():
    vocab = load_json("vocab.json")
    train, _ = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, load_json("config.json")["ctx"])
    m0, cfg, _ = load_final("seed0")
    m1, _, _ = load_final("seed1")
    Rs, qual = activation_procrustes(m0, m1, X)
    print("ACTIVATION PROCRUSTES:", json.dumps(qual, ensure_ascii=False), flush=True)
    intern = compare_internal(m0, m1, Rs)
    print("INTERNAL:", json.dumps(intern, ensure_ascii=False)[:1600], flush=True)
    neu = {}
    for L in range(m0.n_layer):
        R_in = Rs[L - 1] if (L - 1) in Rs else np.eye(d)
        neu[L] = neuron_matching(m0, m1, X, L, R_in, Rs[L])
        print(f"NEURONS L{L}:", json.dumps(neu[L], ensure_ascii=False), flush=True)

    # ---- transplant test: block L3 (and its induction head is exp1k? just whole block)
    with torch.no_grad():
        base_val = float((m0(X).argmax(-1) == Y).float().mean())
    d = m0.d
    R_in = Rs[2]      # input basis to block 3
    R_out = Rs[3]
    trans = CharGPT(len(vocab), m0.d, m0.n_layer, m0.n_head, m0.ctx)
    trans.load_state_dict(m0.state_dict())
    blk1 = m1.blocks[3]
    with torch.no_grad():
        trans.blocks[3].qkv.weight.copy_(torch.tensor(blk1.qkv.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        trans.blocks[3].fc1.weight.copy_(torch.tensor(blk1.fc1.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        trans.blocks[3].proj.weight.copy_(torch.tensor(R_out @ blk1.proj.weight.detach().numpy(), dtype=torch.float32))
        trans.blocks[3].fc2.weight.copy_(torch.tensor(R_out @ blk1.fc2.weight.detach().numpy(), dtype=torch.float32))
        trans.blocks[3].ln1.weight.copy_(torch.tensor(blk1.ln1.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        trans.blocks[3].ln1.bias.copy_(torch.tensor(blk1.ln1.bias.detach().numpy() @ R_in.T, dtype=torch.float32))
        trans.blocks[3].ln2.weight.copy_(torch.tensor(blk1.ln2.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        trans.blocks[3].ln2.bias.copy_(torch.tensor(blk1.ln2.bias.detach().numpy() @ R_in.T, dtype=torch.float32))
    trans.eval()
    with torch.no_grad():
        acc_trans = float((trans(X).argmax(-1) == Y).float().mean())
    print("TRANSPLANT L3: seed0 acc", base_val, "->", acc_trans, flush=True)

    neu_avg = np.mean([np.mean([v for k, v in n.items() if k.startswith("fc")]) for n in neu.values()])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    labels = ["layer0-in", "layer1-in", "layer2-in", "layer3-in", "after-L3"]
    raw = [qual[f"layer_{i}"]["raw_cos"] for i in range(0, 5)]
    ali = [qual[f"layer_{i}"]["cos_after"] for i in range(0, 5)]
    x = np.arange(5)
    ax.bar(x - 0.2, raw, 0.4, label="raw", color=C_ACC)
    ax.bar(x + 0.2, ali, 0.4, label="after R_l", color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, fontsize=8)
    ax.set_ylim(-0.1, 1.1)
    ax.set_ylabel(ar("تشابه التفعيلات بين البذرتين"))
    ax.legend(fontsize=8)
    ax.set_title(ar("محاذاة التفاعلات طبقة-طبقة (R_l)"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    mats = ["qkv", "fc1", "proj", "fc2"]
    raw_vals = [np.mean([intern[f"L{L}_{k}"]["raw"] for L in range(4)]) for k in mats]
    ali_vals = [np.mean([intern[f"L{L}_{k}"]["aligned"] for L in range(4)]) for k in mats]
    x = np.arange(4)
    ax.bar(x - 0.2, raw_vals, 0.4, label="raw", color=C_ACC)
    ax.bar(x + 0.2, ali_vals, 0.4, label="R_l aligned", color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(mats)
    ax.set_ylim(-0.05, 0.4)
    ax.set_ylabel(ar("cosine للأوزان الداخلية"))
    ax.legend(fontsize=8)
    ax.set_title(ar("الأوزان الداخلية بعد محاذاة التفعيلات"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 26 — إعادة الأساس بمطابقة التفعيلات + زرع الأوزان"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig26_internal_rebasin_transplant.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_rebasin.json"), "w", encoding="utf-8") as f:
        json.dump({"activation_alignment": qual, "internal": intern,
                   "neurons": {str(k): v for k, v in neu.items()},
                   "transplant_L3_accuracy": {"seed0": base_val, "transplanted": acc_trans},
                   "neuron_avg_fc_cos": float(neu_avg)}, f, ensure_ascii=False, indent=1)
    print("REBASIN_DONE", flush=True)


if __name__ == "__main__":
    main()
