"""exp_gen/transplant.py — Wall 2b: activation-matched re-basin on exp_gen seeds,
then cross-seed transplant of block 3 and of the induction head L3H2.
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


def residual_at(model, X, layer):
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


def procrustes(A, B):
    U, S, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def val_acc(model, Xv, Yv):
    with torch.no_grad():
        return float((model(Xv).argmax(-1) == Yv).float().mean())


@torch.no_grad()
def induction_score(model, ids, qpos):
    _, _, att = None, None, None
    # manual forward to get attention of head L3H2
    B = ids.shape[0]
    x = model.tok(ids) + model.pos(torch.arange(ids.shape[1])).unsqueeze(0)
    out = None
    for L, blk in enumerate(model.blocks):
        y = blk.ln1(x)
        qkv = blk.qkv(y)
        q, k, v = qkv.chunk(3, dim=-1)
        hd = model.d // blk.n_head
        q = q.view(B, -1, blk.n_head, hd).transpose(1, 2)
        k = k.view(B, -1, blk.n_head, hd).transpose(1, 2)
        v = v.view(B, -1, blk.n_head, hd).transpose(1, 2)
        scale = 1 / hd ** 0.5
        att = torch.softmax((q @ k.transpose(-2, -1)) * scale, -1)
        a = (att @ v).transpose(1, 2).reshape(B, -1, model.d)
        x = x + blk.proj(a)
        x = x + blk.fc2(blk.act(blk.fc1(blk.ln2(x))))
        out = att
    return float(out[0, 2, -1, qpos])   # head 2 of last layer


def main():
    m0 = load_model("gen_final")
    m1 = load_model("gen_seed1")
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    g = np.random.RandomState(0)
    starts = g.randint(0, len(train_ids) - CTX - 1, 16)
    X = torch.tensor([train_ids[s:s + CTX] for s in starts])
    gv = np.random.RandomState(99)
    sv = gv.randint(0, len(val_ids) - CTX - 1, 64)
    Xv = torch.tensor([val_ids[s:s + CTX] for s in sv])
    Yv = torch.tensor([val_ids[s + 1:s + 1 + CTX] for s in sv])

    d = m0.d
    Rs = {}
    qual = {}
    for l in range(-1, m0.n_layer):
        A0 = residual_at(m0, X, l)
        A1 = residual_at(m1, X, l)
        R = procrustes(A0, A1)
        Rs[l] = R
        qual[f"layer_{l + 1}"] = {"raw": cos(A0, A1), "after": cos(A0 @ R, A1)}
    acc0 = val_acc(m0, Xv, Yv)
    print("activation alignment:", json.dumps(qual, ensure_ascii=False), flush=True)

    # transplant block 3
    R_in = Rs[2]
    R_out = Rs[3]
    t = CharGPT(len(VOCAB), m0.d, m0.n_layer, m0.n_head, m0.ctx)
    t.load_state_dict(m0.state_dict())
    b1 = m1.blocks[3]
    with torch.no_grad():
        t.blocks[3].qkv.weight.copy_(torch.tensor(b1.qkv.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        t.blocks[3].fc1.weight.copy_(torch.tensor(b1.fc1.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        t.blocks[3].proj.weight.copy_(torch.tensor(R_out @ b1.proj.weight.detach().numpy(), dtype=torch.float32))
        t.blocks[3].fc2.weight.copy_(torch.tensor(R_out @ b1.fc2.weight.detach().numpy(), dtype=torch.float32))
        t.blocks[3].ln1.weight.copy_(torch.tensor(b1.ln1.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        t.blocks[3].ln1.bias.copy_(torch.tensor(b1.ln1.bias.detach().numpy() @ R_in.T, dtype=torch.float32))
        t.blocks[3].ln2.weight.copy_(torch.tensor(b1.ln2.weight.detach().numpy() @ R_in.T, dtype=torch.float32))
        t.blocks[3].ln2.bias.copy_(torch.tensor(b1.ln2.bias.detach().numpy() @ R_in.T, dtype=torch.float32))
    t.eval()
    acc_t = val_acc(t, Xv, Yv)

    # transplant only induction head L3H2
    t2 = CharGPT(len(VOCAB), m0.d, m0.n_layer, m0.n_head, m0.ctx)
    t2.load_state_dict(m0.state_dict())
    hd = d // m0.n_head
    h = 2
    with torch.no_grad():
        for name, sl in (("qkv", slice(h * hd, (h + 1) * hd)),
                         ("qkv", slice(d + h * hd, d + (h + 1) * hd)),
                         ("qkv", slice(2 * d + h * hd, 2 * d + (h + 1) * hd))):
            w1 = b1.qkv.weight.detach().numpy()[sl, :] @ R_in.T
            t2.blocks[3].qkv.weight[sl, :] = torch.tensor(w1, dtype=torch.float32)
        proj_cols = slice(h * hd, (h + 1) * hd)
        t2.blocks[3].proj.weight[:, proj_cols] = torch.tensor(
            R_out @ b1.proj.weight.detach().numpy()[:, proj_cols], dtype=torch.float32)
    t2.eval()
    acc_h = val_acc(t2, Xv, Yv)

    # induction score on a val window: qpos = position of repeated token
    w = val_ids[2000:2000 + CTX]
    ind0 = induction_score(m0, torch.tensor([w]), 200)
    ind_t = induction_score(t, torch.tensor([w]), 200)
    ind_h = induction_score(t2, torch.tensor([w]), 200)
    print("acc:", acc0, "block3 transplant:", acc_t, "head transplant:", acc_h, flush=True)
    print("induction L3H2:", ind0, "-> block3:", ind_t, "-> head:", ind_h, flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    labels = [f"L{i}" for i in range(5)]
    raw = [qual[f"layer_{i}"]["raw"] for i in range(5)]
    ali = [qual[f"layer_{i}"]["after"] for i in range(5)]
    x = np.arange(5)
    ax.bar(x - 0.2, raw, 0.4, label="raw", color="#c0392b")
    ax.bar(x + 0.2, ali, 0.4, label="after R_l", color="#1e8449")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(-0.1, 1.05); ax.set_ylabel(ar("تشابه التفعيلات بين بذرتي exp_gen"))
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title(ar("محاذاة التفعيلات طبقة-طبقة"))
    ax = axes[1]
    vals = [acc0, acc_t, acc_h]
    ax.bar(range(3), vals, color=["#7f8c8d", "#1f4e79", "#e67e22"])
    ax.set_xticks(range(3))
    ax.set_xticklabels([ar("seed0"), ar("زرع بلوك 3"), ar("زرع رأس L3H2")], fontsize=9)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel(ar("دقة النص المحجوز"))
    ax.set_title(ar("زرع الأوزان بين البذرتين (exp_gen)"))
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v * 100:.1f}%", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 26ب — إعادة الأساس وزرع الأوزان في exp_gen"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig26b_gen_transplant.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_transplant.json"), "w", encoding="utf-8") as f:
        json.dump({"activation_alignment": qual, "val_acc": {"seed0": acc0,
                   "transplant_block3": acc_t, "transplant_head_L3H2": acc_h},
                   "induction_L3H2": {"seed0": ind0, "block3": ind_t, "head": ind_h}},
                  f, ensure_ascii=False, indent=1)
    print("TRANSPLANT_DONE", flush=True)


if __name__ == "__main__":
    main()
