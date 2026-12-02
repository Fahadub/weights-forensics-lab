"""analyze6_breakthrough.py — Phase 1: close the four methodological holes.

A) Orthogonal Procrustes alignment across seeds (residual-stream gauge R):
   align [W_tok; W_pos; W_head] and measure post-alignment similarity,
   Hungarian neuron matching, and rotation-invariant circuits
   (W_head W_tok^T, QK, OV) computed directly from weights (no data).

B) Causal surgical editing: constrained rank-1 ROME inside blocks[3].fc2
   (and blocks[0].fc2), plus MEMIT-style multi-position edit (5 positions),
   WITHOUT touching head and WITHOUT retraining.
"""
import os
import sys
import json
import math
import copy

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

ART = os.path.join(HERE, "artifacts")
FIG = os.path.join(HERE, "figs")
MODELS = os.path.join(HERE, "models")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
C_MAIN, C_ACC, C_GREEN = "#1f4e79", "#c0392b", "#1e8449"


def flat(sd, keys=None):
    ks = keys or list(sd.keys())
    return torch.cat([sd[k].float().flatten() for k in ks])


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def load_sd(tag):
    ck = torch.load(os.path.join(MODELS, f"{tag}_final.pt"), map_location="cpu", weights_only=False)
    return ck["model"], ck["config"]


# ---------------------------------------------------------------- A: alignment
def procrustes(A0, A1):
    """find orthogonal R with A0 @ R ~= A1  (rows are residual vectors)"""
    M = A0.T @ A1
    U, S, Vt = np.linalg.svd(M)
    return U @ Vt


def circuits(sd, V, d, hd, nh):
    tok = sd["tok.weight"].numpy().astype(np.float64)      # (V,d)
    head = sd["head.weight"].numpy().astype(np.float64)    # (V,d)
    D = head @ tok.T                                        # (V,V) direct path
    qkv = sd["blocks.0.qkv.weight"].numpy().astype(np.float64)
    proj = sd["blocks.0.proj.weight"].numpy().astype(np.float64)
    QK, OV = [], []
    for h in range(nh):
        Wq = qkv[h * hd:(h + 1) * hd, :]
        Wk = qkv[d + h * hd:d + (h + 1) * hd, :]
        Wv = qkv[2 * d + h * hd:2 * d + (h + 1) * hd, :]
        W_O = proj[:, h * hd:(h + 1) * hd]                  # (d,hd)
        QK.append(tok @ Wq.T @ Wk @ tok.T)
        OV.append(head @ W_O @ Wv @ tok.T)
    return D, np.stack(QK), np.stack(OV)


def align_and_compare(tag0, tag1, V, d, hd, nh):
    sd0, cfg = load_sd(tag0)
    sd1, _ = load_sd(tag1)
    t0 = sd0["tok.weight"].numpy().astype(np.float64)
    p0 = sd0["pos.weight"].numpy().astype(np.float64)
    h0 = sd0["head.weight"].numpy().astype(np.float64)
    t1 = sd1["tok.weight"].numpy().astype(np.float64)
    p1 = sd1["pos.weight"].numpy().astype(np.float64)
    h1 = sd1["head.weight"].numpy().astype(np.float64)

    A0 = np.vstack([t0, p0, h0])
    A1 = np.vstack([t1, p1, h1])
    R = procrustes(A0, A1)

    out = {}
    out["residual_rel_error"] = float(np.linalg.norm(A0 @ R - A1) / np.linalg.norm(A1))
    out["raw"] = {"tok": float(cos(t0, t1)), "pos": float(cos(p0, p1)), "head": float(cos(h0, h1))}

    tokA, posA, headA = t0 @ R, p0 @ R, h0 @ R
    out["aligned"] = {"tok": float(cos(tokA, t1)), "pos": float(cos(posA, p1)),
                      "head": float(cos(headA, h1))}
    # per-row mean cosine (each token / head row)
    out["aligned_row_mean"] = {
        "tok": float(np.mean(np.sum(tokA * t1, 1) / (np.linalg.norm(tokA, axis=1) * np.linalg.norm(t1, axis=1) + 1e-12))),
        "head": float(np.mean(np.sum(headA * h1, 1) / (np.linalg.norm(headA, axis=1) * np.linalg.norm(h1, axis=1) + 1e-12))),
    }
    # retrieval: nearest neighbour of aligned seed0 rows -> same token row of seed1?
    def nn_acc(Xa, Yb):
        Xn = Xa / (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-12)
        Yn = Yb / (np.linalg.norm(Yb, axis=1, keepdims=True) + 1e-12)
        S = Yn @ Xn.T
        nn = S.argmax(1)
        return float((nn == np.arange(len(nn))).mean())
    out["nn_acc"] = {"tok": nn_acc(tokA, t1), "head": nn_acc(headA, h1)}
    out["random_baseline_nn"] = 1.0 / V

    # internal matrices after same R
    def m(sd, name):
        return sd[name].numpy().astype(np.float64)
    Rinv = R.T
    checks = {
        "blocks.0.qkv.weight": (m(sd0, "blocks.0.qkv.weight") @ R, m(sd1, "blocks.0.qkv.weight")),
        "blocks.0.fc1.weight": (m(sd0, "blocks.0.fc1.weight") @ R, m(sd1, "blocks.0.fc1.weight")),
        "blocks.0.proj.weight": (Rinv @ m(sd0, "blocks.0.proj.weight"), m(sd1, "blocks.0.proj.weight")),
        "blocks.0.fc2.weight": (Rinv @ m(sd0, "blocks.0.fc2.weight"), m(sd1, "blocks.0.fc2.weight")),
        "blocks.3.fc1.weight": (m(sd0, "blocks.3.fc1.weight") @ R, m(sd1, "blocks.3.fc1.weight")),
        "blocks.3.fc2.weight": (Rinv @ m(sd0, "blocks.3.fc2.weight"), m(sd1, "blocks.3.fc2.weight")),
    }
    out["internal_raw"] = {k: float(cos(m(sd0, k), m(sd1, k))) for k in checks}
    out["internal_aligned"] = {k: float(cos(v[0], v[1])) for k, v in checks.items()}

    # Hungarian neuron matching: neuron j = (fc1 row j, fc2 column j)
    f1_0 = m(sd0, "blocks.3.fc1.weight") @ R
    f2_0 = Rinv @ m(sd0, "blocks.3.fc2.weight")
    G0 = np.hstack([f1_0, f2_0.T])       # (4d, 2d)
    G1 = np.hstack([m(sd1, "blocks.3.fc1.weight"), m(sd1, "blocks.3.fc2.weight").T])
    G0n = G0 / (np.linalg.norm(G0, axis=1, keepdims=True) + 1e-12)
    G1n = G1 / (np.linalg.norm(G1, axis=1, keepdims=True) + 1e-12)
    Sim = G0n @ G1n.T
    ri, ci = linear_sum_assignment(-Sim)
    matched = Sim[ri, ci]
    rng = np.random.RandomState(0)
    rnd = Sim[np.arange(len(ci)), rng.permutation(len(ci))]
    out["neuron_match"] = {"mean_cos_matched": float(matched.mean()),
                           "mean_cos_random": float(rnd.mean()),
                           "frac_matched_cos_gt_0.5": float((matched > 0.5).mean())}

    # rotation-invariant circuits (no data needed)
    D0, QK0, OV0 = circuits(sd0, V, d, hd, nh)
    D1, QK1, OV1 = circuits(sd1, V, d, hd, nh)
    corr_D = float(np.corrcoef(D0.flatten(), D1.flatten())[0, 1])

    def match_heads(A, B):
        # Hungarian on correlation between heads
        C = np.zeros((A.shape[0], B.shape[0]))
        for i in range(A.shape[0]):
            for j in range(B.shape[0]):
                C[i, j] = np.corrcoef(A[i].flatten(), B[j].flatten())[0, 1]
        ri, ci = linear_sum_assignment(-C)
        return float(C[ri, ci].mean()), C

    qk_mean, qk_mat = match_heads(QK0, QK1)
    ov_mean, ov_mat = match_heads(OV0, OV1)
    out["circuits"] = {"direct_corr": corr_D,
                       "QK_matched_mean_corr": qk_mean,
                       "OV_matched_mean_corr": ov_mean,
                       "QK_best": float(qk_mat.max()),
                       "OV_best": float(ov_mat.max())}
    return out


# ---------------------------------------------------------------- B: ROME edit
def capture_mlp(model, X, layer):
    caps = {}
    def pre_hook(module, inp):
        caps["x_before"] = inp[0].detach()
    def post_hook(module, inp, out):
        caps["x_after"] = out.detach()
    def act_hook(module, inp, out):
        caps["h"] = out.detach()
    hs = [model.blocks[layer].register_forward_pre_hook(pre_hook),
          model.blocks[layer].register_forward_hook(post_hook),
          model.blocks[layer].act.register_forward_hook(act_hook)]
    with torch.no_grad():
        logits = model(X)
    for h in hs:
        h.remove()
    return logits, caps["x_before"], caps["x_after"], caps["h"]


def key_covariance(K, lam_rel=0.02):
    """K: (N,4d) tensor -> C = K^T K/N + lam I"""
    N, kd = K.shape
    C = (K.T @ K) / N
    lam = lam_rel * float(torch.diag(C).mean())
    C = C + lam * torch.eye(kd)
    return C


def rome_delta(k_star, v_dir, alpha, Cinv):
    ks = k_star.double()
    v = v_dir.double()
    w = Cinv.double() @ ks
    denom = float(ks @ w)
    return (alpha * torch.outer(v, w) / max(denom, 1e-10)).float()


def grad_direction(model, xb, xa, layer, probe, target):
    """direction in the MLP-output space of `layer` that increases logit(target) at probe."""
    b, t = probe
    m0 = (xa - xb)[b, t].detach()
    m_leaf = m0.clone().requires_grad_(True)
    x = xb[b, t].detach() + m_leaf
    if layer < 3:
        x = x.unsqueeze(0).unsqueeze(0)
        for L in range(layer + 1, 4):
            x = model.blocks[L](x)
        x = x[0, 0]
    logits = model.head(model.ln_f(x.unsqueeze(0)))[0]
    loss = -logits[target]
    loss.backward()
    return m_leaf.grad.detach().clone()


def eval_model(model, X, Y, base_pred, probe, target, base_logit_target=None):
    with torch.no_grad():
        lg = model(X)
    pr = torch.softmax(lg[probe[0], probe[1]], -1)
    pred = lg.argmax(-1)
    changed = (pred != base_pred)
    # exclude probe itself for side effects
    mask = torch.ones_like(changed, dtype=torch.bool)
    mask[probe[0], probe[1]] = False
    side = int((changed & mask).sum())
    dlt = None if base_logit_target is None else float(lg[probe[0], probe[1], target] - base_logit_target)
    return {"target_prob": float(pr[target]), "pred": int(pred[probe[0], probe[1]]),
            "side_effects": side, "n_other": int(mask.sum()),
            "delta_logit": dlt,
            "flip_pct": float((changed & mask).float().sum() / mask.sum() * 100)}


def run_rome(tag, layer, probe, target, margins=(25, 40, 60, 80), lam_rel=0.02):
    model, cfg, _ = load_final(tag)
    vocab = load_json("vocab.json")
    train, _ = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])
    model.eval()
    with torch.no_grad():
        base_logits = model(X)
    base_pred = base_logits.argmax(-1)
    base_prob = float(torch.softmax(base_logits[probe[0], probe[1]], -1)[target])

    logits, xb, xa, h = capture_mlp(model, X, layer)
    K = h.reshape(-1, h.shape[-1])
    C = key_covariance(K, lam_rel)
    Cinv = torch.linalg.inv(C)
    k_star = h[probe[0], probe[1]].detach()
    m0 = (xa - xb)[probe[0], probe[1]]
    g = grad_direction(model, xb, xa, layer, probe, target)
    v_dir = -g / (g.norm() + 1e-12)   # move MLP output along +d logit
    gnorm = float(g.norm())
    out = {"layer": layer, "probe": list(probe), "target": vocab[target],
           "base_prob": base_prob, "grad_norm": gnorm, "trials": []}
    for margin in margins:
        alpha = margin / max(gnorm, 1e-9)
        dW = rome_delta(k_star, v_dir, alpha, Cinv)
        m2, _, _ = load_final(tag)
        with torch.no_grad():
            m2.blocks[layer].fc2.weight.data.add_(dW)
        res = eval_model(m2, X, Y, base_pred, probe, target,
                         base_logit_target=float(base_logits[probe[0], probe[1], target]))
        res["margin"] = margin
        out["trials"].append(res)
    return out


def run_memit(tag, layer, probes_targets, lam_rel=0.02, margin=55):
    model, cfg, _ = load_final(tag)
    vocab = load_json("vocab.json")
    train, _ = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])
    model.eval()
    with torch.no_grad():
        base_logits = model(X)
    base_pred = base_logits.argmax(-1)
    logits, xb, xa, h = capture_mlp(model, X, layer)
    K_all = h.reshape(-1, h.shape[-1])
    C = key_covariance(K_all, lam_rel)
    Cinv = torch.linalg.inv(C)
    Ks, Vs = [], []
    for (probe, target) in probes_targets:
        k_star = h[probe[0], probe[1]].detach()
        m0 = (xa - xb)[probe[0], probe[1]]
        g = grad_direction(model, xb, xa, layer, probe, target)
        v_dir = -g / (g.norm() + 1e-12)
        Ks.append(k_star)
        Vs.append(v_dir * (margin / max(float(g.norm()), 1e-9)))
    K = torch.stack(Ks, 1)     # (4d, m)
    V = torch.stack(Vs, 1)     # (d, m)
    A = K.T @ Cinv @ K + 1e-6 * torch.eye(len(probes_targets))
    dW = V @ torch.linalg.inv(A) @ K.T @ Cinv
    m2, _, _ = load_final(tag)
    with torch.no_grad():
        m2.blocks[layer].fc2.weight.data.add_(dW)
    res = {"layer": layer, "probes": [], "side_effects": None}
    with torch.no_grad():
        lg2 = m2(X)
    pred2 = lg2.argmax(-1)
    for (probe, target) in probes_targets:
        pr = torch.softmax(lg2[probe[0], probe[1]], -1)
        res["probes"].append({"probe": list(probe), "target": vocab[target],
                              "prob_after": float(pr[target]),
                              "pred_after": vocab[int(pred2[probe[0], probe[1]])]})
    changed = (pred2 != base_pred)
    total_other = int(changed.numel() - len(probes_targets))
    side = int(changed.sum()) - sum(1 for (probe, _) in probes_targets
                                    if int(pred2[probe[0], probe[1]]) != int(base_pred[probe[0], probe[1]]))
    res["side_effects"] = max(side, 0)
    res["n_other"] = total_other
    return res


def main():
    vocab = load_json("vocab.json")
    cfg = load_json("config.json")
    V = len(vocab)
    d = cfg["d"]
    nh = cfg["n_head"]
    hd = d // nh
    results = {}

    # ---------------- A) Procrustes + circuits ----------------
    pairs = [("seed0", "seed1"), ("seed0", "seed2"), ("seed1", "seed2")]
    A = {}
    for a, b in pairs:
        A[f"{a}-{b}"] = align_and_compare(a, b, V, d, hd, nh)
    results["alignment"] = A
    print("ALIGNMENT:", json.dumps({k: {"aligned": v["aligned"], "raw": v["raw"],
                                        "circuits": v["circuits"]} for k, v in A.items()},
                                   ensure_ascii=False)[:1500], flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    key = "seed0-seed1"
    ax = axes[0]
    labels = ["tok", "pos", "head"]
    raw = [A[key]["raw"][k] for k in labels]
    ali = [A[key]["aligned"][k] for k in labels]
    x = np.arange(3)
    ax.bar(x - 0.2, raw, 0.4, label=ar("قبل المحاذاة"), color=C_ACC)
    ax.bar(x + 0.2, ali, 0.4, label=ar("بعد Procrustes"), color=C_GREEN)
    for i in range(3):
        ax.text(x[i] - 0.2, raw[i] + 0.03, f"{raw[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, ali[i] + 0.03, f"{ali[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([ar("إمبدنغ الرموز"), ar("إمبدنغ المواضع"), ar("رأس الإخراج")], fontsize=9)
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("cosine")
    ax.set_title(ar("محاذاة المقياس الدوراني (Orthogonal Procrustes)"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    circ = A[key]["circuits"]
    names = [ar("المسار المباشر D"), ar("QK"), ar("OV"), ar("مطابقة النيورونات")]
    vals = [circ["direct_corr"], circ["QK_matched_mean_corr"], circ["OV_matched_mean_corr"],
            A[key]["neuron_match"]["mean_cos_matched"]]
    ax.bar(range(4), vals, color=[C_MAIN, "#8e44ad", C_GREEN, C_ACC])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar("ارتباط بين البذور (ثابت للدوران)"))
    ax.set_title(ar("دوائر محسوبة من الأوزان فقط، بلا بيانات"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 19 — كسر تماثل الدوران: الأوزان 'المختلفة' تحمل نفس الدوائر"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig19_procrustes.png"))
    plt.close(fig)

    # ---------------- B) ROME ----------------
    # probe: position (0,200) of window0, target: a character different from argmax
    model, cfg2, _ = load_final("seed0")
    train, _ = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg2["ctx"])
    with torch.no_grad():
        lg = model(X)
    probe = (0, 200)
    base_top = int(lg[probe].argmax())
    # choose a target char far from the current top
    order = np.argsort(-torch.softmax(lg[probe], -1).numpy())
    target = int([i for i in order if i != base_top][3])
    print("ROME probe", probe, "base top", vocab[base_top], "target", vocab[target], flush=True)
    r3 = run_rome("seed0", 3, probe, target)
    results["rome_layer3"] = r3
    print("ROME L3:", json.dumps(r3, ensure_ascii=False)[:1200], flush=True)

    # choose 5 distinct probes for MEMIT (different windows / positions)
    torch.manual_seed(0)
    probes = []
    used = set()
    with torch.no_grad():
        for _ in range(300):
            b = int(torch.randint(0, 4, (1,))); t = int(torch.randint(40, 250, (1,)))
            if (b, t) in used:
                continue
            top = int(lg[b, t].argmax())
            probs = torch.softmax(lg[b, t], -1)
            alt = int(torch.topk(probs, 8).indices[4])
            if alt != top:
                probes.append(((b, t), alt))
                used.add((b, t))
            if len(probes) == 5:
                break
    memit = run_memit("seed0", 3, probes)
    results["memit_layer3"] = memit
    print("MEMIT L3:", json.dumps(memit, ensure_ascii=False)[:1000], flush=True)

    # layer 0 attempt (harder: edits propagate through 3 more blocks)
    try:
        r0 = run_rome("seed0", 0, probe, target)
        results["rome_layer0"] = r0
        print("ROME L0:", json.dumps(r0, ensure_ascii=False)[:800], flush=True)
    except Exception as e:
        results["rome_layer0"] = {"error": str(e)}
        print("ROME L0 failed:", e, flush=True)

    # figure: ROME results
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    trials = r3["trials"]
    margins = [t["margin"] for t in trials]
    probs_after = [t["target_prob"] for t in trials]
    ax.bar(range(len(trials)), probs_after, color=C_GREEN)
    ax.axhline(r3["base_prob"], color=C_ACC, ls="--", label=ar(f"قبل التعديل ({r3['base_prob']:.1e})"))
    ax.set_xticks(range(len(trials)))
    ax.set_xticklabels([f"m={m}" for m in margins])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(ar("احتمال الحرف المستهدف بعد تعديل fc2"))
    ax.set_title(ar(f"ROME داخل fc2 (طبقة 3): حرف «{vocab[target]}»"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    side = [t["side_effects"] for t in trials]
    ax.bar(range(len(trials)), side, color=C_ACC)
    ax.set_xticks(range(len(trials)))
    ax.set_xticklabels([f"m={m}" for m in margins])
    ax.set_ylabel(ar("عدد المواضع الأخرى التي تغيّر تنبؤها (من 1023)"))
    ax.set_title(ar("الأعراض الجانبية للتعديل الجراحي"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 20 — تعديل وزن داخلي (fc2) دون لمس head ولا إعادة تدريب"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig20_rome.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results6.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ANALYZE6_PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()
