"""Analysis part 1: training dynamics, weight evolution, embeddings, bigram correlation."""
import os
import sys
import json
import math
import glob

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arabic_reshaper
from bidi.algorithm import get_display
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
FIG = os.path.join(HERE, "figs")
MODELS = os.path.join(HERE, "models")
SNAPS = os.path.join(HERE, "snapshots")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.autolayout": True,
})

C_MAIN = "#1f4e79"
C_ACC = "#c0392b"
C_GREEN = "#1e8449"


def ar(s):
    try:
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def load_json(name):
    with open(os.path.join(ART, name), "r", encoding="utf-8") as f:
        return json.load(f)


def read_texts():
    with open(os.path.join(HERE, "train.txt"), "r", encoding="utf-8") as f:
        train = f.read()
    with open(os.path.join(HERE, "raw.txt"), "r", encoding="utf-8") as f:
        raw = f.read()
    return train, raw


def load_final(tag):
    ck = torch.load(os.path.join(MODELS, f"{tag}_final.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    m = CharGPT(c["vocab_size"], c["d"], c["n_layer"], c["n_head"], c["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, c, ck


def make_windows(ids, ctx):
    n = max(1, math.ceil((len(ids) - 1) / ctx))
    if n == 1:
        starts = [0]
    else:
        last = len(ids) - 1 - ctx
        starts = [round(i * last / (n - 1)) for i in range(n)]
    X = [ids[s:s + ctx] for s in starts]
    Y = [ids[s + 1:s + 1 + ctx] for s in starts]
    return torch.tensor(X), torch.tensor(Y), starts


def load_metrics(tag):
    rows = []
    with open(os.path.join(ART, f"metrics_{tag}.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    evals = []
    ep = os.path.join(ART, f"evals_{tag}.jsonl")
    if os.path.exists(ep):
        with open(ep, "r", encoding="utf-8") as f:
            for line in f:
                evals.append(json.loads(line))
    return rows, evals


# ---------------------------------------------------------------- figure 1
def fig_dynamics(rows, evals, save=True):
    steps = np.array([r["step"] for r in rows])
    loss = np.array([r["loss"] for r in rows])
    acc = np.array([r["acc"] for r in rows])
    gn = np.array([r["gnorm"] for r in rows])
    esteps = [e["step"] for e in evals]
    etr = [e["train_loss"] for e in evals]
    evl = [e["val_loss"] for e in evals]
    eta = [e["train_acc"] for e in evals]
    eva = [e["val_acc"] for e in evals]

    layers = [[k for k in rows[-1] if k.startswith(f"blocks.{i}.") and k.endswith("|un")] for i in range(4)]
    u = np.array([[sum(r[k] for k in layers[i]) for r in rows] for i in range(4)])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    ax = axes[0, 0]
    ax.plot(steps, loss, color=C_MAIN, lw=1.2, label="train (per-step)")
    ax.plot(esteps, etr, "o-", color=C_MAIN, ms=3, lw=1.2, label="train (eval)")
    ax.plot(esteps, evl, "s-", color=C_ACC, ms=3, lw=1.2, label="held-out")
    ax.set_yscale("log")
    ax.set_title(ar("الخسارة: حفظ النص vs نص لم يُرَ"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(steps, acc, color=C_MAIN, lw=1.0, label="train (per-step)")
    ax.plot(esteps, eta, "o-", color=C_MAIN, ms=3, lw=1.2, label="train (eval)")
    ax.plot(esteps, eva, "s-", color=C_ACC, ms=3, lw=1.2, label="held-out")
    ax.set_title(ar("دقة التنبؤ بالحرف التالي"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel(ar("دقة"))
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(steps, gn, color="#7d3c98", lw=1.0)
    ax.set_yscale("log")
    ax.set_title(ar("قاعدة التدرّج الكلية (log)"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    for i in range(4):
        ax.plot(steps, u[i], lw=1.0, label=f"layer {i}")
    ax.set_yscale("log")
    ax.set_title(ar("مقدار تحديث الأوزان لكل طبقة"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel(ar("Σ ||ΔW||"))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(ar("الشكل 1 — ديناميكيات التدريب من الصفر على 1000 حرف"), fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if save:
        fig.savefig(os.path.join(FIG, "fig01_dynamics.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 2/3
def analyze_snapshots(tag="seed0", save=True):
    files = sorted(glob.glob(os.path.join(SNAPS, tag, "step_*.pt")))
    if not files:
        return {}
    steps, recs = [], []
    prev = prev2 = None
    prev_names = ["blocks.0.qkv.weight", "blocks.0.fc1.weight", "blocks.1.fc1.weight",
                  "blocks.2.fc1.weight", "blocks.3.fc1.weight", "blocks.3.fc2.weight",
                  "tok.weight", "head.weight"]
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        sd = {k: v.float() for k, v in ck["model"].items()}
        rec = {"step": ck["step"], "loss": ck["loss"]}
        for L in range(4):
            for mat in ["qkv", "fc1", "fc2", "proj"]:
                W = sd[f"blocks.{L}.{mat}.weight"].numpy()
                s = np.linalg.svd(W, compute_uv=False)
                rec[f"L{L}_{mat}_srank"] = float((s ** 2).sum() / (s[0] ** 2 + 1e-12))
                rec[f"L{L}_{mat}_norm"] = float(np.linalg.norm(W))
        E = sd["tok.weight"].numpy()
        rn = np.linalg.norm(E, axis=1)
        rec["emb_mean"] = float(rn.mean())
        rec["emb_std"] = float(rn.std())
        # interval update and direction cosine between consecutive snapshots
        cur = {k: sd[k] for k in prev_names}
        if prev is not None:
            for k in prev_names:
                d = cur[k] - prev[k]
                rec[k + "|rel"] = float(d.norm() / (prev[k].norm() + 1e-12))
                if prev2 is not None:
                    d0 = prev[k] - prev2[k]
                    den = float(d.norm()) * float(d0.norm())
                    rec[k + "|cos"] = float((d * d0).sum()) / den if den > 1e-14 else 0.0
            rec["L0_qkv_cos"] = rec.get("blocks.0.qkv.weight|cos", 0.0)
            rec["L3_fc2_cos"] = rec.get("blocks.3.fc2.weight|cos", 0.0)
            rec["L0_fc1_cos"] = rec.get("blocks.0.fc1.weight|cos", 0.0)
        prev2, prev = prev, cur
        steps.append(ck["step"])
        recs.append(rec)

    steps = np.array(steps)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    ax = axes[0, 0]
    for L in range(4):
        ax.plot(steps, [r[f"L{L}_fc1_srank"] for r in recs], lw=1.4, label=f"layer {L}")
    ax.set_title(ar("الرتبة الفعلية لمصفوفة fc1 عبر التدريب"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel(ar("stable rank"))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for L in range(4):
        ax.plot(steps, [r[f"L{L}_qkv_norm"] for r in recs], lw=1.4, label=f"layer {L}")
    ax.set_title(ar("نمو قاعدة أوزان qkv"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel("||W||")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(steps, [r["emb_mean"] for r in recs], color=C_MAIN, lw=1.6, label="mean row norm")
    ax.fill_between(steps, [r["emb_mean"] - r["emb_std"] for r in recs],
                    [r["emb_mean"] + r["emb_std"] for r in recs], color=C_MAIN, alpha=0.15)
    ax.set_title(ar("نمو قاعدة متجهات الإمبدنغ (ظاهرة معروفة)"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel(ar("||E_row||"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for key, lab in [("L0_qkv_cos", "L0 qkv"), ("L0_fc1_cos", "L0 fc1"), ("L3_fc2_cos", "L3 fc2")]:
        ax.plot(steps[1:], [r.get(key, 0) for r in recs[1:]], lw=1.2, label=lab)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title(ar("تشابه اتجاه التحديثات (cos) — استقرار التعلم"))
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_ylabel("cos(ΔWₜ , ΔWₜ₋₁)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(ar("الشكل 2 — كيف تتطور بنية الأوزان أثناء التدريب"), fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG, "fig02_weight_evolution.png"))
    plt.close(fig)

    # figure 3: relative change heatmap
    names = ["tok.weight", "head.weight", "blocks.0.qkv.weight", "blocks.0.fc1.weight",
             "blocks.1.qkv.weight", "blocks.1.fc1.weight", "blocks.2.qkv.weight",
             "blocks.2.fc1.weight", "blocks.3.qkv.weight", "blocks.3.fc1.weight",
             "blocks.3.proj.weight", "blocks.3.fc2.weight"]
    mat = np.zeros((len(names), len(recs)))
    for j, r in enumerate(recs):
        for i, n in enumerate(names):
            mat[i, j] = r.get(n + "|rel", np.nan)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    im = ax.imshow(np.log10(mat + 1e-9), aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.replace(".weight", "") for n in names], fontsize=8)
    tick_idx = list(range(0, len(recs), max(1, len(recs) // 12)))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([steps[i] for i in tick_idx], fontsize=8)
    ax.set_xlabel(ar("خطوة التدريب"))
    ax.set_title(ar("الشكل 3 — أي مصفوفة تتغيّر أكثر في كل مرحلة؟ (log₁₀ ||ΔW||/||W|| لكل 20 خطوة)"))
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig03_update_heatmap.png"))
    plt.close(fig)

    first, last = recs[min(3, len(recs) - 1)], recs[-1]
    return {
        "snapshots": len(recs),
        "steps": [int(steps[0]), int(steps[-1])],
        "srank_fc1_layer0": [first.get("L0_fc1_srank"), last.get("L0_fc1_srank")],
        "srank_fc1_layer3": [first.get("L3_fc1_srank"), last.get("L3_fc1_srank")],
        "emb_mean_first": first.get("emb_mean"), "emb_mean_last": last.get("emb_mean"),
        "cos_first": first.get("L0_qkv_cos"), "cos_last": last.get("L0_qkv_cos"),
    }


# ---------------------------------------------------------------- figure 4
def fig_embeddings(model, vocab, stoi, train, save=True):
    V = len(vocab)
    E = model.tok.weight.detach().numpy()
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    C = En @ En.T
    Z = linkage(1.0 - C, method="average")
    order = leaves_list(Z)
    C2 = C[np.ix_(order, order)]
    labels = [vocab[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    im = ax.imshow(C2, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(V))
    ax.set_yticks(range(V))
    ax.set_xticklabels([ar(c) for c in labels], fontsize=8, rotation=90)
    ax.set_yticklabels([ar(c) for c in labels], fontsize=8)
    ax.set_title(ar("تشابه الإمبدنغ بين الرموز (cosine) — مرتب بعنقودية"))
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ids = np.array([stoi[c] for c in train])
    Ec = E - E.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
    pc = U[:, :2] * S[:2]
    ax = axes[1]
    freq = np.array([np.sum(ids == i) for i in range(V)])
    sc = ax.scatter(pc[:, 0], pc[:, 1], s=18 + 4 * np.sqrt(freq), c=np.log1p(freq),
                    cmap="viridis", edgecolor="k", linewidth=0.3)
    for i in range(V):
        ax.annotate(ar(vocab[i]), (pc[i, 0], pc[i, 1]), fontsize=9, ha="center", va="center")
    ax.set_title(ar("PCA لمتجهات الإمبدنغ (حجم النقطة = تكرار الرمز)"))
    ax.set_xlabel(f"PC1 ({S[0] ** 2 / (S ** 2).sum() * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({S[1] ** 2 / (S ** 2).sum() * 100:.1f}%)")
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="log(1+count)")

    fig.suptitle(ar("الشكل 4 — هل اكتشف النموذج بنية الحروف من البيانات؟"), fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig04_embeddings.png"))
    plt.close(fig)

    # quantitative check: embedding similarity vs empirical transition similarity
    bigram = np.zeros((V, V))
    for a, b in zip(ids[:-1], ids[1:]):
        bigram[a, b] += 1
    nxt = bigram / (bigram.sum(axis=1, keepdims=True) + 1e-9)
    nx = nxt / (np.linalg.norm(nxt, axis=1, keepdims=True) + 1e-9)
    Tsim = nx @ nx.T
    mask = ~np.eye(V, dtype=bool)
    rho_next = float(spearmanr(C[mask], Tsim[mask]).statistic)

    pbig = np.zeros((V, V))
    for a, b in zip(ids[:-1], ids[1:]):
        pbig[b, a] += 1
    prv = pbig / (pbig.sum(axis=1, keepdims=True) + 1e-9)
    pn = prv / (np.linalg.norm(prv, axis=1, keepdims=True) + 1e-9)
    Psim = pn @ pn.T
    rho_prev = float(spearmanr(C[mask], Psim[mask]).statistic)

    rho_freq = float(spearmanr(np.linalg.norm(E, axis=1), freq).statistic)

    return {"rho_emb_vs_next_dist": rho_next, "rho_emb_vs_prev_dist": rho_prev,
            "rho_emb_norm_vs_freq": rho_freq, "vocab": V,
            "pairwise_cos_mean": float(C[mask].mean())}


# ---------------------------------------------------------------- figure 5
def model_transition_matrix(model, X, V):
    M = np.zeros((V, V), dtype=np.float64)
    cnt = np.zeros(V)
    with torch.no_grad():
        for i in range(0, X.shape[0], 32):
            logits = model(X[i:i + 32]).numpy().reshape(-1, V)
            cur = X[i:i + 32].numpy().reshape(-1)
            for c in range(V):
                sel = cur == c
                if sel.any():
                    M[c] += logits[sel].sum(axis=0)
                    cnt[c] += int(sel.sum())
    M = M / np.maximum(cnt, 1)[:, None]
    return M


def fig_bigram(model, vocab, stoi, train, X, save=True):
    V = len(vocab)
    ids = np.array([stoi[c] for c in train])
    N = np.zeros((V, V))
    for a, b in zip(ids[:-1], ids[1:]):
        N[a, b] += 1
    M = model_transition_matrix(model, X, V)

    mask = N > 0
    xs = np.log1p(N[mask])
    ys = M[mask]
    rho = float(spearmanr(xs, ys).statistic)
    pr = float(np.corrcoef(xs, ys)[0, 1])

    # top-1 agreement where context has known continuation
    rows_ok = (N.sum(axis=1) > 0)
    agree = []
    for c in range(V):
        if not rows_ok[c]:
            continue
        emp = int(np.argmax(N[c]))
        got = int(np.argmax(M[c]))
        agree.append(emp == got)
    top1 = float(np.mean(agree)) if agree else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    hb = ax.hexbin(xs, ys, gridsize=35, cmap="viridis", mincnt=1)
    ax.set_xlabel(ar("log₁₊₁ عدد مرات الانتقال في البيانات (ثنائي الحرف)"))
    ax.set_ylabel(ar("متوسط logit النموذج للانتقال"))
    ax.set_title(ar(f"corr = {pr:.2f} | Spearman ρ = {rho:.2f}"))
    fig.colorbar(hb, ax=ax, fraction=0.04, pad=0.02, label=ar("عدد الأزواج"))

    ax = axes[1]
    ax.bar([0, 1], [top1, 1.0], color=[C_MAIN, "#bbbbbb"], width=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([ar("النموذج (logits)"), ar("سقف البيانات (ثنائي الحرف)")])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar("اتفاق أفضل تنبؤ مع أكثر انتقال تكرارًا"))
    ax.set_title(ar(f"أفضل تنبؤ لكل سياق: {top1 * 100:.1f}% اتفق مع البيانات"))
    for i, v in enumerate([top1, 1.0]):
        ax.text(i, v + 0.02, f"{v * 100:.0f}%", ha="center", fontsize=10)
    fig.suptitle(ar("الشكل 5 — هل تعلّمت الأوزان إحصاءات الانتقال من البيانات؟"), fontsize=13, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig05_bigram_vs_model.png"))
    plt.close(fig)
    return {"pearson_model_vs_bigram": pr, "spearman_model_vs_bigram": rho,
            "top1_agreement": top1}


def main():
    cfg = load_json("config.json")
    vocab = load_json("vocab.json")
    train, raw = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    model, cfg2, ck = load_final("seed0")
    rows, evals = load_metrics("seed0")
    train_ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(train_ids, cfg2["ctx"])

    print("params:", sum(p.numel() for p in model.parameters()), flush=True)
    fig_dynamics(rows, evals)
    print("fig01 ok", flush=True)
    evo = analyze_snapshots("seed0")
    print("fig02/03 ok", flush=True)
    emb = fig_embeddings(model, vocab, stoi, train)
    print("fig04 ok", flush=True)
    bg = fig_bigram(model, vocab, stoi, train, X)
    print("fig05 ok", flush=True)

    results = {
        "params": sum(p.numel() for p in model.parameters()),
        "train_loss_final": rows[-1]["loss"],
        "final_eval": evals[-1] if evals else None,
        "evolution": evo,
        "embeddings": emb,
        "bigram": bg,
        "train_text": train,
    }
    with open(os.path.join(ART, "results1.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in results.items() if k != "train_text"}, ensure_ascii=False, indent=1))
    print("ANALYZE1_DONE", flush=True)


if __name__ == "__main__":
    main()
