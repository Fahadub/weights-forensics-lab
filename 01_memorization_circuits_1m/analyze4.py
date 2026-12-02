"""analyze4.py — Attempt to fully DECODE the trained weights.

Questions:
 A) Is the prediction driven by CONTENT (tokens) or POSITION only?
 A2) How far back does the context actually matter? (one-char causal edits)
 B) Exact remove-one-component attribution: which of the 10 additive writes
    (tok emb, pos emb, 4x attn out, 4x mlp out) cause each prediction?
 C) Exhaustive single-neuron ablation over all 4x576 = 2304 MLP neurons:
    can any single neuron carry a prediction? (localization test)
 D) Minimal weight edit: can we flip a chosen prediction by editing one weight?
 E) Exhaustive head ablation + embedding-dim ablation with PREDICTION FLIPS.
"""
import os
import sys
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze1 as a1
from analyze1 import ar, load_json, read_texts, load_final, make_windows
from model import CharGPT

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
C_MAIN, C_ACC, C_GREEN = "#1f4e79", "#c0392b", "#1e8449"


def acc_of(model, X, Y):
    model.eval()
    with torch.no_grad():
        return float((model(X).argmax(-1) == Y).float().mean())


def forward_parts(model, idx):
    """Exact forward that returns the residual stream and each additive component."""
    B, T = idx.shape
    pos = torch.arange(T)
    tok = model.tok(idx)
    posemb = model.pos(pos).unsqueeze(0).expand(B, T, model.d)
    x = tok + posemb
    parts = [("tok", tok), ("pos", posemb)]
    for L, blk in enumerate(model.blocks):
        y = blk.ln1(x)
        qkv = blk.qkv(y)
        q, k, v = qkv.chunk(3, dim=-1)
        hd = model.d // blk.n_head
        q = q.view(B, T, blk.n_head, hd).transpose(1, 2)
        k = k.view(B, T, blk.n_head, hd).transpose(1, 2)
        v = v.view(B, T, blk.n_head, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, model.d)
        attn_out = blk.proj(a)
        x = x + attn_out
        mlp_out = blk.fc2(blk.act(blk.fc1(blk.ln2(x))))
        x = x + mlp_out
        parts.append((f"attn{L}", attn_out))
        parts.append((f"mlp{L}", mlp_out))
    return x, parts


def main():
    vocab = load_json("vocab.json")
    train, _raw = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    model, cfg, ck = load_final("seed0")
    ids = [stoi[c] for c in train]
    X, Y, starts = make_windows(ids, cfg["ctx"])
    V = len(vocab)
    results = {}

    # ---------------- A) information-source ablation ----------------
    base_acc = acc_of(model, X, Y)
    base_logits = None
    with torch.no_grad():
        base_logits = model(X)
    base_prob = torch.softmax(base_logits, -1)
    base_pred = base_logits.argmax(-1)

    w_tok = model.tok.weight.data.clone()
    w_pos = model.pos.weight.data.clone()

    with torch.no_grad():
        model.tok.weight.data.zero_()
    acc_no_tok = acc_of(model, X, Y)
    with torch.no_grad():
        model.tok.weight.data.copy_(w_tok)
        model.pos.weight.data.zero_()
    acc_no_pos = acc_of(model, X, Y)
    with torch.no_grad():
        model.tok.weight.data.zero_()
    acc_no_both = acc_of(model, X, Y)
    with torch.no_grad():
        model.tok.weight.data.copy_(w_tok)
        model.pos.weight.data.copy_(w_pos)

    # random / shuffled content with TRUE positions
    torch.manual_seed(0)
    Xr = torch.randint(0, V, X.shape)
    perm = torch.argsort(torch.rand(X.shape), dim=1)
    Xsh = torch.gather(X, 1, perm)
    acc_rand = acc_of(model, Xr, Y)
    acc_shuf = acc_of(model, Xsh, Y)

    # can we reconstruct the memorized text from POSITION alone (zero token emb)?
    with torch.no_grad():
        model.tok.weight.data.zero_()
        logits_nt = model(X)
        model.tok.weight.data.copy_(w_tok)
    pred_nt = logits_nt.argmax(-1)
    # per-window-position majority vote over the 4 windows
    table = np.zeros((cfg["ctx"], V))
    for w in range(pred_nt.shape[0]):
        for p in range(cfg["ctx"]):
            table[p, int(pred_nt[w, p])] += 1
    rec_chars = np.argmax(table, 1)
    results["sources"] = {
        "full": base_acc, "no_tok_emb": acc_no_tok, "no_pos_emb": acc_no_pos,
        "no_both": acc_no_both, "random_tokens": acc_rand, "shuffled_tokens": acc_shuf,
    }
    print("A)", results["sources"], flush=True)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    names = [ar("كامل"), ar("بدون إمبدنغ الرموز"), ar("بدون إمبدنغ المواضع"),
             ar("بدون الاثنين"), ar("رموز عشوائية"), ar("رموز مخلوطة")]
    vals = [base_acc, acc_no_tok, acc_no_pos, acc_no_both, acc_rand, acc_shuf]
    cols = [C_MAIN, C_ACC, "#8e44ad", "#7f8c8d", C_GREEN, "#e67e22"]
    ax.bar(range(6), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v * 100:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(range(6))
    ax.set_xticklabels(names, rotation=15, fontsize=8.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(ar("دقة الحرف التالي (نص التدريب)"))
    ax.set_title(ar("الشكل 14 — ما الذي يعتمد عليه التنبؤ فعلًا: المحتوى أم الموضع؟"))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(FIG, "fig14_content_vs_position.png"))
    plt.close(fig)

    # ---------------- A2) causal context-length probe ----------------
    torch.manual_seed(1)
    poss = []
    while len(poss) < 64:
        w = int(torch.randint(0, 4, (1,)))
        p = int(torch.randint(129, cfg["ctx"], (1,)))
        poss.append((w, p))
    lags = [1, 2, 4, 8, 16, 32, 64, 128]
    flip_rates, kls = [], []
    for lag in lags:
        Xm = X.clone()
        for (w, p) in poss:
            src = p - lag
            if src < 0:
                continue
            orig = int(Xm[w, src])
            new = int(torch.randint(0, V, (1,)))
            while new == orig:
                new = int(torch.randint(0, V, (1,)))
            Xm[w, src] = new
        with torch.no_grad():
            lg = model(Xm)
        pr = torch.softmax(lg, -1)
        flips = 0
        kl = 0.0
        for (w, p) in poss:
            if int(lg[w, p].argmax()) != int(base_pred[w, p]):
                flips += 1
            kl += float((base_prob[w, p] * (torch.log(base_prob[w, p] + 1e-12) -
                                              torch.log(pr[w, p] + 1e-12))).sum())
        flip_rates.append(flips / len(poss))
        kls.append(kl / len(poss))
    results["context_probe"] = {"lags": lags, "flip_rate": flip_rates, "kl": kls}
    print("A2)", results["context_probe"], flush=True)

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(lags, flip_rates, "o-", color=C_ACC, label=ar("نسبة تغيّر التنبؤ"))
    ax.set_xscale("log", base=2)
    ax.set_xlabel(ar("بُعد الرمز الذي غيّرناه عن الموضع المتوقع (حروف)"))
    ax.set_ylabel(ar("نسبة تغيّر الحرف المتوقع"))
    ax.set_title(ar("الشكل 15 — كم من السياق يؤثر فعليًا على التنبؤ؟ (تغيير حرف واحد)"))
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(lags, kls, "s--", color=C_MAIN, label="KL")
    ax2.set_ylabel("KL")
    ax.legend(fontsize=8, loc="upper right")
    ax2.legend(fontsize=8, loc="center right")
    fig.savefig(os.path.join(FIG, "fig15_context_length.png"))
    plt.close(fig)

    # ---------------- B) exact remove-one-component attribution ----------------
    x_final, parts = forward_parts(model, X)
    with torch.no_grad():
        full_logits = model.head(model.ln_f(x_final))
        ref_logits = model(X)
    print("forward_parts vs model.forward max diff =", float((ref_logits - full_logits).abs().max()), flush=True)
    B, T, D = x_final.shape
    yv = Y.reshape(-1)
    target_logit = full_logits.reshape(-1, V).gather(1, yv.unsqueeze(1)).squeeze(1)
    comp_stats = []
    for name, comp in parts:
        with torch.no_grad():
            wo_logits = model.head(model.ln_f(x_final - comp))
        wo_target = wo_logits.reshape(-1, V).gather(1, yv.unsqueeze(1)).squeeze(1)
        delta = target_logit - wo_target  # causal contribution to the TRUE char logit
        flip = (wo_logits.argmax(-1) != full_logits.argmax(-1)).float()
        comp_stats.append({
            "component": name,
            "mean_contrib": float(delta.mean()),
            "mean_abs": float(delta.abs().mean()),
            "flip_rate": float(flip.mean()),
            "dominates_positions": None,
        })
    contribs = torch.stack([(target_logit - model.head(model.ln_f(x_final - c)).reshape(-1, V)
                             .gather(1, yv.unsqueeze(1)).squeeze(1)).abs() for _, c in parts], 1)
    dom = contribs.argmax(1).numpy()
    names_all = [n for n, _ in parts]
    dom_counts = {names_all[i]: float((dom == i).mean()) for i in range(len(names_all))}
    for cs in comp_stats:
        cs["dominates_positions"] = dom_counts[cs["component"]]
    results["attribution"] = {"components": comp_stats, "dominance": dom_counts}
    print("B)", json.dumps({"dominance": dom_counts}, ensure_ascii=False), flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    order = np.argsort([-c["mean_abs"] for c in comp_stats])
    ax.bar(range(len(comp_stats)), [comp_stats[i]["mean_abs"] for i in order], color=C_MAIN)
    ax.set_xticks(range(len(comp_stats)))
    ax.set_xticklabels([comp_stats[i]["component"] for i in order], rotation=60, fontsize=8)
    ax.set_ylabel(ar("متوسط |مساهمة المكوّن| في logit الحرف الصحيح"))
    ax.set_title(ar("من يصنع التنبؤ؟ (إزالة المكوّن بدقة)"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar(range(len(comp_stats)), [100 * comp_stats[i]["flip_rate"] for i in order], color=C_ACC)
    ax.set_xticks(range(len(comp_stats)))
    ax.set_xticklabels([comp_stats[i]["component"] for i in order], rotation=60, fontsize=8)
    ax.set_ylabel(ar("% التوقعات التي تنقلب"))
    ax.set_title(ar("أثر الحذف على الحرف المتوقع"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 16 — تحليل المساهمة الدقيق: أي مكوّن مسؤول عن كل تنبؤ؟"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig16_attribution.png"))
    plt.close(fig)

    # ---------------- C) exhaustive neuron ablation sweep ----------------
    model.eval()
    with torch.no_grad():
        base_pred2 = model(X).argmax(-1)
    n_tot = 0
    flip_counts = []
    pos_flip_count = np.zeros((X.shape[0], X.shape[1]), dtype=int)
    top_neurons = []
    per_layer = []
    for L in range(model.n_layer):
        f1 = model.blocks[L].fc1.weight
        f2 = model.blocks[L].fc2.weight
        n1 = f1.shape[0]
        lay = []
        for j in range(n1):
            o1 = f1.data[j].clone()
            o2 = f2.data[:, j].clone()
            f1.data[j] = 0
            f2.data[:, j] = 0
            with torch.no_grad():
                pred = model(X).argmax(-1)
            fl = (pred != base_pred2)
            nf = int(fl.sum())
            if nf > 0:
                top_neurons.append((nf, L, j))
                pos_flip_count += fl.numpy()
            lay.append(nf)
            f1.data[j] = o1
            f2.data[:, j] = o2
            n_tot += 1
        per_layer.append({"layer": L, "n": n1, "max_flips": int(max(lay)),
                          "any_effect": int(sum(1 for v in lay if v > 0)),
                          "flip_hist": np.bincount(lay, minlength=6)[:6].tolist()})
        print(f"C) layer {L} done, max_flips={max(lay)}", flush=True)
    top_neurons.sort(reverse=True)
    results["neuron_sweep"] = {
        "n_neurons": n_tot,
        "neurons_with_effect": len(top_neurons),
        "top": [{"flips": n, "layer": L, "neuron": j} for n, L, j in top_neurons[:15]],
        "per_layer": per_layer,
    }
    print("C)", len(top_neurons), "of", n_tot, "neurons flip any prediction", flush=True)

    # positions with zero single-neuron fragility
    results["neuron_sweep"]["positions_with_zero_neuron_effect"] = int((pos_flip_count == 0).sum())
    results["neuron_sweep"]["positions_total"] = int(pos_flip_count.size)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    hist = np.bincount([n for n, _, _ in []], minlength=1)  # placeholder
    counts = [0, 0, 0, 0, 0, 0]
    counts[0] = n_tot - len(top_neurons)
    for n, _, _ in top_neurons:
        counts[min(n, 5)] += 1
    ax.bar(range(6), counts, color=C_MAIN)
    ax.set_xticks(range(6))
    ax.set_xticklabels(["0" if i == 0 else (f"{i}" if i < 5 else "5+") for i in range(6)])
    ax.set_xlabel(ar("عدد المواضع التي يتغير تنبؤها عند حذف النيورون"))
    ax.set_ylabel(ar("عدد النيورونات"))
    ax.set_title(ar(f"مسح كامل: {len(top_neurons)} من {n_tot} نيورون لها أي أثر"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    top_show = top_neurons[:12]
    ax.bar(range(len(top_show)), [n for n, _, _ in top_show], color=C_ACC)
    ax.set_xticks(range(len(top_show)))
    ax.set_xticklabels([f"L{L}#{j}" for _, L, j in top_show], rotation=45, fontsize=8)
    ax.set_ylabel(ar("عدد المواضع المتغيرة"))
    ax.set_title(ar("أقوى 12 نيورون تأثيرًا"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 17 — هل يمكن تحديد 'معنى' في نيورون واحد؟ (مسح شامل للـ2304 نيورون)"),
                 fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig17_neuron_sweep.png"))
    plt.close(fig)

    # ---------------- D) minimal edit for a chosen prediction ----------------
    # take the strongest neuron and inspect exactly which predictions it controls
    edit_result = {}
    if top_neurons:
        n, L, j = top_neurons[0]
        f1 = model.blocks[L].fc1.weight
        f2 = model.blocks[L].fc2.weight
        o1 = f1.data[j].clone()
        o2 = f2.data[:, j].clone()
        f1.data[j] = 0
        f2.data[:, j] = 0
        with torch.no_grad():
            pred = model(X).argmax(-1)
            lg = model(X)
        flips = (pred != base_pred2).numpy()
        idxs = np.argwhere(flips)
        samples = []
        for (w, p) in idxs[:5]:
            samples.append({"window": int(w), "pos": int(p),
                            "context": train[starts[w] + p - 12:starts[w] + p + 1],
                            "true_next": vocab[int(Y[w, p])],
                            "pred_before": vocab[int(base_pred2[w, p])],
                            "pred_after": vocab[int(pred[w, p])]})
        f1.data[j] = o1
        f2.data[:, j] = o2
        edit_result = {"neuron": f"L{L}#{j}", "flips": int(flips.sum()), "samples": samples}
    results["minimal_edit"] = edit_result
    print("D)", json.dumps(edit_result, ensure_ascii=False)[:800], flush=True)

    with open(os.path.join(ART, "results4.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ANALYZE4_DONE", flush=True)


if __name__ == "__main__":
    main()
