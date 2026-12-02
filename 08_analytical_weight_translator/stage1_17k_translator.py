"""exp_translator/stage1_17k_translator.py — Stage 1 of the Analytical Weight Translator Ladder (17.7K -> 494M -> 27B).

Builds & CAUSALLY VERIFIES an Analytical Weight-to-Char/Symbol Translator on 17,712-param GlassGPT:
  1) Complete 192/192 Neuron-to-Char/Symbol Dictionary (Input Trigger -> Promoted (+) & Suppressed (-) chars)
     + 4/4 Attention Head OV Translator (Source Char -> Output Char).
  2) Planted Tuned Lens Translator (Embed & Layer 0 -> Vocab) vs Raw Logit Lens on strictly HELD-OUT Arabic text.
  3) Causal Faithfulness Proof: boost translated neurons live and measure Hit@1/Hit@3/Hit@5 & probability lift
     for the exact characters predicted statically from weights alone!
"""
import os, sys, json, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

GLASS = os.path.join(os.path.dirname(HERE), "04_glassbox_17k")
sys.path.insert(0, GLASS)
from model import GlassGPT

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 165,
    "figure.autolayout": True,
})


def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def pretty_char(c):
    if c == " ": return "[مسافة]"
    if c == "\n": return "[سطر]"
    if c == "\t": return "[Tab]"
    return c


def char_cat(c):
    if c in (" ", "\n", "\t"):
        return "space_ctrl"
    if c.isdigit() or ("\u0660" <= c <= "\u0669"):
        return "digit"
    if "\u0600" <= c <= "\u06ff":
        if c in ("،", "؛", "؟", "ـ"):
            return "punct_sym"
        return "arabic_letter"
    if c.isalpha():
        return "latin"
    return "punct_sym"


def load_glass():
    ck = torch.load(os.path.join(GLASS, "models", "glass_seed0.pt"), map_location="cpu", weights_only=False)
    dc = json.load(open(os.path.join(GLASS, "artifacts", "data_config.json"), encoding="utf-8"))
    cfg = ck.get("config") or ck.get("cfg") or dc
    vocab = dc.get("vocab") or dc.get("itos") or ck.get("vocab")
    m = GlassGPT(cfg["vocab_size"], cfg["d"], cfg["n_layer"], cfg["n_head"], cfg["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    tr = np.load(os.path.join(GLASS, "artifacts", "train_ids.npy"))
    va = np.load(os.path.join(GLASS, "artifacts", "val_ids.npy"))
    return m, cfg, vocab, tr, va


@torch.no_grad()
def forward_states(model, x):
    """Return residual states after embed, block 0, block 1, plus final logits."""
    B, T = x.shape
    pos = torch.arange(T, device=x.device)
    h0 = model.tok(x) + model.pos(pos).unsqueeze(0)
    h1 = model.blocks[0](h0)
    h2 = model.blocks[1](h1)
    logits = model.ln_f(h2) @ model.tok.weight.T
    return [h0, h1, h2], logits


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    model, cfg, vocab, tr, va = load_glass()
    V = len(vocab)
    D = cfg["d"]
    ctx = cfg["ctx"]
    W_U = model.tok.weight.detach()  # (V, D) tied unembedding
    W_E = model.tok.weight.detach()  # (V, D)
    ln_w = model.ln_f.weight.detach()  # (D,)

    print(f"=== STAGE 1: WEIGHT-TO-CHAR/SYMBOL TRANSLATOR ON 17.7K GlassGPT (V={V}, D={D}) ===", flush=True)

    # =========================================================================
    # 1) COMPLETE 192/192 NEURON-TO-CHAR/SYMBOL STATIC WEIGHT TRANSLATOR
    # =========================================================================
    # Scale fc2 columns by final LayerNorm scale gamma (approximating post-ln_f linear direction)
    # and project into vocabulary space W_U!
    dictionary = []
    cat_counts = {"arabic_letter": 0, "punct_sym": 0, "space_ctrl": 0, "digit": 0, "latin": 0}
    for L in range(cfg["n_layer"]):
        blk = model.blocks[L]
        W_fc1 = blk.fc1.weight.detach()  # (4D, D)
        W_fc2 = blk.fc2.weight.detach()  # (D, 4D)
        ln2_w = blk.ln2.weight.detach()  # (D,)
        n_neu = W_fc2.shape[1]
        for j in range(n_neu):
            v_out = W_fc2[:, j]
            # Effective unembedding scores: account for ln_f.weight scaling
            v_eff = v_out * ln_w
            v_eff = v_eff - v_eff.mean()
            out_scores = (W_U @ v_eff).numpy()  # (V,)
            z_out = (out_scores - out_scores.mean()) / (out_scores.std() + 1e-8)

            # Input trigger scores: which token embeddings align with fc1[j]
            u_in = W_fc1[j, :] * ln2_w
            in_scores = (W_E @ u_in).numpy()

            top_pos = np.argsort(-out_scores)[:5]
            top_neg = np.argsort(out_scores)[:5]
            top_in = np.argsort(-in_scores)[:4]
            top1_id = int(top_pos[0])
            top1_ch = vocab[top1_id]
            cat = char_cat(top1_ch)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

            dictionary.append({
                "layer": L,
                "neuron": j,
                "norm": float(v_out.norm()),
                "sharpness_z": float(z_out[top1_id]),
                "category": cat,
                "trigger_in": [pretty_char(vocab[int(i)]) for i in top_in],
                "boost_ids": [int(i) for i in top_pos],
                "boost_chars": [pretty_char(vocab[int(i)]) for i in top_pos],
                "boost_z": [round(float(z_out[int(i)]), 2) for i in top_pos],
                "suppress_chars": [pretty_char(vocab[int(i)]) for i in top_neg],
            })

    print(f"  Translated 100% of MLP neurons ({len(dictionary)}/192)!", flush=True)
    print(f"  Category breakdown of Top-1 translated outputs: {cat_counts}", flush=True)

    # Show top sharpest Layer-1 neurons across categories
    l1_dict = [d for d in dictionary if d["layer"] == 1]
    l1_sorted = sorted(l1_dict, key=lambda d: -d["sharpness_z"])
    print("\n  --- TOP 10 SHARPEST TRANSLATED LAYER-1 NEURONS (Weight -> Char/Symbol) ---")
    for d in l1_sorted[:10]:
        print(f"    L{d['layer']}N{d['neuron']:02d} (z={d['sharpness_z']:.2f}, {d['category']:<13}) | IN {d['trigger_in'][:3]} => BOOST {d['boost_chars'][:4]} | SUPPRESS {d['suppress_chars'][:3]}", flush=True)

    # Also translate all 4 Attention Heads' OV circuits!
    head_translations = []
    hd = D // cfg["n_head"]
    for L in range(cfg["n_layer"]):
        blk = model.blocks[L]
        W_qkv = blk.qkv.weight.detach()  # (3D, D)
        W_v = W_qkv[2 * D:, :]           # (D, D)
        W_o = blk.proj.weight.detach()   # (D, D)
        for h in range(cfg["n_head"]):
            sl = slice(h * hd, (h + 1) * hd)
            W_ov = W_o[:, sl] @ W_v[sl, :]  # (D, D)
            # Full token-to-token OV table: W_U @ diag(ln_w) @ W_ov @ diag(ln1_w) @ W_E.T
            M_ov = (W_U * ln_w) @ W_ov @ (W_E * blk.ln1.weight.detach()).T  # (V, V)
            diag_copy_rate = float((M_ov.argmax(dim=0) == torch.arange(V)).float().mean())
            # Top 6 strongest char -> char rules for this head
            flat_idx = torch.topk(M_ov.flatten(), 6).indices
            rules = []
            for fi in flat_idx:
                tgt, src = int(fi // V), int(fi % V)
                rules.append(f"{pretty_char(vocab[src])}->{pretty_char(vocab[tgt])}")
            head_translations.append({
                "head": f"L{L}H{h}",
                "self_copy_rate": round(diag_copy_rate, 3),
                "top_rules": rules,
            })
            print(f"    Head L{L}H{h} OV Translator | copy_rate={diag_copy_rate*100:.1f}% | top rules: {rules}", flush=True)

    # =========================================================================
    # 2) PLANTED TUNED LENS TRANSLATOR (Embed & Layer 0 -> Vocab) vs RAW LOGIT LENS
    # =========================================================================
    print("\n=== STEP 2: TRAINING PLANTED TUNED LENS TRANSLATOR (Embed & Layer 0 -> Vocab) ===", flush=True)
    # Build 160 train windows & 80 strictly held-out val windows
    def make_batch(arr, n_win, seed):
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, len(arr) - ctx - 1, size=n_win)
        return torch.tensor(np.stack([arr[s:s + ctx] for s in starts]), dtype=torch.long)

    X_tr = make_batch(tr, 160, 101)
    X_va = make_batch(va, 80, 202)
    tr_states, tr_final_logits = forward_states(model, X_tr)
    va_states, va_final_logits = forward_states(model, X_va)

    p_tr_final = F.softmax(tr_final_logits, dim=-1)
    p_va_final = F.softmax(va_final_logits, dim=-1)
    top1_va_final = va_final_logits.argmax(dim=-1)

    lens_results = {}
    for li, lname in [(0, "Embed (قبل الطبقات)"), (1, "Layer 0 (الطبقة الوسطى)"), (2, "Layer 1 (النهائي)")]:
        # Raw Logit Lens: pass h directly through ln_f and W_U
        with torch.no_grad():
            raw_logits = model.ln_f(va_states[li]) @ W_U.T
            raw_logp = F.log_softmax(raw_logits, dim=-1)
            raw_kl = float(F.kl_div(raw_logp, p_va_final, reduction="batchmean"))
            raw_top1 = float((raw_logits.argmax(dim=-1) == top1_va_final).float().mean())
            raw_top5 = float((raw_logits.topk(5, dim=-1).indices == top1_va_final.unsqueeze(-1)).any(dim=-1).float().mean())

        if li < 2:
            # Planted Tuned Lens: residual linear translator T(h) = h + A h + b (only 600 params!)
            A = nn.Parameter(torch.zeros(D, D))
            b = nn.Parameter(torch.zeros(D))
            opt = torch.optim.Adam([A, b], lr=0.05)
            h_tr = tr_states[li].reshape(-1, D)
            pf_tr = p_tr_final.reshape(-1, V)
            for step in range(180):
                opt.zero_grad()
                ht = h_tr + h_tr @ A.T + b
                lg = model.ln_f(ht) @ W_U.T
                loss = F.kl_div(F.log_softmax(lg, dim=-1), pf_tr, reduction="batchmean")
                loss.backward()
                opt.step()
            with torch.no_grad():
                ht_va = va_states[li] + va_states[li] @ A.T + b
                tuned_logits = model.ln_f(ht_va) @ W_U.T
                tuned_logp = F.log_softmax(tuned_logits, dim=-1)
                tuned_kl = float(F.kl_div(tuned_logp, p_va_final, reduction="batchmean"))
                tuned_top1 = float((tuned_logits.argmax(dim=-1) == top1_va_final).float().mean())
                tuned_top5 = float((tuned_logits.topk(5, dim=-1).indices == top1_va_final.unsqueeze(-1)).any(dim=-1).float().mean())
        else:
            tuned_kl, tuned_top1, tuned_top5 = raw_kl, raw_top1, raw_top5

        lens_results[f"L{li}"] = {
            "label": lname,
            "raw_kl": round(raw_kl, 4), "raw_top1": round(raw_top1, 4), "raw_top5": round(raw_top5, 4),
            "tuned_kl": round(tuned_kl, 4), "tuned_top1": round(tuned_top1, 4), "tuned_top5": round(tuned_top5, 4),
        }
        print(f"  {lname:<26} | Raw KL={raw_kl:.4f} (Top1={raw_top1*100:5.1f}%, Top5={raw_top5*100:5.1f}%) => Tuned Lens KL={tuned_kl:.4f} (Top1={tuned_top1*100:5.1f}%, Top5={tuned_top5*100:5.1f}%)", flush=True)

    # =========================================================================
    # 3) CAUSAL FAITHFULNESS PROOF (LIVE INTERVENTION ON TOP 32 LAYER-1 NEURONS!)
    # =========================================================================
    print("\n=== STEP 3: CAUSAL FAITHFULNESS PROOF (DO TRANSLATED WEIGHTS ACTUALLY TRIGGER THOSE CHARS?) ===", flush=True)
    X_eval = X_va[:32]  # 32 held-out Arabic validation sequences (3,072 char positions!)
    with torch.no_grad():
        base_logits = model(X_eval)  # (32, ctx, V)
        base_probs = F.softmax(base_logits, dim=-1).mean(dim=(0, 1))  # (V,)
        base_lse = base_logits.mean(dim=(0, 1))  # (V,)

    def run_with_neuron_boost(layer_idx, neu_idx, boost=4.0):
        """Clamp/add +boost to a single MLP neuron during forward pass."""
        def hook_fn(mod, inp, out):
            out = out.clone()
            out[:, :, neu_idx] = out[:, :, neu_idx] + boost
            return out
        h = model.blocks[layer_idx].act.register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                lg = model(X_eval)
        finally:
            h.remove()
        return lg

    test_neurons = l1_sorted[:32]
    hit1_list, hit3_list, hit5_list, lift_pred, lift_rand = [], [], [], [], []
    causal_examples = []
    for d in test_neurons:
        j = d["neuron"]
        lg_b = run_with_neuron_boost(1, j, boost=4.0)
        delta_lg = (lg_b - base_logits).mean(dim=(0, 1)).numpy()  # (V,) mean logit shift per char!
        probs_b = F.softmax(lg_b, dim=-1).mean(dim=(0, 1)).numpy()
        delta_p = probs_b - base_probs.numpy()

        pred_top1 = d["boost_ids"][0]
        actual_top5 = np.argsort(-delta_lg)[:5].tolist()
        h1 = 1.0 if pred_top1 == actual_top5[0] else 0.0
        h3 = 1.0 if pred_top1 in actual_top5[:3] else 0.0
        h5 = 1.0 if pred_top1 in actual_top5[:5] else 0.0
        hit1_list.append(h1); hit3_list.append(h3); hit5_list.append(h5)
        lift_pred.append(float(delta_lg[pred_top1]))
        lift_rand.append(float(np.mean(delta_lg)))
        if len(causal_examples) < 12:
            causal_examples.append({
                "neuron": f"L1N{j:02d}",
                "cat": d["category"],
                "static_pred_top3": d["boost_chars"][:3],
                "live_actual_top3": [pretty_char(vocab[i]) for i in actual_top5[:3]],
                "logit_lift": round(float(delta_lg[pred_top1]), 3),
                "prob_lift_pct": round(float(delta_p[pred_top1]) * 100, 2),
                "hit1": bool(h1), "hit3": bool(h3),
            })

    hit1 = float(np.mean(hit1_list))
    hit3 = float(np.mean(hit3_list))
    hit5 = float(np.mean(hit5_list))
    print(f"  CAUSAL VERIFICATION (32 Layer-1 neurons on 3,072 held-out positions):", flush=True)
    print(f"    Static Weight Translator Top-1 == Live Boosted #1 (Hit@1): {hit1*100:5.1f}% (random = {100/V:.2f}%)", flush=True)
    print(f"    Static Weight Translator Top-1 in Live Top-3      (Hit@3): {hit3*100:5.1f}% (random = {300/V:.2f}%)", flush=True)
    print(f"    Static Weight Translator Top-1 in Live Top-5      (Hit@5): {hit5*100:5.1f}% (random = {500/V:.2f}%)", flush=True)
    print(f"    Mean Logit Lift on predicted char: +{np.mean(lift_pred):.3f} vs mean all chars {np.mean(lift_rand):+.3f}", flush=True)
    for ex in causal_examples[:8]:
        print(f"    {ex['neuron']} ({ex['cat']:<13}) | Static Pred {ex['static_pred_top3']} | Live Actual {ex['live_actual_top3']} | Δlogit=+{ex['logit_lift']:.2f}", flush=True)

    # Save JSON
    out = {
        "stage": "Stage 1 — 17.7K GlassGPT Analytical Weight-to-Char/Symbol Translator",
        "elapsed_sec": round(time.time() - t0, 1),
        "vocab_size": V, "n_neurons_translated": len(dictionary),
        "category_counts": cat_counts,
        "head_translations": head_translations,
        "tuned_lens": lens_results,
        "causal_verification": {
            "n_neurons_tested": len(test_neurons),
            "hit1": round(hit1, 4), "hit3": round(hit3, 4), "hit5": round(hit5, 4),
            "random_hit1": round(1.0 / V, 4), "random_hit5": round(5.0 / V, 4),
            "mean_logit_lift_pred": round(float(np.mean(lift_pred)), 3),
            "mean_logit_lift_all": round(float(np.mean(lift_rand)), 3),
            "examples": causal_examples,
        },
        "top_neurons_dictionary": l1_sorted[:25],
    }
    with open(os.path.join(ART_DIR, "stage1_17k_translator.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # =========================================================================
    # FIGURE 1: 3-Panel Publication-Grade Arabic Figure for Stage 1 (17.7K)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # Panel 1: Raw Logit Lens vs Planted Tuned Lens (Top-1 & Top-5 Accuracy + KL)
    lkeys = ["L0", "L1", "L2"]
    xlabs = [ar("التضمين\n(Embed)"), ar("الطبقة 0\n(الوسطى)"), ar("الطبقة 1\n(النهائي)")]
    x = np.arange(len(lkeys))
    w = 0.34
    r_acc = [lens_results[k]["raw_top1"] * 100 for k in lkeys]
    t_acc = [lens_results[k]["tuned_top1"] * 100 for k in lkeys]
    axes[0].bar(x - w/2, r_acc, w, color="#95a5a6", label=ar("Logit Lens خام"))
    axes[0].bar(x + w/2, t_acc, w, color="#1f4e79", label=ar("مترجم Tuned Lens مزروع"))
    for i in range(len(x)):
        axes[0].text(x[i] - w/2, r_acc[i] + 1.5, f"{r_acc[i]:.1f}%", ha="center", fontsize=8.5)
        axes[0].text(x[i] + w/2, t_acc[i] + 1.5, f"{t_acc[i]:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#1f4e79")
    axes[0].set_xticks(x); axes[0].set_xticklabels(xlabs, fontsize=9)
    axes[0].set_ylim(0, 112); axes[0].set_ylabel(ar("تطابق التنبؤ مع القرار النهائي Top-1 (%)"))
    axes[0].set_title(ar("1) زرع مترجم Tuned Lens داخل الطبقات"))
    axes[0].legend(fontsize=8.5, loc="upper left"); axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Causal Faithfulness Verification (Static Weight Translator vs Live Intervention!)
    metrics = ["Hit@1", "Hit@3", "Hit@5"]
    vals_tr = [hit1 * 100, hit3 * 100, hit5 * 100]
    vals_rn = [100 / V, 300 / V, 500 / V]
    xm = np.arange(3)
    axes[1].bar(xm - w/2, vals_rn, w, color="#c0392b", alpha=0.75, label=ar("تخمين عشوائي"))
    axes[1].bar(xm + w/2, vals_tr, w, color="#1e8449", label=ar("المترجم الوزني الثابت"))
    for i in range(3):
        axes[1].text(xm[i] - w/2, vals_rn[i] + 1.8, f"{vals_rn[i]:.1f}%", ha="center", fontsize=8.5, color="#c0392b")
        axes[1].text(xm[i] + w/2, vals_tr[i] + 1.8, f"{vals_tr[i]:.1f}%", ha="center", fontsize=9.5, fontweight="bold", color="#1e8449")
    axes[1].set_xticks(xm); axes[1].set_xticklabels(metrics, fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 114); axes[1].set_ylabel(ar("دقة الإثبات السببي الحي (%)"))
    axes[1].set_title(ar("2) التحقق السببي: هل يطابق الوزن الواقع الحي؟"))
    axes[1].legend(fontsize=8.5, loc="upper left"); axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Top 8 Translated Neurons (Neuron -> Translated Arabic Char/Symbol + Live Logit Lift)
    ex8 = causal_examples[:8]
    yl = [f"{e['neuron']}  ->  {ar(e['static_pred_top3'][0])}  ({ar(e['live_actual_top3'][0])})" for e in ex8]
    lifts = [e["logit_lift"] for e in ex8]
    cols = ["#1e8449" if e["hit1"] else "#2e86c1" for e in ex8]
    y_pos = np.arange(len(ex8))[::-1]
    axes[2].barh(y_pos, lifts, color=cols)
    for yp, lf, e in zip(y_pos, lifts, ex8):
        tag = "OK" if e["hit1"] else "~"
        axes[2].text(lf + max(lifts) * 0.02, yp, f"+{lf:.2f} [{tag}]", va="center", fontsize=8.5, fontweight="bold")
    axes[2].set_yticks(y_pos); axes[2].set_yticklabels(yl, fontsize=8.5)
    axes[2].set_xlim(0, max(lifts) * 1.25)
    axes[2].set_xlabel(ar("قفزة الـ Logit الفعلية عند تفعيل النيورون"))
    axes[2].set_title(ar("3) قاموس نيورونات 17.7K (المتوقَّع ← الفعلي)"))
    axes[2].grid(axis="x", alpha=0.25)

    fig.suptitle(ar("المرحلة 1 — المترجم التحليلي للأوزان (Weight-to-Char Translator) على 17.7K GlassGPT"), fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig01_translator_17k.png"))
    plt.close(fig)
    print(f"\nSTAGE 1 (17.7K TRANSLATOR) DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
