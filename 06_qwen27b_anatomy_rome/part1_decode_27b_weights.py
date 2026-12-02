"""exp_27b/part1_decode_27b_weights.py — Direct Weight-Space X-Ray of:
1) FahadPrimeX-b27 (512 LoRA tensors trained on Qwen3.8-27B, 64 layers, d=5120, ff=17408)
2) Direct Weight-to-Vocabulary Logit Lens of FahadPrimeX-b27's strongest MLP singular vectors
   projected through Qwen3.8-27B's real 248,320-token output.weight (dequantized chunkwise from GGUF!)
3) Base Qwen3.8-27B Hybrid Architecture X-Ray (48 Gated-DeltaNet SSM layers vs 16 Full-Attention layers).
"""
import os, re, json, time, math
import numpy as np
import torch
import gguf
from safetensors import safe_open
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

GGUF_PATH = os.environ.get("QWEN27B_GGUF", "./models/qwen3.8-27b-Q4_K_M.gguf")
LORA_PATH = os.environ.get("LORA_ADAPTER_SAFETENSORS", "./models/lora/adapter_model.safetensors")
LORA_CFG  = os.environ.get("LORA_ADAPTER_CONFIG", "./models/lora/adapter_config.json")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "figure.autolayout": True,
})

def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)

def fast_ba_svd(B, A):
    """Exact SVD of low-rank product B @ A without forming the giant (m x n) matrix!
    B: (m, r), A: (r, n). Returns (U_left [m, r], S [r], frob_norm, eff_rank)."""
    # QR decompositions: B = Qb Rb, A.T = Qa Ra => B @ A = Qb (Rb @ Ra.T) Qa.T
    Qb, Rb = torch.linalg.qr(B.float(), mode="reduced")
    Qa, Ra = torch.linalg.qr(A.float().T, mode="reduced")
    M = Rb @ Ra.T  # (r, r) tiny 16x16!
    Um, S, _ = torch.linalg.svd(M)
    U_left = Qb @ Um  # (m, r)
    frob = float(torch.sqrt((S ** 2).sum()))
    p = (S ** 2) / ((S ** 2).sum() + 1e-12)
    eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    return U_left, S, frob, eff_rank

def main():
    t0 = time.time()
    cfg = json.load(open(LORA_CFG, encoding="utf-8"))
    r = cfg.get("r", 16)
    alpha = cfg.get("lora_alpha", 32)
    scale = alpha / r
    print(f"=== 1. X-RAYING FAHADPRIMEX-B27 LORA (r={r}, alpha={alpha}, scale={scale}) ===", flush=True)

    pairs = {}
    with safe_open(LORA_PATH, framework="pt", device="cpu") as f:
        for k in f.keys():
            m = re.match(r".*\.layers\.(\d+)\.(.+)\.lora_(A|B)\.weight$", k)
            if not m:
                continue
            L, mod, ab = int(m.group(1)), m.group(2), m.group(3)
            pairs.setdefault((L, mod), {})[ab] = f.get_tensor(k)

    mods_found = sorted({mod for _, mod in pairs})
    n_layers = max(L for L, _ in pairs) + 1
    print(f"Found {len(pairs)} LoRA modules across {n_layers} layers: {mods_found}", flush=True)

    layer_norms = {mod: np.zeros(n_layers) for mod in mods_found}
    layer_ranks = {mod: np.zeros(n_layers) for mod in mods_found}
    down_top_u = {}  # L -> (u1 [5120], s1, frob)

    for (L, mod), ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            continue
        U, S, frob, er = fast_ba_svd(ab["B"], ab["A"])
        frob_s = frob * scale
        layer_norms[mod][L] = frob_s
        layer_ranks[mod][L] = er
        if mod == "mlp.down_proj":
            down_top_u[L] = (U[:, 0].numpy(), float(S[0] * scale), frob_s)

    for mod in mods_found:
        arr = layer_norms[mod]
        top3 = np.argsort(-arr)[:5].tolist()
        print(f"  {mod:<24} | mean_norm={arr.mean():.3f} | mean_eff_rank={layer_ranks[mod].mean():.2f}/{r} | peak layers={top3} ({[round(float(arr[i]),2) for i in top3]})", flush=True)

    # Compare Full-Attention layers (3,7,11,...,63) vs DeltaNet SSM layers!
    full_idx = [L for L in range(n_layers) if (L + 1) % 4 == 0]
    ssm_idx  = [L for L in range(n_layers) if (L + 1) % 4 != 0]
    dn = layer_norms["mlp.down_proj"]
    print(f"  mlp.down_proj norm: Full-Attn layers (16) mean={dn[full_idx].mean():.3f} vs DeltaNet-SSM layers (48) mean={dn[ssm_idx].mean():.3f}", flush=True)

    # 2) Read GGUF vocab, output_norm, SSM decay rates ssm_a, and run chunkwise Logit Lens on FahadPrimeX-b27!
    print("\n=== 2. READING 27B GGUF VOCAB, HYBRID SSM DECAY, & WEIGHT-SPACE LOGIT LENS ===", flush=True)
    rd = gguf.GGUFReader(GGUF_PATH, "r")
    tmap = {t.name: t for t in rd.tensors}

    # Vocab tokens from GGUF metadata
    tok_field = rd.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(tok_field.parts[idx]).decode("utf-8", "replace") for idx in tok_field.data]
    print(f"  GGUF vocab loaded: {len(vocab):,} tokens", flush=True)

    # Extract ssm_a (log-decay of all 48 DeltaNet SSM layers) — tiny F32 [48] tensors!
    ssm_decays = {}
    for L in range(64):
        name = f"blk.{L}.ssm_a"
        if name in tmap:
            vals = np.array(tmap[name].data, dtype=np.float32)
            ssm_decays[L] = {"mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max()), "std": float(vals.std())}
    print(f"  Decoded ssm_a memory-decay parameters across {len(ssm_decays)} DeltaNet layers!", flush=True)

    # Direct Logit Lens of FahadPrimeX-b27's top mlp.down_proj singular vectors through 27B output.weight!
    # Pick 6 landmark layers (early, mid, peak, late)
    peak_down_layers = sorted(np.argsort(-dn)[:4].tolist() + [62, 63])
    probe_layers = sorted(set(peak_down_layers))
    out_norm = np.array(tmap["output_norm.weight"].data, dtype=np.float32)  # (5120,)

    # Stack probe vectors V: (K, 5120) — normalize RMS like final RMSNorm!
    V_list = []
    for L in probe_layers:
        u = down_top_u[L][0]
        u_rms = u / (np.sqrt(np.mean(u ** 2)) + 1e-6) * out_norm
        V_list.append(u_rms)
    V = np.stack(V_list, axis=0)  # (K, 5120)

    # Dequantize output.weight (Q6_K, shape [5120, 248320] in gguf -> [248320, 5120] rows) in chunks!
    t_out = tmap["output.weight"]
    print(f"  Dequantizing 27B output.weight ({t_out.tensor_type.name}, shape={list(t_out.shape)}) chunkwise...", flush=True)
    t_dq = time.time()
    n_vocab = int(t_out.shape[1])
    d_model = int(t_out.shape[0])
    # In gguf python, t_out.data is raw quantized bytes with shape (n_vocab, row_bytes)
    raw_out = t_out.data
    chunk_rows = 16384
    all_logits = np.zeros((len(probe_layers), n_vocab), dtype=np.float32)
    for start in range(0, n_vocab, chunk_rows):
        end = min(n_vocab, start + chunk_rows)
        W_chunk = gguf.quants.dequantize(raw_out[start:end], t_out.tensor_type)  # (chunk, 5120)
        all_logits[:, start:end] = V @ W_chunk.T
    print(f"  Chunkwise 27B output.weight projection done in {time.time()-t_dq:.1f}s!", flush=True)

    logit_lens_decoded = {}
    for idx, L in enumerate(probe_layers):
        lg = all_logits[idx]
        top_pos = np.argsort(-lg)[:10]
        top_neg = np.argsort(lg)[:10]
        pos_toks = [vocab[i].replace("Ġ", " ").replace("Ċ", "\\n") for i in top_pos]
        neg_toks = [vocab[i].replace("Ġ", " ").replace("Ċ", "\\n") for i in top_neg]
        logit_lens_decoded[str(L)] = {
            "frob_norm": round(down_top_u[L][2], 3),
            "top_pos": pos_toks,
            "top_neg": neg_toks,
        }
        print(f"  Layer {L:2d} (||ΔW||={down_top_u[L][2]:.2f}): +u1 => {pos_toks[:6]} | -u1 => {neg_toks[:6]}", flush=True)

    # Save JSON + Render Figure 1
    out_json = {
        "base_model": "Qwen3.8-27B (Q4_K_M GGUF, 64+1 layers, d=5120, ff=17408, vocab=248320)",
        "lora_adapter": "FahadPrimeX-b27 (rank=16, 512 tensors across all 64 layers)",
        "elapsed_sec": round(time.time() - t0, 1),
        "layer_norms": {k: [round(float(x), 4) for x in v] for k, v in layer_norms.items()},
        "layer_eff_ranks": {k: [round(float(x), 2) for x in v] for k, v in layer_ranks.items()},
        "full_attn_vs_ssm_down_mean": {"full_attn": float(dn[full_idx].mean()), "ssm_deltanet": float(dn[ssm_idx].mean())},
        "ssm_decay_summary": {str(k): v for k, v in ssm_decays.items()},
        "fahadprimex_weight_logit_lens": logit_lens_decoded,
    }
    with open(os.path.join(ART_DIR, "part1_27b_xray.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    # Plot 3-panel 27B X-Ray figure!
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    xs = np.arange(n_layers)
    axes[0].plot(xs, layer_norms["mlp.down_proj"], lw=2, color="#1f4e79", label="mlp.down_proj")
    axes[0].plot(xs, layer_norms["mlp.gate_proj"], lw=1.6, color="#c0392b", alpha=0.85, label="mlp.gate_proj")
    axes[0].plot(xs, layer_norms["mlp.up_proj"], lw=1.6, color="#1e8449", alpha=0.85, label="mlp.up_proj")
    for fl in full_idx:
        axes[0].axvline(fl, color="#f39c12", alpha=0.14, lw=3)
    axes[0].set_title(ar("خريطة طاقة أوزان FahadPrimeX-b27 عبر 64 طبقة"))
    axes[0].set_xlabel(ar("رقم الطبقة (الخطوط الذهبية = Full-Attention)"))
    axes[0].set_ylabel(ar("قوة التحديث ||B·A||_F"))
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(xs, layer_ranks["mlp.down_proj"], "o-", ms=3, lw=1.8, color="#1f4e79", label="down_proj")
    axes[1].plot(xs, layer_ranks["mlp.gate_proj"], "s-", ms=2.5, lw=1.4, color="#c0392b", alpha=0.8, label="gate_proj")
    axes[1].axhline(r, color="gray", ls="--", lw=1, label=f"max rank = {r}")
    axes[1].set_title(ar("الرتبة الفعلية (Effective Rank) لأوزان LoRA 27B"))
    axes[1].set_xlabel(ar("رقم الطبقة (0..63)"))
    axes[1].set_ylabel(ar("الرتبة الفعلية (من أصل 16)"))
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    ssm_ls = sorted(ssm_decays.keys())
    axes[2].plot(ssm_ls, [ssm_decays[L]["mean"] for L in ssm_ls], "o-", ms=3.5, lw=1.8, color="#8e44ad", label=ar("متوسط ssm_a"))
    axes[2].fill_between(
        ssm_ls,
        [ssm_decays[L]["min"] for L in ssm_ls],
        [ssm_decays[L]["max"] for L in ssm_ls],
        color="#8e44ad", alpha=0.18, label=ar("نطاق 48 رأساً"),
    )
    axes[2].set_title(ar("توزيع ذاكرة DeltaNet SSM داخل Qwen3.8-27B"))
    axes[2].set_xlabel(ar("رقم طبقة الـ SSM (48 طبقة)"))
    axes[2].set_ylabel(ar("معامل تلاشي الذاكرة (ssm_a)"))
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle(ar("تشريح مباشر لأوزان نموذج 27B (Qwen3.8-27B + FahadPrimeX-b27) عبر 64 طبقة على CPU"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig01_27b_fahadprimex_xray.png"))
    plt.close(fig)
    print(f"\nPART 1 DONE in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
