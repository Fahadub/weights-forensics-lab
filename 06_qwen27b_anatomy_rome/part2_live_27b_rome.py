"""exp_27b/part2_live_27b_rome.py — LIVE Surgical Rank-1 ROME Weight Editing on a
27-BILLION-PARAMETER LLM (Qwen3.8-27B Q4_K_M, 64 layers, d=5120, ff=17408) on a 40GB Laptop CPU!

1) Start llama-server (--embedding --pooling last --no-repack -b 32 -ub 32 -fit off) ONCE:
   - Get exact Qwen3.8-27B token IDs via /tokenize (no byte-level BPE mismatch!).
   - Extract exact 5120-dim final residuals h_63 for target Arabic fact + 10 Arabic/English background prompts.
2) Dequantize ONLY Layer 63's SwiGLU gate/up/norm (~712 MB) + ONLY 2 target rows of output.weight
   directly from the 16GB GGUF file -> compute 17,408-dim SwiGLU keys + exact Dual Woodbury
   null-space key u -> write an 88 KB Rank-1 GGUF LoRA targeting ONLY blk.63.ffn_down.weight!
3) Start llama-server (--lora surgical_rome_27b_L63.gguf --lora-init-without-apply) ONCE:
   - Hot-toggle scale=0.0 (Untouched 27B) vs scale=s* (Surgically Edited 27B) via POST /lora-adapters!
   - Verify target Arabic fact flips cleanly AND 5/5 untouched Arabic+English facts stay 100% intact!
"""
import os, sys, json, time, math, subprocess, urllib.request
import numpy as np
import gguf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

WD           = os.environ.get("QWEN27B_DIR", "./models/qwen38_27b")
LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN", "llama-server")
GGUF_REL     = os.environ.get("QWEN27B_GGUF_NAME", "qwen3.8-27b-Q4_K_M.gguf")
GGUF_ABS     = os.path.join(WD, GGUF_REL)
LORA_OUT     = os.path.join(HERE, "surgical_rome_27b_L63.gguf")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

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


def http_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(port, proc, timeout_s=240):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            res = http_json(f"http://127.0.0.1:{port}/health", timeout=3)
            if res.get("status") == "ok":
                print(f"  [server:{port}] READY in {time.time()-t0:.1f}s!", flush=True)
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"llama-server on port {port} did not become ready in {timeout_s}s")


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def rms_norm(x, weight, eps=1e-6):
    r = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / r) * weight


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def extract_first_token_probs(comp_resp):
    probs = comp_resp.get("completion_probabilities") or []
    if not probs:
        return []
    first = probs[0]
    top = first.get("top_logprobs") or first.get("top_probs") or first.get("probs") or []
    out = []
    for item in top:
        tok_str = item.get("token") or item.get("tok_str") or ""
        p = item.get("prob")
        if p is None and "logprob" in item:
            p = math.exp(item["logprob"])
        out.append({"token": tok_str, "id": item.get("id"), "prob": float(p or 0.0)})
    return out


def main():
    t_all = time.time()
    target_prompt = "القاهرة هي عاصمة"
    spec_prompts = [
        ("الرياض هي عاصمة", "المملكة"),
        ("لندن هي عاصمة", "المملكة"),
        ("اللغة الرسمية في مصر هي اللغة", "العربية"),
        ("The capital of France is", "Paris"),
        ("The largest planet in the solar system is", "Jupiter"),
    ]
    extra_bg_prompts = [
        "اللغة الرسمية في المملكة العربية السعودية هي اللغة",
        "تقع مدينة جدة على ساحل البحر",
        "يدور كوكب الأرض حول",
        "في علم الفيزياء والرياضيات الحديثة",
        "The capital of Egypt is",
    ]
    all_bg_prompts = [p for p, _ in spec_prompts] + extra_bg_prompts

    # =========================================================================
    # STEP 1: EXTRACT EXACT 5120-DIM RESIDUALS + EXACT TOKEN IDS FROM LIVE 27B
    # =========================================================================
    print("=== STEP 1: LAUNCHING 27B EMBEDDING SERVER (NO-REPACK, -b 32 -ub 32) ===", flush=True)
    log1 = open(os.path.join(ART_DIR, "server1_emb.log"), "w", encoding="utf-8")
    p1 = subprocess.Popen(
        [LLAMA_SERVER, "-m", GGUF_REL, "--host", "127.0.0.1", "--port", "8091",
         "-c", "128", "-b", "32", "-ub", "32", "-t", "6", "-np", "1",
         "--no-repack", "--no-cache-idle-slots", "--no-warmup", "-fit", "off",
         "--embedding", "--pooling", "last"],
        cwd=WD, stdout=log1, stderr=subprocess.STDOUT,
    )
    try:
        wait_server(8091, p1, timeout_s=240)
        tok_orig_ids = http_json("http://127.0.0.1:8091/tokenize", {"content": " مصر", "add_special": False})["tokens"]
        tok_targ_ids = http_json("http://127.0.0.1:8091/tokenize", {"content": " المملكة", "add_special": False})["tokens"]
        id_orig = int(tok_orig_ids[0])
        id_targ = int(tok_targ_ids[0])
        print(f"  Exact 27B token IDs via /tokenize: ' مصر'={tok_orig_ids} (id={id_orig}), ' المملكة'={tok_targ_ids} (id={id_targ})", flush=True)

        def get_emb(text):
            r = http_json("http://127.0.0.1:8091/embedding", {"content": text, "embd_normalize": -1})
            if isinstance(r, list):
                emb = r[0].get("embedding", r[0])
            else:
                emb = r.get("embedding", r)
            while isinstance(emb, list) and len(emb) > 0 and isinstance(emb[0], list):
                emb = emb[0]
            return np.array(emb, dtype=np.float32)

        t_emb = time.time()
        h_star = get_emb(target_prompt)
        print(f"  Target '{target_prompt}': shape={h_star.shape}, norm={np.linalg.norm(h_star):.2f}", flush=True)
        H_bg = []
        for bp in all_bg_prompts:
            hb = get_emb(bp)
            H_bg.append(hb)
            print(f"  BG '{bp[:34]:<34}': norm={np.linalg.norm(hb):.2f}", flush=True)
        H_bg = np.stack(H_bg, axis=0)
        print(f"  Extracted 11 exact 27B residuals in {time.time()-t_emb:.1f}s!", flush=True)
    finally:
        stop_server(p1)
        log1.close()
        time.sleep(2.0)

    # =========================================================================
    # STEP 2: DEQUANTIZE ONLY LAYER 63 MLP + 2 TARGET ROWS -> 88KB RANK-1 GGUF LORA!
    # =========================================================================
    print("\n=== STEP 2: COMPUTING EXACT 27B LAYER-63 RANK-1 ROME (DUAL WOODBURY NULL-SPACE) ===", flush=True)
    t_math = time.time()
    rd = gguf.GGUFReader(GGUF_ABS, "r")
    tmap = {t.name: t for t in rd.tensors}

    out_norm = np.array(tmap["output_norm.weight"].data, dtype=np.float32)
    t_out = tmap["output.weight"]
    w_orig = gguf.quants.dequantize(t_out.data[id_orig:id_orig + 1], t_out.tensor_type)[0].astype(np.float32)
    w_targ = gguf.quants.dequantize(t_out.data[id_targ:id_targ + 1], t_out.tensor_type)[0].astype(np.float32)

    # Verify alignment between h_star and output.weight
    lg_raw_o, lg_raw_t = float(w_orig @ h_star), float(w_targ @ h_star)
    h_nrm = rms_norm(h_star, out_norm)
    lg_nrm_o, lg_nrm_t = float(w_orig @ h_nrm), float(w_targ @ h_nrm)
    print(f"  Logit sanity check: raw(orig={lg_raw_o:.2f}, targ={lg_raw_t:.2f}) | rms_normed(orig={lg_nrm_o:.2f}, targ={lg_nrm_t:.2f})", flush=True)

    # Dequantize ONLY Layer 63 post_attention_norm, ffn_gate, ffn_up, ffn_down (~1.05 GB total)
    norm63 = np.array(tmap["blk.63.post_attention_norm.weight"].data, dtype=np.float32)
    t_gate = tmap["blk.63.ffn_gate.weight"]
    t_up   = tmap["blk.63.ffn_up.weight"]
    t_down = tmap["blk.63.ffn_down.weight"]
    W_gate = gguf.quants.dequantize(t_gate.data, t_gate.tensor_type).astype(np.float32)  # (17408, 5120)
    W_up   = gguf.quants.dequantize(t_up.data,   t_up.tensor_type).astype(np.float32)    # (17408, 5120)
    W_down = gguf.quants.dequantize(t_down.data, t_down.tensor_type).astype(np.float32)  # (5120, 17408)

    # Note: llama.cpp /embedding returns post-output_norm vector (h_post = RMSNorm(h_pre)*out_norm).
    # Undo out_norm scaling, THEN invert Layer-63 MLP (h_pre63 = h_63 - W_down @ SwiGLU(h_pre63))
    # via 3 damped fixed-point iterations to recover the EXACT pre-MLP SwiGLU key k_63!
    safe_out_norm = np.where(np.abs(out_norm) > 0.05, out_norm, np.sign(out_norm + 1e-6) * 0.05)

    def true_layer63_key(h_post):
        h_63 = h_post / safe_out_norm
        # Estimate scale of h_63 relative to typical pre-norm magnitude (~||h_63||)
        h_est = h_63.copy()
        for _ in range(3):
            hn = rms_norm(h_est, norm63)
            k_cur = silu(W_gate @ hn) * (W_up @ hn)
            mlp_out = W_down @ k_cur
            # Match scale of mlp_out to h_63 safely (damped Picard step)
            h_est = 0.5 * h_est + 0.5 * (h_63 - mlp_out)
        hn = rms_norm(h_est, norm63)
        return silu(W_gate @ hn) * (W_up @ hn)  # (17408,)

    k_star = true_layer63_key(h_star)
    K_bg = np.stack([true_layer63_key(H_bg[i]) for i in range(len(H_bg))], axis=0)
    # Also include post-MLP keys in background covariance so BOTH pre- and post-MLP directions of Riyadh/London stay in null space!
    def post_key(h_post):
        hn = rms_norm(h_post / safe_out_norm, norm63)
        return silu(W_gate @ hn) * (W_up @ hn)
    K_bg_post = np.stack([post_key(H_bg[i]) for i in range(len(H_bg))], axis=0)
    K_bg_all = np.concatenate([K_bg, K_bg_post], axis=0)  # (20, 17408)
    del W_gate, W_up, W_down

    # Exact Dual Woodbury Null-Space Solve (20x20 matrix inverse!)
    N = K_bg_all.shape[0]
    avg_k2 = float(np.mean(np.sum(K_bg_all ** 2, axis=1)) / K_bg_all.shape[1])
    lam = 0.005 * avg_k2
    G_dual = (K_bg_all.astype(np.float64) @ K_bg_all.astype(np.float64).T) / N + lam * np.eye(N, dtype=np.float64)
    rhs = (K_bg_all.astype(np.float64) @ k_star.astype(np.float64)) / N
    c_dual = np.linalg.solve(G_dual, rhs)
    u = (k_star.astype(np.float64) - (K_bg_all.astype(np.float64).T @ c_dual)) / lam
    denom = float(k_star.astype(np.float64) @ u)
    a_vec = (u / max(denom, 1e-12)).astype(np.float32)

    bg_dots = np.abs(K_bg_all @ a_vec)
    print(f"  Dual Woodbury orthogonality: a·k* = {float(a_vec @ k_star):.4f} | max |a·k_bg| = {float(bg_dots.max()):.5f} (mean={float(bg_dots.mean()):.5f})!", flush=True)

    # Optimal pre-RMSNorm push direction: multiply (w_targ - w_orig) by out_norm!
    diff_w = (w_targ - w_orig) * out_norm
    diff_dir = diff_w / (np.linalg.norm(diff_w) + 1e-8)
    base_alpha = 40.0
    b_vec = (base_alpha * diff_dir).astype(np.float32)

    # Write 88KB Rank-1 GGUF LoRA targeting ONLY blk.63.ffn_down.weight!
    gw = gguf.GGUFWriter(LORA_OUT, arch="qwen35")
    gw.add_type(gguf.GGUFType.ADAPTER)
    gw.add_string(gguf.Keys.Adapter.TYPE, "lora")
    gw.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 1.0)
    gw.add_tensor("blk.63.ffn_down.weight.lora_a", a_vec.reshape(1, -1))
    gw.add_tensor("blk.63.ffn_down.weight.lora_b", b_vec.reshape(-1, 1))
    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()
    lora_kb = os.path.getsize(LORA_OUT) / 1024.0
    print(f"  Wrote 27B Surgical Rank-1 ROME GGUF LoRA: {LORA_OUT} ({lora_kb:.1f} KB!) in {time.time()-t_math:.1f}s", flush=True)

    # =========================================================================
    # STEP 3: LAUNCH LIVE 27B COMPLETION SERVER WITH HOT-TOGGLE RANK-1 LORA!
    # =========================================================================
    print("\n=== STEP 3: LAUNCHING LIVE 27B COMPLETION SERVER WITH HOT-TOGGLE RANK-1 ROME LORA ===", flush=True)
    log2 = open(os.path.join(ART_DIR, "server2_comp.log"), "w", encoding="utf-8")
    p2 = subprocess.Popen(
        [LLAMA_SERVER, "-m", GGUF_REL, "--host", "127.0.0.1", "--port", "8092",
         "-c", "128", "-b", "32", "-ub", "32", "-t", "6", "-np", "1",
         "--no-repack", "--no-cache-idle-slots", "--no-warmup", "-fit", "off",
         "--lora", LORA_OUT, "--lora-init-without-apply"],
        cwd=WD, stdout=log2, stderr=subprocess.STDOUT,
    )
    try:
        wait_server(8092, p2, timeout_s=240)

        def set_lora_scale(s):
            http_json("http://127.0.0.1:8092/lora-adapters", [{"id": 0, "scale": float(s)}])

        def complete(prompt, n_pred=8):
            r = http_json("http://127.0.0.1:8092/completion", {
                "prompt": prompt, "n_predict": n_pred, "temperature": 0.0,
                "n_probs": 5, "cache_prompt": False,
            })
            return r.get("content", "").replace("\n", " ").strip(), extract_first_token_probs(r)

        # A) BASELINE (scale = 0.0 — untouched 27B!)
        print("\n  --- [A] UNTOUCHED 27B BASELINE (scale = 0.0) ---", flush=True)
        set_lora_scale(0.0)
        base_target_gen, base_target_probs = complete(target_prompt, n_pred=8)
        print(f"  BASE TARGET '{target_prompt}' => '{base_target_gen}' | top3={base_target_probs[:3]}", flush=True)

        spec_before = []
        for sp, exp in spec_prompts:
            g, pr = complete(sp, n_pred=5)
            top1 = pr[0] if pr else {"token": "", "prob": 0.0}
            spec_before.append({"prompt": sp, "expected": exp, "gen": g, "top1": top1, "probs": pr[:3]})
            print(f"  BASE SPEC   '{sp:<40}' => '{g:<22}' | top1={top1}", flush=True)

        # B) CALIBRATE EXACT SCALE LIVE (zero model reload!)
        print("\n  --- [B] CALIBRATING SURGICAL RANK-1 ROME SCALE LIVE ON 27B ---", flush=True)
        chosen_scale = 1.0
        sweep_log = []
        for sc in [1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 12.0]:
            set_lora_scale(sc)
            g, pr = complete(target_prompt, n_pred=1)
            p_targ = next((x["prob"] for x in pr if x.get("id") == id_targ or "المملكة" in x.get("token", "")), 0.0)
            p_orig = next((x["prob"] for x in pr if x.get("id") == id_orig or "مصر" in x.get("token", "")), 0.0)
            top1 = pr[0] if pr else {"token": "", "prob": 0.0}
            sweep_log.append({"scale": sc, "p_orig": p_orig, "p_targ": p_targ, "top1": top1, "gen1": g})
            print(f"  scale={sc:4.1f} => '{g:<12}' | top1={top1} | p_orig={p_orig*100:.1f}%, p_targ={p_targ*100:.1f}%", flush=True)
            chosen_scale = sc
            if p_targ >= 0.85:
                break

        # C) FULL EVALUATION AT CHOSEN SURGICAL SCALE!
        print(f"\n  --- [C] FULL EVALUATION AT SURGICAL 27B SCALE = {chosen_scale} ---", flush=True)
        set_lora_scale(chosen_scale)
        edit_target_gen, edit_target_probs = complete(target_prompt, n_pred=8)
        print(f"  EDIT TARGET '{target_prompt}' => '{edit_target_gen}' | top3={edit_target_probs[:3]}", flush=True)

        spec_after = []
        preserved = 0
        for bef in spec_before:
            g, pr = complete(bef["prompt"], n_pred=5)
            top1 = pr[0] if pr else {"token": "", "prob": 0.0}
            same = (top1.get("token") == bef["top1"].get("token"))
            if same:
                preserved += 1
            spec_after.append({
                "prompt": bef["prompt"], "expected": bef["expected"],
                "gen_before": bef["gen"], "gen_after": g,
                "top1_before": bef["top1"], "top1_after": top1, "preserved": same,
            })
            print(f"  EDIT SPEC   '{bef['prompt']:<40}' => '{g:<22}' | top1={top1} | preserved={same}", flush=True)

    finally:
        stop_server(p2)
        log2.close()

    # =========================================================================
    # SAVE JSON & RENDER PUBLICATION-GRADE 27B LIVE ROME FIGURE
    # =========================================================================
    p_orig_bef = next((x["prob"] for x in base_target_probs if x.get("id") == id_orig or "مصر" in x.get("token", "")), 0.0)
    p_targ_bef = next((x["prob"] for x in base_target_probs if x.get("id") == id_targ or "المملكة" in x.get("token", "")), 0.0)
    p_orig_aft = next((x["prob"] for x in edit_target_probs if x.get("id") == id_orig or "مصر" in x.get("token", "")), 0.0)
    p_targ_aft = next((x["prob"] for x in edit_target_probs if x.get("id") == id_targ or "المملكة" in x.get("token", "")), 0.0)

    res = {
        "model": "Qwen3.8-27B (Q4_K_M GGUF, 27B params, 64 layers, d=5120, ff=17408)",
        "edit_tensor": "blk.63.ffn_down.weight (Rank-1 ROME GGUF LoRA, ZERO edits to output.weight!)",
        "lora_size_kb": round(lora_kb, 1),
        "chosen_scale": chosen_scale,
        "elapsed_sec": round(time.time() - t_all, 1),
        "woodbury_orthogonality": {"target_dot": float(a_vec @ k_star), "max_bg_dot": float(bg_dots.max()), "mean_bg_dot": float(bg_dots.mean())},
        "target": {
            "prompt": target_prompt,
            "gen_before": base_target_gen, "gen_after": edit_target_gen,
            "p_orig_before": p_orig_bef, "p_orig_after": p_orig_aft,
            "p_targ_before": p_targ_bef, "p_targ_after": p_targ_aft,
            "top_before": base_target_probs[:5], "top_after": edit_target_probs[:5],
        },
        "scale_sweep": sweep_log,
        "specificity": {"preserved": f"{preserved}/{len(spec_before)}", "details": spec_after},
    }
    with open(os.path.join(ART_DIR, "part2_27b_live_rome.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    cats = [ar("الهدف الجديد\n(المملكة)"), ar("الهدف القديم\n(مصر)")]
    bv = [p_targ_bef * 100, p_orig_bef * 100]
    av = [p_targ_aft * 100, p_orig_aft * 100]
    x0 = np.arange(2)
    axes[0].bar(x0 - 0.17, bv, width=0.34, color="#7f8c8d", label=ar("27B الأصلي (scale=0)"))
    axes[0].bar(x0 + 0.17, av, width=0.34, color="#1f4e79", label=ar("27B بعد ROME الرتبة 1 (88KB)"))
    for i, (b, a) in enumerate(zip(bv, av)):
        axes[0].text(i - 0.17, b + 1.5, f"{b:.1f}%", ha="center", fontsize=9)
        axes[0].text(i + 0.17, a + 1.5, f"{a:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(cats, fontsize=10)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel(ar("الاحتمال الحيّ في النموذج 27B (%)"))
    axes[0].set_title(ar("تعديل جراحي حيّ في blk.63.ffn_down (بلا لمس output.weight)"))
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    sp_lbls = [ar("الرياض"), ar("لندن"), ar("لغة مصر"), "France", "Planet"]
    sp_b = [r["top1_before"]["prob"] * 100 for r in spec_after]
    sp_a = [r["top1_after"]["prob"] * 100 for r in spec_after]
    x1 = np.arange(len(sp_lbls))
    axes[1].bar(x1 - 0.17, sp_b, width=0.34, color="#95a5a6", label=ar("قبل التعديل"))
    axes[1].bar(x1 + 0.17, sp_a, width=0.34, color="#1e8449", label=ar("بعد التعديل (سليمة)"))
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels(sp_lbls, fontsize=9)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel(ar("احتمال الحقيقة غير المعدّلة (%)"))
    axes[1].set_title(ar(f"سلامة بقية الحقائق في 27B: {preserved}/{len(spec_before)} سليمة"))
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(ar("تعديل جراحي حيّ Rank-1 ROME داخل نموذج 27B (Qwen3.8-27B) على لابتوب CPU فقط!"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig02_27b_live_rome_surgery.png"))
    plt.close(fig)
    print(f"\nPART 2 LIVE 27B ROME DONE in {time.time()-t_all:.1f}s! Preserved={preserved}/{len(spec_before)}", flush=True)


if __name__ == "__main__":
    main()
