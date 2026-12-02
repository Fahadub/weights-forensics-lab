"""exp_translator/stage2_494m_translator.py — Stage 2 of the Analytical Weight Translator Ladder (494M Qwen2.5-0.5B).

Builds & CAUSALLY VERIFIES a Multilingual Weight-to-Word/Symbol Translator on real 494M 24-layer Qwen2.5-0.5B:
  1) Direct Weight-to-Vocab Translation of ALL 4,864 neurons in Layer 23 (mlp.down_proj -> 151,936 vocab):
     - Auto-discovers Pure Arabic, Pure English, Code/Symbol, Punctuation/Digit, CJK, and Bilingual Bridge neurons!
  2) Planted Tuned Lens Translator across ALL 24 LAYERS (L0..L23) vs Raw Logit Lens on strictly HELD-OUT prompts:
     - Tracks live Layer-by-Layer "Thought Translation" for Arabic & Code prompts ("عاصمة المملكة العربية السعودية هي" -> "الرياض"!).
  3) Live Causal Verification on 494M: boost 16 statically translated neurons (Arabic/English/Code/Punct)
     inside Layer 23 and measure Hit@1 / Hit@5 / Hit@10 out of 151,936 tokens!
"""
import os, re, json, time, math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-0.5B"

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


def tok_category(s):
    t = s.strip()
    if not t:
        return "punct_sym"
    if re.search(r"[\u0600-\u06FF]", t):
        return "arabic"
    if re.search(r"[\u4e00-\u9fff]", t):
        return "cjk"
    if re.fullmatch(r"[\d.,:%+-]+", t):
        return "digit_math"
    if any(k in s for k in ["def", "return", "import", "class", "const", "=>", "==", "::", "->", "{", "}", "();", "self", "None", "True", "False", "lambda", "async", "null", "var", "int", "str", "printf", "std"]):
        return "code_sym"
    if re.fullmatch(r"[^\w\s]+", t):
        return "punct_sym"
    if re.search(r"[A-Za-z]", t):
        return "english"
    return "punct_sym"


def clean_tok(s):
    return s.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def rms_norm(x, weight, eps=1e-6):
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    print(f"=== STAGE 2: MULTILINGUAL WEIGHT TRANSLATOR ON 494M ({MODEL_ID}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()
    n_layers = model.config.num_hidden_layers  # 24
    D = model.config.hidden_size               # 896
    V = model.config.vocab_size                # 151936
    W_U = model.lm_head.weight.detach()        # (V, D)
    norm_w = model.model.norm.weight.detach()  # (D,)
    norm_eps = getattr(model.config, "rms_norm_eps", 1e-6)
    print(f"  Loaded {MODEL_ID} in {time.time()-t0:.1f}s (layers={n_layers}, D={D}, V={V:,})", flush=True)

    # =========================================================================
    # 1) STATIC WEIGHT-TO-WORD/SYMBOL TRANSLATOR FOR ALL 4,864 LAYER-23 NEURONS!
    # =========================================================================
    print("\n=== STEP 1: STATIC TRANSLATION OF ALL 4,864 NEURONS IN LAYER 23 (ZERO INFERENCE!) ===", flush=True)
    t_s1 = time.time()
    W_down = model.model.layers[n_layers - 1].mlp.down_proj.weight.detach()  # (D, 4864)
    n_neu = W_down.shape[1]
    W_U_eff = W_U * norm_w.unsqueeze(0)  # (V, D)

    # Chunked matmul over neurons: (V, D) @ (D, chunk) -> (V, chunk)
    chunk = 256
    top1_ids = np.zeros(n_neu, dtype=np.int64)
    top5_ids = np.zeros((n_neu, 5), dtype=np.int64)
    top15_ids = np.zeros((n_neu, 15), dtype=np.int64)
    bot3_ids = np.zeros((n_neu, 3), dtype=np.int64)
    sharp_z = np.zeros(n_neu, dtype=np.float32)

    with torch.no_grad():
        for s in range(0, n_neu, chunk):
            e = min(n_neu, s + chunk)
            S = W_U_eff @ W_down[:, s:e]  # (V, C)
            mu = S.mean(dim=0, keepdim=True)
            sd = S.std(dim=0, keepdim=True).clamp(min=1e-8)
            Z = (S - mu) / sd
            vals, idxs = torch.topk(Z, k=15, dim=0)
            _, bidxs = torch.topk(-Z, k=3, dim=0)
            top1_ids[s:e] = idxs[0].numpy()
            top5_ids[s:e] = idxs[:5].T.numpy()
            top15_ids[s:e] = idxs.T.numpy()
            bot3_ids[s:e] = bidxs.T.numpy()
            sharp_z[s:e] = vals[0].numpy()

    # Decode top tokens and classify all 4,864 neurons!
    cat_counts = {}
    cat_neurons = {"arabic": [], "english": [], "code_sym": [], "punct_sym": [], "digit_math": [], "cjk": []}
    bilingual_ar_en = []
    for j in range(n_neu):
        t5 = [tok.decode([int(i)]) for i in top5_ids[j]]
        c5 = [tok_category(t) for t in t5]
        # Majority category among top-5 (preferring top-1 on tie)
        cat = max(set(c5), key=lambda c: (c5.count(c), c == c5[0]))
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        rec = {
            "neuron": int(j),
            "z": round(float(sharp_z[j]), 2),
            "cat": cat,
            "top1_id": int(top1_ids[j]),
            "top5_ids": [int(i) for i in top5_ids[j]],
            "top5": [clean_tok(t) for t in t5],
            "suppress3": [clean_tok(tok.decode([int(i)])) for i in bot3_ids[j]],
        }
        if cat in cat_neurons:
            cat_neurons[cat].append(rec)

        # Check bilingual Arabic <-> English bridge neurons in Top-15
        if sharp_z[j] >= 5.5:
            t15 = [tok.decode([int(i)]) for i in top15_ids[j]]
            ar_toks = [clean_tok(t) for t in t15 if tok_category(t) == "arabic" and len(t.strip()) >= 2]
            en_toks = [clean_tok(t) for t in t15 if tok_category(t) == "english" and len(t.strip()) >= 3]
            if len(ar_toks) >= 2 and len(en_toks) >= 2:
                bilingual_ar_en.append({
                    "neuron": int(j), "z": round(float(sharp_z[j]), 2),
                    "arabic_toks": ar_toks[:4], "english_toks": en_toks[:4],
                })

    for k in cat_neurons:
        cat_neurons[k].sort(key=lambda r: -r["z"])
    bilingual_ar_en.sort(key=lambda r: -r["z"])

    print(f"  Translated ALL {n_neu:,} Layer-23 neurons in {time.time()-t_s1:.1f}s!", flush=True)
    print(f"  Language/Symbol breakdown: {cat_counts}", flush=True)
    print(f"  Found {len(bilingual_ar_en)} Bilingual Arabic<->English Bridge Neurons (z>=5.5)!", flush=True)
    for cname in ["arabic", "english", "code_sym", "punct_sym", "digit_math"]:
        print(f"  Top {cname:<10} neurons:", flush=True)
        for r in cat_neurons[cname][:3]:
            print(f"    L23N{r['neuron']:04d} (z={r['z']:5.2f}) => BOOST {r['top5']} | SUPP {r['suppress3']}", flush=True)
    if bilingual_ar_en:
        print("  Top Bilingual AR<->EN Bridge Neurons:", flush=True)
        for b in bilingual_ar_en[:4]:
            print(f"    L23N{b['neuron']:04d} (z={b['z']:5.2f}) | AR={b['arabic_toks']} <-> EN={b['english_toks']}", flush=True)

    # =========================================================================
    # 2) PLANTED TUNED LENS TRANSLATOR ACROSS ALL 24 LAYERS (L0..L23)
    # =========================================================================
    print("\n=== STEP 2: PLANTED TUNED LENS TRANSLATOR ACROSS ALL 24 LAYERS ===", flush=True)
    t_s2 = time.time()
    train_prompts = [
        "اللغة العربية هي أكثر اللغات السامية تحدثًا في العالم العربي، وتضم مفردات غنية وقواعد دقيقة.",
        "الرياض هي عاصمة المملكة العربية السعودية وأكبر مدنها وتقع في قلب شبه الجزيرة العربية.",
        "القاهرة هي عاصمة جمهورية مصر العربية وتشتهر بنهر النيل والأهرامات التاريخية.",
        "الفيزياء هي العلم الذي يدرس الطاقة والقوة والمادة وحركتها في الزمان والمكان.",
        "التاريخ الإسلامي شهد نهضة علمية كبرى في الطب والرياضيات والفلك والكيمياء.",
        "الذكاء الاصطناعي يعتمد على الشبكات العصبية العميقة لتعلم الأنماط من البيانات الضخمة.",
        "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity.",
        "Python is a high-level programming language known for readability and clean syntax.",
        "The capital of France is Paris, which is famous for the Eiffel Tower and art museums.",
        "The Solar System consists of the Sun and eight planets orbiting around it in space.",
        "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
        "const scene = new THREE.Scene();\nconst camera = new THREE.PerspectiveCamera(75, 1.5, 0.1, 1000);",
        "import numpy as np\nx = np.linspace(0, 10, 100)\ny = np.sin(x)",
        "In mathematics, a prime number is a natural number greater than 1 with no positive divisors.",
    ]
    val_prompts = [
        "عاصمة المملكة العربية السعودية هي مدينة",
        "عاصمة فرنسا هي مدينة",
        "الماء يتكون من ذرتين من الهيدروجين وذرة واحدة من",
        "The capital of Japan is",
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <=",
        "Water freezes at zero degrees",
    ]

    @torch.no_grad()
    def extract_all_layers(prompts):
        layer_hs = [[] for _ in range(n_layers + 1)]
        final_logits_list = []
        for pr in prompts:
            ids = tok(pr, return_tensors="pt").input_ids
            out = model(ids, output_hidden_states=True)
            for li in range(n_layers + 1):
                layer_hs[li].append(out.hidden_states[li][0])  # (T, D)
            final_logits_list.append(out.logits[0])            # (T, V)
        return [torch.cat(hs, dim=0) for hs in layer_hs], torch.cat(final_logits_list, dim=0)

    tr_hs, _ = extract_all_layers(train_prompts)
    va_hs, va_final_logits = extract_all_layers(val_prompts)
    p_va_final = F.softmax(va_final_logits, dim=-1)
    top1_va_final = va_final_logits.argmax(dim=-1)

    # Fit fast closed-form regularized Residual Tuned Lens W_l (mapping h_l -> h_24 residual!) for ALL 24 layers!
    # h_target = h_final; solve min || (H_l @ A + b) - (H_final - H_l) ||^2 + lam ||A||^2
    H_tr_final = tr_hs[n_layers]  # (N_tr, D)
    N_tr = H_tr_final.shape[0]
    ones_tr = torch.ones((N_tr, 1))
    lam = 50.0  # strong ridge regularization so strictly held-out generalization is clean!

    lens_curve = []
    tuned_params = {}
    with torch.no_grad():
        for li in range(n_layers + 1):
            # Raw Logit Lens
            raw_lg = rms_norm(va_hs[li], norm_w, norm_eps) @ W_U.T
            raw_kl = float(F.kl_div(F.log_softmax(raw_lg, dim=-1), p_va_final, reduction="batchmean"))
            raw_top1 = float((raw_lg.argmax(dim=-1) == top1_va_final).float().mean())
            raw_top5 = float((raw_lg.topk(5, dim=-1).indices == top1_va_final.unsqueeze(-1)).any(dim=-1).float().mean())

            if li < n_layers:
                X = torch.cat([tr_hs[li], ones_tr], dim=1)  # (N_tr, D+1)
                Y = H_tr_final - tr_hs[li]                  # (N_tr, D)
                reg = lam * torch.eye(D + 1)
                reg[-1, -1] = 1e-3  # don't penalize bias heavily
                W_aug = torch.linalg.solve(X.T @ X + reg, X.T @ Y)  # (D+1, D)
                A_l = W_aug[:D, :]
                b_l = W_aug[D, :]
                tuned_params[li] = (A_l, b_l)
                ht_va = va_hs[li] + va_hs[li] @ A_l + b_l
                tuned_lg = rms_norm(ht_va, norm_w, norm_eps) @ W_U.T
                tuned_kl = float(F.kl_div(F.log_softmax(tuned_lg, dim=-1), p_va_final, reduction="batchmean"))
                tuned_top1 = float((tuned_lg.argmax(dim=-1) == top1_va_final).float().mean())
                tuned_top5 = float((tuned_lg.topk(5, dim=-1).indices == top1_va_final.unsqueeze(-1)).any(dim=-1).float().mean())
            else:
                tuned_kl, tuned_top1, tuned_top5 = raw_kl, raw_top1, raw_top5

            lens_curve.append({
                "layer": li,
                "raw_kl": round(raw_kl, 3), "tuned_kl": round(tuned_kl, 3),
                "raw_top1": round(raw_top1, 4), "tuned_top1": round(tuned_top1, 4),
                "raw_top5": round(raw_top5, 4), "tuned_top5": round(tuned_top5, 4),
            })

    mean_raw_kl = float(np.mean([x["raw_kl"] for x in lens_curve[:-1]]))
    mean_tuned_kl = float(np.mean([x["tuned_kl"] for x in lens_curve[:-1]]))
    print(f"  24-Layer Tuned Lens fitted & verified on held-out prompts in {time.time()-t_s2:.1f}s!", flush=True)
    print(f"  Mean KL across Layers 0..23: Raw Logit Lens = {mean_raw_kl:.2f} => Planted Tuned Lens = {mean_tuned_kl:.2f} ({(1 - mean_tuned_kl/mean_raw_kl)*100:.1f}% reduction!)", flush=True)
    for li in [0, 4, 8, 12, 16, 20, 23, 24]:
        x = lens_curve[li]
        print(f"    Layer {li:2d} | Raw KL={x['raw_kl']:5.2f} (Top1={x['raw_top1']*100:4.1f}%) => Tuned KL={x['tuned_kl']:5.2f} (Top1={x['tuned_top1']*100:4.1f}%, Top5={x['tuned_top5']*100:4.1f}%)", flush=True)

    # Trace live Layer-by-Layer "Thought Translation" for Arabic factual prompt!
    trace_prompt = "عاصمة المملكة العربية السعودية هي"
    ids_trc = tok(trace_prompt, return_tensors="pt").input_ids
    thought_trace = []
    with torch.no_grad():
        out_trc = model(ids_trc, output_hidden_states=True)
        for li in [0, 4, 8, 12, 16, 18, 20, 22, 24]:
            h_last = out_trc.hidden_states[li][0, -1:]  # (1, D)
            raw_p = F.softmax(rms_norm(h_last, norm_w, norm_eps) @ W_U.T, dim=-1)[0]
            if li < n_layers:
                A_l, b_l = tuned_params[li]
                ht = h_last + h_last @ A_l + b_l
                tun_p = F.softmax(rms_norm(ht, norm_w, norm_eps) @ W_U.T, dim=-1)[0]
            else:
                tun_p = raw_p
            r_top = int(raw_p.argmax()); t_top = int(tun_p.argmax())
            thought_trace.append({
                "layer": li,
                "raw_word": clean_tok(tok.decode([r_top])), "raw_prob": round(float(raw_p[r_top]), 3),
                "tuned_word": clean_tok(tok.decode([t_top])), "tuned_prob": round(float(tun_p[t_top]), 3),
            })
            print(f"    [Thought L{li:02d}] '{trace_prompt}' -> Raw: '{thought_trace[-1]['raw_word']}' ({raw_p[r_top]*100:4.1f}%) | Tuned Lens: '{thought_trace[-1]['tuned_word']}' ({tun_p[t_top]*100:4.1f}%)", flush=True)

    # =========================================================================
    # 3) CAUSAL FAITHFULNESS PROOF ON LIVE 494M (16 STATICALLY TRANSLATED NEURONS!)
    # =========================================================================
    print("\n=== STEP 3: CAUSAL FAITHFULNESS PROOF ON LIVE 494M (16 NEURONS ACROSS 4 FAMILIES) ===", flush=True)
    probe_prompts = [
        "اليوم في المؤتمر العلمي تحدث الباحث عن",
        "The researcher carefully examined the new",
        "def compute_result(data):\n    value =",
        "في بداية الفقرة كتب المؤلف",
    ]
    probe_ids = [tok(p, return_tensors="pt").input_ids for p in probe_prompts]
    with torch.no_grad():
        base_last_logits = torch.stack([model(ids).logits[0, -1] for ids in probe_ids], dim=0)  # (4, V)

    selected = []
    for cname in ["arabic", "english", "code_sym", "punct_sym"]:
        selected.extend(cat_neurons[cname][:4])

    hit1, hit5, hit10 = [], [], []
    causal_rows = []
    for rec in selected:
        j = rec["neuron"]
        def pre_hook(mod, inp):
            x = inp[0].clone()
            x[:, -1, j] = x[:, -1, j] + 8.0
            return (x,)
        h = model.model.layers[n_layers - 1].mlp.down_proj.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                mod_logits = torch.stack([model(ids).logits[0, -1] for ids in probe_ids], dim=0)
        finally:
            h.remove()
        delta = (mod_logits - base_last_logits).mean(dim=0)  # (V,)
        top10_actual = torch.topk(delta, 10).indices.tolist()
        pred_id = rec["top1_id"]
        h1 = 1.0 if pred_id == top10_actual[0] else 0.0
        h5 = 1.0 if pred_id in top10_actual[:5] else 0.0
        h10 = 1.0 if pred_id in top10_actual[:10] else 0.0
        hit1.append(h1); hit5.append(h5); hit10.append(h10)
        row = {
            "neuron": f"L23N{j:04d}", "cat": rec["cat"],
            "static_pred": rec["top5"][:3],
            "live_actual": [clean_tok(tok.decode([i])) for i in top10_actual[:3]],
            "logit_lift": round(float(delta[pred_id]), 2),
            "hit1": bool(h1), "hit5": bool(h5), "hit10": bool(h10),
        }
        causal_rows.append(row)
        print(f"    {row['neuron']} ({row['cat']:<9}) | Static={row['static_pred']} | Live={row['live_actual']} | Δlogit=+{row['logit_lift']:.2f} | Hit@5={row['hit5']}", flush=True)

    print(f"  494M CAUSAL VERIFICATION (out of {V:,} tokens!): Hit@1={np.mean(hit1)*100:.1f}%, Hit@5={np.mean(hit5)*100:.1f}%, Hit@10={np.mean(hit10)*100:.1f}% (random Hit@5 = {500/V:.4f}%!)", flush=True)

    # Save JSON
    out = {
        "stage": "Stage 2 — 494M Qwen2.5-0.5B Multilingual Weight-to-Word/Symbol Translator",
        "elapsed_sec": round(time.time() - t0, 1),
        "vocab_size": V, "n_neurons_l23": n_neu,
        "category_counts": cat_counts,
        "bilingual_bridge_count": len(bilingual_ar_en),
        "bilingual_bridge_top": bilingual_ar_en[:10],
        "top_by_category": {k: cat_neurons[k][:6] for k in ["arabic", "english", "code_sym", "punct_sym", "digit_math"]},
        "tuned_lens_24layers": lens_curve,
        "mean_raw_kl": round(mean_raw_kl, 3), "mean_tuned_kl": round(mean_tuned_kl, 3),
        "thought_trace_ar": {"prompt": trace_prompt, "steps": thought_trace},
        "causal_verification": {
            "n_tested": len(selected),
            "hit1": round(float(np.mean(hit1)), 4),
            "hit5": round(float(np.mean(hit5)), 4),
            "hit10": round(float(np.mean(hit10)), 4),
            "rows": causal_rows,
        },
    }
    with open(os.path.join(ART_DIR, "stage2_494m_translator.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # =========================================================================
    # FIGURE 2: 3-Panel Publication-Grade Arabic Figure for Stage 2 (494M)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))

    # Panel 1: Raw Logit Lens vs Planted Tuned Lens KL across ALL 24 layers!
    ls = [x["layer"] for x in lens_curve]
    axes[0].plot(ls, [x["raw_kl"] for x in lens_curve], "o--", color="#c0392b", lw=2.0, ms=4.5, label=ar("Logit Lens خام"))
    axes[0].plot(ls, [x["tuned_kl"] for x in lens_curve], "s-", color="#1f4e79", lw=2.5, ms=5.0, label=ar("مترجم Tuned Lens مزروع"))
    axes[0].fill_between(ls, [x["tuned_kl"] for x in lens_curve], [x["raw_kl"] for x in lens_curve], color="#1f4e79", alpha=0.12)
    axes[0].set_xlabel(ar("رقم الطبقة (0 ← 24)"))
    axes[0].set_ylabel(ar("تباعد KL عن القرار النهائي (الأقل أفضل)"))
    axes[0].set_title(ar(f"1) مترجم Tuned Lens عبر 24 طبقة (خفض KL بنسبة {(1-mean_tuned_kl/mean_raw_kl)*100:.0f}%)"))
    axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.25)

    # Panel 2: Language/Symbol Specialization of ALL 4,864 Layer-23 Neurons!
    ckeys = ["english", "code_sym", "punct_sym", "cjk", "arabic", "digit_math"]
    clabs = ["English", ar("برمجة\nورموز"), ar("ترقيم\nوعلامات"), ar("صيني\nCJK"), ar("عربي"), ar("أرقام")]
    cvals = [cat_counts.get(k, 0) for k in ckeys]
    ccols = ["#2e86c1", "#1e8449", "#8e44ad", "#7f8c8d", "#d35400", "#16a085"]
    axes[1].bar(range(len(ckeys)), cvals, color=ccols)
    for i, v in enumerate(cvals):
        axes[1].text(i, v + max(cvals) * 0.02, f"{v}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(range(len(ckeys))); axes[1].set_xticklabels(clabs, fontsize=8.5)
    axes[1].set_ylabel(ar("عدد النيورونات المتخصصة (من 4,864)"))
    axes[1].set_title(ar(f"2) خريطة لغات ورموز الطبقة 23 ({len(bilingual_ar_en)} جسر عربي-إنجليزي)"))
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Live Causal Verification on 494M (Hit@1 / Hit@5 / Hit@10 out of 151,936 tokens!)
    m_lbls = ["Hit@1", "Hit@5", "Hit@10"]
    m_vals = [np.mean(hit1)*100, np.mean(hit5)*100, np.mean(hit10)*100]
    bars = axes[2].bar(range(3), m_vals, width=0.48, color=["#1f4e79", "#1e8449", "#2e86c1"])
    for i, v in enumerate(m_vals):
        axes[2].text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    axes[2].set_xticks(range(3)); axes[2].set_xticklabels(m_lbls, fontsize=10, fontweight="bold")
    axes[2].set_ylim(0, 114); axes[2].set_ylabel(ar("دقة الإثبات السببي الحي (%)"))
    axes[2].set_title(ar("3) التحقق السببي على 494M (من 151,936 رمز؛ عشوائي 0.003%)"))
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(ar("المرحلة 2 — المترجم التحليلي متعدد اللغات للأوزان على Qwen2.5-0.5B (494M معلمة، 24 طبقة)"), fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig02_translator_494m.png"))
    plt.close(fig)
    print(f"\nSTAGE 2 (494M TRANSLATOR) DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
