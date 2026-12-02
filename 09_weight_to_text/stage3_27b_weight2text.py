"""exp_weight2text/stage3_27b_weight2text.py — Stage 3 (27B Qwen3.8-27B + FahadPrimeX-b27):
Converts raw 27B Layer-63 neuron weights & all 16 FahadPrimeX-b27 LoRA ranks into:
  1) Real raw float weight snapshots + full Arabic & English readable explanations.
  2) LIVE 27B MULTI-TOKEN SENTENCE ROLLOUTS using our zero-cheating 88KB raw-column GGUF probes
     (fires ONLY raw column W_down[:, j] at token 0, then lets live 27B continue fluently into full sentences!).
  3) Renders fig03_w2t_27b_fulltext.png and saves stage3_27b_weight2text.json for the Interactive HTML Atlas!
"""
import os, json, time, subprocess, urllib.request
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

WD           = os.environ.get("QWEN27B_DIR", "./models/qwen38_27b")
LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN", "llama-server")
GGUF_REL     = os.environ.get("QWEN27B_GGUF_NAME", "qwen3.8-27b-Q4_K_M.gguf")
GGUF_ABS     = os.path.join(WD, GGUF_REL)
LORA_PATH    = os.environ.get("LORA_ADAPTER_SAFETENSORS", "./models/lora/adapter_model.safetensors")
TRANS3_DIR   = os.path.join(os.path.dirname(HERE), "08_analytical_weight_translator", "artifacts")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 170,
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
        method="POST" if data else "GET",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(port, proc, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            if http_json(f"http://127.0.0.1:{port}/health", timeout=3).get("status") == "ok":
                print(f"  [server:{port}] READY in {time.time()-t0:.1f}s!", flush=True)
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("server timeout")


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=10)
        except: proc.kill(); proc.wait(timeout=5)


def main():
    t0 = time.time()
    print("=== STAGE 3: 27B & FAHADPRIMEX-B27 WEIGHT-TO-FULL-VISIBLE-TEXT + LIVE ROLLOUTS ===", flush=True)

    st3_trans = json.load(open(os.path.join(TRANS3_DIR, "stage3_27b_translator.json"), encoding="utf-8"))

    # 1) Extract REAL raw float slices directly from blk.63.ffn_down.weight (27B!)
    rd = gguf.GGUFReader(GGUF_ABS, "r")
    tmap = {t.name: t for t in rd.tensors}
    td = tmap["blk.63.ffn_down.weight"]
    W_down = gguf.quants.dequantize(td.data, td.tensor_type).astype(np.float32)  # (5120, 17408)
    print(f"  Dequantized 27B blk.63.ffn_down.weight ({W_down.shape}) in {time.time()-t0:.1f}s", flush=True)

    star_specs = [
        (3499,  "L63N03499", 66.20, "مع / con / кон",      [" con", " مع", "مع", " кон", "con"],       ["Converter", "_connector"],
         "نيورون عالمي للمعية والاقتران في الطبقة 63 (z=66.20): يجمع «مع/معنا» بالعربية مع «con» بالإسبانية والإيطالية و«кон» بالروسية في متجه وزن واحد من 5,120 رقمًا، ويكبح مصطلحات مثل Converter.",
         "Universal 'with' preposition neuron in Layer 63 (z=66.20): binds Arabic 'مع', Spanish/Italian 'con', and Russian 'кон' into a single 5,120-float weight column while suppressing 'Converter'."),
        (8700,  "L63N08700", 55.85, "هناك / there",        [" there", "there", " There", " هناك", " وهناك"], ["它具有", "具有"],
         "نيورون ظرف المكان والوجود العالمي (z=55.85): يربط «هناك/وهناك» بالعربية مع «there/There» بالإنجليزية في عمود وزن واحد داخل الطبقة 63.",
         "Universal existential 'there' neuron (z=55.85): unifies Arabic 'هناك/وهناك' and English 'there/There' in a single Layer-63 weight vector."),
        (5581,  "L63N05581", 47.22, "من / von",            [" من", "من", " مِن", " von", "von"],       ["Converter"],
         "نيورون حرف الجر العالمي للمصدر «من» (z=47.22): يربط «من/مِن/ومن» بالعربية مع «von» بالألمانية مباشرة داخل نفس الأوزان.",
         "Universal source preposition 'from' neuron (z=47.22): links Arabic 'من/مِن' and German 'von' directly in one weight vector."),
        (12881, "L63N12881", 39.88, "ها / she / elle / ella / 她", ["ها", "هَا", " she", " elle", " ella", "她"], ["_caps"],
         "نيورون ضمير المؤنث العابر لـ 5 لغات معًا (z=39.88): يترجم عمود الوزن الواحد إلى «ها» بالعربية، و«she» بالإنجليزية، و«elle» بالفرنسية، و«ella» بالإسبانية، و«她» بالصينية!",
         "Five-language feminine pronoun neuron (z=39.88): one single weight column maps to Arabic 'ها', English 'she', French 'elle', Spanish 'ella', and Chinese '她'."),
        (3890,  "L63N03890", 35.06, "قوس الكود {",         ["{", " {", "{text", "{n", "{id"],          ["({\"", "({\'"],
         "نيورون برمجي خالص لقوس فتح الكتل `{` (z=35.06): يدفع لكتابة `{` و`{text` و`{id` في كود البرمجة ويكبح `({\"` في القطب المعاكس.",
         "Pure programming opening-brace '{' neuron (z=35.06): drives '{', '{text', '{id' in code and suppresses '({\"' on the negative pole."),
        (10922, "L63N10922", 58.24, "nature / natureza",   [" nature", " Nature", "nature", " naturaleza", " natureza"], ["_HINT", "_caps"],
         "نيورون مفهوم «الطبيعة» (z=58.24): يدفع كلمات nature وNature وnatureza بكتلة احتمال حيّة 100.0% ويكبح _HINT و_caps.",
         "Universal 'nature' concept neuron (z=58.24): drives 'nature'/'Nature'/'natureza' with 100.0% live probability mass while suppressing '_HINT'/'_caps'."),
        (10444, "L63N10444", 32.30, "strictly / 严格 / строго", [" strictly", "严格", " строго", " strongly"], [" temporarily", " moderately"],
         "نيورون التشديد والصرامة ثلاثي اللغة (z=32.30): يجمع strictly بالإنجليزية مع 严格 بالصينية وстрого بالروسية ويكبح temporarily وmoderately!",
         "Trilingual strictness neuron (z=32.30): binds English 'strictly', Chinese '严格', and Russian 'строго' while suppressing 'temporarily' and 'moderately'."),
        (11058, "L63N11058", 24.25, "أرقام 0-4",           ["0", "2", "1", "4", "3"],                  ["quential", "Occurred"],
         "نيورون الأرقام الحسابية الصافية (z=24.25): متخصص في توليد الأرقام 0 و1 و2 و3 و4 مباشرة داخل الطبقة 63.",
         "Pure numeric digit neuron (z=24.25): specialized in emitting digits 0, 1, 2, 3, 4 directly in Layer 63."),
    ]

    neurons_27b = []
    for j, nid, zval, title, b_toks, s_toks, ar_txt, en_txt in star_specs:
        col = W_down[:, j]
        neurons_27b.append({
            "id": nid, "neuron": j, "z": zval, "title": title,
            "norm": round(float(np.linalg.norm(col)), 3),
            "min": round(float(col.min()), 4), "max": round(float(col.max()), 4), "std": round(float(col.std()), 4),
            "raw_sample_24": [round(float(x), 4) for x in col[:24].tolist()],
            "boost_toks": b_toks, "suppress_toks": s_toks,
            "full_text_ar": ar_txt, "full_text_en": en_txt,
        })
    del W_down

    # 2) Extract FahadPrimeX-b27 Layer-63 LoRA 16 ranks + raw float samples + full visible text cards!
    with safe_open(LORA_PATH, framework="pt", device="cpu") as f:
        A63 = f.get_tensor("base_model.model.model.layers.63.mlp.down_proj.lora_A.weight").float()
        B63 = f.get_tensor("base_model.model.model.layers.63.mlp.down_proj.lora_B.weight").float()
    Qb, Rb = torch.linalg.qr(B63, mode="reduced")
    Qa, Ra = torch.linalg.qr(A63.T, mode="reduced")
    Um, S63, _ = torch.linalg.svd(Rb @ Ra.T)
    U_lora16 = (Qb @ Um).numpy()  # (5120, 16)

    lora_cards = []
    for rk_info in st3_trans["fahadprimex_l63_16ranks"]:
        r_idx = rk_info["rank"] - 1
        u_vec = U_lora16[:, r_idx]
        b5 = rk_info["boost5"]
        s5 = rk_info["suppress5"]
        ar_card = (
            f"رتبة FahadPrimeX-b27 رقم {rk_info['rank']} (قوة σ={rk_info['sigma']:.2f}، فئة: {rk_info['dominant_cat']}): "
            f"تدفع رموز ({' ، '.join(b5[:4])}) وتكبح ({' ، '.join(s5[:3])}) داخل الطبقة 63 من 27B."
        )
        en_card = (
            f"FahadPrimeX-b27 Rank {rk_info['rank']} (σ={rk_info['sigma']:.2f}, {rk_info['dominant_cat']}): "
            f"promotes {b5[:4]} while suppressing {s5[:3]} in Layer 63 of 27B."
        )
        lora_cards.append({
            "rank": rk_info["rank"], "sigma": rk_info["sigma"], "z": rk_info["z"],
            "category": rk_info["dominant_cat"], "boost5": b5, "suppress5": s5,
            "raw_sample_24": [round(float(x), 4) for x in u_vec[:24].tolist()],
            "full_text_ar": ar_card, "full_text_en": en_card,
        })

    # 3) LIVE 27B MULTI-TOKEN SENTENCE ROLLOUTS FROM ONLY RAW 88KB NEURON WEIGHT COLUMNS!
    print("\n=== STEP 2: LIVE 27B MULTI-TOKEN WEIGHT-TO-SENTENCE ROLLOUTS (4 PROBES, 20 TOKENS EACH!) ===", flush=True)
    probe_specs = [
        ("L63N03499", "ar_con",   os.path.join(TRANS3_DIR, "probe_live_ar_con_N3499.gguf"),   "في الجملة التالية الكلمة هي",              -60.0),
        ("L63N08700", "ar_there", os.path.join(TRANS3_DIR, "probe_live_ar_there_N8700.gguf"), "في الجملة التالية الكلمة هي",              -60.0),
        ("L63N03890", "code_sym", os.path.join(TRANS3_DIR, "probe_live_code_sym_N3890.gguf"), "In the following sentence, the next word is", -60.0),
        ("L63N10922", "english",  os.path.join(TRANS3_DIR, "probe_live_english_N10922.gguf"), "In the following sentence, the next word is", -60.0),
    ]
    log_p = open(os.path.join(ART_DIR, "stage3_27b_rollout.log"), "w", encoding="utf-8")
    cmd = [
        LLAMA_SERVER, "-m", GGUF_REL, "--host", "127.0.0.1", "--port", "8097",
        "-c", "128", "-b", "64", "-ub", "64", "-t", "6", "-np", "1",
        "--no-repack", "--no-cache-idle-slots", "--no-warmup", "-fit", "off",
        "--lora-init-without-apply",
    ]
    for _, _, gp, _, _ in probe_specs:
        cmd.extend(["--lora", gp])

    proc = subprocess.Popen(cmd, cwd=WD, stdout=log_p, stderr=subprocess.STDOUT)
    rollouts_27b = []
    try:
        wait_server(8097, proc)
        def set_only(idx, sc):
            http_json("http://127.0.0.1:8097/lora-adapters",
                      [{"id": i, "scale": float(sc) if i == idx else 0.0} for i in range(len(probe_specs))])
        def gen_20(prompt):
            r = http_json("http://127.0.0.1:8097/completion", {
                "prompt": prompt, "n_predict": 20, "temperature": 0.0, "cache_prompt": False,
            })
            return r.get("content", "").replace("\n", " ").strip()

        set_only(-1, 0.0)
        base_ar_s = gen_20("في الجملة التالية الكلمة هي")
        base_en_s = gen_20("In the following sentence, the next word is")
        print(f"  [BASE AR] 'في الجملة التالية الكلمة هي' => '{base_ar_s}'", flush=True)
        print(f"  [BASE EN] 'In the following sentence, the next word is' => '{base_en_s}'", flush=True)

        for idx, (nid, key, gp, prompt, sc) in enumerate(probe_specs):
            set_only(idx, sc)
            gen_pos = gen_20(prompt)
            set_only(idx, -sc)
            gen_neg = gen_20(prompt)
            row = {
                "id": nid, "key": key, "prompt": prompt,
                "live_sentence_pos_pole": gen_pos,
                "live_sentence_neg_pole": gen_neg,
            }
            rollouts_27b.append(row)
            # Attach live rollout back onto matching neuron card!
            for nc in neurons_27b:
                if nc["id"] == nid:
                    nc["live_27b_sentence_pos"] = gen_pos
                    nc["live_27b_sentence_neg"] = gen_neg
            print(f"  [27B {nid}] +Pole => '{gen_pos}'", flush=True)
            print(f"  [27B {nid}] -Pole => '{gen_neg}'", flush=True)
    finally:
        stop_server(proc)
        log_p.close()

    out = {
        "stage": "Stage 3 — 27B (Qwen3.8-27B + FahadPrimeX-b27) Weight-to-Full-Visible-Text + Live Rollouts",
        "elapsed_sec": round(time.time() - t0, 1),
        "baseline_ar": base_ar_s, "baseline_en": base_en_s,
        "neurons_27b": neurons_27b,
        "fahadprimex_16ranks": lora_cards,
        "live_rollouts_27b": rollouts_27b,
    }
    with open(os.path.join(ART_DIR, "stage3_27b_weight2text.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Render Figure 3: Visual Raw-Floats -> Full Live 27B Sentences Board!
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.5), gridspec_kw={"width_ratios": [1.0, 1.35]})
    # Panel 1: Actual Raw Float Heatmap of our 8 iconic 27B Layer-63 neurons (first 24 dimensions!)
    mat = np.array([n["raw_sample_24"] for n in neurons_27b], dtype=np.float32)  # (8, 24)
    vmax = float(np.percentile(np.abs(mat), 98))
    im = axes[0].imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0].set_yticks(range(len(neurons_27b)))
    axes[0].set_yticklabels([f"{n['id']} (z={n['z']:.0f})" for n in neurons_27b], fontsize=8.8, fontweight="bold")
    axes[0].set_xlabel(ar("أول 24 رقمًا عشريًا خامًا من عمود الوزن (من أصل 5,120)"))
    axes[0].set_title(ar("1) الأرقام الخام الحقيقية داخل blk.63.ffn_down (27B)"))
    plt.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02)

    # Panel 2: Exact Visible Full-Sentence Translation + Live 27B Multi-Token Output!
    axes[1].axis("off")
    axes[1].text(0.01, 0.99, ar("2) تحوّل الأرقام الخام إلى جمل مرئية حيّة على Qwen3.8-27B (قطب + وقطب −):"), fontsize=10.2, fontweight="bold", color="#1f4e79", va="top")
    yc = 0.90
    for r in rollouts_27b:
        box_txt = (
            f"{r['id']}  (+Pole Raw Weight -> Live 27B):\n"
            f"   + \"{r['live_sentence_pos_pole'][:78]}\"\n"
            f"   - \"{r['live_sentence_neg_pole'][:78]}\""
        )
        axes[1].text(0.01, yc, box_txt, fontsize=8.5, family="Consolas", va="top",
                     bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef6fc", edgecolor="#1f4e79", lw=1.2))
        yc -= 0.225

    fig.suptitle(ar("المرحلة 3 — تحويل الأرقام المعلمة في 27B إلى جمل نصية مرئية حيّة (من عمود الوزن الخام وحده!)"), fontsize=12.2, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig03_w2t_27b_fulltext.png"))
    plt.close(fig)
    print(f"STAGE 3 (27B WEIGHT-TO-TEXT) DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
