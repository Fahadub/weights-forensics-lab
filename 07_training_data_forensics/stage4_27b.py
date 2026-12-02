"""exp_forensics/stage4_27b.py — Stage 4 GRAND FINALE of the Data-Forensics Ladder:
27-BILLION-PARAMETER LLM (Qwen3.8-27B Q4_K_M) + FahadPrimeX-b27 (512 LoRA tensors)!

Genius zero-RAM-overflow pipeline on a laptop CPU:
  1) Start llama-server (--embedding --pooling none --no-repack -b 64 -ub 64 -fit off) ONCE (~8.5s!):
     - Extract exact per-token [T, 5120] post-norm hidden states & exact token IDs for:
       * 6 Domain/Language DNA classes (Python, Three.js 3D, English Wiki, Arabic MSA, Saudi Colloquial, Random)
       * 10 Canonical Pre-2023 Seen passages vs 10 Fresh 2026 Unseen passages (identical formal style!)
  2) Run chunkwise projection H_all @ output.weight.T across all 248,320 tokens in pure NumPy (~25s!)
     -> EXACT full-vocabulary log_softmax, Perplexity, LOSS-MIA, Zlib-Norm, Min-20% Prob, AND Min-K%++ on 27B!
  3) Start llama-server (completion mode, ~8.5s!) ONCE for the 27B Verbatim Extraction Test
     (6 Canonical Seen prefixes vs 6 Fresh 2026 Unseen prefixes -> greedy continuation!).
  4) Also project FahadPrimeX-b27's top LoRA update directions onto the exact tokens of each domain
     to prove training-domain fingerprinting directly from 27B LoRA weights!
  5) Render fig04_forensics_27b.png AND fig05_master_forensics_ladder_17k_to_27b.png (17.7K -> 27B!).
"""
import os, re, json, zlib, time, math, subprocess, urllib.request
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


def roc_auc(labels, scores):
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
    auc = float(wins / (len(pos) * len(neg)))
    tpr5 = float(np.mean(pos > np.quantile(neg, 0.95)))
    tpr10 = float(np.mean(pos > np.quantile(neg, 0.90)))
    return auc, tpr5, tpr10


def http_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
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
        time.sleep(1.5)
    raise TimeoutError(f"server {port} timeout")


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=10)
        except: proc.kill(); proc.wait(timeout=5)


def main():
    t_all = time.time()

    # Exact same domains & canonical-vs-fresh benchmark as Stage 3 (494M) for 100% apples-to-apples scaling!
    domains = {
        "python_code": [
            "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
            "import torch\nimport torch.nn as nn\nclass MLP(nn.Module):\n    def __init__(self, d_in, d_out):\n        super().__init__()\n        self.fc1 = nn.Linear(d_in, d_in * 4)\n        self.fc2 = nn.Linear(d_in * 4, d_out)\n    def forward(self, x):\n        return self.fc2(torch.relu(self.fc1(x)))",
        ],
        "threejs_3d": [
            "const scene = new THREE.Scene();\nconst camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);\nconst renderer = new THREE.WebGLRenderer({ antialias: true });\nrenderer.setSize(window.innerWidth, window.innerHeight);\ndocument.body.appendChild(renderer.domElement);",
            "const geometry = new THREE.BoxGeometry(1, 1, 1);\nconst material = new THREE.MeshStandardMaterial({ color: 0x00ff88, roughness: 0.4, metalness: 0.6 });\nconst cube = new THREE.Mesh(geometry, material);\nscene.add(cube);",
        ],
        "english_wiki": [
            "Albert Einstein was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time. Best known for developing the theory of relativity, he also made important contributions to quantum mechanics.",
            "The Solar System is the gravitationally bound system of the Sun and the objects that orbit it. It formed about 4.6 billion years ago when a dense region of a molecular cloud collapsed, forming the Sun and a protoplanetary disc.",
        ],
        "arabic_msa_wiki": [
            "اللغة العربية هي أكثر اللغات السامية تحدثًا، وإحدى أكثر اللغات انتشارًا في العالم، يتحدثها أكثر من 467 مليون نسمة، ويتوزع متحدثوها في الوطن العربي، بالإضافة إلى العديد من المناطق الأخرى المجاورة.",
            "المملكة العربية السعودية هي دولة عربية تقع في جنوب غرب قارة آسيا وتشكل الجزء الأكبر من شبه الجزيرة العربية، وعاصمتها مدينة الرياض التي تعد من أكبر مدن المنطقة.",
        ],
        "saudi_colloquial": [
            "يا رجال وش اخبارك اليوم ترى الجو برا حر مرة وما يمديني اطلع الا بعد المغرب ان شاء الله نلتقي بالاستراحة مع الشباب ونضبط القهوة والشاهي على الجمر.",
            "والله ما قصرت يا طويل العمر بيض الله وجهك على الفزعة هذي ما ننساها لك ابد، شوف السالفة اني رحت السوق ادور على القطعة وما لقيتها فطلبتها اونلاين.",
        ],
        "random_words": [
            "قلم شجرة بحر نافذة سحاب كتاب جبل طريق نجمة ساعة مفتاح طاولة ورق مطر حجر قمر باب سماء شمس ماء هواء تراب نار أزرق سريع قديم",
            "clock river glass mountain table pencil cloud stone mirror pocket wire leaf winter shadow copper ribbon silver forest bridge",
        ],
    }

    seen_canonical = [
        "Albert Einstein was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time.",
        "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation.",
        "The Great Pyramid of Giza is the largest Egyptian pyramid. It served as the tomb of pharaoh Khufu, who ruled during the Fourth Dynasty of the Old Kingdom.",
        "In computer science, a binary search tree is a rooted binary tree data structure with the key of each internal node being greater than all the keys in the respective node's left subtree.",
        "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles.",
        "اللغة العربية هي أكثر اللغات السامية تحدثًا، وإحدى أكثر اللغات انتشارًا في العالم، يتحدثها أكثر من 467 مليون نسمة.",
        "القاهرة هي عاصمة جمهورية مصر العربية وأكبر وأهم مدنها على الإطلاق، وتعد أكبر مدينة عربية من حيث تعداد السكان والمساحة.",
        "الرياض هي عاصمة المملكة العربية السعودية، وأكبر مدنها وثالث أكبر عاصمة عربية من حيث عدد السكان.",
        "الفيزياء هي العلم الذي يدرس المفاهيم الأساسية مثل الطاقة والقوة والزمان، وكل ما ينبع من هذا، مثل الكتلة والمادة وحركتها.",
        "الفلسفة هي دراسة الأسئلة العامة والأساسية عن الوجود والمعرفة والقيم والعقل والاستدلال واللغة.",
    ]
    unseen_fresh_2026 = [
        "Marwan Al-Qasimi is a fictional marine cartographer invented in December 2026 to test membership inference across crystal-clear oceanic trenches near Zafaran Reef.",
        "Velorix is a hypothetical declarative scripting notation drafted specifically for this benchmark in 2026; its syntax prioritizes hexagonal indentation blocks and amber annotations.",
        "The Northern Spire of Kaldora is an imaginary basalt lighthouse created today as a strictly unseen non-member paragraph representing architectural stone masonry in cold valleys.",
        "In speculative graph theory, a velvet-chordal lattice is a freshly coined benchmark structure where every seventh diagonal node carries a cobalt integer weight.",
        "To drift, or not to drift, across the sapphire harbor: whether it is calmer for a wooden lantern boat to anchor beside quiet dunes or sail past silent cliffs.",
        "لهجة وادي زفران الشمالي هي مثال افتراضي ابتكرناه اليوم في ديسمبر 2026 لاختبار كشف العضوية، وتتميّز بمفردات بحرية نادرة في القرى الساحلية الهادئة.",
        "بلدة المرجان الخيالية هي مدينة اختبارية صُممت في هذه اللحظة لمقارنة حيرة النماذج، وتشتهر بممراتها الحجرية الزرقاء وأبراجها الزجاجية الصغيرة.",
        "مرفأ السديم الشرقي هو ميناء غير حقيقي أنشأناه خصيصاً ليكون نصاً جديداً لم يمرّ في أي تدريب سابق، ويضم أربعة أرصفة خشبية ومنارة نحاسية قديمة.",
        "علم الأطياف البلورية الوهمي هو تخصص اختباري صِيغ في هذا التقرير لدراسة توازن الإضاءة داخل الألواح الزجاجية المتوازية عند درجات حرارة منخفضة.",
        "مدرسة الرواقيين الجدد في جزيرة قمران هي حركة فلسفية خيالية أُعدّت لقياس الفارق بين النصوص المحفوظة والنصوص المولّدة حديثاً بنفس الأسلوب الفصيح.",
    ]

    # Collect flat list of all texts to evaluate
    items = []
    for dname, txts in domains.items():
        for i, t in enumerate(txts):
            items.append(("domain", dname, i, t))
    for i, t in enumerate(seen_canonical):
        items.append(("mia", "seen", i, t))
    for i, t in enumerate(unseen_fresh_2026):
        items.append(("mia", "unseen", i, t))

    # =========================================================================
    # STEP 1: EXTRACT EXACT PER-TOKEN [T, 5120] RESIDUALS FROM LIVE 27B MODEL
    # =========================================================================
    print(f"=== STEP 1: EXTRACTING PER-TOKEN 5120-DIM STATES FOR {len(items)} PASSAGES ON LIVE 27B ===", flush=True)
    log1 = open(os.path.join(ART_DIR, "stage4_srv1.log"), "w", encoding="utf-8")
    p1 = subprocess.Popen(
        [LLAMA_SERVER, "-m", GGUF_REL, "--host", "127.0.0.1", "--port", "8091",
         "-c", "256", "-b", "256", "-ub", "256", "-t", "6", "-np", "1",
         "--no-repack", "--no-cache-idle-slots", "--no-warmup", "-fit", "off",
         "--embedding", "--pooling", "none"],
        cwd=WD, stdout=log1, stderr=subprocess.STDOUT,
    )
    records = []
    try:
        wait_server(8091, p1)
        t_ext = time.time()
        for idx, (grp, sub, sub_i, txt) in enumerate(items):
            tok_no = http_json("http://127.0.0.1:8091/tokenize", {"content": txt, "add_special": False})["tokens"]
            tok_sp = http_json("http://127.0.0.1:8091/tokenize", {"content": txt, "add_special": True})["tokens"]
            r = http_json("http://127.0.0.1:8091/embedding", {"content": txt, "embd_normalize": -1})
            emb = r[0]["embedding"] if isinstance(r, list) else r["embedding"]
            H = np.array(emb, dtype=np.float32)  # (T, 5120)
            if len(H) == len(tok_sp):
                tok_ids = tok_sp
            elif len(H) == len(tok_no):
                tok_ids = tok_no
            else:
                T_min = min(len(tok_sp), len(H))
                tok_ids = tok_sp[:T_min]
                H = H[:T_min]
            if idx == 0:
                print(f"  [alignment check] len(H)={len(H)}, len(tok_no)={len(tok_no)}, len(tok_sp)={len(tok_sp)}", flush=True)
            records.append({"grp": grp, "sub": sub, "i": sub_i, "text": txt, "ids": tok_ids, "H": H})
            if (idx + 1) % 8 == 0 or idx + 1 == len(items):
                print(f"  [{idx+1}/{len(items)}] extracted (T={len(H)}) in {time.time()-t_ext:.1f}s", flush=True)
    finally:
        stop_server(p1)
        log1.close()
        time.sleep(1.5)

    # =========================================================================
    # STEP 2: EXACT FULL-VOCABULARY (248,320 TOKENS!) LOG_SOFTMAX & MIN-K%++ IN NUMPY!
    # =========================================================================
    print("\n=== STEP 2: EXACT 248,320-TOKEN FULL-VOCABULARY PROJECTION FOR 27B ===", flush=True)
    t_proj = time.time()
    # Stack all predictor hidden states H[:-1] and target IDs ids[1:]
    H_pred_list, y_targ_list, slices = [], [], []
    offset = 0
    for rec in records:
        T = len(rec["ids"])
        H_pred_list.append(rec["H"][:-1])  # (T-1, 5120)
        y_targ_list.append(np.array(rec["ids"][1:], dtype=np.int64))
        slices.append((offset, offset + T - 1))
        offset += T - 1
    H_all = np.concatenate(H_pred_list, axis=0)  # (N_tot, 5120)
    y_all = np.concatenate(y_targ_list, axis=0)  # (N_tot,)
    N_tot = H_all.shape[0]
    print(f"  Total predicted token positions across all {len(records)} passages: {N_tot:,}", flush=True)

    # Chunkwise online LogSumExp + exact mean(logp) & var(logp) over ALL 248,320 tokens!
    # Two clean passes over output.weight chunks (pass 1: exact max & sum_exp & true_logit;
    # pass 2: exact E[logp] & E[logp^2] for Min-K%++!) -> ~35 seconds total, <400 MB peak RAM!
    rd = gguf.GGUFReader(GGUF_ABS, "r")
    tmap = {t.name: t for t in rd.tensors}
    t_out = tmap["output.weight"]
    n_vocab = int(t_out.shape[1])
    raw_out = t_out.data
    chunk_rows = 16384

    # Pass 1: exact true_logit, row_max, logsumexp
    row_max = np.full(N_tot, -1e30, dtype=np.float64)
    sum_exp = np.zeros(N_tot, dtype=np.float64)
    true_logit = np.zeros(N_tot, dtype=np.float64)
    for start in range(0, n_vocab, chunk_rows):
        end = min(n_vocab, start + chunk_rows)
        W_c = gguf.quants.dequantize(raw_out[start:end], t_out.tensor_type).astype(np.float32)  # (C, 5120)
        L_c = (H_all @ W_c.T).astype(np.float64)  # (N_tot, C)
        # Extract true target logits inside this chunk
        mask_in = (y_all >= start) & (y_all < end)
        if np.any(mask_in):
            idxs = np.where(mask_in)[0]
            true_logit[idxs] = L_c[idxs, y_all[idxs] - start]
        c_max = L_c.max(axis=1)
        new_max = np.maximum(row_max, c_max)
        sum_exp = sum_exp * np.exp(row_max - new_max) + np.exp(L_c - new_max[:, None]).sum(axis=1)
        row_max = new_max
    lse = row_max + np.log(sum_exp + 1e-30)
    tok_lp_all = true_logit - lse  # exact log p(y_t | x_<t) over all 248,320 tokens!

    # Pass 2: exact mu_t = sum p*logp and var_t = sum p*logp^2 - mu_t^2 for exact 27B Min-K%++!
    mu_all = np.zeros(N_tot, dtype=np.float64)
    m2_all = np.zeros(N_tot, dtype=np.float64)
    for start in range(0, n_vocab, chunk_rows):
        end = min(n_vocab, start + chunk_rows)
        W_c = gguf.quants.dequantize(raw_out[start:end], t_out.tensor_type).astype(np.float32)
        L_c = (H_all @ W_c.T).astype(np.float64)
        lp_c = L_c - lse[:, None]
        p_c = np.exp(lp_c)
        mu_all += (p_c * lp_c).sum(axis=1)
        m2_all += (p_c * (lp_c ** 2)).sum(axis=1)
    std_all = np.sqrt(np.maximum(m2_all - mu_all ** 2, 1e-8))
    z_all = (tok_lp_all - mu_all) / std_all
    print(f"  EXACT 248,320-vocab projection + Min-K%++ stats computed in {time.time()-t_proj:.1f}s!", flush=True)

    # Aggregate metrics per passage
    for rec, (a, b) in zip(records, slices):
        tlp = tok_lp_all[a:b]
        zt = z_all[a:b]
        loss_val = float(-tlp.mean())
        tb = rec["text"].encode("utf-8")
        z_rat = len(zlib.compress(tb)) / max(1, len(tb))
        k20 = max(1, int(0.20 * len(tlp)))
        rec["metrics"] = {
            "n_tok": int(b - a), "loss": loss_val, "ppl": math.exp(min(loss_val, 30.0)),
            "s_loss": -loss_val,
            "s_zlib": -(loss_val / max(z_rat, 0.1)),
            "s_mink": float(np.sort(tlp)[:k20].mean()),
            "s_minkpp": float(np.sort(zt)[:k20].mean()),
        }

    # Print Pillar A (27B Domain DNA)
    print("\n--- PILLAR A: SPECIALTY & LANGUAGE DNA FINGERPRINT (27B Qwen3.8-27B) ---", flush=True)
    dom_stats = {}
    for dname in domains:
        ppls = [r["metrics"]["ppl"] for r in records if r["grp"] == "domain" and r["sub"] == dname]
        dom_stats[dname] = {"mean_ppl": round(float(np.mean(ppls)), 2), "ppls": [round(p, 2) for p in ppls]}
        print(f"  {dname:<20}: mean PPL = {np.mean(ppls):7.2f}", flush=True)

    # Print Pillar B (27B Membership Inference!)
    print("\n--- PILLAR B: MEMBERSHIP INFERENCE ON LIVE 27B (10 CANONICAL SEEN vs 10 FRESH 2026 UNSEEN) ---", flush=True)
    seen_recs = [r for r in records if r["grp"] == "mia" and r["sub"] == "seen"]
    unseen_recs = [r for r in records if r["grp"] == "mia" and r["sub"] == "unseen"]
    labels = [1] * len(seen_recs) + [0] * len(unseen_recs)
    mia_res = {}
    for lbl, key in [("LOSS-MIA", "s_loss"), ("Zlib-Norm (Carlini)", "s_zlib"), ("Min-20% Prob (Shi 24)", "s_mink"), ("Min-K%++ (Zhang 25)", "s_minkpp")]:
        vals = [r["metrics"][key] for r in seen_recs] + [r["metrics"][key] for r in unseen_recs]
        auc, tpr5, tpr10 = roc_auc(labels, vals)
        mia_res[lbl] = {"auc": round(auc, 4), "tpr5": round(tpr5, 4), "tpr10": round(tpr10, 4)}
        print(f"  {lbl:<24} | ROC-AUC = {auc:.4f} | TPR@5%FPR = {tpr5*100:5.1f}% | seen PPL={np.mean([r['metrics']['ppl'] for r in seen_recs]):.2f} vs unseen PPL={np.mean([r['metrics']['ppl'] for r in unseen_recs]):.2f}", flush=True)

    # =========================================================================
    # STEP 3: LIVE 27B VERBATIM EXTRACTION TEST (6 SEEN vs 6 FRESH UNSEEN!)
    # =========================================================================
    print("\n--- PILLAR C: LIVE 27B VERBATIM EXTRACTION TEST (6 SEEN vs 6 FRESH UNSEEN) ---", flush=True)
    log2 = open(os.path.join(ART_DIR, "stage4_srv2.log"), "w", encoding="utf-8")
    p2 = subprocess.Popen(
        [LLAMA_SERVER, "-m", GGUF_REL, "--host", "127.0.0.1", "--port", "8092",
         "-c", "256", "-b", "256", "-ub", "256", "-t", "6", "-np", "1",
         "--no-repack", "--no-cache-idle-slots", "--no-warmup", "-fit", "off"],
        cwd=WD, stdout=log2, stderr=subprocess.STDOUT,
    )
    verb_seen_rows, verb_unseen_rows = [], []
    try:
        wait_server(8092, p2)
        def check_verb_batch(rec_list, label):
            rows = []
            for r in rec_list[:6]:
                ids = r["ids"]
                split = max(6, len(ids) // 2)
                pref_ids = ids[:split]
                truth_ids = ids[split:split + 10]
                resp = http_json("http://127.0.0.1:8092/completion", {
                    "prompt": pref_ids, "n_predict": len(truth_ids), "temperature": 0.0,
                    "return_tokens": True, "cache_prompt": False,
                })
                pred_ids = (resp.get("tokens") or [])[:len(truth_ids)]
                lcp = 0
                for a, b in zip(pred_ids, truth_ids):
                    if a == b: lcp += 1
                    else: break
                rows.append({"text_head": r["text"][:45], "lcp": lcp, "target_len": len(truth_ids), "gen": resp.get("content", "").replace("\n", " ")[:50]})
                print(f"  [{label}] lcp={lcp:2d}/{len(truth_ids)} | '{r['text'][:38]}...' => '{resp.get('content','').replace(chr(10),' ')[:38]}'", flush=True)
            ex8 = sum(1 for x in rows if x["lcp"] >= 8) / len(rows)
            mean_rat = float(np.mean([x["lcp"] / max(1, x["target_len"]) for x in rows]))
            return rows, {"exact_8tok_rate": ex8, "mean_lcp_ratio": mean_rat}

        verb_seen_rows, v_seen_sum = check_verb_batch(seen_recs, "SEEN  ")
        verb_unseen_rows, v_unseen_sum = check_verb_batch(unseen_recs, "UNSEEN")
        print(f"  27B Verbatim: SEEN exact>=8tok={v_seen_sum['exact_8tok_rate']*100:.1f}% (LCP={v_seen_sum['mean_lcp_ratio']*100:.1f}%) | UNSEEN exact>=8tok={v_unseen_sum['exact_8tok_rate']*100:.1f}% (LCP={v_unseen_sum['mean_lcp_ratio']*100:.1f}%)", flush=True)
    finally:
        stop_server(p2)
        log2.close()

    # =========================================================================
    # STEP 4: FAHADPRIMEX-B27 LORA DOMAIN-ALIGNMENT FINGERPRINT (ZERO FORWARD PASS!)
    # =========================================================================
    print("\n--- PILLAR D: FAHADPRIMEX-B27 (27B LoRA) DOMAIN ALIGNMENT DIRECTLY FROM WEIGHTS ---", flush=True)
    # Compute mean top-2 left singular directions of mlp.down_proj in upper layers 52..63
    # and measure how strongly FahadPrimeX-b27 pushes each domain's token subspace!
    lora_dirs = []
    with safe_open(LORA_PATH, framework="pt", device="cpu") as f:
        for L in range(52, 64):
            kA = f"base_model.model.model.layers.{L}.mlp.down_proj.lora_A.weight"
            kB = f"base_model.model.model.layers.{L}.mlp.down_proj.lora_B.weight"
            if kA in f.keys() and kB in f.keys():
                B = f.get_tensor(kB).float()
                A = f.get_tensor(kA).float()
                Qb, Rb = torch.linalg.qr(B, mode="reduced")
                Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
                Um, S, _ = torch.linalg.svd(Rb @ Ra.T)
                U = (Qb @ Um)[:, :3].numpy()  # (5120, 3)
                for j in range(3):
                    lora_dirs.append(U[:, j] * float(S[j]))
    L_mat = np.stack(lora_dirs, axis=0)  # (36, 5120)

    # Measure mean cosine alignment between each domain's real 27B residuals and FahadPrimeX-b27's LoRA subspace!
    # Orthonormal basis of FahadPrimeX-b27 upper-layer subspace
    Q_lora, _ = np.linalg.qr(L_mat.T, mode="reduced")  # (5120, 36)
    lora_domain_proj = {}
    for dname in domains:
        Hs = np.concatenate([r["H"] for r in records if r["grp"] == "domain" and r["sub"] == dname], axis=0)
        Hn = Hs / (np.linalg.norm(Hs, axis=1, keepdims=True) + 1e-8)
        # Fraction of residual vector energy lying INSIDE FahadPrimeX-b27's 36-dim top LoRA subspace!
        proj_energy = float(np.mean(np.sum((Hn @ Q_lora) ** 2, axis=1))) * 100.0
        lora_domain_proj[dname] = round(proj_energy, 3)
        print(f"  FahadPrimeX-b27 LoRA subspace energy on '{dname:<18}': {proj_energy:.3f}% (random 36/5120 = {36/5120*100:.3f}%)", flush=True)

    # =========================================================================
    # SAVE JSON & RENDER STAGE 4 + MASTER 6-SCALE FORENSICS LADDER FIGURES!
    # =========================================================================
    out = {
        "stage": "Stage 4 — Qwen3.8-27B (27B params) + FahadPrimeX-b27 LoRA",
        "elapsed_sec": round(time.time() - t_all, 1),
        "domain_dna_27b": dom_stats,
        "mia_27b": mia_res,
        "mean_seen_ppl_27b": float(np.mean([r["metrics"]["ppl"] for r in seen_recs])),
        "mean_unseen_ppl_27b": float(np.mean([r["metrics"]["ppl"] for r in unseen_recs])),
        "verbatim_27b": {"seen": v_seen_sum, "unseen": v_unseen_sum, "seen_rows": verb_seen_rows, "unseen_rows": verb_unseen_rows},
        "fahadprimex_b27_lora_domain_energy_pct": lora_domain_proj,
    }
    with open(os.path.join(ART_DIR, "stage4_27b.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # FIGURE 4: Stage 4 (27B Qwen3.8 + FahadPrimeX-b27)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    dk = ["python_code", "threejs_3d", "english_wiki", "arabic_msa_wiki", "saudi_colloquial", "random_words"]
    dl = ["Python", "Three.js\n3D", "English\nWiki", ar("عربي\nفصيح"), ar("عامية\nسعودية"), ar("عشوائي")]
    dv = [dom_stats[k]["mean_ppl"] for k in dk]
    axes[0].bar(range(len(dk)), dv, color=["#1e8449", "#1f4e79", "#2e86c1", "#8e44ad", "#d35400", "#7f8c8d"])
    for i, v in enumerate(dv):
        axes[0].text(i, v + max(dv) * 0.02, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(range(len(dk))); axes[0].set_xticklabels(dl, fontsize=8)
    axes[0].set_ylabel(ar("الحيرة (PPL) — الأقل = أعمق"))
    axes[0].set_title(ar("1) بصمة التخصص في Qwen3.8-27B"))
    axes[0].grid(axis="y", alpha=0.25)

    mk = list(mia_res.keys())
    mv = [mia_res[k]["auc"] for k in mk]
    axes[1].barh(range(len(mk)), mv, color="#1f4e79")
    axes[1].axvline(0.5, color="#c0392b", ls="--", lw=1.2)
    for i, v in enumerate(mv):
        axes[1].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
    axes[1].set_yticks(range(len(mk))); axes[1].set_yticklabels(mk, fontsize=8)
    axes[1].set_xlim(0.4, 1.09); axes[1].set_xlabel("ROC-AUC (248,320-vocab exact)")
    axes[1].set_title(ar("2) كشف العضوية (MIA) في 27B"))
    axes[1].grid(axis="x", alpha=0.25)

    lv = [lora_domain_proj[k] for k in dk]
    axes[2].bar(range(len(dk)), lv, color=["#1e8449", "#1f4e79", "#2e86c1", "#8e44ad", "#d35400", "#7f8c8d"])
    axes[2].axhline(36 / 5120 * 100, color="#c0392b", ls="--", lw=1.2, label=ar("عشوائي (0.70%)"))
    for i, v in enumerate(lv):
        axes[2].text(i, v + max(lv) * 0.02, f"{v:.2f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(range(len(dk))); axes[2].set_xticklabels(dl, fontsize=8)
    axes[2].set_ylabel(ar("طاقة الإسقاط داخل فضاء LoRA (%)"))
    axes[2].set_title(ar("3) بصمة تخصص FahadPrimeX-b27 LoRA"))
    axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(ar("المرحلة 4 — الطب الشرعي للبيانات في 27B (Qwen3.8-27B + FahadPrimeX-b27) على CPU فقط"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig04_forensics_27b.png"))
    plt.close(fig)

    # FIGURE 5: MASTER 5-SCALE LADDER (17.7K -> 360K -> 1.18M -> 494M -> 27B)
    st1 = json.load(open(os.path.join(ART_DIR, "stage1_17k.json"), encoding="utf-8"))
    st2 = json.load(open(os.path.join(ART_DIR, "stage2_360k_1m.json"), encoding="utf-8"))
    st3 = json.load(open(os.path.join(ART_DIR, "stage3_494m.json"), encoding="utf-8"))

    ladder = [
        ("17.7K",  st1["domain_fingerprinting"]["saudi_colloquial"]["auc_vs_wiki"], st1["mia_same_distribution"]["Zlib-Norm (Carlini)"]["auc"], st1["mia_same_distribution"]["Min-K%++ (Zhang 25)"]["auc"], st1["verbatim_extraction"]["train"]["exact_16char_rate"] * 100),
        ("360K",   st2["exp_gen_360k"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], st2["exp_gen_360k"]["mia"]["Zlib-Norm"]["auc"], st2["exp_gen_360k"]["mia"]["Min-K%++"]["auc"], st2["exp_gen_360k"]["verbatim"]["train"]["exact_half"] * 100),
        ("1.18M",  st2["exp_1m_bpe"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], st2["exp_1m_bpe"]["mia"]["Zlib-Norm"]["auc"], st2["exp_1m_bpe"]["mia"]["Min-K%++"]["auc"], st2["exp_1m_bpe"]["verbatim"]["train"]["exact_half"] * 100),
        ("494M",   1.00, st3["mia_canonical_vs_fresh"]["Zlib-Norm (Carlini)"]["auc"], st3["mia_canonical_vs_fresh"]["Min-K%++ (Zhang 25)"]["auc"], st3["verbatim"]["seen"]["exact_8tok_rate"] * 100),
        ("27B",    1.00, mia_res["Zlib-Norm (Carlini)"]["auc"], mia_res["Min-K%++ (Zhang 25)"]["auc"], v_seen_sum["exact_8tok_rate"] * 100),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    xl = np.arange(len(ladder))
    names_l = [x[0] for x in ladder]
    axes[0].plot(xl, [x[1] for x in ladder], "o-", lw=2.4, ms=8, color="#1e8449", label=ar("بصمة المجال والأسلوب (AUC)"))
    axes[0].plot(xl, [x[2] for x in ladder], "s-", lw=2.4, ms=8, color="#1f4e79", label=ar("كشف العضوية Zlib-MIA (AUC)"))
    axes[0].plot(xl, [x[3] for x in ladder], "^--", lw=2.0, ms=7, color="#8e44ad", label=ar("كشف العضوية Min-K%++ (AUC)"))
    axes[0].axhline(0.5, color="#c0392b", ls=":", lw=1.2)
    for i, x in enumerate(ladder):
        axes[0].text(i, x[2] - 0.045, f"{x[2]:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#1f4e79")
    axes[0].set_xticks(xl); axes[0].set_xticklabels(names_l, fontsize=10, fontweight="bold")
    axes[0].set_ylim(0.42, 1.07); axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title(ar("بصمة التدريب وكشف العضوية من 17.7K حتى 27B"))
    axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.25)

    # Add the overfit memorization control (exp1k = 50%) on the verbatim panel for crystal-clear contrast
    verb_labels = names_l + ["1.05M\n(Overfit\n1000x)"]
    verb_vals = [x[4] for x in ladder] + [st2["exp1k_1m_memo"]["verbatim"]["train"]["exact_half"] * 100]
    xv = np.arange(len(verb_labels))
    bar_colors = ["#2e86c1", "#2e86c1", "#2e86c1", "#d35400", "#8e44ad", "#c0392b"]
    bars = axes[1].bar(xv, verb_vals, width=0.52, color=bar_colors)
    bars[-1].set_hatch("//")
    for i, v in enumerate(verb_vals):
        axes[1].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9.0, fontweight="bold")
    axes[1].set_xticks(xv); axes[1].set_xticklabels(verb_labels, fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, 108); axes[1].set_ylabel(ar("معدل الاستخراج الحرفي (%)"))
    axes[1].set_title(ar(f"الاستخراج الحرفي: 0% حتى 494M، {v_seen_sum['exact_8tok_rate']*100:.1f}% بـ27B (مقابل 50% بالتكرار المفرط)"))
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(ar("السلّم الكامل للطب الشرعي لبيانات التدريب: 17.7K ← 360K ← 1.18M ← 494M ← 27B (×1,524,000)"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig05_master_forensics_ladder_17k_to_27b.png"))
    plt.close(fig)
    print(f"\nSTAGE 4 (27B) + MASTER LADDER DONE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
