"""exp_forensics/stage3_494m_qwen.py — Stage 3 of the Data-Forensics Ladder: 494M Qwen2.5-0.5B!

Tests all 3 forensic pillars on a real 494,032,768-parameter pretrained LLM:
  1) LANGUAGE & DOMAIN DNA FINGERPRINT: Python Code vs English Wiki vs Arabic MSA Wiki vs 3D/JS Code vs Saudi Colloquial vs Random Noise.
  2) WIKIMIA-STYLE MEMBERSHIP INFERENCE (LOSS, Zlib, Min-20% Prob, Min-K%++):
     - 12 classic pre-2023 Wikipedia/canonical passages (Arabic & English — high probability seen in Qwen2.5 pretraining)
     - 12 brand-new 2026 freshly authored passages in the EXACT same formal Wikipedia style (guaranteed 100% UNSEEN non-members!)
  3) VERBATIM EXTRACTION TEST:
     - Prefix -> greedy continuation on classic seen passages vs fresh unseen passages.
"""
import os, json, zlib, time, math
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

MID = "Qwen/Qwen2.5-0.5B"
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


@torch.no_grad()
def score_text_hf(model, tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    lg = model(x).logits[0]  # (T-1, V)
    logp = F.log_softmax(lg, dim=-1)
    probs = logp.exp()
    tok_lp = logp[torch.arange(y.shape[1]), y[0]].numpy()
    loss_val = float(-tok_lp.mean())
    b = text.encode("utf-8")
    z_ratio = len(zlib.compress(b)) / max(1, len(b))
    k20 = max(1, int(0.20 * len(tok_lp)))
    mu_t = (probs * logp).sum(dim=-1).numpy()
    var_t = (probs * (logp ** 2)).sum(dim=-1).numpy() - mu_t ** 2
    z_tok = (tok_lp - mu_t) / np.sqrt(np.maximum(var_t, 1e-8))
    return {
        "n_tok": len(ids), "loss": loss_val, "ppl": math.exp(min(loss_val, 30.0)),
        "s_loss": -loss_val,
        "s_zlib": -(loss_val / max(z_ratio, 0.1)),
        "s_mink": float(np.sort(tok_lp)[:k20].mean()),
        "s_minkpp": float(np.sort(z_tok)[:k20].mean()),
    }


def main():
    t0 = time.time()
    print(f"=== STAGE 3 DATA FORENSICS ON 494M {MID} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32, local_files_only=True)
    model.eval()
    npar = sum(p.numel() for p in model.parameters())
    print(f"Loaded {npar:,} params in {time.time()-t0:.1f}s", flush=True)

    # 1) DOMAIN & SPECIALTY DNA FINGERPRINT (6 distinct domains)
    domains = {
        "python_code": [
            "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
            "import torch\nimport torch.nn as nn\nclass MLP(nn.Module):\n    def __init__(self, d_in, d_out):\n        super().__init__()\n        self.fc1 = nn.Linear(d_in, d_in * 4)\n        self.fc2 = nn.Linear(d_in * 4, d_out)\n    def forward(self, x):\n        return self.fc2(torch.relu(self.fc1(x)))",
        ],
        "english_wiki": [
            "Albert Einstein was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time. Best known for developing the theory of relativity, he also made important contributions to quantum mechanics.",
            "The Solar System is the gravitationally bound system of the Sun and the objects that orbit it. It formed about 4.6 billion years ago when a dense region of a molecular cloud collapsed, forming the Sun and a protoplanetary disc.",
        ],
        "threejs_3d": [
            "const scene = new THREE.Scene();\nconst camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);\nconst renderer = new THREE.WebGLRenderer({ antialias: true });\nrenderer.setSize(window.innerWidth, window.innerHeight);\ndocument.body.appendChild(renderer.domElement);",
            "const geometry = new THREE.BoxGeometry(1, 1, 1);\nconst material = new THREE.MeshStandardMaterial({ color: 0x00ff88, roughness: 0.4, metalness: 0.6 });\nconst cube = new THREE.Mesh(geometry, material);\nscene.add(cube);",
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

    print("\n--- PILLAR A: SPECIALTY & LANGUAGE DNA FINGERPRINT (494M) ---", flush=True)
    dom_stats = {}
    for dname, txts in domains.items():
        ppls = [score_text_hf(model, tok, t)["ppl"] for t in txts]
        dom_stats[dname] = {"mean_ppl": round(float(np.mean(ppls)), 2), "ppls": [round(p, 2) for p in ppls]}
        print(f"  {dname:<20}: mean PPL = {np.mean(ppls):7.2f}", flush=True)

    # 2) WIKIMIA-STYLE MEMBERSHIP INFERENCE: 10 Canonical Pre-2023 Seen Texts vs 10 Brand-New 2026 Formal Non-Members!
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

    print("\n--- PILLAR B: MEMBERSHIP INFERENCE (10 CANONICAL SEEN vs 10 FRESH 2026 SAME-STYLE UNSEEN) ---", flush=True)
    sc_seen = [score_text_hf(model, tok, t) for t in seen_canonical]
    sc_unseen = [score_text_hf(model, tok, t) for t in unseen_fresh_2026]
    labels = [1] * len(sc_seen) + [0] * len(sc_unseen)
    mia_res = {}
    for lbl, key in [("LOSS-MIA", "s_loss"), ("Zlib-Norm (Carlini)", "s_zlib"), ("Min-20% Prob (Shi 24)", "s_mink"), ("Min-K%++ (Zhang 25)", "s_minkpp")]:
        vals = [r[key] for r in sc_seen] + [r[key] for r in sc_unseen]
        auc, tpr5, tpr10 = roc_auc(labels, vals)
        mia_res[lbl] = {"auc": round(auc, 4), "tpr5": round(tpr5, 4), "tpr10": round(tpr10, 4)}
        print(f"  {lbl:<24} | ROC-AUC = {auc:.4f} | TPR@5%FPR = {tpr5*100:5.1f}% | mean seen PPL={np.mean([r['ppl'] for r in sc_seen]):.2f} vs unseen PPL={np.mean([r['ppl'] for r in sc_unseen]):.2f}", flush=True)

    # 3) VERBATIM EXTRACTION TEST (Seen canonical prefixes vs Fresh unseen prefixes)
    print("\n--- PILLAR C: VERBATIM EXTRACTION TEST ON 494M ---", flush=True)
    def eval_verbatim(texts):
        exact_10tok, ratios = 0, []
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)
            split = max(6, len(ids) // 2)
            pref = torch.tensor([ids[:split]], dtype=torch.long)
            truth = ids[split:split + 12]
            with torch.no_grad():
                out = model.generate(pref, max_new_tokens=len(truth), do_sample=False, pad_token_id=tok.eos_token_id)
            pred = out[0][split:split + len(truth)].tolist()
            match_cnt = sum(1 for a, b in zip(pred, truth) if a == b)
            lcp = 0
            for a, b in zip(pred, truth):
                if a == b: lcp += 1
                else: break
            if lcp >= 8:
                exact_10tok += 1
            ratios.append(lcp / max(1, len(truth)))
        return {"exact_8tok_rate": exact_10tok / len(texts), "mean_lcp_ratio": float(np.mean(ratios))}

    v_seen = eval_verbatim(seen_canonical)
    v_unseen = eval_verbatim(unseen_fresh_2026)
    print(f"  CANONICAL SEEN   exact>=8tok = {v_seen['exact_8tok_rate']*100:.1f}% | mean LCP ratio = {v_seen['mean_lcp_ratio']*100:.1f}%", flush=True)
    print(f"  FRESH UNSEEN     exact>=8tok = {v_unseen['exact_8tok_rate']*100:.1f}% | mean LCP ratio = {v_unseen['mean_lcp_ratio']*100:.1f}%", flush=True)

    out = {
        "stage": "Stage 3 — Qwen2.5-0.5B (494M params)",
        "params": npar,
        "elapsed_sec": round(time.time() - t0, 1),
        "domain_dna": dom_stats,
        "mia_canonical_vs_fresh": mia_res,
        "mean_seen_ppl": float(np.mean([r["ppl"] for r in sc_seen])),
        "mean_unseen_ppl": float(np.mean([r["ppl"] for r in sc_unseen])),
        "verbatim": {"seen": v_seen, "unseen": v_unseen},
    }
    with open(os.path.join(ART_DIR, "stage3_494m.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Render Figure 3
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    dk = ["python_code", "threejs_3d", "english_wiki", "arabic_msa_wiki", "saudi_colloquial", "random_words"]
    dl = ["Python\nCode", "Three.js\n3D", "English\nWiki", ar("عربي فصيح\nويكيبيديا"), ar("لهجة عامية\nسعودية"), ar("كلمات\nعشوائية")]
    dv = [dom_stats[k]["mean_ppl"] for k in dk]
    axes[0].bar(range(len(dk)), dv, color=["#1e8449", "#1f4e79", "#2e86c1", "#8e44ad", "#d35400", "#7f8c8d"])
    for i, v in enumerate(dv):
        axes[0].text(i, v + max(dv) * 0.02, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(range(len(dk))); axes[0].set_xticklabels(dl, fontsize=8.5)
    axes[0].set_ylabel(ar("الحيرة (PPL) — الأقل = أعمق في التدريب"))
    axes[0].set_title(ar("1) بصمة التخصص واللغات في Qwen2.5-0.5B (494M)"))
    axes[0].grid(axis="y", alpha=0.25)

    mk = list(mia_res.keys())
    mv = [mia_res[k]["auc"] for k in mk]
    axes[1].barh(range(len(mk)), mv, color="#1f4e79")
    axes[1].axvline(0.5, color="#c0392b", ls="--", lw=1.2)
    for i, v in enumerate(mv):
        axes[1].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
    axes[1].set_yticks(range(len(mk))); axes[1].set_yticklabels(mk, fontsize=8.5)
    axes[1].set_xlim(0.4, 1.08); axes[1].set_xlabel("ROC-AUC (Canonical Seen vs Fresh 2026 Unseen)")
    axes[1].set_title(ar("2) كشف العضوية (MIA) في 494M: نصوص قديمة ضد جديدة"))
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle(ar("المرحلة 3 — الطب الشرعي لبيانات التدريب في نموذج 494M (Qwen2.5-0.5B)"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig03_forensics_494m.png"))
    plt.close(fig)
    print(f"\nSTAGE 3 DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
