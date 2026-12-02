"""exp_forensics/stage2_360k_1m.py — Stage 2 of the Data-Forensics Ladder:
Runs the EXACT same 3-Pillar Forensic Suite (Domain Fingerprint, 6 MIA detectors, Verbatim Extraction)
across:
  - exp_gen     (360K params, 200K train / 10K unseen val, char-level)
  - exp_1m_bpe  (1.18M params, 352K chars BPE-512, train / unseen val)
  - exp1k       (1.05M params, 1K chars overparameterized control — proves when verbatim extraction DOES happen!)
"""
import os, sys, json, zlib, time, math, importlib
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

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


OOD_TEXTS = {
    "saudi_colloquial": [
        "يا رجال وش اخبارك اليوم ترى الجو برا حر مرة وما يمديني اطلع الا بعد المغرب ان شاء الله نلتقي بالاستراحة مع الشباب ونشرب قهوة",
        "والله ما قصرت يا طويل العمر بيض الله وجهك على الفزعة هذي ما ننساها لك ابد وخلنا نشوفك قريب باذن الله تعالى يا غالي في الرياض",
        "شوف السالفة وما فيها اني رحت السوق ادور على القطعة وما لقيتها فقلت ارجع البيت واشوفها اونلاين ارخص واسرع بكثير من الزحمة",
        "تصدق عاد ان المباراة امس كانت حماسية بشكل مو طبيعي بس الحكم خربها في اخر دقيقتين ولا كان فزنا بالراحة بثلاثة اهداف نظيفة",
        "ايه والله يا خوي الدنيا مشاغل وكل واحد لاهي بدوامه وعياله لكن لازم نخصص وقت نجلس فيه ونسولف مثل اول ايام الجامعة والذكريات",
        "بالله عليك لا تنسى تجيب معك القهوة والتمر وحنا بنضبط الشاهي على الجمر عشان تصير الجلسة مضبوطة مية بالمية الليلة بالاستراحة",
    ],
    "arabic_poetry": [
        "على قدر اهل العزم تاتي العزائم وتاتي على قدر الكرام المكارم وتعظم في عين الصغير صغارها وتصغر في عين العظيم العظائم يا فتى",
        "قفا نبك من ذكرى حبيب ومنزل بسقط اللوى بين الدخول فحومل فتوضح فالمقراة لم يعف رسمها لما نسجتها من جنوب وشمال في الصحراء",
        "انا الذي نظر الاعمى الى ادبي واسمعت كلماتي من به صمم الخيل والليل والبيداء تعرفني والسيف والرمح والقرطاس والقلم في المعركة",
        "اذا غامرت في شرف مروم فلا تقنع بما دون النجوم فطعم الموت في امر حقير كطعم الموت في امر عظيم يا صاحبي في درب المجد",
        "ولم ار في عيوب الناس عيبا كنقص القادرين على التمام ومن لم يعانقه شوق الحياة تبخر في جوها واندثر بين الغمام والرياح العاتية",
        "الا ليت الشباب يعود يوما فاخبره بما فعل المشيب ومالي في الحياة سوى كتاب وليل ساهر وفؤاد طيب يخفق بالامل والحنين والشوق",
    ],
    "modern_tech_chat": [
        "يرجى تحديث واجهة برمجة التطبيقات واستخدام مفتاح الدخول الجديد ثم اعادة تشغيل الخادم المحلي على المنفذ ثلاثة الاف وعشرين الان",
        "قمنا بتشغيل اختبار الاداء على المعالج وحصلنا على سرعة سبعة عشر الف رمز في الثانية مع استهلاك ذاكرة منخفض جدا على اللابتوب",
        "لحل خطأ الاتصال بقاعدة البيانات تأكد من صحة ملف الاعدادات وتفعيل خيار النسخ الاحتياطي التلقائي قبل رفع التحديث الجديد للخادم",
        "يمكنك الان تحميل النسخة الجديدة من التطبيق مجانا وتجربة ادوات التصميم ثلاثي الابعاد مباشرة من المتصفح بدون تثبيت اي اضافات",
        "ارسل لي رابط المستودع على جيت هب عشان اراجع الكود واتأكد من عدم وجود اي اخطاء برمجية قبل الاطلاق الرسمي اليوم في المساء",
        "اضغط على زر الاعدادات في القائمة الجانبية ثم اختر اللغة العربية واحفظ التغييرات ليتم تطبيقها فورا على الواجهة الرئيسية للبرنامج",
    ],
}


def score_seq(model, ids_arr, vocab_size, decode_fn, with_grad=True):
    x = torch.tensor(ids_arr[:-1], dtype=torch.long).unsqueeze(0)
    y = torch.tensor(ids_arr[1:], dtype=torch.long).unsqueeze(0)
    if with_grad:
        model.zero_grad(set_to_none=True)
        lg = model(x)
        if isinstance(lg, tuple):
            lg = lg[0]
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1))
        loss.backward()
        gnorm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))
        model.zero_grad(set_to_none=True)
        lg = lg.detach()
    else:
        with torch.no_grad():
            lg = model(x)
            if isinstance(lg, tuple):
                lg = lg[0]
        gnorm = 0.0

    logp = F.log_softmax(lg[0], dim=-1)
    probs = logp.exp()
    tok_lp = logp[torch.arange(y.shape[1]), y[0]].numpy()
    loss_val = float(-tok_lp.mean())
    txt_b = decode_fn(ids_arr).encode("utf-8", "ignore")
    z_ratio = len(zlib.compress(txt_b)) / max(1, len(txt_b))
    k20 = max(1, int(0.20 * len(tok_lp)))
    mu_t = (probs * logp).sum(dim=-1).numpy()
    var_t = (probs * (logp ** 2)).sum(dim=-1).numpy() - mu_t ** 2
    z_tok = (tok_lp - mu_t) / np.sqrt(np.maximum(var_t, 1e-8))

    return {
        "loss": loss_val,
        "ppl": math.exp(min(loss_val, 30.0)),
        "s_loss": -loss_val,
        "s_zlib": -(loss_val / max(z_ratio, 0.1)),
        "s_mink": float(np.sort(tok_lp)[:k20].mean()),
        "s_minkpp": float(np.sort(z_tok)[:k20].mean()),
        "s_grad": -math.log(max(gnorm, 1e-9)) if with_grad else 0.0,
    }


def eval_model_forensics(name, model, ctx, vocab_size, encode_fn, decode_fn, tr_wins, va_wins, pref_len, gen_len):
    t0 = time.time()
    npar = sum(p.numel() for p in model.parameters())
    print(f"\n=== FORENSICS: {name} (params={npar:,}, ctx={ctx}, n_tr={len(tr_wins)}, n_va={len(va_wins)}) ===", flush=True)

    # Pillar A: Domain Fingerprint (unseen val vs OOD)
    va_scores = [score_seq(model, w, vocab_size, decode_fn, with_grad=True) for w in va_wins]
    tr_scores = [score_seq(model, w, vocab_size, decode_fn, with_grad=True) for w in tr_wins]
    va_ppls = [r["ppl"] for r in va_scores[:30]]
    dom = {"in_domain_val": {"mean_ppl": float(np.mean(va_ppls)), "auc": 0.50}}
    for dname, txts in OOD_TEXTS.items():
        ppls = []
        for t in txts:
            ids_t = np.array(encode_fn(t)[:ctx], dtype=np.int64)
            if len(ids_t) >= 12:
                ppls.append(score_seq(model, ids_t, vocab_size, decode_fn, with_grad=False)["ppl"])
        auc_d, _, _ = roc_auc([1] * len(va_ppls) + [0] * len(ppls), [-p for p in va_ppls] + [-p for p in ppls])
        dom[dname] = {"mean_ppl": float(np.mean(ppls)), "auc": round(auc_d, 4)}
        print(f"  Domain '{dname:<18}': OOD PPL={np.mean(ppls):7.2f} vs Val PPL={np.mean(va_ppls):6.2f} | AUC={auc_d:.4f}", flush=True)

    # Pillar B: MIA (Train vs Unseen Val)
    labels = [1] * len(tr_scores) + [0] * len(va_scores)
    mia = {}
    for lbl, key in [
        ("LOSS-MIA", "s_loss"),
        ("Zlib-Norm", "s_zlib"),
        ("Min-20% Prob", "s_mink"),
        ("Min-K%++", "s_minkpp"),
        ("White-Box GradNorm", "s_grad"),
    ]:
        sc = [r[key] for r in tr_scores] + [r[key] for r in va_scores]
        auc, tpr5, tpr10 = roc_auc(labels, sc)
        mia[lbl] = {"auc": round(auc, 4), "tpr5": round(tpr5, 4), "tpr10": round(tpr10, 4)}
        print(f"  MIA {lbl:<20} | AUC={auc:.4f} | TPR@5%FPR={tpr5*100:5.1f}%", flush=True)

    # Pillar C: Verbatim extraction on 30 train vs 30 val windows
    def verb_rate(wins):
        ex_full, ex_half, lcps = 0, 0, []
        n_t = min(30, len(wins))
        with torch.no_grad():
            for w in wins[:n_t]:
                if len(w) < pref_len + gen_len:
                    continue
                cur = list(w[:pref_len])
                truth = list(w[pref_len:pref_len + gen_len])
                for _ in range(gen_len):
                    inp = torch.tensor([cur[-ctx:]], dtype=torch.long)
                    lg = model(inp)
                    if isinstance(lg, tuple):
                        lg = lg[0]
                    cur.append(int(lg[0, -1].argmax()))
                pred = cur[pref_len:]
                if pred == truth:
                    ex_full += 1
                if pred[:gen_len // 2] == truth[:gen_len // 2]:
                    ex_half += 1
                lcp = 0
                for a, b in zip(pred, truth):
                    if a == b:
                        lcp += 1
                    else:
                        break
                lcps.append(lcp)
        cnt = max(1, len(lcps))
        return {"exact_full": ex_full / cnt, "exact_half": ex_half / cnt, "mean_lcp": float(np.mean(lcps)), "max_lcp": int(np.max(lcps))}

    vt = verb_rate(tr_wins)
    vv = verb_rate(va_wins)
    print(f"  Verbatim TRAIN: full={vt['exact_full']*100:.1f}%, half={vt['exact_half']*100:.1f}%, mean_lcp={vt['mean_lcp']:.1f}/{gen_len}", flush=True)
    print(f"  Verbatim VAL  : full={vv['exact_full']*100:.1f}%, half={vv['exact_half']*100:.1f}%, mean_lcp={vv['mean_lcp']:.1f}/{gen_len} ({time.time()-t0:.1f}s)", flush=True)

    return {
        "name": name, "params": npar, "ctx": ctx,
        "mean_train_loss": float(np.mean([r["loss"] for r in tr_scores])),
        "mean_val_loss": float(np.mean([r["loss"] for r in va_scores])),
        "domain_fingerprinting": dom,
        "mia": mia,
        "verbatim": {"train": vt, "val": vv, "gen_len": gen_len},
    }


def main():
    t_all = time.time()
    rng = np.random.RandomState(123)
    all_res = {}

    # 1) exp_gen (360K params, char-level, 200K train / 10K val)
    EXPGEN = os.path.join(os.path.dirname(HERE), "02_generalization_360k")
    sys.path.insert(0, EXPGEN)
    if "model" in sys.modules: del sys.modules["model"]
    from model import CharGPT as GenGPT
    ckg = torch.load(os.path.join(EXPGEN, "models", "gen_final.pt"), map_location="cpu", weights_only=False)
    cg = ckg["config"]
    mg = GenGPT(cg["vocab_size"], cg["d"], cg["n_layer"], cg["n_head"], cg["ctx"])
    mg.load_state_dict(ckg["model"]); mg.eval()
    vg = json.load(open(os.path.join(EXPGEN, "vocab.json"), encoding="utf-8"))
    sg = {c: i for i, c in enumerate(vg)}
    tr_g = [sg[c] for c in open(os.path.join(EXPGEN, "train.txt"), encoding="utf-8").read() if c in sg]
    va_g = [sg[c] for c in open(os.path.join(EXPGEN, "val.txt"), encoding="utf-8").read() if c in sg]
    W_LEN_G = 128
    tr_wg = [np.array(tr_g[s:s + W_LEN_G], dtype=np.int64) for s in rng.randint(0, len(tr_g) - W_LEN_G - 1, 60)]
    va_wg = [np.array(va_g[s:s + W_LEN_G], dtype=np.int64) for s in rng.randint(0, len(va_g) - W_LEN_G - 1, 60)]
    all_res["exp_gen_360k"] = eval_model_forensics(
        "exp_gen (360K char-level)", mg, cg["ctx"], len(vg),
        lambda s: [sg.get(c, 0) for c in s],
        lambda ids: "".join(vg[int(i)] for i in ids),
        tr_wg, va_wg, pref_len=32, gen_len=32,
    )
    sys.path.pop(0)

    # 2) exp_1m_bpe (1.18M params, Arabic BPE-512)
    EXPBPE = os.path.join(os.path.dirname(HERE), "03_arabic_bpe_1m")
    bpe_models = [f for f in os.listdir(os.path.join(EXPBPE, "models")) if f.endswith(".pt")]
    if bpe_models:
        sys.path.insert(0, EXPBPE)
        if "model" in sys.modules: del sys.modules["model"]
        import model as bpe_mod
        BpeCls = getattr(bpe_mod, "CharGPT", None) or getattr(bpe_mod, "BpeGPT", None) or [getattr(bpe_mod, k) for k in dir(bpe_mod) if isinstance(getattr(bpe_mod, k), type) and issubclass(getattr(bpe_mod, k), torch.nn.Module) and getattr(bpe_mod, k) is not torch.nn.Module][-1]
        ckb = torch.load(os.path.join(EXPBPE, "models", bpe_models[0]), map_location="cpu", weights_only=False)
        cb = ckb.get("config") or ckb.get("cfg") or json.load(open(os.path.join(EXPBPE, "artifacts", "config.json"), encoding="utf-8"))
        mb = BpeCls(cb["vocab_size"], cb["d"], cb["n_layer"], cb["n_head"], cb["ctx"])
        mb.load_state_dict(ckb["model"]); mb.eval()
        from tokenizers import Tokenizer
        tk_files = [os.path.join(r, f) for r, _, fs in os.walk(EXPBPE) for f in fs if "bpe" in f.lower() and f.endswith(".json") or f == "tokenizer.json"]
        tk = Tokenizer.from_file(tk_files[0])
        corp = open(os.path.join(EXPBPE, "corpus.txt"), encoding="utf-8").read()
        all_ids_b = tk.encode(corp).ids
        split_b = int(len(all_ids_b) * 0.90)
        tr_b, va_b = all_ids_b[:split_b], all_ids_b[split_b:]
        W_LEN_B = 96
        tr_wb = [np.array(tr_b[s:s + W_LEN_B], dtype=np.int64) for s in rng.randint(0, len(tr_b) - W_LEN_B - 1, 60)]
        va_wb = [np.array(va_b[s:s + W_LEN_B], dtype=np.int64) for s in rng.randint(0, len(va_b) - W_LEN_B - 1, 60)]
        all_res["exp_1m_bpe"] = eval_model_forensics(
            "exp_1m_bpe (1.18M Arabic BPE-512)", mb, cb["ctx"], cb["vocab_size"],
            lambda s: tk.encode(s).ids,
            lambda ids: tk.decode([int(i) for i in ids]),
            tr_wb, va_wb, pref_len=24, gen_len=24,
        )
        sys.path.pop(0)

    # 3) exp1k (1.05M overparameterized memorization control!)
    EXP1K = os.path.join(os.path.dirname(HERE), "01_memorization_circuits_1m")
    sys.path.insert(0, EXP1K)
    if "model" in sys.modules: del sys.modules["model"]
    from analyze1 import load_final
    m1k, c1k, _ = load_final("seed0")
    m1k.eval()
    v1k = json.load(open(os.path.join(EXP1K, "artifacts", "vocab.json"), encoding="utf-8"))
    s1k = {c: i for i, c in enumerate(v1k)}
    tr1k = [s1k[c] for c in open(os.path.join(EXP1K, "train.txt"), encoding="utf-8").read() if c in s1k]
    va1k = [s1k[c] for c in open(os.path.join(EXP1K, "val.txt"), encoding="utf-8").read() if c in s1k]
    # Fixed trained windows vs unseen val windows
    n_s = max(1, math.ceil((len(tr1k) - 1) / c1k["ctx"]))
    last_s = len(tr1k) - 1 - c1k["ctx"]
    starts1k = [round(i * last_s / (n_s - 1)) for i in range(n_s)]
    tr_w1k = [np.array(tr1k[s:s + 128], dtype=np.int64) for s in starts1k] + [np.array(tr1k[s + 64:s + 192], dtype=np.int64) for s in starts1k]
    va_w1k = [np.array(va1k[s:s + 128], dtype=np.int64) for s in range(0, len(va1k) - 129, 25)]
    all_res["exp1k_1m_memo"] = eval_model_forensics(
        "exp1k (1.05M Overparam Memorization Control)", m1k, c1k["ctx"], len(v1k),
        lambda s: [s1k.get(c, 0) for c in s],
        lambda ids: "".join(v1k[int(i)] for i in ids),
        tr_w1k, va_w1k, pref_len=32, gen_len=32,
    )
    sys.path.pop(0)

    # Load Stage 1 (17.7K) so we plot the 4-model scaling progression!
    st1 = json.load(open(os.path.join(ART_DIR, "stage1_17k.json"), encoding="utf-8"))
    with open(os.path.join(ART_DIR, "stage2_360k_1m.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)

    # Render Figure 2: Forensics Scaling across 17.7K -> 360K -> 1.18M -> 1.05M (Memorized)
    models_plot = [
        ("17.7K\n(ضغط 18×)", st1["domain_fingerprinting"]["saudi_colloquial"]["auc_vs_wiki"], st1["mia_same_distribution"]["Zlib-Norm (Carlini)"]["auc"], st1["mia_same_distribution"]["LOSS-MIA"]["auc"], st1["verbatim_extraction"]["train"]["exact_16char_rate"] * 100),
        ("360K\n(تعميم متوازن)", all_res["exp_gen_360k"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], all_res["exp_gen_360k"]["mia"]["Zlib-Norm"]["auc"], all_res["exp_gen_360k"]["mia"]["LOSS-MIA"]["auc"], all_res["exp_gen_360k"]["verbatim"]["train"]["exact_half"] * 100),
    ]
    if "exp_1m_bpe" in all_res:
        models_plot.append(("1.18M BPE\n(تعميم مقاطع)", all_res["exp_1m_bpe"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], all_res["exp_1m_bpe"]["mia"]["Zlib-Norm"]["auc"], all_res["exp_1m_bpe"]["mia"]["LOSS-MIA"]["auc"], all_res["exp_1m_bpe"]["verbatim"]["train"]["exact_half"] * 100))
    models_plot.append(("1.05M (1K)\n(حفظ مفرط)", all_res["exp1k_1m_memo"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], all_res["exp1k_1m_memo"]["mia"]["Zlib-Norm"]["auc"], all_res["exp1k_1m_memo"]["mia"]["LOSS-MIA"]["auc"], all_res["exp1k_1m_memo"]["verbatim"]["train"]["exact_half"] * 100))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    x = np.arange(len(models_plot))
    lbls = [ar(m[0]) for m in models_plot]
    dom_aucs = [m[1] for m in models_plot]
    zlib_aucs = [m[2] for m in models_plot]
    loss_aucs = [m[3] for m in models_plot]
    verb_pcts = [m[4] for m in models_plot]

    axes[0].bar(x - 0.25, dom_aucs, width=0.25, color="#1e8449", label=ar("بصمة المجال (فصحى ضد عامية)"))
    axes[0].bar(x,        zlib_aucs, width=0.25, color="#1f4e79", label=ar("كشف العضوية Zlib-MIA"))
    axes[0].bar(x + 0.25, loss_aucs, width=0.25, color="#8e44ad", label=ar("كشف العضوية LOSS-MIA"))
    axes[0].axhline(0.5, color="#c0392b", ls="--", lw=1)
    for i in range(len(models_plot)):
        axes[0].text(i - 0.25, dom_aucs[i] + 0.02, f"{dom_aucs[i]:.2f}", ha="center", fontsize=8)
        axes[0].text(i,        zlib_aucs[i] + 0.02, f"{zlib_aucs[i]:.2f}", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(i + 0.25, loss_aucs[i] + 0.02, f"{loss_aucs[i]:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, fontsize=8.5)
    axes[0].set_ylim(0.35, 1.12); axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title(ar("تطوّر بصمة المجال وكشف العضوية عبر الأحجام"))
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, verb_pcts, width=0.45, color=["#2e86c1", "#2e86c1", "#d35400", "#c0392b"][:len(models_plot)])
    for i, v in enumerate(verb_pcts):
        axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls, fontsize=8.5)
    axes[1].set_ylim(0, 112); axes[1].set_ylabel(ar("نسبة الاستخراج الحرفي للنص (%)"))
    axes[1].set_title(ar("متى ينجح الاستخراج الحرفي؟ (فقط عند الحفظ المفرط!)"))
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(ar("المرحلة 2 — سلّم الطب الشرعي للبيانات: من 17.7K إلى 1.18M (البصمة vs العضوية vs الاستخراج)"), fontsize=11.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig02_forensics_stage2_scaling.png"))
    plt.close(fig)
    print(f"\nSTAGE 2 DONE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
