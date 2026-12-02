"""Re-render fig03_translator_27b.png cleanly with zero legend/label overlap."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")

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


st3 = json.load(open(os.path.join(ART_DIR, "stage3_27b_translator.json"), encoding="utf-8"))
census_unbiased = st3["unbiased_census_256"]
n_unbiased = sum(census_unbiased.values())
lora_16_ranks = st3["fahadprimex_l63_16ranks"]
results = st3["live_27b_causal_verification"]["probes"]

fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

ckeys = ["english", "code_sym", "cjk", "punct_sym", "arabic", "digit_math"]
clabs = ["English", ar("برمجة\nو3D"), ar("صيني\nCJK"), ar("ترقيم\nوعلامات"), ar("عربي\n(جسور)"), ar("أرقام")]
cvals = [census_unbiased.get(k, 0) / n_unbiased * 100.0 for k in ckeys]
ccols = ["#2e86c1", "#1e8449", "#7f8c8d", "#8e44ad", "#d35400", "#16a085"]
axes[0].bar(range(len(ckeys)), cvals, color=ccols)
axes[0].set_ylim(0, max(cvals) * 1.15)
for i, v in enumerate(cvals):
    axes[0].text(i, v + max(cvals) * 0.025, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_xticks(range(len(ckeys))); axes[0].set_xticklabels(clabs, fontsize=8.5)
axes[0].set_ylabel(ar("نسبة النيورونات في الطبقة 63 (%)"))
axes[0].set_title(ar(f"1) خريطة لغات ورموز الطبقة 63 في 27B ({st3['bilingual_ar_en_count']} جسر AR-EN)"))
axes[0].grid(axis="y", alpha=0.25)

rks = [r["rank"] for r in lora_16_ranks]
sigs = [r["sigma"] for r in lora_16_ranks]
cat_col_map = {"code_sym": "#1e8449", "english": "#2e86c1", "punct_sym": "#8e44ad", "arabic": "#d35400", "cjk": "#7f8c8d", "digit_math": "#16a085"}
rcols = [cat_col_map.get(r["dominant_cat"], "#34495e") for r in lora_16_ranks]
axes[1].bar(rks, sigs, color=rcols)
axes[1].set_ylim(0, max(sigs) * 1.19)
annot_rks = [(1, "updateDyn"), (2, "const/**"), (3, "\\n / ()"), (7, "Controls"), (8, "texture")]
for rk_i, lbl_t in annot_rks:
    s_v = lora_16_ranks[rk_i - 1]["sigma"]
    axes[1].text(rk_i, s_v + max(sigs) * 0.025, lbl_t, ha="center", fontsize=7.8, rotation=18, fontweight="bold")
axes[1].set_xticks(rks); axes[1].set_xlabel(ar("رتبة المصفوفة المفردة (Rank 1 ← 16)"))
axes[1].set_ylabel(ar("قوة القيمة المفردة (σ)"))
axes[1].set_title(ar("2) ترجمة رتب FahadPrimeX-b27 الـ 16 (كود و3D)"))
axes[1].grid(axis="y", alpha=0.25)

plabs = [
    f"L63N03499\n{ar('مع / con')}",
    f"L63N08700\n{ar('هناك / there')}",
    f"L63N03890\n{ar('رمز الكود')} {{",
    f"L63N10922\nnature",
]
masses = [r["pred_mass"] * 100.0 for r in results]
xp = np.arange(len(results))
axes[2].bar(xp - 0.17, [0.3] * len(xp), width=0.30, color="#c0392b", label=ar("قبل التفعيل (≈0%)"))
axes[2].bar(xp + 0.17, masses, width=0.38, color=["#d35400", "#8e44ad", "#1e8449", "#2e86c1"], label=ar("بعد تفعيل عمود الوزن الخام"))
for i, m in enumerate(masses):
    axes[2].text(xp[i] + 0.17, m + 2.5, f"{m:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
axes[2].set_xticks(xp); axes[2].set_xticklabels(plabs, fontsize=8.3, fontweight="bold")
axes[2].set_ylim(0, 130); axes[2].set_ylabel(ar("احتمال الكلمات المتوقّعة في مخرج 27B الحي (%)"))
axes[2].set_title(ar("3) البرهان السببي الحي على 27B (عمود الوزن وحده!)"))
axes[2].legend(fontsize=8.2, loc="upper center", ncol=2, framealpha=0.92)
axes[2].grid(axis="y", alpha=0.25)

fig.suptitle(ar("المرحلة 3 — المترجم التحليلي للأوزان على 27B (Qwen3.8-27B + FahadPrimeX-b27) والبرهان السببي الحي"), fontsize=12.5, fontweight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig03_translator_27b.png"))
plt.close(fig)
print("Polished fig03_translator_27b.png cleanly!")
