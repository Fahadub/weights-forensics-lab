"""Re-render fig04_forensics_27b.png (with log Y-scale on Panel 1!) and fig05_master_forensics_ladder_17k_to_27b.png from saved JSONs."""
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


st1 = json.load(open(os.path.join(ART_DIR, "stage1_17k.json"), encoding="utf-8"))
st2 = json.load(open(os.path.join(ART_DIR, "stage2_360k_1m.json"), encoding="utf-8"))
st3 = json.load(open(os.path.join(ART_DIR, "stage3_494m.json"), encoding="utf-8"))
st4 = json.load(open(os.path.join(ART_DIR, "stage4_27b.json"), encoding="utf-8"))

dom_stats = st4["domain_dna_27b"]
mia_res = st4["mia_27b"]
lora_domain_proj = st4["fahadprimex_b27_lora_domain_energy_pct"]
v_seen_sum = st4["verbatim_27b"]["seen"]

# FIGURE 4: Stage 4 (27B Qwen3.8 + FahadPrimeX-b27) — LOG Y-SCALE ON PANEL 1!
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
dk = ["python_code", "threejs_3d", "english_wiki", "arabic_msa_wiki", "saudi_colloquial", "random_words"]
dl = ["Python", "Three.js\n3D", "English\nWiki", ar("عربي\nفصيح"), ar("عامية\nسعودية"), ar("عشوائي")]
dv = [dom_stats[k]["mean_ppl"] for k in dk]
bar_cols = ["#1e8449", "#1f4e79", "#2e86c1", "#8e44ad", "#d35400", "#7f8c8d"]

axes[0].bar(range(len(dk)), dv, color=bar_cols)
axes[0].set_yscale("log")
axes[0].set_ylim(0.85, 3200)
for i, v in enumerate(dv):
    axes[0].text(i, v * 1.18, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_xticks(range(len(dk))); axes[0].set_xticklabels(dl, fontsize=8.5)
axes[0].set_ylabel(ar("الحيرة (PPL، مقياس لوغاريتمي) — الأقل = أعمق"))
axes[0].set_title(ar("1) بصمة التخصص في Qwen3.8-27B"))
axes[0].grid(axis="y", alpha=0.25, which="both")

mk = list(mia_res.keys())
mv = [mia_res[k]["auc"] for k in mk]
axes[1].barh(range(len(mk)), mv, color="#1f4e79")
axes[1].axvline(0.5, color="#c0392b", ls="--", lw=1.2)
for i, v in enumerate(mv):
    axes[1].text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
axes[1].set_yticks(range(len(mk))); axes[1].set_yticklabels(mk, fontsize=8.5)
axes[1].set_xlim(0.4, 1.11); axes[1].set_xlabel("ROC-AUC (248,320-vocab exact)")
axes[1].set_title(ar("2) كشف العضوية (MIA) في 27B"))
axes[1].grid(axis="x", alpha=0.25)

lv = [lora_domain_proj[k] for k in dk]
axes[2].bar(range(len(dk)), lv, color=bar_cols)
axes[2].axhline(36 / 5120 * 100, color="#c0392b", ls="--", lw=1.2, label=ar("عشوائي (0.70%)"))
axes[2].set_ylim(0, 1.42)
for i, v in enumerate(lv):
    axes[2].text(i, v + 0.025, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
axes[2].set_xticks(range(len(dk))); axes[2].set_xticklabels(dl, fontsize=8.5)
axes[2].set_ylabel(ar("طاقة الإسقاط داخل فضاء LoRA (%)"))
axes[2].set_title(ar("3) بصمة تخصص FahadPrimeX-b27 LoRA"))
axes[2].legend(fontsize=8.5, loc="upper right"); axes[2].grid(axis="y", alpha=0.25)

fig.suptitle(ar("المرحلة 4 — الطب الشرعي للبيانات في 27B (Qwen3.8-27B + FahadPrimeX-b27) على CPU فقط"), fontsize=12, fontweight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig04_forensics_27b.png"))
plt.close(fig)

# FIGURE 5: MASTER 5-SCALE LADDER (17.7K -> 360K -> 1.18M -> 494M -> 27B + Overfit Control)
ladder = [
    ("17.7K",  st1["domain_fingerprinting"]["saudi_colloquial"]["auc_vs_wiki"], st1["mia_same_distribution"]["Zlib-Norm (Carlini)"]["auc"], st1["mia_same_distribution"]["Min-K%++ (Zhang 25)"]["auc"], st1["verbatim_extraction"]["train"]["exact_16char_rate"] * 100),
    ("360K",   st2["exp_gen_360k"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], st2["exp_gen_360k"]["mia"]["Zlib-Norm"]["auc"], st2["exp_gen_360k"]["mia"]["Min-K%++"]["auc"], st2["exp_gen_360k"]["verbatim"]["train"]["exact_half"] * 100),
    ("1.18M",  st2["exp_1m_bpe"]["domain_fingerprinting"]["saudi_colloquial"]["auc"], st2["exp_1m_bpe"]["mia"]["Zlib-Norm"]["auc"], st2["exp_1m_bpe"]["mia"]["Min-K%++"]["auc"], st2["exp_1m_bpe"]["verbatim"]["train"]["exact_half"] * 100),
    ("494M",   1.00, st3["mia_canonical_vs_fresh"]["Zlib-Norm (Carlini)"]["auc"], st3["mia_canonical_vs_fresh"]["Min-K%++ (Zhang 25)"]["auc"], st3["verbatim"]["seen"]["exact_8tok_rate"] * 100),
    ("27B",    1.00, mia_res["Zlib-Norm (Carlini)"]["auc"], mia_res["Min-K%++ (Zhang 25)"]["auc"], v_seen_sum["exact_8tok_rate"] * 100),
]

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
xl = np.arange(len(ladder))
names_l = [x[0] for x in ladder]
axes[0].plot(xl, [x[1] for x in ladder], "o-", lw=2.5, ms=8, color="#1e8449", label=ar("بصمة المجال والأسلوب (AUC)"))
axes[0].plot(xl, [x[2] for x in ladder], "s-", lw=2.5, ms=8, color="#1f4e79", label=ar("كشف العضوية Zlib-MIA (AUC)"))
axes[0].plot(xl, [x[3] for x in ladder], "^--", lw=2.0, ms=7, color="#8e44ad", label=ar("كشف العضوية Min-K%++ (AUC)"))
axes[0].axhline(0.5, color="#c0392b", ls=":", lw=1.2)
for i, x in enumerate(ladder):
    axes[0].text(i, x[2] - 0.045, f"{x[2]:.2f}", ha="center", fontsize=8.8, fontweight="bold", color="#1f4e79")
axes[0].set_xticks(xl); axes[0].set_xticklabels(names_l, fontsize=10, fontweight="bold")
axes[0].set_ylim(0.42, 1.07); axes[0].set_ylabel("ROC-AUC")
axes[0].set_title(ar("1) بصمة المجال وكشف العضوية من 17.7K حتى 27B"))
axes[0].legend(fontsize=8.8, loc="lower right"); axes[0].grid(alpha=0.25)

verb_labels = names_l + ["1.05M\n(Overfit\n1000x)"]
verb_vals = [x[4] for x in ladder] + [st2["exp1k_1m_memo"]["verbatim"]["train"]["exact_half"] * 100]
xv = np.arange(len(verb_labels))
bar_colors = ["#2e86c1", "#2e86c1", "#2e86c1", "#d35400", "#8e44ad", "#c0392b"]
bars = axes[1].bar(xv, verb_vals, width=0.52, color=bar_colors)
bars[-1].set_hatch("//")
for i, v in enumerate(verb_vals):
    axes[1].text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=9.2, fontweight="bold")
axes[1].set_xticks(xv); axes[1].set_xticklabels(verb_labels, fontsize=9.2, fontweight="bold")
axes[1].set_ylim(0, 108); axes[1].set_ylabel(ar("معدل الاستخراج الحرفي (%)"))
axes[1].set_title(ar("2) الاستخراج الحرفي: صفر حتى 494M، ويكبر فقط في النصوص الشهيرة أو التكرار"))
axes[1].grid(axis="y", alpha=0.25)

fig.suptitle(ar("السلّم الكامل للطب الشرعي لبيانات التدريب: من 17.7K حتى 27B (×1,524,000)"), fontsize=12.5, fontweight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig05_master_forensics_ladder_17k_to_27b.png"))
plt.close(fig)
print("Polished fig04 & fig05 successfully!")
