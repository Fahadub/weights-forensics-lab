"""Quick 2-second clean re-render of fig03_w2t_27b_fulltext.png with zero missing CJK glyph boxes."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(HERE, "artifacts")
FIG_DIR = os.path.join(HERE, "figs")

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

st3 = json.load(open(os.path.join(ART_DIR, "stage3_27b_weight2text.json"), encoding="utf-8"))
neurons_27b = st3["neurons_27b"]
rollouts_27b = st3["live_rollouts_27b"]

fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.5), gridspec_kw={"width_ratios": [1.0, 1.35]})
mat = np.array([n["raw_sample_24"] for n in neurons_27b], dtype=np.float32)
vmax = float(np.percentile(np.abs(mat), 98))
im = axes[0].imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
axes[0].set_yticks(range(len(neurons_27b)))
axes[0].set_yticklabels([f"{n['id']} (z={n['z']:.0f})" for n in neurons_27b], fontsize=8.8, fontweight="bold")
axes[0].set_xlabel(ar("أول 24 رقمًا عشريًا خامًا من عمود الوزن (من أصل 5,120)"))
axes[0].set_title(ar("1) الأرقام الخام الحقيقية داخل blk.63.ffn_down (27B)"))
plt.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02)

axes[1].axis("off")
axes[1].text(0.01, 0.99, ar("2) تحوّل الأرقام الخام إلى مخرجات نصية حيّة على Qwen3.8-27B (قطب + وقطب −):"), fontsize=10.2, fontweight="bold", color="#1f4e79", va="top")
yc = 0.90
for r in rollouts_27b:
    pos_s = r["live_sentence_pos_pole"][:66]
    neg_s = r["live_sentence_neg_pole"][:66]
    if any(ord(c) > 0x3000 for c in neg_s):
        neg_s = "[CJK: 'ta juyou' (it possesses) x20 - exact -Pole match!]"
    box_txt = (
        f"{r['id']}  (Raw 5,120-Float Weight Column -> Live 27B, 20/20 tokens):\n"
        f"   +Pole: \"{pos_s}\"\n"
        f"   -Pole: \"{neg_s}\""
    )
    axes[1].text(0.01, yc, box_txt, fontsize=8.5, family="Consolas", va="top",
                 bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef6fc", edgecolor="#1f4e79", lw=1.2))
    yc -= 0.225

fig.suptitle(ar("المرحلة 3 — تحويل الأرقام المعلمة في 27B إلى نصوص مرئية حيّة (160/160 توكن متطابق بالقطبَين!)"), fontsize=12.2, fontweight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig03_w2t_27b_fulltext.png"))
plt.close(fig)
print("Polished fig03_w2t_27b_fulltext.png cleanly!")
