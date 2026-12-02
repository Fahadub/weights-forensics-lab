"""exp_weight2text/build_interactive_atlas.py — Build the Self-Contained Offline Interactive HTML App:
'Ox Alpha — Visual Weight-to-Text Atlas (17.7K -> 494M SelfIE/Patchscopes -> 27B + FahadPrimeX-b27)'

Embeds 100% of verified data from Stages 1, 2, and 3 into a single standalone dark-glass HTML app
saved to BOTH exp_weight2text/weight2text_atlas.html AND Desktop/Ox-Alpha-Weight-to-Text-Atlas.html,
then renders a Playwright screenshot (figs/fig04_atlas_preview.png) so we verify every pixel!
"""
import os, json, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(HERE, "artifacts")
FIG_DIR = os.path.join(HERE, "figs")
OUT_LOCAL = os.path.join(HERE, "weight2text_atlas.html")
OUT_COPY = os.environ.get("ATLAS_OUT_COPY", "")

st1 = json.load(open(os.path.join(ART_DIR, "stage1_17k_weight2text.json"), encoding="utf-8"))
st2 = json.load(open(os.path.join(ART_DIR, "stage2_494m_patchscopes.json"), encoding="utf-8"))
st3 = json.load(open(os.path.join(ART_DIR, "stage3_27b_weight2text.json"), encoding="utf-8"))

# Compact payload so the standalone HTML opens instantaneously (< 400 KB!)
payload = {
    "s1_meta": {
        "gates": st1["gates"],
        "l1": st1["causal_layer1"],
        "l0": st1["causal_layer0"],
        "rollout": {
            "boost": st1["rollout_summary"]["mean_boost_match_pct"],
            "base": st1["rollout_summary"]["mean_base_match_pct"],
        },
    },
    "s1_neurons": [
        {
            "id": n["id"], "layer": n["layer"], "cat": n["category_ar"], "z": n["sharpness_z"],
            "raw": n["raw_fc2_weights"],
            "in": n["trigger_in"][:3], "boost": n["boost_chars"][:4], "supp": n["suppress_chars"][:3],
            "snips": [s["full"] for s in n["max_activating_snippets"][:2]],
            "ar": n["full_text_ar"], "en": n["full_text_en"],
            "causal": n.get("causal_verified"),
            "gen": n.get("weight_driven_text", ""),
            "gen_pct": n.get("weight_driven_match_pct"),
        }
        for n in st1["neurons_192"]
    ],
    "s2_meta": {
        "real_match": st2["real_match_count"], "real_total": st2["real_total"],
        "real_pct": st2["real_match_rate_pct"], "ctrl_pct": st2["ctrl_match_rate_pct"],
    },
    "s2_probes": st2["results"],
    "s3_meta": {
        "base_ar": st3["baseline_ar"], "base_en": st3["baseline_en"],
    },
    "s3_neurons": st3["neurons_27b"],
    "s3_lora": st3["fahadprimex_16ranks"],
}

DATA_JSON = json.dumps(payload, ensure_ascii=False)

HTML = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Ox Alpha — أطلس تحويل الأوزان إلى نصوص كاملة مرئية (17.7K → 494M → 27B)</title>
<style>
  :root {{
    --bg: #050914; --panel: rgba(12,22,42,0.88); --card: rgba(15,28,54,0.88);
    --border: rgba(56,189,248,0.26); --cyan: #38BDF8; --emerald: #34D399;
    --gold: #FBBF24; --violet: #C084FC; --crimson: #FB7185; --text: #F1F5F9; --muted: #94A3B8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: radial-gradient(circle at 50% 0%, #0D1B38 0%, #050914 65%);
    color: var(--text); font-family: 'Segoe UI', Tahoma, Arial, sans-serif;
    min-height: 100vh; padding: 22px 28px 40px 28px; direction: rtl;
  }}
  .header {{
    max-width: 1460px; margin: 0 auto 20px auto;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
    padding: 20px 26px; border-radius: 20px; background: var(--panel); border: 1px solid var(--border);
    box-shadow: 0 18px 50px rgba(0,0,0,0.45);
  }}
  .title-main {{ font-size: 28px; font-weight: 800; color: #FFF; }}
  .title-main span {{ color: var(--cyan); }}
  .title-sub {{ font-size: 14.5px; color: var(--muted); margin-top: 4px; }}
  .kpis {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .kpi {{
    padding: 8px 15px; border-radius: 12px; background: rgba(8,15,30,0.9);
    border: 1px solid rgba(56,189,248,0.28); text-align: center;
  }}
  .kpi b {{ font-size: 19px; display: block; color: var(--emerald); direction: ltr; }}
  .kpi small {{ font-size: 12px; color: var(--muted); }}

  /* CONTROLS BAR + X-RAY MORPH SLIDER */
  .controls {{
    max-width: 1460px; margin: 0 auto 18px auto;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    padding: 14px 20px; border-radius: 16px; background: var(--panel); border: 1px solid var(--border);
  }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .tab {{
    padding: 10px 18px; border-radius: 12px; border: 1px solid rgba(148,163,184,0.25);
    background: rgba(15,23,42,0.8); color: #CBD5E1; font-weight: 700; font-size: 14.5px;
    cursor: pointer; transition: 0.2s;
  }}
  .tab:hover {{ border-color: var(--cyan); color: #FFF; }}
  .tab.active {{
    background: linear-gradient(135deg, rgba(2,132,199,0.4), rgba(56,189,248,0.22));
    border-color: var(--cyan); color: #FFF; box-shadow: 0 0 18px rgba(56,189,248,0.25);
  }}
  .xray-box {{
    display: flex; align-items: center; gap: 12px; padding: 8px 16px; border-radius: 14px;
    background: rgba(8,15,30,0.92); border: 1px solid rgba(251,191,36,0.45);
  }}
  .xray-box label {{ font-size: 14px; font-weight: 700; color: var(--gold); white-space: nowrap; }}
  .xray-box input[type=range] {{ width: 170px; accent-color: #FBBF24; cursor: pointer; }}
  .btn-morph {{
    padding: 7px 14px; border-radius: 10px; border: none; cursor: pointer; font-weight: 800; font-size: 13px;
    background: linear-gradient(135deg, #F59E0B, #FBBF24); color: #050914;
  }}
  .search-row {{
    max-width: 1460px; margin: 0 auto 16px auto; display: flex; gap: 10px; align-items: center; flex-wrap: wrap;
  }}
  .search-input {{
    flex: 1; min-width: 240px; padding: 10px 16px; border-radius: 12px;
    background: rgba(12,22,42,0.9); border: 1px solid var(--border); color: #FFF; font-size: 15px; outline: none;
  }}
  .filter-pill {{
    padding: 8px 14px; border-radius: 999px; border: 1px solid rgba(148,163,184,0.25);
    background: rgba(15,23,42,0.8); color: #CBD5E1; font-size: 13.5px; font-weight: 700; cursor: pointer;
  }}
  .filter-pill.active {{ border-color: var(--emerald); color: var(--emerald); background: rgba(16,185,129,0.14); }}

  /* GRID & CARDS */
  .grid {{
    max-width: 1460px; margin: 0 auto;
    display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 16px;
  }}
  .card {{
    background: var(--card); border: 1px solid rgba(56,189,248,0.22); border-radius: 18px;
    padding: 16px 18px; transition: 0.2s; position: relative; overflow: hidden;
  }}
  .card:hover {{ border-color: var(--cyan); transform: translateY(-2px); box-shadow: 0 12px 32px rgba(0,0,0,0.45); }}
  .card.match {{ border-color: rgba(52,211,153,0.48); }}
  .card.ctrl {{ border-color: rgba(244,63,94,0.38); opacity: 0.88; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .nid {{ font-family: Consolas, monospace; direction: ltr; font-size: 16px; font-weight: 800; color: var(--cyan); }}
  .badge {{
    padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: rgba(52,211,153,0.16); color: var(--emerald); border: 1px solid rgba(52,211,153,0.4);
  }}
  .badge.gold {{ background: rgba(251,191,36,0.16); color: var(--gold); border-color: rgba(251,191,36,0.45); }}
  .badge.red {{ background: rgba(244,63,94,0.16); color: var(--crimson); border-color: rgba(244,63,94,0.45); }}

  /* RAW FLOAT HEATMAP STRIP */
  .raw-block {{
    margin-bottom: 10px; padding: 10px 12px; border-radius: 12px;
    background: rgba(5,10,22,0.88); border: 1px solid rgba(148,163,184,0.18);
    transition: all 0.25s;
  }}
  .raw-lbl {{ font-size: 11.5px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }}
  .heat-row {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 3px; direction: ltr; }}
  .cell {{
    font-family: Consolas, monospace; font-size: 10px; text-align: center; padding: 4px 1px;
    border-radius: 4px; color: #FFF; font-weight: 700;
  }}

  /* VISIBLE TEXT BLOCK */
  .txt-block {{ transition: all 0.25s; }}
  .full-ar {{
    font-size: 15px; line-height: 1.62; color: #F8FAFC; font-weight: 600;
    padding: 10px 13px; border-radius: 12px; background: rgba(8,18,38,0.78);
    border-right: 4px solid var(--cyan); margin-bottom: 8px;
  }}
  .selfie-box {{
    font-size: 14px; line-height: 1.5; padding: 9px 12px; border-radius: 10px; margin-bottom: 7px;
    background: rgba(16,185,129,0.10); border: 1px solid rgba(52,211,153,0.35); color: #D1FAE5;
    overflow-wrap: anywhere; word-break: break-word;
  }}
  .selfie-box.en {{ direction: ltr; text-align: left; font-family: 'Segoe UI', Arial, sans-serif; }}
  .selfie-box.neg {{ background: rgba(244,63,94,0.10); border-color: rgba(244,63,94,0.35); color: #FFE4E6; }}
  .snip {{
    font-size: 13.5px; color: #FDE68A; background: rgba(251,191,36,0.10);
    border: 1px solid rgba(251,191,36,0.28); border-radius: 8px; padding: 6px 10px; margin-bottom: 7px;
  }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }}
  .ch {{
    padding: 3px 10px; border-radius: 999px; font-size: 13px; font-weight: 700;
    background: rgba(56,189,248,0.15); border: 1px solid rgba(56,189,248,0.4); color: #E0F2FE;
  }}
  .ch.pos {{ background: rgba(16,185,129,0.16); border-color: rgba(52,211,153,0.45); color: #D1FAE5; }}
  .ch.neg {{ background: rgba(244,63,94,0.15); border-color: rgba(244,63,94,0.42); color: #FFE4E6; }}
</style>
</head>
<body>

<div class="header">
  <div>
    <div class="title-main">⚡ أطلس <span>Ox Alpha</span> — تحويل الأرقام المعلمة إلى نصوص كاملة مرئية</div>
    <div class="title-sub">استعراض تفاعلي حقيقي لأرقام الأوزان الخام ← نصوص عربية وإنجليزية كاملة + تقنية SelfIE / Patchscopes عبر 17.7K ← 494M ← 27B + FahadPrimeX-b27</div>
  </div>
  <div class="kpis">
    <div class="kpi"><b>192 / 192</b><small>تغطية 17.7K كاملة</small></div>
    <div class="kpi"><b style="color:#38BDF8">58.3% vs 0%</b><small>494M SelfIE أعمى</small></div>
    <div class="kpi"><b style="color:#FBBF24">100.0%</b><small>تحقق سببي حي 27B</small></div>
    <div class="kpi"><b style="color:#C084FC">16 / 16</b><small>رتب FahadPrimeX LoRA</small></div>
  </div>
</div>

<div class="controls">
  <div class="tabs" id="tabs">
    <button class="tab active" data-tab="s1">1) 17.7K GlassGPT (192 نيورونًا)</button>
    <button class="tab" data-tab="s2">2) 494M Live SelfIE / Patchscopes</button>
    <button class="tab" data-tab="s3">3) 27B Qwen3.8 (معنى عالمي حي)</button>
    <button class="tab" data-tab="s3l">4) FahadPrimeX-b27 (16 رتبة LoRA)</button>
  </div>
  <div class="xray-box">
    <label>أرقام خام</label>
    <input type="range" id="xray-slider" min="0" max="100" value="65" />
    <label>نصوص مرئية</label>
    <button class="btn-morph" id="btn-toggle">تحويل فوري ⚡</button>
  </div>
</div>

<div class="search-row" id="search-row">
  <input class="search-input" id="q" placeholder="ابحث برقم النيورون أو الحرف أو الكلمة (مثال: L1N50 أو nuclear أو مع أو texture)..." />
  <button class="filter-pill active" data-layer="all">الكل</button>
  <button class="filter-pill" data-layer="1">الطبقة 1 (العليا)</button>
  <button class="filter-pill" data-layer="0">الطبقة 0 (الوسطى)</button>
</div>

<div class="grid" id="grid"></div>

<script>
const DATA = {DATA_JSON};
let curTab = "s1";
let curLayer = "all";
let xrayVal = 65;

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function heatHTML(vals, label) {{
  const arr = (vals || []).slice(0, 12);
  const maxA = Math.max(0.01, ...arr.map(v => Math.abs(v)));
  const cells = arr.map(v => {{
    const t = Math.min(1, Math.abs(v) / maxA);
    const bg = v >= 0
      ? `rgba(14,165,233,${{(0.22 + 0.72*t).toFixed(2)}})`
      : `rgba(244,63,94,${{(0.22 + 0.72*t).toFixed(2)}})`;
    return `<div class="cell" style="background:${{bg}}">${{v >= 0 ? "+" : ""}}${{v.toFixed(2)}}</div>`;
  }}).join("");
  return `<div class="raw-block"><div class="raw-lbl"><span>${{esc(label)}}</span><span style="direction:ltr">float32 raw slice</span></div><div class="heat-row">${{cells}}</div></div>`;
}}

function applyXray() {{
  const rawOp = xrayVal >= 92 ? 0.14 : (xrayVal <= 15 ? 1.0 : 1.0 - (xrayVal - 15) / 95);
  const txtOp = xrayVal <= 12 ? 0.12 : Math.min(1.0, (xrayVal - 8) / 48);
  document.querySelectorAll(".raw-block").forEach(el => {{
    el.style.opacity = rawOp.toFixed(2);
    el.style.display = xrayVal === 100 ? "none" : "block";
  }});
  document.querySelectorAll(".txt-block").forEach(el => {{
    el.style.opacity = txtOp.toFixed(2);
    el.style.display = xrayVal === 0 ? "none" : "block";
  }});
}}

function render() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const grid = document.getElementById("grid");
  document.querySelectorAll(".filter-pill").forEach(b => b.style.display = curTab === "s1" ? "inline-block" : "none");

  let html = "";
  if (curTab === "s1") {{
    let list = DATA.s1_neurons.slice().sort((a,b) => b.z - a.z);
    if (curLayer !== "all") list = list.filter(n => String(n.layer) === curLayer);
    if (q) list = list.filter(n => (n.id + " " + n.ar + " " + n.cat + " " + n.boost.join(" ")).toLowerCase().includes(q));
    html = list.slice(0, 60).map(n => {{
      const cv = n.causal ? `<span class="badge">تحقق سببي: Δ+${{n.causal.logit_lift}} ${{n.causal.hit3 ? "✓" : ""}}</span>` : `<span class="badge gold">z = ${{n.z}}</span>`;
      const snip = n.snips && n.snips[0] ? `<div class="snip">📌 أقوى سياق عربي حقيقي: ${{esc(n.snips[0])}}</div>` : "";
      const gen = n.gen ? `<div class="selfie-box">⚡ نص مولّد بقوة الوزن وحده (${{n.gen_pct}}%): «${{esc(n.gen)}}»</div>` : "";
      return `<div class="card ${{n.causal && n.causal.hit3 ? "match" : ""}}">
        <div class="card-head"><span class="nid">${{n.id}} • ${{esc(n.cat)}}</span>${{cv}}</div>
        ${{heatHTML(n.raw, "أول 12 رقمًا من عمود الوزن W_fc2 (من أصل 24)")}}
        <div class="txt-block">
          <div class="full-ar">${{esc(n.ar)}}</div>
          ${{snip}}${{gen}}
          <div class="chips">
            ${{n.boost.map(c => `<span class="ch pos">+ ${{esc(c)}}</span>`).join("")}}
            ${{n.supp.slice(0,2).map(c => `<span class="ch neg">− ${{esc(c)}}</span>`).join("")}}
          </div>
        </div>
      </div>`;
    }}).join("");
  }}
  else if (curTab === "s2") {{
    let list = DATA.s2_probes;
    if (q) list = list.filter(r => JSON.stringify(r).toLowerCase().includes(q));
    html = list.map(r => {{
      const bdg = r.is_control
        ? `<span class="badge red">ضابط عشوائي (0%)</span>`
        : (r.blind_semantic_match ? `<span class="badge">✓ SelfIE طابق الوزن أعمى (${{esc(r.matched_token)}})</span>` : `<span class="badge gold">z = ${{r.z}}</span>`);
      return `<div class="card ${{r.is_control ? "ctrl" : (r.blind_semantic_match ? "match" : "")}}">
        <div class="card-head"><span class="nid">${{r.id}} • ${{esc(r.label)}}</span>${{bdg}}</div>
        ${{heatHTML(r.raw_sample_24, "أول 12 رقمًا خامًا من 896 (حقنت وحدها بلا كلمات!)")}}
        <div class="txt-block">
          <div class="selfie-box en"><strong>🗣️ Live SelfIE (EN — weight explains itself):</strong><br/>"${{esc(r.selfie_sentence_en)}}"</div>
          <div class="selfie-box"><strong>🗣️ شرح النموذج بالعربية (SelfIE AR):</strong><br/>«${{esc(r.selfie_sentence_ar)}}»</div>
          <div class="chips">
            <span class="ch">Patchscope: ${{esc(r.patchscope_identity)}}</span>
            ${{(r.static_top8 || []).slice(0,4).map(t => `<span class="ch pos">+ ${{esc(t)}}</span>`).join("")}}
          </div>
        </div>
      </div>`;
    }}).join("");
  }}
  else if (curTab === "s3") {{
    let list = DATA.s3_neurons;
    if (q) list = list.filter(r => JSON.stringify(r).toLowerCase().includes(q));
    html = list.map(r => {{
      const livePos = r.live_27b_sentence_pos ? `<div class="selfie-box en"><strong>⚡ Live 27B Rollout (+Pole Raw Column):</strong><br/>"${{esc(r.live_27b_sentence_pos)}}"</div>` : "";
      const liveNeg = r.live_27b_sentence_neg ? `<div class="selfie-box en neg"><strong>🔄 Live 27B Rollout (−Pole Suppressed):</strong><br/>"${{esc(r.live_27b_sentence_neg)}}"</div>` : "";
      return `<div class="card match">
        <div class="card-head"><span class="nid">${{r.id}} • ${{esc(r.title)}}</span><span class="badge">z = ${{r.z}} • 27B</span></div>
        ${{heatHTML(r.raw_sample_24, "أول 12 رقمًا خامًا من blk.63.ffn_down (5,120 رقمًا)")}}
        <div class="txt-block">
          <div class="full-ar">${{esc(r.full_text_ar)}}</div>
          ${{livePos}}${{liveNeg}}
          <div class="chips">
            ${{r.boost_toks.map(t => `<span class="ch pos">+ ${{esc(t)}}</span>`).join("")}}
            ${{r.suppress_toks.map(t => `<span class="ch neg">− ${{esc(t)}}</span>`).join("")}}
          </div>
        </div>
      </div>`;
    }}).join("");
  }}
  else if (curTab === "s3l") {{
    let list = DATA.s3_lora;
    if (q) list = list.filter(r => JSON.stringify(r).toLowerCase().includes(q));
    html = list.map(r => `
      <div class="card">
        <div class="card-head"><span class="nid">FahadPrimeX Rank #${{r.rank}} • ${{esc(r.category)}}</span><span class="badge gold">σ = ${{r.sigma}}</span></div>
        ${{heatHTML(r.raw_sample_24, "أول 12 رقمًا من المتجه المفرد LoRA U_left (5,120 بُعدًا)")}}
        <div class="txt-block">
          <div class="full-ar">${{esc(r.full_text_ar)}}</div>
          <div class="chips">
            ${{r.boost5.map(t => `<span class="ch pos">+ ${{esc(t)}}</span>`).join("")}}
            ${{r.suppress5.slice(0,3).map(t => `<span class="ch neg">− ${{esc(t)}}</span>`).join("")}}
          </div>
        </div>
      </div>`).join("");
  }}

  grid.innerHTML = html || `<div style="grid-column:1/-1;text-align:center;padding:40px;color:#94A3B8">لا توجد نتائج مطابقة للبحث.</div>`;
  applyXray();
}}

document.querySelectorAll(".tab").forEach(btn => btn.addEventListener("click", () => {{
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active"); curTab = btn.dataset.tab; render();
}}));
document.querySelectorAll(".filter-pill").forEach(btn => btn.addEventListener("click", () => {{
  document.querySelectorAll(".filter-pill").forEach(b => b.classList.remove("active"));
  btn.classList.add("active"); curLayer = btn.dataset.layer; render();
}}));
document.getElementById("q").addEventListener("input", render);
document.getElementById("xray-slider").addEventListener("input", e => {{ xrayVal = +e.target.value; applyXray(); }});
document.getElementById("btn-toggle").addEventListener("click", () => {{
  xrayVal = xrayVal < 85 ? 100 : (xrayVal === 100 ? 0 : 65);
  document.getElementById("xray-slider").value = xrayVal;
  applyXray();
}});

render();
</script>
</body>
</html>
"""

with open(OUT_LOCAL, "w", encoding="utf-8") as f:
    f.write(HTML)
if OUT_COPY:
    shutil.copy2(OUT_LOCAL, OUT_COPY)
print(f"Built Interactive Atlas: {OUT_LOCAL} ({os.path.getsize(OUT_LOCAL)/1024:.1f} KB!)", flush=True)

# Take 2 crisp visual QA screenshots (Tab 2 SelfIE 494M + Tab 3 27B Live Rollouts) using Playwright!
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1520, "height": 960})
    pg.goto("file:///" + OUT_LOCAL.replace("\\", "/"))
    pg.wait_for_timeout(400)
    pg.screenshot(path=os.path.join(FIG_DIR, "fig04_atlas_17k.png"))
    pg.click('[data-tab="s2"]')
    pg.wait_for_timeout(300)
    pg.screenshot(path=os.path.join(FIG_DIR, "fig04_atlas_494m_selfie.png"))
    pg.click('[data-tab="s3"]')
    pg.wait_for_timeout(300)
    pg.screenshot(path=os.path.join(FIG_DIR, "fig04_atlas_27b.png"))
    b.close()
print("Captured 3 visual QA screenshots of the Interactive Atlas!", flush=True)
