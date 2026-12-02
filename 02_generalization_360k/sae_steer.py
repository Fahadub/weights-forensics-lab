"""exp_gen/sae_steer.py — Wall 4: name SAE features (Arabic contexts + logit-lens
chars) and show live Arabic generation before/after clamping a single feature."""
import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
FIG = os.path.join(HERE, "figs")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
VOCAB = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))
STOI = {c: i for i, c in enumerate(VOCAB)}
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
CTX = CFG["ctx"]


def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def load_model(tag="gen_final"):
    ck = torch.load(os.path.join(MODELS, f"{tag}.pt"), map_location="cpu", weights_only=False)
    m = CharGPT(ck["config"]["vocab_size"], ck["config"]["d"], ck["config"]["n_layer"],
                ck["config"]["n_head"], ck["config"]["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m


class SAE(torch.nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.enc = torch.nn.Linear(d, h)
        self.dec = torch.nn.Linear(h, d)
        self.k = k

    def forward(self, x):
        pre = self.enc(x)
        v, i = pre.topk(self.k, dim=-1)
        acts = torch.zeros_like(pre).scatter(-1, i, v)
        return self.dec(acts), acts


def collect(model, X, layer):
    caps = {}
    h = model.blocks[layer].register_forward_hook(lambda m, i, o: caps.__setitem__("x", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"].reshape(-1, model.d).numpy()


def train_sae(A, d, h=576, k=16, steps=1500, seed=0):
    torch.manual_seed(seed)
    mu = A.mean(0)
    sd = A.std(0) + 1e-6
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    sae = SAE(d, h, k)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3)
    rng = np.random.RandomState(seed)
    for _ in range(steps):
        x = Z[torch.tensor(rng.randint(0, len(Z), 512))]
        xhat, _ = sae(x)
        loss = F.mse_loss(xhat, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return sae, mu, sd, float(loss)


def analyze_features(sae, mu, sd, A, pos_ids, text, window_starts):
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        _, acts = sae(Z)
    acts = acts.numpy()
    feats = []
    for j in range(acts.shape[1]):
        mask = acts[:, j] > 1e-6
        n = int(mask.sum())
        if n < 12:
            continue
        chars = np.bincount(pos_ids[mask], minlength=len(VOCAB))
        purity = float(chars.max() / n)
        top_chars = [VOCAB[int(i)] for i in np.argsort(-chars)[:5] if chars[i] > 0]
        # contexts: for top-activation positions take preceding 10 chars of the window text
        idxs = np.argsort(-acts[:, j])[:5]
        ctxs = []
        for idx in idxs:
            w = int(idx // CTX)
            p = int(idx % CTX)
            start = window_starts[w]
            ctxs.append(text[max(0, start + p - 10):start + p + 1])
        # logit lens on the decoder direction
        dirv = torch.tensor(sd * sae.dec.weight[:, j].detach().numpy(), dtype=torch.float32)
        with torch.no_grad():
            lg = model_global.head(model_global.ln_f(dirv.unsqueeze(0)))[0]
            promot = torch.softmax(lg, -1)
            top_prom = [(VOCAB[int(i)], float(promot[i])) for i in torch.topk(promot, 5).indices]
        feats.append({"feature": j, "count": n, "purity": purity, "top_chars": top_chars,
                      "contexts": ctxs, "promoted": top_prom,
                      "score": float(acts[mask, j].mean() * purity)})
    feats.sort(key=lambda r: -r["score"])
    return feats


model_global = None


def make_hook(sae, mu, sd, j, target_value, dirv):
    mu_t = torch.tensor(mu, dtype=torch.float32)
    sd_t = torch.tensor(sd, dtype=torch.float32)

    def hook(m, inp, out):
        z = (out - mu_t) / sd_t
        a = sae.enc(z)[..., j]
        return out + (target_value - a).unsqueeze(-1) * dirv
    return hook


@torch.no_grad()
def generate(model, prompt, n=110, temperature=0.85, hook=None, layer=0):
    ids = [STOI[c] for c in prompt if c in STOI]
    x = torch.tensor([ids[-CTX:]])
    out = list(ids)
    h = model.blocks[layer].register_forward_hook(hook) if hook is not None else None
    for _ in range(n):
        logits = model(x[:, -CTX:])[0, -1] / temperature
        v, idx = torch.topk(logits, 40)
        probs = torch.softmax(v, -1)
        nxt = int(idx[torch.multinomial(probs, 1)])
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    if h is not None:
        h.remove()
    return "".join(VOCAB[i] for i in out)


def main():
    global model_global
    model = load_model("gen_final")
    model_global = model
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    g = np.random.RandomState(0)
    starts = g.randint(0, len(train_ids) - CTX - 1, 40)
    X = torch.tensor([train_ids[s:s + CTX] for s in starts])
    pos_ids = X.numpy().reshape(-1)
    layer = 0
    A = collect(model, X, layer)
    sae, mu, sd, loss = train_sae(A, model.d)
    feats = analyze_features(sae, mu, sd, A, pos_ids, train, starts)
    print("SAE loss", loss, "features", len(feats), flush=True)
    print("TOP FEATURES:", json.dumps(feats[:10], ensure_ascii=False)[:1500], flush=True)

    # choose 3 features for steering: highest score, plus one space-feature
    chosen = []
    seen_space = False
    for f in feats:
        if " " in f["top_chars"] and not seen_space:
            chosen.append(f); seen_space = True
        elif len(chosen) >= 3:
            break
        elif not any(f["feature"] == c["feature"] for c in chosen):
            chosen.append(f)
        if len(chosen) == 3:
            break

    prompts = ["اللغة العربية", "الرياضيات"]
    generations = {}
    for f in chosen[:2]:
        j = f["feature"]
        dirv = torch.tensor(sd * sae.dec.weight[:, j].detach().numpy(), dtype=torch.float32)
        Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            pre = sae.enc(Z)
        maxact = float(pre[:, j].max())
        hook = make_hook(sae, mu, sd, j, 3 * maxact, dirv)
        for p in prompts:
            base = generate(model, p)
            steered = generate(model, p, hook=hook, layer=layer)
            generations[f"feature{j}_{p}"] = {"feature": j, "top_chars": f["top_chars"],
                                              "contexts": f["contexts"], "promoted": f["promoted"],
                                              "base": base, "steered": steered}
            print(f"=== FEATURE {j} | prompt {p} ===")
            print("BASE   :", base[:110], flush=True)
            print("STEERED:", steered[:110], flush=True)

    # figure 28: feature table + example activation/char profile
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    ax.axis("off")
    rows = feats[:12]
    lines = ["Feature | purity | top chars | top promoted"]
    for f in rows:
        prom = " ".join(p[0] for p in f["promoted"][:3])
        lines.append(f"f{f['feature']:4d} | {f['purity']:.2f} | {' '.join(f['top_chars'][:3])} | {prom}")
    ax.text(0.01, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=9)
    ax.set_title(ar("أفضل ميزات SAE: نقاء، حروف مُشعِلة، وحروف يرفعها logit lens"))

    ax = axes[1]
    f0 = chosen[0]
    j = f0["feature"]
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        _, acts = sae(Z)
    acts = acts.numpy()
    order = np.argsort(-acts[:, j])[:30]
    chars = [VOCAB[int(pos_ids[i])] for i in order]
    ax.bar(range(30), acts[order, j])
    ax.set_xticks(range(30))
    ax.set_xticklabels([ar(c) for c in chars], fontsize=9)
    ax.set_ylabel(ar("تفعيل الميزة"))
    ax.set_title(ar(f"أقوى 30 تفعيلًا للميزة f{j} مع الرمز المُشعِل"))
    fig.suptitle(ar("الشكل 28 — تسمية ميزات SAE وتوجيه التوليد العربي"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig28_sae_arabic_steering.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_sae_steer.json"), "w", encoding="utf-8") as f:
        json.dump({"sae_loss": loss, "features": feats, "chosen": [c["feature"] for c in chosen],
                   "generations": generations}, f, ensure_ascii=False, indent=1)
    print("SAE_STEER_DONE", flush=True)


if __name__ == "__main__":
    main()
