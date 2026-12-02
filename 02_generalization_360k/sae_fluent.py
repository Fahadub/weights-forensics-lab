"""exp_gen/sae_fluent.py — Wall 4 fix: ReLU-TopK SAE on layers 2 & 3 with
unit-norm decoder columns, feature naming by Arabic contexts, and SOFT steering
(+1.5σ / +3.0σ) preserving fluent Arabic.
"""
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
VOCAB = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))
STOI = {c: i for i, c in enumerate(VOCAB)}
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
CTX = CFG["ctx"]
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 150,
                     "figure.autolayout": True})
C_MAIN, C_ACC = "#1f4e79", "#c0392b"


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
        pre = F.relu(self.enc(x))
        v, i = torch.topk(pre, self.k, dim=-1)
        acts = torch.zeros_like(pre).scatter(-1, i, v)
        xhat = self.dec(acts)
        return xhat, acts


def train_sae(A, d, h=576, k=12, steps=1500, seed=0):
    torch.manual_seed(seed)
    mu = A.mean(0)
    sd = A.std(0) + 1e-6
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    sae = SAE(d, h, k)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3)
    rng = np.random.RandomState(seed)
    for step in range(steps):
        x = Z[torch.tensor(rng.randint(0, len(Z), 512))]
        xhat, _ = sae(x)
        loss = F.mse_loss(xhat, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.dec.weight.data /= (sae.dec.weight.data.norm(dim=0, keepdim=True) + 1e-8)
    return sae, mu, sd, float(loss)


def collect(model, X, layer):
    caps = {}
    h = model.blocks[layer].register_forward_hook(lambda m, i, o: caps.__setitem__("x", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"].reshape(-1, model.d).numpy()


def feature_contexts(sae, mu, sd, A, ids, starts, text, topk=5):
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        _, acts = sae(Z)
    acts = acts.numpy()
    feats = []
    for j in range(acts.shape[1]):
        mask = acts[:, j] > 1e-6
        n = int(mask.sum())
        if n < 15:
            continue
        chars = np.bincount(ids[mask], minlength=len(VOCAB))
        purity = float(chars.max() / n)
        idxs = np.argsort(-acts[:, j])[:topk]
        ctxs = []
        for idx in idxs:
            w = int(idx // CTX); p = int(idx % CTX)
            ctxs.append(text[max(0, starts[w] + p - 12):starts[w] + p + 1])
        def contains_any(s, pats):
            return any(p in s for p in pats)
        cats = {
            "definite": sum(1 for c in ctxs if "ال" in c[-6:]),
            "prep": sum(1 for c in ctxs if contains_any(c[-8:], ["في", "من", "على", "إلى", "عن", " بـ", " لـ"])),
            "taa": sum(1 for c in ctxs if c.endswith("ة")),
            "punct": sum(1 for c in ctxs if c and c[-1] in "،.؟:؛"),
        }
        cat = max(cats, key=cats.get)
        feats.append({"feature": j, "count": n, "purity": purity,
                      "top_chars": [VOCAB[int(i)] for i in np.argsort(-chars)[:4] if chars[i] > 0],
                      "contexts": ctxs, "category": cat,
                      "cat_hits": cats, "mean_act": float(acts[mask, j].mean()),
                      "std_act": float(acts[:, j].std()),
                      "score": float(acts[mask, j].mean() * purity)})
    feats.sort(key=lambda r: -r["score"])
    return feats, acts


def generate(model, prompt, n=100, temperature=0.85, hook=None, layer=2):
    ids = [STOI[c] for c in prompt if c in STOI]
    x = torch.tensor([ids[-CTX:]])
    out = list(ids)
    h = model.blocks[layer].register_forward_hook(hook) if hook is not None else None
    with torch.no_grad():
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


def perplexity(model, text):
    ids = [STOI.get(c, 0) for c in text]
    if len(ids) < 20:
        return float("nan")
    ids = torch.tensor(ids[:CTX + 1])
    with torch.no_grad():
        _, loss = model(ids.unsqueeze(0)[:, :-1], ids.unsqueeze(0)[:, 1:])
    return float(torch.exp(loss))


def pattern_stats(text):
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    return {"definite": text.count(" ال"), "taa": text.count("ة"),
            "punct": sum(text.count(c) for c in "،.؟"),
            "arabic_ratio": arabic / max(len(text), 1)}


def make_hook(sae, mu, sd, j, target_val, dirv):
    mu_t = torch.tensor(mu); sd_t = torch.tensor(sd)

    def hook(m, inp, out):
        z = (out - mu_t) / sd_t
        a = sae.enc(z)[..., j]
        return out + (target_val - a).unsqueeze(-1) * dirv
    return hook


def main():
    model = load_model("gen_final")
    train = open(os.path.join(HERE, "train.txt"), encoding="utf-8").read()
    train_ids = [STOI[c] for c in train]
    g = np.random.RandomState(0)
    starts = g.randint(0, len(train_ids) - CTX - 1, 40)
    X = torch.tensor([train_ids[s:s + CTX] for s in starts])
    ids = X.numpy().reshape(-1)
    results = {}
    for layer in (2, 3):
        A = collect(model, X, layer)
        sae, mu, sd, loss = train_sae(A, model.d)
        feats, acts = feature_contexts(sae, mu, sd, A, ids, starts, train)
        results[f"layer{layer}"] = {"loss": loss, "features": feats[:20]}
        print(f"layer {layer}: loss={loss:.4f} features={len(feats)}", flush=True)
        for f in feats[:6]:
            print("  f", f["feature"], f["category"], f["top_chars"], f["contexts"][:2], flush=True)

    # soft steering with a chosen feature from layer 2 (prefer definite/taa/punct)
    layer = 2
    sae, mu, sd, _ = train_sae(collect(model, X, layer), model.d)
    feats, acts = feature_contexts(sae, mu, sd, collect(model, X, layer), ids, starts, train)
    chosen = None
    for cat in ("definite", "taa", "punct", "prep"):
        for f in feats:
            if f["category"] == cat:
                chosen = f
                break
        if chosen:
            break
    j = chosen["feature"]
    dirv = torch.tensor(sd * sae.dec.weight[:, j].detach().numpy(), dtype=torch.float32)
    mean_act = chosen["mean_act"]
    sd_act = chosen["std_act"]
    prompts = ["اللغة العربية", "الرياضيات"]
    gen = {}
    for k in (0.0, 1.5, 3.0):
        hook = None
        if k > 0:
            target = mean_act + k * sd_act
            hook = make_hook(sae, mu, sd, j, target, dirv)
        for p in prompts:
            txt = generate(model, p, hook=hook, layer=layer)
            st = pattern_stats(txt)
            gen[f"k{k}_{p}"] = {"text": txt, "perplexity": perplexity(model, txt), **st}
            print(f"k={k} prompt={p}: ppl={gen[f'k{k}_{p}']['perplexity']:.2f} "
                  f"def={st['definite']} taa={st['taa']} punct={st['punct']} arab={st['arabic_ratio']:.2f}",
                  flush=True)
            print("   ", txt[:110], flush=True)
    results["steering"] = {"feature": chosen, "generations": gen}

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ks = [0.0, 1.5, 3.0]
    ppls = [np.mean([gen[f"k{k}_{p}"]["perplexity"] for p in prompts]) for k in ks]
    ax.plot(ks, ppls, "o-", color=C_MAIN)
    ax.set_xlabel(ar("قوة التوجيه (σ)"))
    ax.set_ylabel(ar("perplexity للنص المولَّد"))
    ax.set_title(ar("الطلاقة تحت التوجيه الناعم"))
    ax.grid(alpha=0.3)
    ax = axes[1]
    cats = ["definite", "taa", "punct"]
    width = 0.25
    for i, k in enumerate(ks):
        vals = [np.mean([gen[f"k{k}_{p}"][c] for p in prompts]) for c in cats]
        ax.bar(np.arange(len(cats)) + i * width, vals, width, label=f"+{k}σ")
    ax.set_xticks(np.arange(len(cats)) + width)
    ax.set_xticklabels([ar("الـ التعريف"), ar("تاء مربوطة"), ar("ترقيم")], fontsize=9)
    ax.set_ylabel(ar("متوسط التكرار في النص المولَّد"))
    ax.set_title(ar(f"تغيّر السمة اللغوية — ميزة f{j} ({chosen['category']})"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 28 المصحّح — توجيه ناعم لميزة SAE مع حفظ الطلاقة العربية"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig28_fluent_arabic_steering.png"))
    plt.close(fig)
    with open(os.path.join(ART, "results_sae_fluent.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("SAE_FLUENT_DONE", flush=True)


if __name__ == "__main__":
    main()
