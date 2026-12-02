"""exp_gen/analyze.py — Phase 2 analysis:
 1) held-out generalization vs unigram/bigram/trigram baselines (was the flaw fixed?)
 2) induction-head measurement (real in-context circuits?)
 3) SAE features on the generalized model + causal clamp
 4) surgical ROME edit on a held-out probe (no head touch, no retraining)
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
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
C_MAIN, C_ACC, C_GREEN = "#1f4e79", "#c0392b", "#1e8449"

VOCAB = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))
STOI = {c: i for i, c in enumerate(VOCAB)}
V = len(VOCAB)
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
CTX = CFG["ctx"]


def read(p):
    return open(os.path.join(HERE, p), "r", encoding="utf-8").read()


def ar(s):
    import arabic_reshaper
    from bidi.algorithm import get_display
    try:
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def load_model():
    ck = torch.load(os.path.join(MODELS, "gen_final.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    m = CharGPT(c["vocab_size"], c["d"], c["n_layer"], c["n_head"], c["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def sample_windows(ids, n, seed):
    g = np.random.RandomState(seed)
    starts = g.randint(0, len(ids) - CTX - 1, n)
    X = torch.tensor([ids[s:s + CTX] for s in starts])
    Y = torch.tensor([ids[s + 1:s + 1 + CTX] for s in starts])
    return X, Y


@torch.no_grad()
def eval_windows(model, X, Y):
    model.eval()
    tot, cnt, corr = 0.0, 0, 0
    for i in range(0, len(X), 21):
        lg, loss = model(X[i:i + 21], Y[i:i + 21])
        tot += float(loss) * Y[i:i + 21].numel()
        cnt += Y[i:i + 21].numel()
        corr += int((lg.argmax(-1) == Y[i:i + 21]).sum())
    return tot / cnt, corr / cnt


def baseline_tables(train_ids):
    V = len(VOCAB)
    N = np.zeros((V, V))
    uni = np.bincount(train_ids, minlength=V)
    tri = {}
    for a, b, c in zip(train_ids[:-2], train_ids[1:-1], train_ids[2:]):
        key = (a, b)
        if key not in tri:
            tri[key] = np.zeros(V)
        tri[key][c] += 1
    for a, b in zip(train_ids[:-1], train_ids[1:]):
        N[a, b] += 1
    return N, uni, tri


def baselines_acc(X, Y, N, uni, tri):
    Xn = X.numpy()
    Yn = Y.numpy()
    prev1 = Xn[:, :-1].reshape(-1)
    y1 = Yn[:, :-1].reshape(-1)
    acc_uni = float((np.argmax(uni) == y1).mean())
    acc_bi = float((N[prev1].argmax(1) == y1).mean())
    prev2 = Xn[:, :-2].reshape(-1)
    prev1b = Xn[:, 1:-1].reshape(-1)
    y2 = Yn[:, :-2].reshape(-1)
    ok = 0
    for a, b, c in zip(prev2, prev1b, y2):
        arr = tri.get((int(a), int(b)))
        ok += int(arr is not None and int(np.argmax(arr)) == int(c))
    return {"unigram": acc_uni, "bigram": acc_bi, "trigram": ok / len(y2)}


@torch.no_grad()
def attention_roles(model, window_ids):
    inp = torch.tensor([window_ids])
    lg, atts = model(inp, return_attn=True)
    T = inp.shape[1]
    roles = []
    for L in range(model.n_layer):
        at = atts[L][0].numpy()
        for h in range(model.n_head):
            prev = float(np.mean([at[h, i, i - 1] for i in range(1, T)]))
            vals = []
            for i in range(2, T):
                js = [j for j in range(0, i - 1) if window_ids[j] == window_ids[i]]
                if js:
                    vals.append(at[h, i, js[-1] + 1])
            ind = float(np.mean(vals)) if vals else 0.0
            roles.append({"layer": L, "head": h, "prev_token": prev, "induction": ind})
    return roles


def collect_acts(model, X, layer):
    caps = {}
    h = model.blocks[layer].register_forward_hook(lambda m, i, o: caps.__setitem__("x", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    return caps["x"].reshape(-1, model.d).numpy()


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


def train_sae(A, d, h=288, k=12, steps=900, seed=0):
    torch.manual_seed(seed)
    mu = A.mean(0)
    sd = A.std(0) + 1e-6
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    sae = SAE(d, h, k)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3)
    rng = np.random.RandomState(seed)
    for _ in range(steps):
        x = Z[torch.tensor(rng.randint(0, len(Z), 256))]
        xhat, _ = sae(x)
        loss = F.mse_loss(xhat, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return sae, mu, sd, float(loss)


def sae_features(sae, mu, sd, A, pos_ids, top=6):
    Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        _, acts = sae(Z)
    acts = acts.numpy()
    feats = []
    for j in range(acts.shape[1]):
        mask = acts[:, j] > 1e-6
        n = int(mask.sum())
        if n < 8:
            continue
        chars = np.bincount(pos_ids[mask], minlength=V)
        purity = float(chars.max() / n)
        top_chars = [VOCAB[int(i)] for i in np.argsort(-chars)[:3] if chars[i] > 0]
        feats.append({"feature": j, "count": n, "purity": purity, "top_chars": top_chars,
                      "score": float(acts[mask, j].mean() * purity)})
    feats.sort(key=lambda r: -r["score"])
    return feats[:top], acts


def clamp_effect(model, sae, mu, sd, acts, layer, j, base_pred, X, mode="amp"):
    mu_t = torch.tensor(mu, dtype=torch.float32)
    sd_t = torch.tensor(sd, dtype=torch.float32)
    dirv = torch.tensor(sd * sae.dec.weight[:, j].detach().numpy(), dtype=torch.float32)
    cur = float(acts[:, j].max())

    def hook(m, inp, out):
        z = (out - mu_t) / sd_t
        a = sae.enc(z)[..., j]
        tgt = torch.zeros_like(a) if mode == "zero" else torch.full_like(a, 3 * cur)
        return out + (tgt - a).unsqueeze(-1) * dirv

    h = model.blocks[layer].register_forward_hook(hook)
    with torch.no_grad():
        lg = model(X)
    h.remove()
    changed = (lg.argmax(-1) != base_pred)
    return float(changed.float().mean() * 100)


# ---------------- ROME ----------------
def capture_mlp(model, X, layer):
    caps = {}

    def pre(m, inp):
        caps["xb"] = inp[0].detach()

    def post(m, inp, out):
        caps["xa"] = out.detach()

    def act(m, i, o):
        caps["h"] = o.detach()

    hs = [model.blocks[layer].register_forward_pre_hook(pre),
          model.blocks[layer].register_forward_hook(post),
          model.blocks[layer].act.register_forward_hook(act)]
    with torch.no_grad():
        lg = model(X)
    for h in hs:
        h.remove()
    return lg, caps["xb"], caps["xa"], caps["h"]


def grad_dir(model, xb, xa, layer, probe, target):
    b, t = probe
    m_leaf = (xa - xb)[b, t].detach().clone().requires_grad_(True)
    x = xb[b, t].detach() + m_leaf
    logits = model.head(model.ln_f(x.unsqueeze(0)))[0]
    loss = -logits[target]
    loss.backward()
    return m_leaf.grad.detach().clone()


def rome(model, layer, probe, target, margin, lam_rel=0.02, Xkeys=None):
    lg, xb, xa, h = capture_mlp(model, Xkeys, layer)
    K = h.reshape(-1, h.shape[-1])
    C = (K.T @ K) / len(K)
    lam = lam_rel * float(torch.diag(C).mean())
    Cinv = torch.linalg.inv(C + lam * torch.eye(C.shape[0]))
    k_star = h[probe[0], probe[1]].detach()
    g = grad_dir(model, xb, xa, layer, probe, target)
    v = -g / (g.norm() + 1e-12)
    alpha = margin / max(float(g.norm()), 1e-9)
    w = Cinv.double() @ k_star.double()
    denom = float(k_star.double() @ w)
    dW = (alpha * torch.outer(v.double(), w) / max(denom, 1e-10)).float()
    m2, _ = load_model()
    with torch.no_grad():
        m2.blocks[layer].fc2.weight.data.add_(dW)
    return m2


def main():
    model, ck = load_model()
    train, val = read("train.txt"), read("val.txt")
    train_ids = [STOI[c] for c in train]
    val_ids = [STOI[c] for c in val]
    results = {"final_ckpt": ck["final"]}

    # ---------- 1) generalization vs baselines ----------
    Xv, Yv = sample_windows(val_ids, 64, seed=999)
    Xt, Yt = sample_windows(train_ids, 64, seed=7)
    vloss, vacc = eval_windows(model, Xv, Yv)
    tloss, tacc = eval_windows(model, Xt, Yt)
    N, uni, tri = baseline_tables(train_ids)
    base_v = baselines_acc(Xv, Yv, N, uni, tri)
    base_t = baselines_acc(Xt, Yt, N, uni, tri)
    results["generalization"] = {"val": {"model": vacc, **base_v, "loss": vloss},
                                 "train": {"model": tacc, **base_t, "loss": tloss}}
    print("GENERALIZATION:", json.dumps(results["generalization"], ensure_ascii=False), flush=True)

    # ---------- 2) induction heads ----------
    roles_all = []
    for seed in range(4):
        ids = [val_ids[s] for s in np.random.RandomState(seed).randint(0, len(val_ids) - CTX, 1)]
        # build one val window
        g = np.random.RandomState(100 + seed)
        s = int(g.randint(0, len(val_ids) - CTX - 1))
        roles_all.append(attention_roles(model, val_ids[s:s + CTX]))
    # average
    avg = {}
    for roles in roles_all:
        for r in roles:
            key = (r["layer"], r["head"])
            avg.setdefault(key, []).append((r["prev_token"], r["induction"]))
    roles = [{"layer": L, "head": h,
              "prev_token": float(np.mean([x[0] for x in v])),
              "induction": float(np.mean([x[1] for x in v]))}
             for (L, h), v in sorted(avg.items())]
    best_ind = max(roles, key=lambda r: r["induction"])
    best_prev = max(roles, key=lambda r: r["prev_token"])
    results["induction"] = {"roles": roles, "best_induction": best_ind, "best_prev": best_prev}
    print("INDUCTION best:", json.dumps(best_ind, ensure_ascii=False),
          "| prev best:", json.dumps(best_prev, ensure_ascii=False), flush=True)

    # ---------- 3) SAE ----------
    Xs, Ys = sample_windows(val_ids, 16, seed=5)
    pos_ids = Xs.numpy().reshape(-1)
    with torch.no_grad():
        base_pred = model(Xs).argmax(-1)
    sae_results = {}
    for layer in (0, 3):
        A = collect_acts(model, Xs, layer)
        sae, mu, sd, loss = train_sae(A, model.d)
        feats, acts = sae_features(sae, mu, sd, A, pos_ids)
        cl = []
        for f in feats[:4]:
            eff = clamp_effect(model, sae, mu, sd, acts, layer, f["feature"], base_pred, Xs)
            cl.append({"feature": f["feature"], "top_chars": f["top_chars"],
                       "purity": f["purity"], "clamp_flip_pct": eff})
        # random feature control
        used = {f["feature"] for f in feats}
        jr = next(j for j in range(sae.enc.out_features) if j not in used)
        rnd = clamp_effect(model, sae, mu, sd, acts, layer, jr, base_pred, Xs)
        sae_results[f"layer{layer}"] = {"loss": loss, "features": feats,
                                        "clamp": cl, "random_clamp_flip_pct": rnd}
        print(f"SAE layer{layer}: loss={loss:.4f} top={feats[0] if feats else None}",
              flush=True)
    results["sae"] = sae_results

    # ---------- 4) ROME on held-out probe ----------
    Xk, _ = sample_windows(val_ids, 8, seed=11)
    with torch.no_grad():
        lg = model(Xk)
    base_pred = lg.argmax(-1)
    probe = (0, 120)
    top = int(lg[probe].argmax())
    probs = torch.softmax(lg[probe], -1)
    target = int(torch.topk(probs, 10).indices[5])
    best = None
    for margin in [20, 30, 40, 50]:
        m2 = rome(model, 3, probe, target, margin, Xkeys=Xk)
        with torch.no_grad():
            lg2 = m2(Xk)
            lgv2 = m2(Xv)
        pr = torch.softmax(lg2[probe[0], probe[1]], -1)
        changed = (lg2.argmax(-1) != base_pred)
        mask = torch.ones_like(changed, dtype=torch.bool); mask[probe[0], probe[1]] = False
        side = int((changed & mask).sum())
        # side effects on val windows (unseen)
        with torch.no_grad():
            basev = model(Xv).argmax(-1)
        sidev = int((lgv2.argmax(-1) != basev).sum())
        row = {"margin": margin, "target_prob": float(pr[target]),
               "pred": VOCAB[int(lg2[probe[0], probe[1]].argmax())],
               "base_prob": float(probs[target]), "side_same_window": side,
               "side_val_positions": sidev, "val_positions": int(Xv.numel())}
        print("ROME", json.dumps(row, ensure_ascii=False), flush=True)
        if best is None or row["target_prob"] > best["target_prob"]:
            best = row
    results["rome"] = {"probe": list(probe), "target": VOCAB[target], "best": best}

    # ---------- figures ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    names = [ar("أكثر حرف"), ar("ثنائي"), ar("ثلاثي"), ar("النموذج")]
    tr = [base_t["unigram"], base_t["bigram"], base_t["trigram"], tacc]
    va = [base_v["unigram"], base_v["bigram"], base_v["trigram"], vacc]
    x = np.arange(4)
    ax.bar(x - 0.2, tr, 0.4, label=ar("تدريب"), color=C_MAIN)
    ax.bar(x + 0.2, va, 0.4, label=ar("محجوز"), color=C_ACC)
    for i in range(4):
        ax.text(x[i] - 0.2, tr[i] + 0.02, f"{tr[i] * 100:.0f}%", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, va[i] + 0.02, f"{va[i] * 100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(ar("دقة الحرف التالي"))
    ax.set_title(ar("exp_gen: هل تحسّن التعميم بعد إصلاح العشوائية؟"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    M = np.zeros((4, 4))
    for r in roles:
        M[r["layer"], r["head"]] = r["induction"]
    im = ax.imshow(M, cmap="magma")
    for L in range(4):
        for h in range(4):
            ax.text(h, L, f"{M[L, h]:.3f}", ha="center", va="center",
                    color="white" if M[L, h] < M.max() * 0.6 else "black", fontsize=9)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xlabel(ar("رأس"))
    ax.set_ylabel(ar("طبقة"))
    ax.set_title(ar("قوة رؤوس الاستقراء (induction) على نص محجوز"))
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle(ar("الشكل 23 — التعميم ورؤوس الاستقراء في exp_gen"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig23_gen_generalization.png"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    feats = sae_results["layer0"]["features"]
    ax.bar(range(len(feats)), [f["purity"] for f in feats], color=C_MAIN)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([f"f{f['feature']}: {''.join(f['top_chars'][:2])}" for f in feats],
                       rotation=30, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(ar("SAE على النموذج المُعمَّم: ميزات أحادية المعنى"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    cl = sae_results["layer0"]["clamp"]
    vals = [c["clamp_flip_pct"] for c in cl] + [sae_results["layer0"]["random_clamp_flip_pct"]]
    ax.bar(range(len(vals)), vals, color=[C_ACC] * len(cl) + ["gray"])
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([f"f{c['feature']}" for c in cl] + ["random"], fontsize=8)
    ax.set_ylabel(ar("% تغيّر التنبؤ بعد clamp"))
    ax.set_title(ar("التوجيه السببي لميزة واحدة"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 24 — ميزات SAE على exp_gen"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig24_gen_sae.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_gen.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("GEN_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
