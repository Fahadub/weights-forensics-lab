"""Analysis part 2: attention heads, neurons, causal ablation, weight editing,
seed consistency, and model-vs-empirical statistics."""
import os
import sys
import json
import copy
import glob

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze1 as a1
from analyze1 import ar, load_json, read_texts, load_final, make_windows, model_transition_matrix
from model import CharGPT

ART = os.path.join(HERE, "artifacts")
FIG = os.path.join(HERE, "figs")
MODELS = os.path.join(HERE, "models")
SNAPS = os.path.join(HERE, "snapshots")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.autolayout": True,
})
C_MAIN, C_ACC, C_GREEN = "#1f4e79", "#c0392b", "#1e8449"


# ------------------------------------------------------------------ helpers
def build_val(raw_ids, train_len, ctx, n=400):
    xs, ys = [], []
    end = min(train_len + n, len(raw_ids))
    for t in range(train_len, end):
        xs.append(raw_ids[t - ctx:t])
        ys.append(raw_ids[t])
    return torch.tensor(xs), torch.tensor(ys)


def forward_loss(model, X, Y):
    model.eval()
    with torch.no_grad():
        if X.shape[0] > 32:
            tot, cnt = 0.0, 0
            for i in range(0, X.shape[0], 32):
                _, l = model(X[i:i + 32], Y[i:i + 32])
                tot += float(l) * Y[i:i + 32].numel()
                cnt += Y[i:i + 32].numel()
            return tot / cnt
        _, l = model(X, Y)
        return float(l)


def val_loss(model, VX, VY):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, VX.shape[0], 32):
            logits = model(VX[i:i + 32])
            pred = logits[:, -1, :]
            l = F.cross_entropy(pred, VY[i:i + 32], reduction="sum")
            tot += float(l)
            cnt += VY[i:i + 32].numel()
    return tot / cnt


def eval_logits(model, X):
    model.eval()
    with torch.no_grad():
        return model(X)


def effect_metrics(model, X, Y, base_logits):
    """Sensitive causal metrics: the CE loss is saturated (~0.001), so use KL,
    prediction-change % and accuracy delta to expose hidden damage."""
    logits = eval_logits(model, X)
    V = base_logits.size(-1)
    base_l = F.cross_entropy(base_logits.reshape(-1, V), Y.reshape(-1))
    new_l = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1))
    bp = torch.softmax(base_logits, -1)
    np_ = torch.softmax(logits, -1)
    kl = float((bp * (torch.log(bp + 1e-12) - torch.log(np_ + 1e-12))).sum(-1).mean())
    change = float((base_logits.argmax(-1) != logits.argmax(-1)).float().mean())
    acc = float((logits.argmax(-1) == Y).float().mean())
    base_acc = float((base_logits.argmax(-1) == Y).float().mean())
    return {"d_loss": float(new_l - base_l), "d_acc": acc - base_acc, "kl": kl, "change_pct": change}


def softmax_np(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


# ------------------------------------------------------------------ fig 6
def attention_stats(model, ids):
    inp = torch.tensor(ids).unsqueeze(0)
    with torch.no_grad():
        logits, atts = model(inp, return_attn=True)
    A = [a[0].numpy() for a in atts]
    out = []
    for L, at in enumerate(A):
        nh, T, _ = at.shape
        prev, self_, sink, ent, ind, copy_ = [], [], [], [], [], []
        for h in range(nh):
            prev.append(np.mean([at[h, i, i - 1] for i in range(1, T)]))
            self_.append(np.mean([at[h, i, i] for i in range(T)]))
            sink.append(at[h, :, 0].mean())
            ent.append(float(-(at[h] * np.log(at[h] + 1e-12)).sum(-1).mean()))
            vals_i, vals_c = [], []
            for i in range(2, T):
                js = [j for j in range(0, i - 1) if ids[j] == ids[i]]
                if js:
                    j = js[-1]
                    vals_i.append(at[h, i, j + 1])
                    vals_c.append(at[h, i, j])
            ind.append(float(np.mean(vals_i)) if vals_i else 0.0)
            copy_.append(float(np.mean(vals_c)) if vals_c else 0.0)
        out.append({"prev": np.array(prev), "self": np.array(self_), "sink": np.array(sink),
                    "entropy": np.array(ent), "induction": np.array(ind), "copy": np.array(copy_)})
    return A, out


def fig_attention(model, vocab, train_ids):
    ids = train_ids[-256:]
    A, stats = attention_stats(model, ids)
    fig, axes = plt.subplots(4, 4, figsize=(11, 10))
    for L in range(4):
        for h in range(4):
            ax = axes[L, h]
            at = np.sqrt(A[L][h])
            ax.imshow(at, cmap="viridis", vmin=0, vmax=1, origin="upper", aspect="auto")
            st = stats[L]
            ax.set_title(f"L{L}H{h} | prev={st['prev'][h]:.2f} ind={st['induction'][h]:.2f}",
                         fontsize=7.5, fontname="DejaVu Sans")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(ar("الشكل 6 — 16 رأس انتباه (طبقة×رأس) على آخر 256 حرفًا: أين ينظر كل رأس؟"), fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG, "fig06_attention_heads.png"))
    plt.close(fig)

    # aggregate role table
    roles = []
    for L in range(4):
        for h in range(4):
            roles.append({"layer": L, "head": h,
                          "prev": float(stats[L]["prev"][h]), "induction": float(stats[L]["induction"][h]),
                          "copy": float(stats[L]["copy"][h]), "entropy": float(stats[L]["entropy"][h]),
                          "self": float(stats[L]["self"][h]), "sink": float(stats[L]["sink"][h])})
    best_prev = max(roles, key=lambda r: r["prev"])
    best_ind = max(roles, key=lambda r: r["induction"])
    return {"roles": roles, "best_prev_head": best_prev, "best_induction_head": best_ind, "window_chars": 256}


# ------------------------------------------------------------------ fig 7
def head_ablation(model, X, Y, base_logits):
    d = model.d
    hd = d // model.n_head
    res = []
    for L in range(model.n_layer):
        W = model.blocks[L].proj.weight
        for h in range(model.n_head):
            orig = W.data[h * hd:(h + 1) * hd].clone()
            W.data[h * hd:(h + 1) * hd] = 0
            m = effect_metrics(model, X, Y, base_logits)
            W.data[h * hd:(h + 1) * hd] = orig
            res.append({"layer": L, "head": h, **m})
    res.sort(key=lambda r: -r["kl"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = [f"L{r['layer']}H{r['head']}" for r in res]
    cols = ["#1f4e79", "#2e86c1", "#e67e22", "#c0392b"][:model.n_layer]
    ax = axes[0]
    ax.bar(range(len(res)), [r["kl"] for r in res], color=[cols[r["layer"]] for r in res])
    ax.set_xticks(range(len(res)))
    ax.set_xticklabels(labels, rotation=60, fontsize=8)
    ax.set_ylabel("KL(baseline ‖ ablated)")
    ax.set_title(ar("تأثير حذف كل رأس على توزيع المخرجات"))
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar(range(len(res)), [r["change_pct"] * 100 for r in res], color=[cols[r["layer"]] for r in res])
    ax.set_xticks(range(len(res)))
    ax.set_xticklabels(labels, rotation=60, fontsize=8)
    ax.set_ylabel(ar("% المواضع التي تغيّر تنبؤها"))
    ax.set_title(ar("حذف الرأس: كم موضعًا تغيّر حرفه المتوقع؟"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 7 — حذف كل رأس انتباه على حدة: أين توجد المعلومات الحرجة؟"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig07_head_ablation.png"))
    plt.close(fig)
    return res


# ------------------------------------------------------------------ fig 8/9
def capture_activations(model, X):
    caps = {}
    handles = []
    for L in range(model.n_layer):
        def mk(L=L):
            def hook(m, inp, out):
                caps[L] = out.detach().numpy()
            return hook
        handles.append(model.blocks[L].act.register_forward_hook(mk()))
    with torch.no_grad():
        model(X)
    for h in handles:
        h.remove()
    return caps


def neuron_analysis(model, X, vocab, top_k=12):
    V = len(vocab)
    caps = capture_activations(model, X)
    ids = X.numpy().reshape(-1)
    W2 = {L: model.blocks[L].fc2.weight.detach().numpy() for L in range(model.n_layer)}
    U = model.head.weight.detach().numpy()
    selected = []
    for L in range(model.n_layer):
        A = np.maximum(caps[L].reshape(-1, caps[L].shape[-1]), 0.0)
        M = np.zeros((V, A.shape[1]))
        for c in range(V):
            sel = ids == c
            if sel.sum() > 0:
                M[c] = A[sel].mean(0)
        mean_all = M.mean(axis=0) + 1e-6
        maxc = M.max(axis=0)
        pref = M.argmax(axis=0)
        counts = np.array([np.sum(ids == c) for c in range(V)])
        sel_ratio = maxc / mean_all
        score = maxc * sel_ratio
        score[counts[pref] < 5] = 0.0
        score[maxc < 0.1] = 0.0
        cand = np.argsort(-score)[:3]
        for j in cand:
            j = int(j)
            if maxc[j] < 0.05:
                continue
            proj = U @ W2[L][:, j]
            top_next = np.argsort(-proj)[:3]
            selected.append({"layer": L, "neuron": j, "score": float(score[j]),
                             "max_act": float(maxc[j]), "selectivity": float(sel_ratio[j]),
                             "pref_char": vocab[int(pref[j])],
                             "top_next": [vocab[int(t)] for t in top_next],
                             "mean_act": float(mean_all[j])})
    selected.sort(key=lambda r: -r["score"])
    return selected, caps


def fig_neurons(model, X, vocab, selected):
    V = len(vocab)
    caps = capture_activations(model, X)
    ids = X.numpy().reshape(-1)
    # order chars by frequency
    freq = np.array([np.sum(ids == i) for i in range(V)])
    char_order = np.argsort(-freq)
    rows = selected[:12]
    mat = np.zeros((len(rows), V))
    for r, s in enumerate(rows):
        A = np.maximum(caps[s["layer"]].reshape(-1, caps[s["layer"]].shape[-1]), 0.0)
        m = np.zeros((V,))
        for c in range(V):
            sel = ids == c
            if sel.sum() > 0:
                m[c] = A[sel, s["neuron"]].mean()
        mat[r] = m
    mat = mat / (mat.max(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    im = ax.imshow(mat[:, char_order], aspect="auto", cmap="inferno", vmin=0, vmax=1)
    ax.set_xticks(range(V))
    ax.set_xticklabels([ar(vocab[int(i)]) for i in char_order], fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"L{s['layer']}#{s['neuron']} → {ar(s['pref_char'])}" for s in rows], fontsize=8)
    ax.set_title(ar("الشكل 8 — أعلى 12 نيورون تخصصًا: أي حرف يُشعل أي نيورون؟ (صفوف=نيورونات، أعمدة=رموز)"))
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label=ar("تفعيل نسبي"))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig08_neurons.png"))
    plt.close(fig)


def fig_ablations(model, X, Y, base_logits, valX, valY, selected, vocab):
    # layer knockout (zero all params of one block => block becomes identity)
    lres = []
    for L in range(model.n_layer):
        params = list(model.blocks[L].parameters())
        saves = [p.data.clone() for p in params]
        for p in params:
            p.data.zero_()
        m = effect_metrics(model, X, Y, base_logits)
        for p, s in zip(params, saves):
            p.data.copy_(s)
        lres.append({"layer": L, **m})
    lres.sort(key=lambda r: -r["kl"])

    # neuron ablations (top selective)
    nres = []
    for s in selected[:8]:
        L, j = s["layer"], s["neuron"]
        f1, f2 = model.blocks[L].fc1.weight, model.blocks[L].fc2.weight
        o1 = f1.data[j, :].clone()
        o2 = f2.data[:, j].clone()
        f1.data[j, :] = 0
        f2.data[:, j] = 0
        m = effect_metrics(model, X, Y, base_logits)
        f1.data[j, :] = o1
        f2.data[:, j] = o2
        nres.append({"label": f"L{L}#{j}", "pref": s["pref_char"], **m})
    nres.sort(key=lambda r: -r["kl"])

    # embedding-dimension ablation
    d = model.d
    ed = []
    E = model.tok.weight
    for j in range(d):
        orig = E.data[:, j].clone()
        E.data[:, j] = 0
        m = effect_metrics(model, X, Y, base_logits)
        E.data[:, j] = orig
        ed.append(m["kl"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    cols = ["#1f4e79", "#2e86c1", "#e67e22", "#c0392b"][:model.n_layer]
    ax.bar(range(model.n_layer), [r["kl"] for r in lres], color=cols)
    ax.set_xticks(range(model.n_layer))
    ax.set_xticklabels([f"layer {r['layer']}" for r in lres])
    ax.set_ylabel("KL")
    ax.set_title(ar("حذف طبقة كاملة (identity)"))
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(range(len(nres)), [r["kl"] for r in nres], color=C_ACC)
    ax.set_xticks(range(len(nres)))
    ax.set_xticklabels([r["label"] for r in nres], rotation=45, fontsize=8)
    ax.set_ylabel("KL")
    ax.set_title(ar("حذف نيورونات مخصصة"))
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    order = np.argsort(-np.array(ed))[:15]
    ax.bar(range(len(order)), [ed[i] for i in order], color=C_MAIN)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"d{i}" for i in order], rotation=45, fontsize=8)
    ax.set_ylabel("KL")
    ax.set_title(ar("حذف بُعد من الإمبدنغ: أهم 15"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 9 — أي وزن بالتحديد يهمّ؟ (KL: تغيّر التوزيع بعد الحذف)"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig09_neuron_dim_ablation.png"))
    plt.close(fig)
    return lres, nres, {"top_dims": [int(i) for i in order],
                        "top_deltas": [float(ed[i]) for i in order]}


# ------------------------------------------------------------------ fig 10
def fig_editing(model, vocab, train, train_ids, cfg):
    starts = a1.make_windows(train_ids, cfg["ctx"])[2]
    ids_all = torch.tensor([train_ids[s:s + cfg["ctx"]] for s in starts])
    base_logits_all = eval_logits(model, ids_all)
    probs_all = torch.softmax(base_logits_all, -1)
    best = None
    for w, s in enumerate(starts):
        for p in range(4, cfg["ctx"] - 1):
            t = s + p + 1
            if t >= len(train_ids):
                continue
            pr = float(probs_all[w, p, train_ids[t]])
            top = int(base_logits_all[w, p].argmax())
            if top == train_ids[t] and 0.5 <= pr <= 0.95:
                if best is None or pr > best[0]:
                    best = (pr, w, p, t)
    if best is None:
        # fallback: least-confident correct prediction (still a valid probe)
        for w, s in enumerate(starts):
            for p in range(4, cfg["ctx"] - 1):
                t = s + p + 1
                if t >= len(train_ids):
                    continue
                if int(base_logits_all[w, p].argmax()) == train_ids[t]:
                    pr = float(probs_all[w, p, train_ids[t]])
                    if best is None or pr < best[0]:
                        best = (pr, w, p, t)
    if best is None:
        best = (1.0, 0, 4, 5)
    pr, w, p, t = best
    ws = starts[w]
    ids = torch.tensor([train_ids[ws:ws + cfg["ctx"]]])
    probe = {"window": w, "pos": p, "target_idx": t,
             "context": train[ws:ws + p + 1], "target": vocab[train_ids[t]],
             "baseline_prob": pr}
    target = train_ids[t]

    def probs_of(m):
        with torch.no_grad():
            return torch.softmax(m(ids)[0][p], -1).numpy()

    base = probs_of(model)
    top1 = int(np.argmax(base))
    top_chars = [int(i) for i in np.argsort(-base)[:4]]
    other = [int(i) for i in np.argsort(-base) if int(i) != top1][0]

    res = {"probe": probe, "characters": {}, "deltas": {}}
    for c in top_chars:
        res["characters"][vocab[c]] = float(base[c])

    states = {"baseline": base}
    mcut = load_final("seed0")[0]
    with torch.no_grad():
        mcut.head.weight.data[top1] = 0.0
    states["cut_top1"] = probs_of(mcut)
    res["deltas"]["cut_prob_of_top1"] = [float(base[top1]), float(states["cut_top1"][top1])]

    mboost = load_final("seed0")[0]
    with torch.no_grad():
        mboost.head.weight.data[target] *= 3.0
    states["boost_target"] = probs_of(mboost)
    res["deltas"]["boost_prob_of_target"] = [float(base[target]), float(states["boost_target"][target])]

    mcopy = load_final("seed0")[0]
    with torch.no_grad():
        mcopy.head.weight.data[target] = mcopy.head.weight.data[other].clone()
    states["copy_other"] = probs_of(mcopy)
    res["deltas"]["copy_prob_of_target"] = [float(base[target]), float(states["copy_other"][target])]

    # interpolation init -> final
    init_ck = torch.load(os.path.join(SNAPS, "seed0", "step_0000.pt"), map_location="cpu", weights_only=False)
    fin_ck = torch.load(os.path.join(MODELS, "seed0_final.pt"), map_location="cpu", weights_only=False)
    init_sd = {k: v.float() for k, v in init_ck["model"].items()}
    fin_sd = {k: v.float() for k, v in fin_ck["model"].items()}
    model_i = CharGPT(cfg["vocab_size"], cfg["d"], cfg["n_layer"], cfg["n_head"], cfg["ctx"])
    alphas = np.linspace(0, 1, 21)
    losses = []
    X = torch.tensor([train_ids[s:s + cfg["ctx"]] for s in a1.make_windows(train_ids, cfg["ctx"])[2]])
    Y = torch.tensor([train_ids[s + 1:s + 1 + cfg["ctx"]] for s in a1.make_windows(train_ids, cfg["ctx"])[2]])
    for a in alphas:
        sd = {k: (1 - a) * init_sd[k] + a * fin_sd[k] for k in fin_sd}
        model_i.load_state_dict(sd)
        losses.append(forward_loss(model_i, X, Y))

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    chars4 = [vocab[int(i)] for i in top_chars]
    conds = ["base", "cut", "boost", "copy"]
    width = 0.2
    for k, c in enumerate(conds):
        vals = [states[{"base": "baseline", "cut": "cut_top1", "boost": "boost_target",
                        "copy": "copy_other"}[c]][int(ci)] for ci in top_chars]
        ax.bar(np.arange(4) + k * width, vals, width=width, label=c)
    ax.set_xticks(np.arange(4) + 1.5 * width)
    ax.set_xticklabels([ar(c) for c in chars4], fontsize=10)
    ax.set_ylabel(ar("احتمال الحرف التالي"))
    ax.set_title(ar(f"السياق: «{probe['context'][-25:]}» → الهدف «{probe['target']}»"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.plot(alphas, losses, "o-", color=C_MAIN, ms=3)
    ax.set_xlabel(ar("α (0 = أوزان عشوائية، 1 = الأوزان المدرَّبة)"))
    ax.set_ylabel(ar("خسارة التدريب"))
    ax.set_title(ar("تداخل الأوزان: متى 'يظهر' الحفظ؟"))
    ax.grid(alpha=0.3)
    fig.suptitle(ar("الشكل 10 — تعديل الأوزان مباشرة وتغيير 'معنى' المخرجات"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig10_weight_editing.png"))
    plt.close(fig)

    res["interpolation"] = {"alphas": [float(a) for a in alphas], "losses": [float(l) for l in losses]}
    return res


# ------------------------------------------------------------------ fig 11
def get_hidden(model, X):
    caps = {}
    handles = []
    for L in range(model.n_layer):
        def mk(L=L):
            def hook(m, inp, out):
                caps[L] = out.detach().numpy().reshape(-1, out.shape[-1])
            return hook
        handles.append(model.blocks[L].register_forward_hook(mk()))
    with torch.no_grad():
        model(X)
    for h in handles:
        h.remove()
    return [caps[L] for L in range(model.n_layer)]


def cka_np(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    num = np.linalg.norm(X.T @ Y, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / (den + 1e-12))


def seed_consistency(vocab, train, X):
    tags = [t for t in ["seed0", "seed1", "seed2"] if os.path.exists(os.path.join(MODELS, f"{t}_final.pt"))]
    models, ckpts = {}, {}
    for t in tags:
        m, c, ck = load_final(t)
        models[t] = m
        ckpts[t] = ck
    res = {"tags": tags, "pairs": {}}
    if len(tags) < 2:
        return res
    V = len(vocab)
    Ms = {t: model_transition_matrix(models[t], X, V) for t in tags}
    Cmats = {}
    for t in tags:
        E = models[t].tok.weight.detach().numpy()
        En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        Cmats[t] = En @ En.T
    mask = ~np.eye(V, dtype=bool)
    hid = {t: get_hidden(models[t], X) for t in tags}
    # raw weight cosine on matrices only (LayerNorm weights ≈ 1 constant inflates cosine)
    raw = {t: torch.cat([p.detach().flatten() for p in models[t].parameters() if p.dim() >= 2])
           for t in tags}
    torch.manual_seed(123)
    rnd_a = CharGPT(len(vocab), models[tags[0]].d, models[tags[0]].n_layer,
                    models[tags[0]].n_head, models[tags[0]].ctx)
    torch.manual_seed(456)
    rnd_b = CharGPT(len(vocab), models[tags[0]].d, models[tags[0]].n_layer,
                    models[tags[0]].n_head, models[tags[0]].ctx)
    flat = lambda sd: torch.cat([v.float().flatten() for v in sd.values() if v.dim() >= 2])
    raw_baseline = float(F.cosine_similarity(flat(rnd_a.state_dict()), flat(rnd_b.state_dict()), dim=0))
    res["raw_random_baseline"] = raw_baseline

    pairs = []
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            t0, t1 = tags[i], tags[j]
            r_bg = float(np.corrcoef(Ms[t0][mask], Ms[t1][mask])[0, 1])
            r_rsa = float(np.corrcoef(Cmats[t0][mask], Cmats[t1][mask])[0, 1])
            r_raw = float(F.cosine_similarity(raw[t0], raw[t1], dim=0))
            ck = [cka_np(hid[t0][L], hid[t1][L]) for L in range(len(hid[t0]))]
            pairs.append({"pair": f"{t0}-{t1}", "bigram_matrix_r": r_bg, "rsa_emb_r": r_rsa,
                          "raw_weight_cos": r_raw, "cka_per_layer": ck, "cka_mean": float(np.mean(ck))})
    res["pairs"] = pairs

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    p0 = pairs[0]
    names = ["bigram matrix", "RSA embeddings", "CKA hidden", "raw weights cos"]
    vals = [p0["bigram_matrix_r"], p0["rsa_emb_r"], p0["cka_mean"], p0["raw_weight_cos"]]
    cols = [C_MAIN, C_GREEN, "#8e44ad", C_ACC]
    ax.bar(range(4), vals, color=cols)
    ax.axhline(res["raw_random_baseline"], color="gray", ls="--", lw=1)
    ax.text(2.6, res["raw_random_baseline"] + 0.02, "random init", fontsize=7, color="gray")
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylim(-0.2, 1.05)
    ax.set_ylabel("Pearson r")
    ax.set_title(ar(f"تشابه {p0['pair']}: الوظيفة تتكرر، أما توزيع الأوزان فليس"))
    for i, v in enumerate(vals):
        ax.text(i, v + (0.03 if v >= 0 else -0.06), f"{v:.2f}", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    width = 0.8 / len(pairs)
    for k, p in enumerate(pairs):
        ax.bar(np.arange(4) + k * width, p["cka_per_layer"], width=width, label=p["pair"])
    ax.set_xticks(np.arange(4) + 0.4 - width / 2)
    ax.set_xticklabels([f"layer {i}" for i in range(4)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("linear CKA")
    ax.set_title(ar("تشابه التمثيلات الداخلية بين البذور لكل طبقة"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar("الشكل 11 — هل ما تعلّمه النموذج حقيقي أم صدفة أوزان؟"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig11_seed_consistency.png"))
    plt.close(fig)
    return res


# ------------------------------------------------------------------ fig 12
def stats_comparison(model, vocab, train_ids, raw_ids, X, Y, cfg):
    V = len(vocab)
    N = np.zeros((V, V))
    for a, b in zip(train_ids[:-1], train_ids[1:]):
        N[a, b] += 1
    uni = int(np.argmax(np.bincount(train_ids, minlength=V)))
    tri = {}
    for a, b, c in zip(train_ids[:-2], train_ids[1:-1], train_ids[2:]):
        tri.setdefault((a, b), np.zeros(V))
        tri[(a, b)][c] += 1

    # model top1 on train windows
    with torch.no_grad():
        logits = model(X).numpy().reshape(-1, V)
    ytrue = Y.numpy().reshape(-1)
    acc_model_train = float((logits.argmax(1) == ytrue).mean())
    Xnp = X.numpy()
    prev_c = Xnp[:, :-1].reshape(-1)
    yv = Y.numpy()[:, :-1].reshape(-1)
    acc_uni = float((np.full_like(yv, uni) == yv).mean())
    acc_bi = float((N[prev_c].argmax(1) == yv).mean())
    prev2 = Xnp[:, :-2].reshape(-1)
    prev1 = Xnp[:, 1:-1].reshape(-1)
    yv2 = Y.numpy()[:, :-2].reshape(-1)
    acc_tri = []
    for a, b, c in zip(prev2, prev1, yv2):
        arr = tri.get((int(a), int(b)))
        acc_tri.append(int(np.argmax(arr)) == int(c) if arr is not None else False)
    acc_tri = float(np.mean(acc_tri))

    # val
    VX, VY = build_val(raw_ids, len(train_ids), cfg["ctx"])
    with torch.no_grad():
        acc_model_val = 0.0
        cnt = 0
        for i in range(0, VX.shape[0], 32):
            lg = model(VX[i:i + 32])
            pred = lg[:, -1, :].argmax(-1)
            acc_model_val += int((pred == VY[i:i + 32]).sum())
            cnt += VY.shape[0] if False else VY[i:i + 32].numel()
        acc_model_val /= cnt
    last = VX[:, -1].numpy()
    prev = VX[:, -2].numpy()
    prev2v = VX[:, -3].numpy()
    acc_uni_v = float((np.full_like(VY.numpy(), uni) == VY.numpy()).mean())
    acc_bi_v = float((N[last].argmax(1) == VY.numpy()).mean())
    at = []
    for a, b, c in zip(prev2v, prev, VY.numpy()):
        arr = tri.get((int(a), int(b)))
        at.append(int(np.argmax(arr)) == int(c) if arr is not None else False)
    acc_tri_v = float(np.mean(at))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [ar("أكثر حرف شيوعًا"), ar("ثنائي الحرف"), ar("ثلاثي الحرف"), ar("النموذج")]
    tr = [acc_uni, acc_bi, acc_tri, acc_model_train]
    va = [acc_uni_v, acc_bi_v, acc_tri_v, acc_model_val]
    x = np.arange(4)
    ax.bar(x - 0.2, tr, 0.4, label=ar("نص التدريب"), color=C_MAIN)
    ax.bar(x + 0.2, va, 0.4, label=ar("نص محجوز"), color=C_ACC)
    for i in range(4):
        ax.text(x[i] - 0.2, tr[i] + 0.02, f"{tr[i] * 100:.0f}%", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, va[i] + 0.02, f"{va[i] * 100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(ar("دقة التنبؤ بالحرف التالي"))
    ax.set_title(ar("الشكل 12 — النموذج vs إحصاءات البيانات البسيطة (حفظ مقابل تعميم)"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig12_model_vs_stats.png"))
    plt.close(fig)
    return {"train": {"unigram": acc_uni, "bigram": acc_bi, "trigram": acc_tri, "model": acc_model_train},
            "val": {"unigram": acc_uni_v, "bigram": acc_bi_v, "trigram": acc_tri_v, "model": acc_model_val}}


# ------------------------------------------------------------------ main
def main():
    cfg = load_json("config.json")
    vocab = load_json("vocab.json")
    train, raw = read_texts()
    stoi = {c: i for i, c in enumerate(vocab)}
    model, cfg2, ck = load_final("seed0")
    train_ids = [stoi[c] for c in train]
    raw_ids = [stoi[c] for c in raw]
    X, Y, starts = make_windows(train_ids, cfg2["ctx"])
    VX, VY = build_val(raw_ids, len(train_ids), cfg2["ctx"])
    base_logits = eval_logits(model, X)
    base = float(F.cross_entropy(base_logits.reshape(-1, model.vocab_size), Y.reshape(-1)))
    print("base train loss", base, flush=True)

    results = {"base_train_loss": base, "base_val_loss": val_loss(model, VX, VY)}

    att = fig_attention(model, vocab, train_ids)
    results["attention"] = att
    print("fig06 ok", flush=True)

    hab = head_ablation(model, X, Y, base_logits)
    results["head_ablation"] = hab
    print("fig07 ok", flush=True)

    selected, _caps = neuron_analysis(model, X, vocab)
    results["neurons"] = selected
    fig_neurons(model, X, vocab, selected)
    print("fig08 ok", flush=True)

    lres, nres, ed = fig_ablations(model, X, Y, base_logits, VX, VY, selected, vocab)
    results["layer_ablation"] = lres
    results["neuron_ablation"] = nres
    results["embedding_dim_ablation"] = ed
    print("fig09 ok", flush=True)

    edt = fig_editing(model, vocab, train, train_ids, cfg2)
    results["editing"] = edt
    print("fig10 ok", flush=True)

    seeds = seed_consistency(vocab, train, X)
    results["seeds"] = seeds
    print("fig11 ok", flush=True)

    stats = stats_comparison(model, vocab, train_ids, raw_ids, X, Y, cfg2)
    results["stats"] = stats
    print("fig12 ok", flush=True)

    with open(os.path.join(ART, "results2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in results.items() if k not in ("neurons",)}, ensure_ascii=False, indent=1)[:4000])
    print("ANALYZE2_DONE", flush=True)


if __name__ == "__main__":
    main()
