"""Full micro-decoding of the 17.7K GlassGPT on real Arabic data:
val accuracy vs n-grams, position-shift test, all 4 heads, composition wiring,
readout matrices, head ablation, 192-neuron sweep, ReLU-TopK SAE purity,
seed rebasin + block transplant, and ROME inside blocks[1].fc2.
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
from model import GlassGPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 150,
                     "figure.autolayout": True})
C_MAIN, C_ACC, C_GREEN = "#1f4e79", "#c0392b", "#1e8449"

CFG = json.load(open(os.path.join(ART, "data_config.json"), encoding="utf-8"))
ITOS = CFG["itos"]
CTX = CFG["ctx"]
UNK = CFG["unk"]
TRAIN = np.load(os.path.join(ART, "train_ids.npy"))
VAL = np.load(os.path.join(ART, "val_ids.npy"))


def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def load_model(seed):
    ck = torch.load(os.path.join(MODELS, f"glass_seed{seed}.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    m = GlassGPT(c["vocab_size"], c["d"], c["n_layer"], c["n_head"], c["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def windows(arr, n, seed):
    g = np.random.RandomState(seed)
    s = g.randint(0, len(arr) - CTX - 1, n)
    X = torch.tensor([arr[i:i + CTX] for i in s])
    Y = torch.tensor([arr[i + 1:i + 1 + CTX] for i in s])
    return X, Y


@torch.no_grad()
def val_metrics(model, n=128, seed=999):
    X, Y = windows(VAL, n, seed)
    tot, cnt, corr = 0.0, 0, 0
    for i in range(0, n, 32):
        lg, loss = model(X[i:i + 32], Y[i:i + 32])
        tot += float(loss) * Y[i:i + 32].numel()
        cnt += Y[i:i + 32].numel()
        corr += int((lg.argmax(-1) == Y[i:i + 32]).sum())
    loss = tot / cnt
    return {"loss": loss, "acc": corr / cnt, "ppl": float(np.exp(loss))}


def baselines():
    V = 56
    N = np.zeros((V, V))
    for a, b in zip(TRAIN[:-1], TRAIN[1:]):
        N[a, b] += 1
    tri = {}
    for a, b, c in zip(TRAIN[:-2], TRAIN[1:-1], TRAIN[2:]):
        tri.setdefault((int(a), int(b)), np.zeros(V))
        tri[(int(a), int(b))][int(c)] += 1
    uni = np.bincount(TRAIN, minlength=V)
    Xv, Yv = windows(VAL, 128, 999)
    Xn, Yn = Xv.numpy(), Yv.numpy()
    p = Xn[:, :-1].reshape(-1)
    y = Yn[:, :-1].reshape(-1)
    acc_uni = float((np.argmax(uni) == y).mean())
    acc_bi = float((N[p].argmax(1) == y).mean())
    p2 = Xn[:, :-2].reshape(-1)
    p1 = Xn[:, 1:-1].reshape(-1)
    y2 = Yn[:, :-2].reshape(-1)
    ok = 0
    for a, b, c in zip(p2, p1, y2):
        arr = tri.get((int(a), int(b)))
        ok += int(arr is not None and int(np.argmax(arr)) == int(c))
    return {"unigram": acc_uni, "bigram": acc_bi, "trigram": ok / len(y2)}


def head_weights(model, L):
    d, nh = model.d, model.n_head
    hd = d // nh
    blk = model.blocks[L]
    qkv = blk.qkv.weight.detach()
    proj = blk.proj.weight.detach()
    gamma = blk.ln1.weight.detach()
    Q, K, V = [], [], []
    for h in range(nh):
        Q.append(qkv[h * hd:(h + 1) * hd, :] * gamma)
        K.append(qkv[d + h * hd:d + (h + 1) * hd, :] * gamma)
        V.append(qkv[2 * d + h * hd:2 * d + (h + 1) * hd, :] * gamma)
    return Q, K, V, hd


def head_roles(model, n_win=8):
    X, _ = windows(VAL, n_win, 5)
    with torch.no_grad():
        lg, atts = model(X, return_attn=True)
    roles = []
    ids = X.numpy()
    space_idx = ITOS.index(" ") if " " in ITOS else 0
    alef_idx = ITOS.index("ا") if "ا" in ITOS else 1
    for L in range(model.n_layer):
        at = atts[L].numpy()   # (B,nh,T,T)
        for h in range(model.n_head):
            prev, ind, space, defi, ent = [], [], [], [], []
            for b in range(n_win):
                row = at[b, h]
                T = row.shape[0]
                prev.append(np.mean([row[i, i - 1] for i in range(1, T)]))
                ent.append(float(-(row * np.log(row + 1e-12)).sum(-1).mean()))
                vals_ind, vals_sp, vals_def = [], [], []
                for i in range(2, T):
                    js = [j for j in range(0, i - 1) if ids[b, j] == ids[b, i]]
                    if js:
                        vals_ind.append(row[i, js[-1] + 1])
                    if ids[b, i] == space_idx:
                        vals_sp.append(row[i, i - 1])
                    if ids[b, i] == alef_idx:
                        vals_def.append(row[i, i - 1])
                ind.append(np.mean(vals_ind) if vals_ind else 0.0)
                space.append(np.mean(vals_sp) if vals_sp else 0.0)
                defi.append(np.mean(vals_def) if vals_def else 0.0)
            roles.append({"layer": L, "head": h, "prev": float(np.mean(prev)),
                          "induction": float(np.mean(ind)), "space_attn": float(np.mean(space)),
                          "def_attn": float(np.mean(defi)), "entropy": float(np.mean(ent))})
    return roles


def composition(model):
    d, nh = model.d, model.n_head
    hd = d // nh
    Q0, K0, V0, _ = head_weights(model, 0)
    Q1, K1, V1, _ = head_weights(model, 1)
    proj0 = model.blocks[0].proj.weight.detach()
    comp = []
    for h1 in range(nh):
        W_O = proj0[:, h1 * hd:(h1 + 1) * hd]
        ov = W_O @ V0[h1]
        for h2 in range(nh):
            for kind, W in (("Q", Q1[h2]), ("K", K1[h2]), ("V", V1[h2])):
                M = W @ ov
                score = float(torch.linalg.norm(M) / (torch.linalg.norm(ov) * torch.linalg.norm(W) + 1e-9))
                comp.append({"from": f"L0H{h1}", "to": f"L1H{h2}", "kind": kind, "score": score})
    return comp


def readout_matrix(model, h, L=0):
    d, nh = model.d, model.n_head
    hd = d // nh
    qkv = model.blocks[L].qkv.weight.detach()
    proj = model.blocks[L].proj.weight.detach()
    gamma = model.blocks[L].ln1.weight.detach()
    Wv = qkv[2 * d + h * hd:2 * d + (h + 1) * hd, :] * gamma
    W_O = proj[:, h * hd:(h + 1) * hd]
    ov = W_O @ Wv
    tok = model.tok.weight.detach()
    M = tok @ ov @ tok.T
    return M


def head_ablation(model, n=64):
    X, Y = windows(VAL, n, 999)
    with torch.no_grad():
        base = model(X).argmax(-1)
    res = []
    d, nh = model.d, model.n_head
    hd = d // nh
    for L in range(model.n_layer):
        W = model.blocks[L].proj.weight
        for h in range(nh):
            orig = W.data[h * hd:(h + 1) * hd].clone()
            W.data[h * hd:(h + 1) * hd] = 0
            with torch.no_grad():
                pred = model(X).argmax(-1)
            W.data[h * hd:(h + 1) * hd] = orig
            acc = float((pred == Y).float().mean())
            flips = int((pred != base).sum())
            res.append({"layer": L, "head": h, "acc": acc,
                        "delta_acc": acc - float((base == Y).float().mean()),
                        "flips": flips})
    res.sort(key=lambda r: r["delta_acc"])
    return res


def neuron_sweep(model, n=32):
    X, Y = windows(VAL, n, 7)
    with torch.no_grad():
        base = model(X).argmax(-1)
    base_acc = float((base == Y).float().mean())
    out = []
    for L in range(model.n_layer):
        f1 = model.blocks[L].fc1.weight
        f2 = model.blocks[L].fc2.weight
        for j in range(f1.shape[0]):
            o1 = f1.data[j].clone(); o2 = f2.data[:, j].clone()
            f1.data[j] = 0; f2.data[:, j] = 0
            with torch.no_grad():
                pred = model(X).argmax(-1)
            f1.data[j] = o1; f2.data[:, j] = o2
            flips = int((pred != base).sum())
            out.append({"layer": L, "neuron": j, "flips": flips,
                        "acc": float((pred == Y).float().mean())})
    return out, base_acc


def neuron_purity(model, n=32):
    """purity of raw MLP neurons: input-char distribution of top activations."""
    X, _ = windows(TRAIN, n, 3)
    ids = X.numpy().reshape(-1)
    caps = {}
    handles = []
    for L in range(model.n_layer):
        def mk(L=L):
            def hook(m, i, o):
                caps[L] = o.detach()
            return hook
        handles.append(model.blocks[L].act.register_forward_hook(mk()))
    with torch.no_grad():
        model(X)
    for h in handles:
        h.remove()
    pur = []
    for L in range(model.n_layer):
        A = caps[L].reshape(-1, caps[L].shape[-1]).numpy()
        for j in range(A.shape[1]):
            acts = A[:, j]
            idx = np.argsort(-acts)[:max(10, len(acts) // 50)]
            chars = np.bincount(ids[idx], minlength=56)
            pur.append({"layer": L, "neuron": j, "purity": float(chars.max() / len(idx)),
                        "max_act": float(acts.max())})
    return pur


def sae_purity(model, n=32, k=6, h=128, steps=700):
    X, _ = windows(TRAIN, n, 3)
    ids = X.numpy().reshape(-1)

    def collect(L):
        caps = {}
        hh = model.blocks[L].register_forward_hook(lambda m, i, o: caps.__setitem__("x", o.detach()))
        with torch.no_grad():
            model(X)
        hh.remove()
        return caps["x"].reshape(-1, model.d).numpy()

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
            return self.dec(acts), acts

    res = {}
    for L in range(model.n_layer):
        A = collect(L)
        mu = A.mean(0); sd = A.std(0) + 1e-6
        Z = torch.tensor((A - mu) / sd, dtype=torch.float32)
        sae = SAE(model.d, h, k)
        opt = torch.optim.AdamW(sae.parameters(), lr=2e-3)
        rng = np.random.RandomState(0)
        for _ in range(steps):
            x = Z[torch.tensor(rng.randint(0, len(Z), 256))]
            xhat, _ = sae(x)
            loss = F.mse_loss(xhat, x)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                sae.dec.weight.data /= sae.dec.weight.data.norm(dim=0, keepdim=True) + 1e-8
        with torch.no_grad():
            _, acts = sae(Z)
        acts = acts.numpy()
        feats = []
        for j in range(acts.shape[1]):
            mask = acts[:, j] > 1e-6
            if mask.sum() < 10:
                continue
            idx = np.where(mask)[0]
            chars = np.bincount(ids[idx], minlength=56)
            feats.append({"layer": L, "feature": j, "count": int(mask.sum()),
                          "purity": float(chars.max() / mask.sum()),
                          "max_act": float(acts[mask, j].max())})
        feats.sort(key=lambda r: -r["purity"])
        res[L] = feats[:10]
    return res


def activation_rebasin(m0, m1, n=32):
    X, _ = windows(TRAIN, n, 11)

    def resid(model, L):
        caps = {}
        if L < 0:
            h = model.blocks[0].register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
        else:
            h = model.blocks[L].register_forward_hook(lambda m, i, o: caps.__setitem__("x", o.detach()))
        with torch.no_grad():
            model(X)
        h.remove()
        return caps["x"].reshape(-1, model.d).numpy()

    Rs = {}
    qual = {}
    for l in range(-1, m0.n_layer):
        A0 = resid(m0, l); A1 = resid(m1, l)
        U, S, Vt = np.linalg.svd(A0.T @ A1)
        R = U @ Vt
        Rs[l] = R
        qual[f"layer_{l + 1}"] = {"raw": float(np.sum(A0 * A1) / (np.linalg.norm(A0) * np.linalg.norm(A1) + 1e-9)),
                                  "after": float(np.sum((A0 @ R) * A1) / (np.linalg.norm(A0 @ R) * np.linalg.norm(A1) + 1e-9))}
    return Rs, qual, X


def ridge(X, Y, lam=1e-2):
    Xc = X - X.mean(0); Yc = Y - Y.mean(0)
    A = np.linalg.solve(Xc.T @ Xc + lam * len(X) * np.eye(X.shape[1]), Xc.T @ Yc)
    b = Y.mean(0) - X.mean(0) @ A
    return A.astype(np.float32), b.astype(np.float32)


class Stitched(torch.nn.Module):
    def __init__(self, donor, A_in, b_in, A_back, b_back):
        super().__init__()
        self.donor = donor
        self.A_in = torch.tensor(A_in); self.b_in = torch.tensor(b_in)
        self.A_back = torch.tensor(A_back); self.b_back = torch.tensor(b_back)

    def forward(self, x, return_attn=False):
        x1 = x @ self.A_in + self.b_in
        if return_attn:
            y1, att = self.donor(x1, return_attn=True)
        else:
            y1 = self.donor(x1)
            att = None
        d1 = y1 - x1
        out = x + d1 @ self.A_back + self.b_back
        return (out, att) if return_attn else out


def transplant(m0, m1, X, Ls):
    def cap(model, L):
        caps = {}
        h1 = model.blocks[L].register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
        h2 = model.blocks[L].register_forward_hook(lambda m, i, o: caps.__setitem__("y", o.detach()))
        with torch.no_grad():
            model(X)
        h1.remove(); h2.remove()
        return caps["x"].reshape(-1, model.d).numpy(), caps["y"].reshape(-1, model.d).numpy()

    m = load_model(0)[0]
    for L in Ls:
        x0, y0 = cap(m0, L)
        x1, y1 = cap(m1, L)
        A_in, b_in = ridge(x0, x1)
        d0 = y0 - x0; d1 = y1 - x1
        A_back, b_back = ridge(d1, d0)
        m.blocks[L] = Stitched(m1.blocks[L], A_in, b_in, A_back, b_back)
    return m


def rome_edit(model, X, probe, target, steps=200):
    caps = {}
    h = model.ln_f.register_forward_pre_hook(lambda m, i: caps.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    xf = caps["x"][probe[0], probe[1]]
    dv = torch.zeros(model.d, requires_grad=True)
    opt = torch.optim.Adam([dv], lr=0.2)
    best = None
    for _ in range(steps):
        logits = model.tok.weight @ model.ln_f((xf + dv).unsqueeze(0)).T
        p = torch.softmax(logits[:, 0], -1)[target]
        loss = -torch.log(p + 1e-9) + 0.005 * (dv ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pv = float(torch.softmax(logits[:, 0], -1)[target])
            if best is None or pv > best[0]:
                best = (pv, dv.detach().clone())
    p_opt, dv = best
    capsk = {}
    h = model.blocks[1].act.register_forward_hook(lambda m, i, o: capsk.__setitem__("h", o.detach()))
    with torch.no_grad():
        model(X)
    h.remove()
    kstar = capsk["h"][probe[0], probe[1]]
    h2 = model.blocks[1].act.register_forward_hook(lambda m, i, o: capsk.__setitem__("all", o.detach()))
    with torch.no_grad():
        model(X)
    h2.remove()
    K = capsk["all"].reshape(-1, capsk["all"].shape[-1])
    C0 = (K.T @ K) / len(K) + 0.005 * torch.eye(K.shape[1])
    w = torch.linalg.solve(C0, kstar)
    denom = float(kstar @ w)
    dW = torch.outer(dv, w / denom)
    with torch.no_grad():
        model.blocks[1].fc2.weight.data.add_(dW)
    return model, p_opt


def main():
    m0, ck0 = load_model(0)
    m1, _ = load_model(1)
    npar = sum(p.numel() for p in m0.parameters())
    results = {"params": npar, "val0": val_metrics(m0), "val1": val_metrics(m1),
               "baseline": baselines()}
    print("PARAMS", npar, "VAL0", results["val0"], "VAL1", results["val1"],
          "BASE", results["baseline"], flush=True)

    # generation samples
    results["samples"] = {s: ck["sample"] for s, ck in ((0, ck0), (1, load_model(1)[1]))}

    # position-shift test on seed0
    seq = VAL[1000:1040]
    offsets = [0, 16, 32, 48]
    preds = []
    neutral = int(np.argmax(np.bincount(TRAIN, minlength=56)))
    with torch.no_grad():
        for o in offsets:
            row = torch.full((CTX,), neutral, dtype=torch.long)
            row[o:o + 40] = torch.tensor(seq)
            lg = m0(row.unsqueeze(0))[0, o + 39]
            preds.append(int(lg.argmax()))
    target = int(m0(torch.tensor(VAL[1000:1040].astype(np.int64)).unsqueeze(0))[0, 39].argmax())
    results["position_shift"] = {"offsets": offsets, "preds": [ITOS[i] for i in preds],
                                 "same_pred": len(set(preds)) == 1}

    # heads
    roles = head_roles(m0)
    results["head_roles"] = roles
    comp = composition(m0)
    results["composition"] = comp
    readouts = {}
    for h in range(m0.n_head):
        M = readout_matrix(m0, h)
        top = torch.topk(M, 3)
        pairs = [(ITOS[int(i)], ITOS[int(M[i].argmax())]) for i in range(56)]
        readouts[f"L0H{h}"] = {"max": float(M.max()),
                               "example": sorted(set(pairs), key=lambda p: -float(M[ITOS.index(p[0])][ITOS.index(p[1])]))[:12]}
    results["readout"] = readouts
    hab = head_ablation(m0)
    results["head_ablation"] = hab
    print("HEADS", json.dumps(roles, ensure_ascii=False), flush=True)
    print("COMP", json.dumps(comp, ensure_ascii=False)[:800], flush=True)
    print("HAB", json.dumps(hab, ensure_ascii=False), flush=True)

    # neurons + SAE
    ns, base_acc = neuron_sweep(m0)
    results["neuron_sweep"] = {"base_acc": base_acc, "n": len(ns),
                               "with_effect": sum(1 for r in ns if r["flips"] > 0),
                               "top": sorted(ns, key=lambda r: -r["flips"])[:10]}
    npur = neuron_purity(m0)
    sae = sae_purity(m0)
    results["neuron_purity"] = {"raw_mean": float(np.mean([p["purity"] for p in npur])),
                                "raw_top": sorted(npur, key=lambda r: -r["purity"])[:10],
                                "sae": sae,
                                "sae_mean": float(np.mean([f["purity"] for L in sae for f in sae[L]]))}
    print("NEURON", results["neuron_sweep"], flush=True)
    print("PURITY", {"raw": results["neuron_purity"]["raw_mean"],
                     "sae": results["neuron_purity"]["sae_mean"]}, flush=True)

    # rebasin + transplant
    Rs, qual, Xfit = activation_rebasin(m0, m1)
    results["rebasin"] = qual
    acc0 = val_metrics(m0)["acc"]
    tr_res = {}
    for name, Ls in (("block0", [0]), ("block1", [1]), ("both", [0, 1])):
        m = transplant(m0, m1, Xfit, Ls)
        tr_res[name] = val_metrics(m)["acc"]
    results["transplant"] = {"seed0_acc": acc0, **tr_res}
    print("REBASIN", qual, flush=True)
    print("TRANSPLANT", tr_res, flush=True)

    # ROME on seed0 copy
    Xp, Yp = windows(VAL, 8, 13)
    with torch.no_grad():
        lgp = m0(Xp)
    probe = (0, 40)
    pr = torch.softmax(lgp[probe[0], probe[1]], -1)
    target = int(torch.topk(pr, 3).indices[1])
    base_p = float(pr[target])
    m2, p_opt = rome_edit(m0, Xp, probe, target)
    with torch.no_grad():
        p_after = float(torch.softmax(m2(Xp)[0, probe[1]], -1)[target])
    acc_after = val_metrics(m2)["acc"]
    results["rome"] = {"probe": list(probe), "target": ITOS[target], "base_prob": base_p,
                       "optimized_prob": p_opt, "after_prob": p_after,
                       "val_acc_before": acc0, "val_acc_after": acc_after,
                       "delta": acc_after - acc0}
    print("ROME", results["rome"], flush=True)

    # ---------------- figures ----------------
    # fig31: heads
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    names = [f"L{r['layer']}H{r['head']}" for r in roles]
    metrics = ["prev", "induction", "space_attn", "def_attn"]
    M = np.array([[r[m] for m in metrics] for r in roles])
    ax = axes[0]
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=20, fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < M.max() * 0.6 else "black", fontsize=8)
    ax.set_title(ar("وظائف الرؤوس الأربعة"))
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax = axes[1]
    mat = np.zeros((2, 2))
    for c in comp:
        if c["kind"] == "K":
            h1 = int(c["from"][3]); h2 = int(c["to"][3])
            mat[h1, h2] = c["score"]
    im = ax.imshow(mat, cmap="magma")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="white" if mat[i, j] < mat.max() * 0.6 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel(ar("رأس الطبقة 1")); ax.set_ylabel(ar("رأس الطبقة 0"))
    ax.set_title(ar("تركيب K المصحّح M = W@ov"))

    ax = axes[2]
    labels = [f"L{r['layer']}H{r['head']}" for r in hab]
    vals = [r["delta_acc"] * 100 for r in hab]
    ax.bar(range(len(vals)), vals, color=C_ACC)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(ar("تغير دقة المحجوز (نقطة %) بعد حذف الرأس"))
    ax.set_title(ar("حذف كل رأس: الأثر السببي"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar(f"الشكل 31 — صندوق زجاجي {npar:,} بارامتر: الرؤوس الأربعة كاملة"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig31_glass20k_all4heads.png"))
    plt.close(fig)

    # fig32: rebasin/transplant/rome + purity
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    labels = ["layer1-in", "layer2-in", "layer3-out"]
    raw = [qual["layer_0"]["raw"], qual["layer_1"]["raw"], qual["layer_2"]["raw"]]
    after = [qual["layer_0"]["after"], qual["layer_1"]["after"], qual["layer_2"]["after"]]
    x = np.arange(3)
    ax.bar(x - 0.2, raw, 0.4, label="raw", color=C_ACC)
    ax.bar(x + 0.2, after, 0.4, label="after R_l", color=C_GREEN)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel(ar("تشابه التفعيلات بين البذرتين"))
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title(ar("محاذاة التفعيلات"))
    ax = axes[1]
    labels2 = ["seed0", "زرع block0", "زرع block1", "زرع الاثنين"]
    vals2 = [acc0, tr_res["block0"], tr_res["block1"], tr_res["both"]]
    ax.bar(range(4), vals2, color=[C_MAIN, "#e67e22", "#8e44ad", C_GREEN])
    ax.set_xticks(range(4)); ax.set_xticklabels(labels2, rotation=15, fontsize=8)
    ax.set_ylim(0, max(vals2) * 1.2); ax.set_ylabel(ar("دقة المحجوز"))
    ax.set_title(ar("زرع بلوكات بين البذرتين (Delta-Preserving)"))
    for i, v in enumerate(vals2):
        ax.text(i, v + 0.005, f"{v * 100:.2f}%", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[2]
    cats = ["النيورونات الخام", "ميزات SAE"]
    vals3 = [results["neuron_purity"]["raw_mean"], results["neuron_purity"]["sae_mean"]]
    ax.bar(cats, vals3, color=[C_ACC, C_MAIN])
    for i, v in enumerate(vals3):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ar("متوسط النقاء (monosemanticity)"))
    ax.set_title(ar("هل الضغط يزيد التراكب؟"))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ar(f"الشكل 32 — إعادة أساس وزرع وتعديل جراحي في {npar:,} بارامتر"), fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig32_glass20k_rebasin_rome.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_glass.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("GLASS_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
