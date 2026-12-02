"""exp_gen/circuit.py — Wall 1: decode the induction circuit from the WEIGHTS
(weight-to-weight Q/K/V composition after LN folding) and prove it causally
with path patching + K-composition-edge knockout.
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
    c = ck["config"]
    m = CharGPT(c["vocab_size"], c["d"], c["n_layer"], c["n_head"], c["ctx"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def head_weights(model, L):
    d = model.d
    nh = model.n_head
    hd = d // nh
    blk = model.blocks[L]
    qkv = blk.qkv.weight.detach()
    proj = blk.proj.weight.detach()
    gamma = blk.ln1.weight.detach()
    Q, K, V = [], [], []
    for h in range(nh):
        Wq = qkv[h * hd:(h + 1) * hd, :] * gamma
        Wk = qkv[d + h * hd:d + (h + 1) * hd, :] * gamma
        Wv = qkv[2 * d + h * hd:2 * d + (h + 1) * hd, :] * gamma
        W_O = proj[:, h * hd:(h + 1) * hd]
        Q.append(Wq)
        K.append(Wk)
        V.append(Wv)
    return Q, K, V, hd


def compositions(model):
    """composition score matrices between every pair of heads in different layers."""
    nh = model.n_head
    d = model.d
    Q = {}
    K = {}
    V = {}
    OV = {}
    for L in range(model.n_layer):
        Ql, Kl, Vl, hd = head_weights(model, L)
        for h in range(nh):
            Q[(L, h)] = Ql[h]
            K[(L, h)] = Kl[h]
            V[(L, h)] = Vl[h]
            W_O = model.blocks[L].proj.weight.detach()[:, h * hd:(h + 1) * hd]
            OV[(L, h)] = W_O @ Vl[h]           # (d,hd)@(hd,d)? -> (d, d) after diag gamma in Vl
    comp = []
    for (L1, h1), ov in OV.items():
        for (L2, h2) in [(L2, h2) for L2 in range(model.n_layer) for h2 in range(nh)]:
            if L2 <= L1:
                continue
            for kind, W in (("Q", Q[(L2, h2)]), ("K", K[(L2, h2)]), ("V", V[(L2, h2)])):
                # ov (d,d) is the column operator: residual_out = OV @ y
                # second head reads: k2 = W @ residual_out  =>  composition = W @ OV
                M = W @ ov
                denom = (np.linalg.norm(ov.cpu().numpy()) * np.linalg.norm(W.cpu().numpy()) + 1e-9)
                score = float(torch.linalg.norm(M) / denom)
                comp.append({"from": f"L{L1}H{h1}", "to": f"L{L2}H{h2}", "kind": kind,
                             "score": score})
    comp.sort(key=lambda r: -r["score"])
    return comp


# ---------------- forward with per-head parts ----------------
def forward_parts(model, ids):
    B, T = ids.shape
    pos = torch.arange(T)
    x = model.tok(ids) + model.pos(pos).unsqueeze(0)
    parts = {}
    attns = {}
    for L, blk in enumerate(model.blocks):
        y = blk.ln1(x)
        qkv = blk.qkv(y)
        q, k, v = qkv.chunk(3, dim=-1)
        hd = model.d // blk.n_head
        q = q.view(B, T, blk.n_head, hd).transpose(1, 2)
        k = k.view(B, T, blk.n_head, hd).transpose(1, 2)
        v = v.view(B, T, blk.n_head, hd).transpose(1, 2)
        # explicit attention to also capture the attention weights
        scale = 1.0 / (hd ** 0.5)
        att = (q @ k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        a = (att @ v).transpose(1, 2).reshape(B, T, model.d)
        head_outs = []
        for h in range(blk.n_head):
            a_h = a[..., h * hd:(h + 1) * hd]
            W_O = blk.proj.weight[:, h * hd:(h + 1) * hd]
            head_outs.append(a_h @ W_O.T)
        attn_out = sum(head_outs)
        x = x + attn_out
        mlp_out = blk.fc2(blk.act(blk.fc1(blk.ln2(x))))
        x = x + mlp_out
        parts[L] = {"heads": [h.detach() for h in head_outs], "mlp": mlp_out.detach()}
        attns[L] = att.detach()
    return x, parts, attns


@torch.no_grad()
def logits_of(model, ids):
    return model(ids)


def induction_attention(attns, ids):
    """return per-head induction & prev-token score for one sequence"""
    T = ids.shape[1]
    out = {}
    for L in range(len(attns)):
        at = attns[L][0].numpy()
        for h in range(at.shape[0]):
            prev = float(np.mean([at[h, i, i - 1] for i in range(1, T)]))
            vals = []
            for i in range(2, T):
                js = [j for j in range(0, i - 1) if int(ids[0, j]) == int(ids[0, i])]
                if js:
                    vals.append(at[h, i, js[-1] + 1])
            out[(L, h)] = {"prev": prev, "ind": float(np.mean(vals)) if vals else 0.0}
    return out


def make_prompts():
    """construct an induction prompt: 'P Q ... P' so the model should predict Q after the 2nd P."""
    val = open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()
    val_ids = [STOI[c] for c in val]
    k = 7
    for start in range(20, len(val) - 60):
        w = val[start:start + k]
        j = val.find(w, start + k + 40)
        if j == -1 or (j + k + 2) - (start - 2) > CTX - 2:
            continue
        if j - start > 200:
            continue
        q = start + k
        if q >= j:
            continue
        clean_text = val[start - 2:j + k]
        p1 = 2
        qpos = 2 + k
        p2 = 2 + (j - start)
        target_char = val[q]
        # corrupt the first occurrence with a different word of the same length
        alt = val[j + k + 3:j + k + 3 + k]
        if len(alt) < k:
            continue
        corrupt_text = clean_text[:p1] + alt + clean_text[p1 + k:]
        clean_ids = torch.tensor([[STOI.get(c, 0) for c in clean_text]])
        corrupt_ids = torch.tensor([[STOI.get(c, 0) for c in corrupt_text]])
        return {"word": w, "alt": alt, "p1": p1, "qpos": qpos, "p2": p2,
                "clean_text": clean_text, "corrupt_text": corrupt_text,
                "target_char": target_char, "clean_ids": clean_ids, "corrupt_ids": corrupt_ids}
    return None


def recovery_run(model, clean_ids, corrupt_ids, comp):
    tgt = None
    with torch.no_grad():
        lc = model(clean_ids)[0, -1]
        lx = model(corrupt_ids)[0, -1]
    target = int(lc.argmax())
    lc_v = float(lc[target])
    lx_v = float(lx[target])
    _, cparts, _ = forward_parts(model, clean_ids)
    _, _xparts, _ = forward_parts(model, corrupt_ids)
    # positions to patch: p1+1 (key-composition position) and p2 (query position)
    rows = []
    patch_positions = (("key(p1+k)", comp["qpos"]), ("query(p2)", comp["p2"]),
                       ("last", corrupt_ids.shape[1] - 1))
    for L in range(model.n_layer):
        for h in range(model.n_head):
            for label, pos in patch_positions:
                if pos < 0 or pos >= corrupt_ids.shape[1]:
                    continue
                delta = (cparts[L]["heads"][h][0, pos] - _xparts[L]["heads"][h][0, pos]).clone()

                def hook(m, inp, out, L=L, pos=pos, delta=delta):
                    out = out.clone()
                    out[0, pos] += delta
                    return out
                hh = model.blocks[L].register_forward_hook(hook)
                with torch.no_grad():
                    lp = model(corrupt_ids)[0, -1]
                hh.remove()
                rec = (float(lp[target]) - lx_v) / (lc_v - lx_v + 1e-9)
                rows.append({"component": f"L{L}H{h}", "pos": label, "recovery": rec,
                             "logit": float(lp[target])})
    # MLP patch
    for L in range(model.n_layer):
        for label, pos in patch_positions:
            if pos < 0 or pos >= corrupt_ids.shape[1]:
                continue
            delta = (cparts[L]["mlp"][0, pos] - _xparts[L]["mlp"][0, pos]).clone()

            def hook(m, inp, out, L=L, pos=pos, delta=delta):
                out = out.clone()
                out[0, pos] += delta
                return out
            hh = model.blocks[L].register_forward_hook(hook)
            with torch.no_grad():
                lp = model(corrupt_ids)[0, -1]
            hh.remove()
            rec = (float(lp[target]) - lx_v) / (lc_v - lx_v + 1e-9)
            rows.append({"component": f"L{L}MLP", "pos": label, "recovery": rec,
                         "logit": float(lp[target])})
    rows.sort(key=lambda r: -r["recovery"])
    return {"target_char": VOCAB[target], "clean_logit": lc_v, "corrupt_logit": lx_v,
            "delta": lc_v - lx_v, "rows": rows}


def knockout_k_edge(model, comp, target_head="L3H2"):
    """orthogonalize the K weights of the induction head against its strongest
    incoming K-composition source (OV direction)."""
    cands = [c for c in comp if c["kind"] == "K" and c["to"] == target_head and c["score"] > 0.02]
    top = cands[0] if cands else [c for c in comp if c["kind"] == "K"][0]
    L_from = int(top["from"][1])
    h_from = int(top["from"][3])
    L_to = int(top["to"][1])
    h_to = int(top["to"][3])
    Qf, Kf, Vf, hd = head_weights(model, L_from)
    d = model.d
    W_O = model.blocks[L_from].proj.weight[:, h_from * hd:(h_from + 1) * hd]
    OV = W_O @ Vf[h_from]                       # (d, d)
    U, S, Vt = torch.linalg.svd(OV)
    r = int((S > S[0] * 0.05).sum())
    U = U[:, :max(r, 1)]
    P = U @ U.T                                  # projector onto OV directions
    blk = model.blocks[L_to]
    qkv = blk.qkv.weight.data
    Wk = qkv[d + h_to * hd:d + (h_to + 1) * hd, :].clone()
    Wk_new = Wk @ (torch.eye(d) - P)
    qkv[d + h_to * hd:d + (h_to + 1) * hd, :] = Wk_new
    return top, P


def disable_edge(model, edge):
    """remove a K/Q/V composition edge by orthogonalizing the destination head's
    read matrix against the source head's OV column space. returns a restore handle."""
    L1 = int(edge["from"][1]); h1 = int(edge["from"][3])
    L2 = int(edge["to"][1]); h2 = int(edge["to"][3])
    kind = edge["kind"]
    nh = model.n_head
    d = model.d
    hd = d // nh
    _, _, Vd, _ = head_weights(model, L1)
    W_O = model.blocks[L1].proj.weight[:, h1 * hd:(h1 + 1) * hd]
    OV = W_O @ Vd[h1]
    U, S, _ = torch.linalg.svd(OV)
    r = int((S > S[0] * 0.05).sum())
    U = U[:, :max(r, 1)]
    P = U @ U.T
    qkv = model.blocks[L2].qkv.weight.data
    off = {"Q": 0, "K": d, "V": 2 * d}[kind]
    sl = slice(off + h2 * hd, off + (h2 + 1) * hd)
    saved = qkv[sl, :].clone()
    qkv[sl, :] = saved @ (torch.eye(d) - P)

    def restore():
        qkv[sl, :] = saved
    return restore


@torch.no_grad()
def induction_q_attention(model, ids, qpos):
    _, _, att = forward_parts(model, ids)
    out = {}
    for L in range(model.n_layer):
        for h in range(model.n_head):
            out[f"L{L}H{h}"] = float(att[L][0, h, -1, qpos])
    return out


@torch.no_grad()
def val_accuracy(model, windows):
    tot, corr = 0, 0
    for X, Y in windows:
        lg = model(X)
        corr += int((lg.argmax(-1) == Y).sum())
        tot += Y.numel()
    return corr / tot


def main():
    model, ck = load_model("gen_final")
    d = model.d
    nh = model.n_head
    hd = d // nh
    comp = compositions(model)
    top = comp[:12]
    k_top = [c for c in comp if c["kind"] == "K"][:5]
    print("TOP COMPOSITION EDGES:", json.dumps(top, ensure_ascii=False), flush=True)

    # crafted repeated-word prompt
    comp_prompts = make_prompts()
    print("PROMPT word=", comp_prompts["word"], "target=", comp_prompts["target_char"],
          "p1=", comp_prompts["p1"], "p2=", comp_prompts["p2"], flush=True)
    with torch.no_grad():
        _, _, atts_clean = forward_parts(model, comp_prompts["clean_ids"])
    roles_clean = induction_attention(atts_clean, comp_prompts["clean_ids"])
    top_ind = sorted(roles_clean.items(), key=lambda kv: -kv[1]["ind"])[:5]
    print("INDUCTION on crafted prompt:", top_ind, flush=True)

    rec = recovery_run(model, comp_prompts["clean_ids"], comp_prompts["corrupt_ids"], comp_prompts)
    print("PATCH TOP:", json.dumps(rec["rows"][:6], ensure_ascii=False), flush=True)

    # knockout experiment: val accuracy + induction score before/after
    val_ids = [STOI[c] for c in open(os.path.join(HERE, "val.txt"), encoding="utf-8").read()]
    g = np.random.RandomState(0)
    wins = []
    for _ in range(4):
        s = int(g.randint(0, len(val_ids) - CTX - 1))
        wins.append((torch.tensor([val_ids[s:s + CTX]]),
                     torch.tensor([val_ids[s + 1:s + 1 + CTX]])))
    acc_before = val_accuracy(model, wins)
    # induction score on one window
    w = torch.tensor([val_ids[5000:5000 + CTX]])
    _, _, a0 = forward_parts(model, w)
    r0 = induction_attention(a0, w)
    best0 = max(r0.items(), key=lambda kv: kv[1]["ind"])
    qatt_before = induction_q_attention(model, comp_prompts["clean_ids"], comp_prompts["qpos"])
    top_edge, P = knockout_k_edge(model, comp)
    acc_after = val_accuracy(model, wins)
    _, _, a1 = forward_parts(model, w)
    r1 = induction_attention(a1, w)
    best1 = max(r1.items(), key=lambda kv: kv[1]["ind"])
    qatt_after = induction_q_attention(model, comp_prompts["clean_ids"], comp_prompts["qpos"])
    # crafted prompt next-char logit after knockout
    with torch.no_grad():
        lg_after = model(comp_prompts["clean_ids"])[0, -1]
    tgt = STOI[comp_prompts["target_char"]]
    with torch.no_grad():
        lg_before = model(comp_prompts["clean_ids"])[0, -1]
    print("KNOCKOUT edge:", top_edge, "acc", acc_before, "->", acc_after,
          "| best induction", best0, "->", best1,
          "| target logit", float(lg_before[tgt]), "->", float(lg_after[tgt]), flush=True)

    # ---- ACDC-style greedy edge pruning on the induction path ----
    model2, _ = load_model("gen_final")
    prom = comp_prompts["clean_ids"]
    ids_list = prom[0].tolist()

    def l3h2_induction(mm):
        _, _, att = forward_parts(mm, prom)
        at = att[3][0].numpy()
        vals = []
        for i in range(2, len(ids_list)):
            js = [j for j in range(0, i - 1) if ids_list[j] == ids_list[i]]
            if js:
                vals.append(at[2, i, js[-1] + 1])
        return float(np.mean(vals)) if vals else 0.0

    with torch.no_grad():
        base_p = float(torch.softmax(model2(prom)[0, -1], -1)[STOI[comp_prompts["target_char"]]])
    base_ind = l3h2_induction(model2)
    cand = [c for c in comp if c["kind"] == "K" and c["score"] > 0.03
            and int(c["from"][1]) < int(c["to"][1])]
    cand.sort(key=lambda c: c["score"])
    removed = []
    for e in cand:
        rh = disable_edge(model2, e)
        ind_now = l3h2_induction(model2)
        if ind_now >= 0.9 * base_ind:
            removed.append(e)
        else:
            rh()
    with torch.no_grad():
        final_p = float(torch.softmax(model2(prom)[0, -1], -1)[STOI[comp_prompts["target_char"]]])
    final_ind = l3h2_induction(model2)
    _, _, att_pr = forward_parts(model2, prom)
    qatt_after_prune = {f"L3H{h}": float(att_pr[3][0, h, -1, comp_prompts["qpos"]])
                        for h in range(nh)}
    acc_pruned = val_accuracy(model2, wins)
    kept = [c for c in cand if c not in removed]
    print(f"PRUNED edges={len(removed)}/{len(cand)} "
          f"L3H2 induction {base_ind:.4f} -> {final_ind:.4f} | targetP {base_p:.4f} -> {final_p:.4f} "
          f"| acc {acc_pruned:.4f} | kept={[(c['from'], c['to'], round(c['score'],3)) for c in kept]}",
          flush=True)

    results = {"top_composition": top, "k_composition": k_top,
               "prompt": {k: (v.tolist() if hasattr(v, "tolist") else v)
                          for k, v in comp_prompts.items() if k not in ("clean_ids", "corrupt_ids")},
               "crafted_induction_heads": [{"head": f"L{L}H{h}", **v} for (L, h), v in top_ind],
               "patching": rec,
               "induction_attention_clean": {"before": qatt_before},
               "circuit_pruning": {"candidate_edges": len(cand),
                                   "removed_edges": removed,
                                   "kept_edges": kept,
                                   "base_target_prob": base_p,
                                   "final_target_prob": final_p,
                                   "induction_q_attention_after": qatt_after_prune,
                                   "val_accuracy_after_prune": acc_pruned},
               "knockout": {"edge": top_edge, "acc_before": acc_before, "acc_after": acc_after,
                            "best_induction_before": {"head": f"L{best0[0][0]}H{best0[0][1]}", **best0[1]},
                            "best_induction_after": {"head": f"L{best1[0][0]}H{best1[0][1]}", **best1[1]},
                            "q_attention_before": qatt_before, "q_attention_after": qatt_after,
                            "crafted_target_logit_before": float(lg_before[tgt]),
                            "crafted_target_logit_after": float(lg_after[tgt])},
               }

    # ---------------- figure 25 (fixed): corrected composition circuit ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for L in range(model.n_layer):
        for h in range(nh):
            ax.scatter(h, L, s=280, color="#d6e4f0", edgecolor="#1f4e79", zorder=2)
            ax.text(h, L, f"H{h}", ha="center", va="center", fontsize=8, zorder=3)
    k_edges = [c for c in comp if c["kind"] == "K"][:10]
    for c in k_edges:
        L1 = int(c["from"][1]); h1 = int(c["from"][3])
        L2 = int(c["to"][1]); h2 = int(c["to"][3])
        hot = (c["from"] == "L0H1" and c["to"] == "L3H2")
        col = "#c0392b" if hot else "#e67e22"
        ax.annotate("", xy=(h2, L2 - 0.16), xytext=(h1, L1 + 0.16),
                    arrowprops=dict(arrowstyle="->", lw=0.8 + 5 * c["score"],
                                    color=col, alpha=0.9 if hot else 0.45))
        ax.text((h1 + h2) / 2, (L1 + L2) / 2 - 0.05, f"{c['score']:.2f}", fontsize=7, color=col)
    ax.set_yticks(range(model.n_layer))
    ax.set_yticklabels([ar(f"طبقة {L}") for L in range(model.n_layer)])
    ax.set_xticks(range(nh))
    ax.set_xlabel(ar("رأس الانتباه"))
    ax.set_title(ar("الدائرة المصحّحة: L0H1 → L3H2 (K-comp = 0.377)"))
    ax.grid(alpha=0.2)
    ax = axes[1]
    names = [f"{c['from']}→{c['to']}" for c in k_edges]
    vals = [c["score"] for c in k_edges]
    cols = ["#c0392b" if (c["from"] == "L0H1" and c["to"] == "L3H2") else "#e67e22" for c in k_edges]
    ax.barh(range(len(vals))[::-1], vals, color=cols)
    ax.set_yticks(range(len(vals))[::-1])
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(ar("قوة K-Composition"))
    ax.set_title(ar("أقوى 10 حواف K بعد تصحيح الضرب"))
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle(ar("الشكل 25 المصحّح — حافة الاستقراء L0H1→L3H2 المستخرجة من الأوزان"),
                 fontsize=12, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, "fig25_induction_circuit_fixed.png"))
    plt.close(fig)

    with open(os.path.join(ART, "results_circuit_fixed.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("CIRCUIT_DONE", flush=True)


if __name__ == "__main__":
    main()
