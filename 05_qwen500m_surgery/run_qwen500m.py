"""exp_qwen500m/run_qwen500m.py — Real 494M Pre-Trained LLM (Qwen2.5-0.5B)
Mechanistic Interpretability, Causal Tracing, Surgical Internal ROME Weight Editing,
Real Hallucination Repair, and Live Fluent Arabic SAE/Activation Steering on CPU.
"""
import os
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
ART_DIR = os.path.join(HERE, "artifacts")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

CORPUS_AR = os.path.join(os.path.dirname(HERE), "03_arabic_bpe_1m", "corpus.txt")
MID = "Qwen/Qwen2.5-0.5B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "figure.autolayout": True,
})


def ar(s):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(s)))
    except Exception:
        return str(s)


def gen_text(model, tok, prompt, max_new=14):
    inp = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).replace("\n", " ").strip()


def next_prob(model, tok, prompt, token_id):
    inp = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        lg = model(**inp).logits[0, -1]
        pr = torch.softmax(lg, -1)
    top_id = int(lg.argmax())
    return float(pr[token_id]), top_id, tok.decode([top_id]), float(pr[top_id])


def first_tok_id(tok, s):
    ids = tok.encode(s, add_special_tokens=False)
    return ids[0], len(ids)


@torch.no_grad()
def logit_lens(model, tok, prompt, target_id):
    """Track probability & rank of target_id across all 24 layers via final RMSNorm + lm_head."""
    inp = tok(prompt, return_tensors="pt")
    out = model(**inp, output_hidden_states=True)
    # hidden_states: tuple of 25 tensors (emb + 24 layers), each (1, T, d)
    probs, ranks = [], []
    norm = model.model.norm
    head = model.lm_head
    for h in out.hidden_states:
        lg = head(norm(h[0, -1:]))[0]
        p = torch.softmax(lg, -1)
        probs.append(float(p[target_id]))
        rank = int((lg > lg[target_id]).sum().item()) + 1
        ranks.append(rank)
    return probs, ranks


@torch.no_grad()
def causal_tracing_layers(model, tok, clean_prompt, corrupt_prompt, target_id):
    """Activation patching (Causal Tracing): restore each layer's Attention vs MLP output
    from clean_prompt into corrupt_prompt at all positions to see WHICH layers carry the fact!"""
    inp_c = tok(clean_prompt, return_tensors="pt")
    inp_x = tok(corrupt_prompt, return_tensors="pt")
    # Ensure same sequence length by picking aligned prompts (or patching last token if lengths differ)
    same_len = inp_c["input_ids"].shape[1] == inp_x["input_ids"].shape[1]
    nL = model.config.num_hidden_layers

    clean_attn, clean_mlp, clean_res = {}, {}, {}
    hooks = []
    for L in range(nL):
        blk = model.model.layers[L]
        hooks.append(blk.self_attn.register_forward_hook(
            lambda m, i, o, L=L: clean_attn.__setitem__(L, (o[0] if isinstance(o, tuple) else o).detach().clone())
        ))
        hooks.append(blk.mlp.register_forward_hook(
            lambda m, i, o, L=L: clean_mlp.__setitem__(L, o.detach().clone())
        ))
        hooks.append(blk.register_forward_hook(
            lambda m, i, o, L=L: clean_res.__setitem__(L, (o[0] if isinstance(o, tuple) else o).detach().clone())
        ))
    lg_clean = model(**inp_c).logits[0, -1]
    for h in hooks:
        h.remove()
    p_clean = float(torch.softmax(lg_clean, -1)[target_id])

    lg_corrupt = model(**inp_x).logits[0, -1]
    p_corrupt = float(torch.softmax(lg_corrupt, -1)[target_id])

    # Patch each layer's MLP or Attention (at last token, or full seq if same_len)
    mlp_rec, attn_rec, res_rec = [], [], []
    for L in range(nL):
        blk = model.model.layers[L]
        # 1) Patch MLP
        def mk_mlp_hook(L=L):
            def fn(m, i, o):
                out = o.clone()
                if same_len:
                    out[:, :, :] = clean_mlp[L]
                else:
                    out[:, -1, :] = clean_mlp[L][:, -1, :]
                return out
            return fn
        h = blk.mlp.register_forward_hook(mk_mlp_hook(L))
        p_m = float(torch.softmax(model(**inp_x).logits[0, -1], -1)[target_id])
        h.remove()
        mlp_rec.append(p_m)

        # 2) Patch Attention
        def mk_attn_hook(L=L):
            def fn(m, i, o):
                if isinstance(o, tuple):
                    t0 = o[0].clone()
                    if same_len:
                        t0[:, :, :] = clean_attn[L]
                    else:
                        t0[:, -1, :] = clean_attn[L][:, -1, :]
                    return (t0,) + o[1:]
                out = o.clone()
                if same_len:
                    out[:, :, :] = clean_attn[L]
                else:
                    out[:, -1, :] = clean_attn[L][:, -1, :]
                return out
            return fn
        h = blk.self_attn.register_forward_hook(mk_attn_hook(L))
        p_a = float(torch.softmax(model(**inp_x).logits[0, -1], -1)[target_id])
        h.remove()
        attn_rec.append(p_a)

        # 3) Patch full layer output at last token (indirect effect)
        def mk_res_hook(L=L):
            def fn(m, i, o):
                if isinstance(o, tuple):
                    t0 = o[0].clone()
                    t0[:, -1, :] = clean_res[L][:, -1, :]
                    return (t0,) + o[1:]
                out = o.clone()
                out[:, -1, :] = clean_res[L][:, -1, :]
                return out
            return fn
        h = blk.register_forward_hook(mk_res_hook(L))
        p_r = float(torch.softmax(model(**inp_x).logits[0, -1], -1)[target_id])
        h.remove()
        res_rec.append(p_r)

    return {
        "same_len": same_len,
        "p_clean": p_clean, "p_corrupt": p_corrupt,
        "mlp_probs": mlp_rec, "attn_probs": attn_rec, "res_probs": res_rec,
    }


@torch.no_grad()
def collect_bg_stats(model, tok, target_layers, corpus_text, max_tokens=2800):
    """Collect real Arabic + English background SwiGLU keys (input to down_proj) and Layer-14 residuals."""
    en_filler = (
        " The Earth orbits the Sun once every year. Science, history, mathematics, and literature "
        "shape human civilization across continents and centuries. Cairo is a historic city on the Nile. "
        "Riyadh is a major capital in the Arabian Peninsula. Tokyo, London, Berlin, Madrid, and Rome are global capitals. "
    ) * 4
    sample_text = corpus_text[:18000] + en_filler
    ids = tok.encode(sample_text, add_special_tokens=False)[:max_tokens]
    chunks = [ids[i:i + 128] for i in range(0, len(ids) - 127, 128)]

    keys_buf = {L: [] for L in target_layers}
    res_buf = []
    res_layer = target_layers[0]
    hooks = []
    for L in target_layers:
        hooks.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(
            lambda m, inp, L=L: keys_buf[L].append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
        ))
    hooks.append(model.model.layers[res_layer].register_forward_hook(
        lambda m, i, o: res_buf.append((o[0] if isinstance(o, tuple) else o).detach().reshape(-1, model.config.hidden_size))
    ))
    for ch in chunks:
        model(torch.tensor([ch]))
    for h in hooks:
        h.remove()

    covs = {}
    for L in target_layers:
        K = torch.cat(keys_buf[L], dim=0)  # (N, 4864)
        C = (K.T @ K) / K.shape[0]
        covs[L] = (C, K.shape[0])
    R_acts = torch.cat(res_buf, dim=0)
    return covs, R_acts, chunks


@torch.no_grad()
def eval_ar_perplexity(model, tok, val_text, max_tokens=1024):
    ids = tok.encode(val_text, add_special_tokens=False)[:max_tokens]
    chunks = [ids[i:i + 128] for i in range(0, len(ids) - 127, 128)]
    tot_loss, tot_n = 0.0, 0
    for ch in chunks:
        x = torch.tensor([ch[:-1]])
        y = torch.tensor([ch[1:]])
        lg = model(x).logits
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum")
        tot_loss += float(loss)
        tot_n += y.numel()
    return math.exp(tot_loss / max(1, tot_n))


def rome_edit_swiGLU(model, tok, prompt, target_id, edit_layers, covs, lam=0.08, target_p=0.96, lr=0.18, steps=60):
    """Exact minimum-norm multi-layer ROME inside Qwen2.5 SwiGLU mlp.down_proj.weight (ZERO lm_head edits!)."""
    inp = tok(prompt, return_tensors="pt")
    last_L = edit_layers[-1]

    # Optimize minimum-norm residual delta dv at output of last_L so final model predicts target_id!
    # Hook adds dv at the last token of last_L output (preserving exact downstream layers last_L+1..23!).
    d = model.config.hidden_size
    dv = torch.zeros(d, requires_grad=True)
    opt = torch.optim.Adam([dv], lr=lr)

    def add_dv_hook(m, i, o):
        if isinstance(o, tuple):
            t0 = o[0].clone()
            t0[:, -1, :] = t0[:, -1, :] + dv
            return (t0,) + o[1:]
        out = o.clone()
        out[:, -1, :] = out[:, -1, :] + dv
        return out

    h = model.model.layers[last_L].register_forward_hook(add_dv_hook)
    final_p = 0.0
    for st in range(steps):
        lg = model(**inp).logits[0, -1]
        p_t = torch.softmax(lg, -1)[target_id]
        loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([target_id])) + 0.03 * (dv.norm() ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        final_p = float(p_t.detach())
        if final_p >= target_p and st >= 18:
            break
    h.remove()
    dv_star = dv.detach().clone()

    # Distribute dv_star cleanly across edit_layers into mlp.down_proj.weight via C_0^{-1} k*
    backups = {L: model.model.layers[L].mlp.down_proj.weight.data.clone() for L in edit_layers}
    fracs = [1.0] if len(edit_layers) == 1 else [0.42, 0.58] if len(edit_layers) == 2 else [0.30, 0.35, 0.35]

    with torch.no_grad():
        for L, frac in zip(edit_layers, fracs):
            cap = {}
            hk = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(
                lambda m, x: cap.__setitem__("k", x[0][0, -1].detach().clone())
            )
            model(**inp)
            hk.remove()
            k_star = cap["k"]  # (4864,)
            C, _ = covs[L]
            diag_mean = float(torch.diag(C).mean())
            C_reg = C + (lam * diag_mean) * torch.eye(C.shape[0])
            u = torch.linalg.solve(C_reg, k_star)
            denom = float(k_star @ u)
            dW = torch.outer(frac * dv_star, u / max(denom, 1e-10))  # exact Rank-1!
            model.model.layers[L].mlp.down_proj.weight.data.add_(dW)

    return backups, float(dv_star.norm()), final_p


class TopKSAE(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.enc = nn.Linear(d, h)
        self.dec = nn.Linear(h, d, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.k = k
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))

    def forward(self, x):
        xc = x - self.b_pre
        pre = F.relu(self.enc(xc))
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre).scatter(-1, idx, vals)
        return self.dec(z) + self.b_pre, z


def main():
    t_all = time.time()
    print(f"Loading {MID} from local cache...", flush=True)
    tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32, local_files_only=True)
    model.eval()
    npar = sum(p.numel() for p in model.parameters())
    nL = model.config.num_hidden_layers
    d = model.config.hidden_size
    d_ff = model.config.intermediate_size
    print(f"Loaded in {time.time()-t_all:.1f}s | params={npar:,} | layers={nL} | d={d} | d_ff={d_ff}", flush=True)

    corpus_text = open(CORPUS_AR, encoding="utf-8").read()
    val_ar_text = corpus_text[-12000:]

    # ------------------------------------------------------------------
    # PART 1: LOGIT LENS & CAUSAL TRACING ACROSS ALL 24 LAYERS
    # ------------------------------------------------------------------
    t1 = time.time()
    print("\n=== PART 1: LOGIT LENS & CAUSAL TRACING (ALL 24 LAYERS) ===", flush=True)
    id_misr, _ = first_tok_id(tok, " مصر")
    id_mamlaka, _ = first_tok_id(tok, " المملكة")
    id_paris, _ = first_tok_id(tok, " Paris")
    id_tokyo, _ = first_tok_id(tok, " Tokyo")
    id_arabiya, _ = first_tok_id(tok, " العربية")
    id_faransiya, _ = first_tok_id(tok, " الفرنسية")

    print(f"Single-token check: ' مصر'={tok.encode(' مصر', add_special_tokens=False)}, "
          f"' المملكة'={tok.encode(' المملكة', add_special_tokens=False)}, "
          f"' الفرنسية'={tok.encode(' الفرنسية', add_special_tokens=False)}, "
          f"' Paris'={tok.encode(' Paris', add_special_tokens=False)}, "
          f"' Tokyo'={tok.encode(' Tokyo', add_special_tokens=False)}", flush=True)

    lens_cairo, rank_cairo = logit_lens(model, tok, "القاهرة هي عاصمة", id_misr)
    lens_riyadh, rank_riyadh = logit_lens(model, tok, "الرياض هي عاصمة", id_mamlaka)
    lens_paris, rank_paris = logit_lens(model, tok, "The capital of France is", id_paris)

    ct_ar = causal_tracing_layers(
        model, tok,
        clean_prompt="القاهرة هي عاصمة",
        corrupt_prompt="المدينة هي عاصمة",
        target_id=id_misr,
    )
    ct_en = causal_tracing_layers(
        model, tok,
        clean_prompt="The capital of France is",
        corrupt_prompt="The capital of country is",
        target_id=id_paris,
    )
    top_mlp_ar = int(np.argmax(ct_ar["mlp_probs"]))
    top_attn_ar = int(np.argmax(ct_ar["attn_probs"]))
    top_mlp_en = int(np.argmax(ct_en["mlp_probs"]))
    top_attn_en = int(np.argmax(ct_en["attn_probs"]))
    print(f"Arabic Causal Tracing ('القاهرة هي عاصمة' -> ' مصر'): clean={ct_ar['p_clean']*100:.1f}%, corrupt={ct_ar['p_corrupt']*100:.1f}% | peak MLP=L{top_mlp_ar} ({ct_ar['mlp_probs'][top_mlp_ar]*100:.1f}%), peak Attn=L{top_attn_ar} ({ct_ar['attn_probs'][top_attn_ar]*100:.1f}%)", flush=True)
    print(f"English Causal Tracing ('The capital of France is' -> ' Paris'): clean={ct_en['p_clean']*100:.1f}%, corrupt={ct_en['p_corrupt']*100:.1f}% | peak MLP=L{top_mlp_en} ({ct_en['mlp_probs'][top_mlp_en]*100:.1f}%), peak Attn=L{top_attn_en} ({ct_en['attn_probs'][top_attn_en]*100:.1f}%)", flush=True)
    print(f"Part 1 done in {time.time()-t1:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 2: COLLECT REAL ARABIC+ENGLISH BACKGROUND COVARIANCE C_0
    # ------------------------------------------------------------------
    t2 = time.time()
    # Edit layers in late-middle zone where factual MLP recall peaks cleanly in 24-layer Qwen2.5-0.5B!
    edit_layers = [14, 15]
    print(f"\n=== PART 2: COLLECTING REAL BACKGROUND COVARIANCE C_0 AT LAYERS {edit_layers} ===", flush=True)
    covs, R14_acts, bg_chunks = collect_bg_stats(model, tok, edit_layers, corpus_text, max_tokens=2816)
    base_ppl = eval_ar_perplexity(model, tok, val_ar_text, max_tokens=768)
    print(f"Collected {covs[edit_layers[0]][1]} real tokens for C_0 (4864x4864) in {time.time()-t2:.1f}s | Base Arabic Val PPL = {base_ppl:.3f}", flush=True)

    # Specificity suite (untouched Arabic + English facts)
    spec_suite = [
        ("الرياض هي عاصمة", id_mamlaka, "المملكة"),
        ("لندن هي عاصمة", id_mamlaka, "المملكة"),
        ("اللغة الرسمية في مصر هي اللغة", id_arabiya, "العربية"),
        ("اللغة الرسمية في المملكة العربية السعودية هي اللغة", id_arabiya, "العربية"),
        ("The capital of France is", id_paris, "Paris"),
        ("The capital of Egypt is", first_tok_id(tok, " Cairo")[0], "Cairo"),
        ("The largest planet in the solar system is", first_tok_id(tok, " Jupiter")[0], "Jupiter"),
    ]
    spec_before = []
    for pr, tid, lbl in spec_suite:
        p, top_id, top_str, top_p = next_prob(model, tok, pr, tid)
        spec_before.append({"prompt": pr, "expected": lbl, "p": p, "top": top_str, "top_p": top_p})

    # ------------------------------------------------------------------
    # PART 3A: COUNTERFACTUAL ARABIC FACT SURGERY (ROME inside layers 14-15 down_proj ONLY!)
    # ------------------------------------------------------------------
    t3 = time.time()
    print("\n=== PART 3A: SURGICAL ROME ARABIC FACT EDIT ('القاهرة هي عاصمة': ' مصر' -> ' المملكة') ===", flush=True)
    prompt_a = "القاهرة هي عاصمة"
    para_a = ["إن القاهرة هي عاصمة", "تُعد القاهرة هي عاصمة", "مدينة القاهرة هي عاصمة"]
    gen_a_before = gen_text(model, tok, prompt_a, 10)
    p_orig_a0, _, _, _ = next_prob(model, tok, prompt_a, id_misr)
    p_targ_a0, _, _, _ = next_prob(model, tok, prompt_a, id_mamlaka)
    para_a_before = [(pp, next_prob(model, tok, pp, id_mamlaka)[0], gen_text(model, tok, pp, 6)) for pp in para_a]

    backups_a, dv_norm_a, _ = rome_edit_swiGLU(model, tok, prompt_a, id_mamlaka, edit_layers, covs, lam=0.08, target_p=0.97)
    gen_a_after = gen_text(model, tok, prompt_a, 10)
    p_orig_a1, _, top_a1, _ = next_prob(model, tok, prompt_a, id_misr)
    p_targ_a1, _, _, _ = next_prob(model, tok, prompt_a, id_mamlaka)
    para_a_after = [(pp, next_prob(model, tok, pp, id_mamlaka)[0], gen_text(model, tok, pp, 6)) for pp in para_a]
    ppl_after_a = eval_ar_perplexity(model, tok, val_ar_text, max_tokens=768)

    spec_after_a = []
    preserved_a = 0
    for (pr, tid, lbl), bef in zip(spec_suite, spec_before):
        p, top_id, top_str, top_p = next_prob(model, tok, pr, tid)
        same_top = (top_str == bef["top"])
        if same_top:
            preserved_a += 1
        spec_after_a.append({"prompt": pr, "expected": lbl, "p_before": bef["p"], "p_after": p,
                             "top_before": bef["top"], "top_after": top_str, "preserved": same_top})

    print(f"  BEFORE: '{prompt_a}' => '{gen_a_before}' | p(' مصر')={p_orig_a0*100:.1f}%, p(' المملكة')={p_targ_a0*100:.2f}%", flush=True)
    print(f"  AFTER : '{prompt_a}' => '{gen_a_after}' | p(' مصر')={p_orig_a1*100:.2f}%, p(' المملكة')={p_targ_a1*100:.2f}%", flush=True)
    print(f"  Specificity: {preserved_a}/{len(spec_suite)} untouched facts preserved! | Arabic Val PPL: {base_ppl:.3f} -> {ppl_after_a:.3f} (delta={ppl_after_a-base_ppl:+.3f})", flush=True)
    for (pp, pb, gb), (_, pa, ga) in zip(para_a_before, para_a_after):
        print(f"  Paraphrase '{pp}': p_target {pb*100:.1f}% -> {pa*100:.1f}% | '{gb}' -> '{ga}'", flush=True)

    # Restore exact original weights
    with torch.no_grad():
        for L, w in backups_a.items():
            model.model.layers[L].mlp.down_proj.weight.data.copy_(w)

    # ------------------------------------------------------------------
    # PART 3B: REAL HALLUCINATION REPAIR INSIDE Qwen2.5-0.5B!
    # Fix: 'اللغة الرسمية في فرنسا هي اللغة' (model WRONGLY said 'الإنجليزية' -> repair to 'الفرنسية'!)
    # ------------------------------------------------------------------
    print("\n=== PART 3B: REAL ARABIC HALLUCINATION REPAIR ('اللغة الرسمية في فرنسا هي اللغة' -> ' الفرنسية') ===", flush=True)
    prompt_b = "اللغة الرسمية في فرنسا هي اللغة"
    gen_b_before = gen_text(model, tok, prompt_b, 10)
    p_b0, _, top_b0, _ = next_prob(model, tok, prompt_b, id_faransiya)
    backups_b, dv_norm_b, _ = rome_edit_swiGLU(model, tok, prompt_b, id_faransiya, edit_layers, covs, lam=0.08, target_p=0.96)
    gen_b_after = gen_text(model, tok, prompt_b, 10)
    p_b1, _, top_b1, _ = next_prob(model, tok, prompt_b, id_faransiya)
    ppl_after_b = eval_ar_perplexity(model, tok, val_ar_text, max_tokens=768)
    preserved_b = sum(1 for (pr, tid, _), bef in zip(spec_suite, spec_before) if next_prob(model, tok, pr, tid)[2] == bef["top"])
    print(f"  BEFORE (BUG): '{prompt_b}' => '{gen_b_before}' | p(' الفرنسية')={p_b0*100:.2f}% (top='{top_b0}')", flush=True)
    print(f"  AFTER (FIX) : '{prompt_b}' => '{gen_b_after}' | p(' الفرنسية')={p_b1*100:.2f}% (top='{top_b1}')", flush=True)
    print(f"  Specificity: {preserved_b}/{len(spec_suite)} preserved | Val PPL: {base_ppl:.3f} -> {ppl_after_b:.3f}", flush=True)
    with torch.no_grad():
        for L, w in backups_b.items():
            model.model.layers[L].mlp.down_proj.weight.data.copy_(w)
    print(f"Part 3 done in {time.time()-t3:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 4: LAYER-14 ReLU-TopK SAE + LIVE FLUENT ARABIC CONCEPT STEERING
    # ------------------------------------------------------------------
    t4 = time.time()
    print("\n=== PART 4: LAYER-14 ReLU-TopK SAE & FLUENT ARABIC STEERING ===", flush=True)
    torch.manual_seed(0)
    mu = R14_acts.mean(0)
    sd = R14_acts.std(0) + 1e-6
    Z_all = (R14_acts - mu) / sd
    sae = TopKSAE(d, 2048, k=24)
    opt_s = torch.optim.AdamW(sae.parameters(), lr=2e-3)
    rng = np.random.RandomState(0)
    for st in range(500):
        idx = torch.tensor(rng.randint(0, len(Z_all), 256))
        xb = Z_all[idx]
        xh, _ = sae(xb)
        loss = F.mse_loss(xh, xb)
        opt_s.zero_grad()
        loss.backward()
        opt_s.step()
        if (st + 1) % 50 == 0:
            with torch.no_grad():
                sae.dec.weight.copy_(F.normalize(sae.dec.weight, dim=0))
    with torch.no_grad():
        xh_all, z_feats = sae(Z_all)
        r2_sae = float(1.0 - F.mse_loss(xh_all, Z_all) / Z_all.var())
        alive_feats = int((z_feats.max(0).values > 1e-5).sum())

    # Contrastive Steering Vector at Layer 14: Arabic Science/Space vs Arabic History/Civilization!
    sci_prompts = [
        "الفيزياء والفضاء والكواكب والنجوم والمجرات والذرة والطاقة",
        "تطور العلوم الحديثة والتكنولوجيا والرياضيات والهندسة والكمبيوتر",
        "يدور كوكب الأرض حول الشمس في مدار علمي محدد في الفضاء",
        "تعتمد التجارب العلمية في المختبرات على القوانين الفيزيائية والكيميائية",
    ]
    his_prompts = [
        "التاريخ القديم والحضارات والملوك والفتوحات والقصور والآثار العريقة",
        "شهدت العصور الوسطى نهضة أدبية وشعرية وتاريخية عظيمة في بغداد ودمشق",
        "روى المؤرخون قصص السلاطين والخلفاء والمدن القديمة عبر القرون الماضية",
        "تزخر المتاحف بالآثار التاريخية والمخطوطات القديمة والعمارة التراثية",
    ]

    @torch.no_grad()
    def mean_layer_act(prompts_list, layer=14):
        vecs = []
        for pr in prompts_list:
            cap = {}
            hk = model.model.layers[layer].register_forward_hook(
                lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].detach())
            )
            model(**tok(pr, return_tensors="pt"))
            hk.remove()
            vecs.append(cap["h"][2:].mean(0))  # skip first 2 tokens
        return torch.stack(vecs).mean(0)

    v_sci = mean_layer_act(sci_prompts, 14)
    v_his = mean_layer_act(his_prompts, 14)
    steer_vec = v_sci - v_his
    steer_vec = steer_vec / (steer_vec.norm() + 1e-8)

    # Also project steer_vec onto our trained SAE to find the top SAE science/history features!
    with torch.no_grad():
        dec_real = sae.dec.weight * sd.unsqueeze(1)  # (d, 2048)
        sims = F.cosine_similarity(dec_real.T, steer_vec.unsqueeze(0), dim=1)
        top_sci_feat = int(sims.argmax())
        top_his_feat = int(sims.argmin())

    neutral_prompt = "في كتاب جديد يتحدث عن"
    base_gen_steer = gen_text(model, tok, neutral_prompt, 22)

    def steered_gen(vec, strength, layer=14, prompt=neutral_prompt, max_new=22):
        def hk_fn(m, i, o):
            if isinstance(o, tuple):
                return (o[0] + strength * vec,) + o[1:]
            return o + strength * vec
        hk = model.model.layers[layer].register_forward_hook(hk_fn)
        txt = gen_text(model, tok, prompt, max_new)
        hk.remove()
        return txt

    sci_gen = steered_gen(steer_vec, +12.0, 14)
    his_gen = steered_gen(steer_vec, -12.0, 14)
    # Single SAE feature steering!
    sae_sci_dir = dec_real[:, top_sci_feat]
    sae_sci_dir = sae_sci_dir / (sae_sci_dir.norm() + 1e-8)
    sae_gen = steered_gen(sae_sci_dir, +14.0, 14)

    print(f"SAE Layer 14: R2={r2_sae*100:.1f}%, alive={alive_feats}/2048 | top_sci_feat=f{top_sci_feat} (cos={float(sims[top_sci_feat]):.3f})", flush=True)
    print(f"  NEUTRAL   : '{neutral_prompt}' => {base_gen_steer}", flush=True)
    print(f"  +SCIENCE  : '{neutral_prompt}' => {sci_gen}", flush=True)
    print(f"  +HISTORY  : '{neutral_prompt}' => {his_gen}", flush=True)
    print(f"  +SAE f{top_sci_feat}: '{neutral_prompt}' => {sae_gen}", flush=True)
    print(f"Part 4 done in {time.time()-t4:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # SAVE JSON RESULTS & GENERATE 3 PUBLICATION-GRADE ARABIC FIGURES
    # ------------------------------------------------------------------
    results = {
        "model": MID,
        "params": npar,
        "layers": nL,
        "d": d,
        "d_ff": d_ff,
        "total_time_sec": round(time.time() - t_all, 1),
        "base_ar_val_ppl": base_ppl,
        "logit_lens": {"cairo_misr": lens_cairo, "riyadh_mamlaka": lens_riyadh, "france_paris": lens_paris},
        "causal_tracing": {"arabic": ct_ar, "english": ct_en},
        "rome_counterfactual": {
            "prompt": prompt_a, "edit_layers": edit_layers, "dv_norm": dv_norm_a,
            "p_orig_before": p_orig_a0, "p_orig_after": p_orig_a1,
            "p_target_before": p_targ_a0, "p_target_after": p_targ_a1,
            "gen_before": gen_a_before, "gen_after": gen_a_after,
            "specificity_preserved": f"{preserved_a}/{len(spec_suite)}",
            "val_ppl_before": base_ppl, "val_ppl_after": ppl_after_a,
            "paraphrases": [{"p": pp, "p_before": pb, "p_after": pa, "gen_before": gb, "gen_after": ga}
                            for (pp, pb, gb), (_, pa, ga) in zip(para_a_before, para_a_after)],
            "specificity_details": spec_after_a,
        },
        "rome_hallucination_repair": {
            "prompt": prompt_b, "p_before": p_b0, "p_after": p_b1,
            "gen_before": gen_b_before, "gen_after": gen_b_after,
            "specificity_preserved": f"{preserved_b}/{len(spec_suite)}",
            "val_ppl_before": base_ppl, "val_ppl_after": ppl_after_b,
        },
        "sae_steering": {
            "layer": 14, "r2": r2_sae, "alive_features": alive_feats,
            "top_sci_feat": top_sci_feat, "top_his_feat": top_his_feat,
            "neutral_prompt": neutral_prompt,
            "neutral_gen": base_gen_steer,
            "science_gen": sci_gen,
            "history_gen": his_gen,
            "sae_single_feat_gen": sae_gen,
        },
    }
    with open(os.path.join(ART_DIR, "results_qwen500m.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # FIGURE 1: Logit Lens + Causal Tracing (24 layers!)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    xs_l = list(range(len(lens_cairo)))
    axes[0].plot(xs_l, [p * 100 for p in lens_cairo], "o-", lw=2, label=ar("القاهرة ← مصر"))
    axes[0].plot(xs_l, [p * 100 for p in lens_riyadh], "s-", lw=2, label=ar("الرياض ← المملكة"))
    axes[0].plot(xs_l, [p * 100 for p in lens_paris], "^--", lw=2, label="France -> Paris")
    axes[0].set_title(ar("عدسة Logit Lens عبر 24 طبقة"))
    axes[0].set_xlabel(ar("رقم الطبقة (0 = إمبدنغ، 24 = نهائي)"))
    axes[0].set_ylabel(ar("احتمال الحقيقة الصحيحة (%)"))
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    ls = np.arange(nL)
    axes[1].bar(ls - 0.18, [p * 100 for p in ct_ar["mlp_probs"]], width=0.36, color="#1f4e79", label=ar("ترقيع MLP"))
    axes[1].bar(ls + 0.18, [p * 100 for p in ct_ar["attn_probs"]], width=0.36, color="#c0392b", label=ar("ترقيع Attention"))
    axes[1].axhline(ct_ar["p_corrupt"] * 100, color="gray", ls="--", lw=1, label=ar("أساس مُفسَد"))
    axes[1].set_title(ar("التتبع السببي العربي: «القاهرة هي عاصمة ← مصر»"))
    axes[1].set_xlabel(ar("رقم الطبقة (0..23)"))
    axes[1].set_ylabel(ar("استعادة الاحتمال (%)"))
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].bar(ls - 0.18, [p * 100 for p in ct_en["mlp_probs"]], width=0.36, color="#1e8449", label=ar("ترقيع MLP"))
    axes[2].bar(ls + 0.18, [p * 100 for p in ct_en["attn_probs"]], width=0.36, color="#d35400", label=ar("ترقيع Attention"))
    axes[2].axhline(ct_en["p_corrupt"] * 100, color="gray", ls="--", lw=1, label=ar("أساس مُفسَد"))
    axes[2].set_title(ar("التتبع السببي الإنجليزي: France -> Paris"))
    axes[2].set_xlabel(ar("رقم الطبقة (0..23)"))
    axes[2].set_ylabel(ar("استعادة الاحتمال (%)"))
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.suptitle(ar("نموذج Qwen2.5-0.5B (494M معلمة): أين تُستدعى الحقائق العربية والإنجليزية عبر 24 طبقة؟"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig01_qwen500m_causal_tracing.png"))
    plt.close(fig)

    # FIGURE 2: Surgical ROME Fact Editing + Hallucination Repair + Specificity!
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    cats = [ar("الهدف (مصر→المملكة)\nاحتمال الجديد"), ar("الهدف القديم\n(مصر)"), ar("إصلاح الهلوسة\n(الفرنسية)")]
    bef_v = [p_targ_a0 * 100, p_orig_a0 * 100, p_b0 * 100]
    aft_v = [p_targ_a1 * 100, p_orig_a1 * 100, p_b1 * 100]
    x0 = np.arange(len(cats))
    axes[0].bar(x0 - 0.18, bef_v, width=0.35, color="#7f8c8d", label=ar("قبل التعديل"))
    axes[0].bar(x0 + 0.18, aft_v, width=0.35, color="#1f4e79", label=ar("بعد ROME الداخلي"))
    for i, (b, a) in enumerate(zip(bef_v, aft_v)):
        axes[0].text(i - 0.18, b + 1.5, f"{b:.1f}%", ha="center", fontsize=8.5)
        axes[0].text(i + 0.18, a + 1.5, f"{a:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(cats, fontsize=9)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel(ar("الاحتمال (%)"))
    axes[0].set_title(ar("التعديل الجراحي داخل mlp.down_proj (بلا لمس lm_head)"))
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # Specificity chart
    sp_labels = [ar("الرياض"), ar("لندن"), ar("لغة مصر"), ar("لغة السعودية"), "France", "Egypt", "Planet"]
    sp_bef = [r["p_before"] * 100 for r in spec_after_a]
    sp_aft = [r["p_after"] * 100 for r in spec_after_a]
    x1 = np.arange(len(sp_labels))
    axes[1].bar(x1 - 0.18, sp_bef, width=0.35, color="#95a5a6", label=ar("قبل التعديل"))
    axes[1].bar(x1 + 0.18, sp_aft, width=0.35, color="#1e8449", label=ar("بعد التعديل (سليمة)"))
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels(sp_labels, fontsize=8.5)
    axes[1].set_ylim(0, 95)
    axes[1].set_ylabel(ar("احتمال الحقيقة غير المعدّلة (%)"))
    axes[1].set_title(ar(f"فحص الأعراض الجانبية: {preserved_a}/{len(spec_suite)} حقائق سليمة | ΔPPL = {ppl_after_a-base_ppl:+.3f}"))
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(ar("إثبات التعديل الجراحي (ROME) وإصلاح الهلوسة داخل أوزان Qwen2.5-0.5B (494M)"), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig02_qwen500m_rome_surgery.png"))
    plt.close(fig)

    print(f"\nALL DONE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
