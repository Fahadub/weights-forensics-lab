"""exp_1m_bpe: fetch ~1M Arabic chars, train Arabic BPE (512), train a ~1.1M-param
GPT with random-offset windows, evaluate, save everything."""
import os
import sys
import re
import json
import math
import time
import urllib.request
import urllib.parse

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models as tk_models, trainers, pre_tokenizers, decoders

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import GPT

ART = os.path.join(HERE, "artifacts")
MODELS = os.path.join(HERE, "models")
os.makedirs(ART, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

TITLES = [
    "اللغة العربية", "الرياضيات", "الفيزياء", "الكيمياء", "علم الحاسوب",
    "الطب", "التاريخ", "الجغرافيا", "الفلسفة", "الأدب",
    "الفلك", "الاقتصاد", "الفيزيولوجيا", "علم النفس", "علم الاجتماع",
    "الهندسة", "الزراعة", "الموسيقى", "الفن", "الأديان",
    "القانون", "السياسة", "البيئة", "المناخ", "الطاقة",
    "النقل", "التعليم", "الصناعة", "التجارة", "السياحة",
    "الآثار", "الخط العربي", "الشعر العربي", "النحو", "البلاغة",
    "التقنية", "الإنترنت", "الروبوت", "الذكاء الاصطناعي", "البيانات",
]


def fetch_batch(titles):
    params = {"action": "query", "prop": "extracts", "explaintext": "1", "format": "json",
              "redirects": "1", "exlimit": "max", "titles": "|".join(titles)}
    url = "https://ar.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "interpretability-lab/0.3 (local research)"})
    with urllib.request.urlopen(req, timeout=40) as r:
        data = json.load(r)
    texts = []
    for page in data["query"]["pages"].values():
        ex = page.get("extract", "")
        if len(ex) > 2000:
            texts.append(ex)
    return texts


def clean(t):
    import re
    t = t.replace("\u200f", "").replace("\u200e", "")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def main():
    # ---------------- data ----------------
    corpus_path = os.path.join(HERE, "corpus.txt")
    if os.path.exists(corpus_path) and os.path.getsize(corpus_path) > 900_000:
        corpus = open(corpus_path, encoding="utf-8").read()
        print("cached corpus", len(corpus), flush=True)
    else:
        texts = []
        total = 0
        for i, title in enumerate(TITLES):
            try:
                titles = [title] + TITLES[i + 1:i + 4]
                ts = [clean(t) for t in fetch_batch(titles)]
                for t in ts:
                    if t not in texts:
                        texts.append(t)
                        total += len(t)
            except Exception as e:
                print("fetch fail", title, str(e)[:60], flush=True)
            if i % 10 == 0:
                print("fetched", total, flush=True)
            if total >= 1_050_000:
                break
            time.sleep(0.35)
        corpus = re.sub(r"\s+", " ", " ".join(texts)).strip()
        extra = os.path.join(os.path.dirname(HERE), "02_generalization_360k", "raw.txt")
        if len(corpus) < 900_000 and os.path.exists(extra):
            extra_text = open(extra, encoding="utf-8").read()
            corpus = (corpus + " " + extra_text).strip()
            print("merged exp_gen corpus", len(corpus), flush=True)
        corpus = corpus[:1_050_000]
        open(corpus_path, "w", encoding="utf-8").write(corpus)
        print("corpus chars", len(corpus), flush=True)

    # ---------------- BPE tokenizer ----------------
    tok_path = os.path.join(HERE, "tokenizer.json")
    if os.path.exists(tok_path):
        tokenizer = Tokenizer.from_file(tok_path)
    else:
        tokenizer = Tokenizer(tk_models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=512, min_frequency=2, show_progress=False)
        tokenizer.train_from_iterator([corpus], trainer)
        tokenizer.save(tok_path)
    vocab_size = tokenizer.get_vocab_size()
    print("bpe vocab", vocab_size, flush=True)

    n_chars = len(corpus)
    val_chars = max(20_000, n_chars // 12)
    train_text = corpus[:n_chars - val_chars]
    val_text = corpus[n_chars - val_chars:]
    train_ids = tokenizer.encode(train_text).ids
    val_ids = tokenizer.encode(val_text).ids
    print("tokens train", len(train_ids), "val", len(val_ids),
          "tokens/char", round((len(train_ids) + len(val_ids)) / len(corpus), 3), flush=True)

    # ---------------- model/train ----------------
    ctx = 256
    torch.manual_seed(0)
    model = GPT(vocab_size, d=144, n_layer=4, n_head=4, ctx=ctx)
    npar = sum(p.numel() for p in model.parameters())
    print("params", npar, flush=True)
    train_t = torch.tensor(train_ids)
    val_t = torch.tensor(val_ids)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=2e-3, betas=(0.9, 0.95))
    steps = 1000
    g = torch.Generator().manual_seed(1)
    mf = open(os.path.join(ART, "metrics.jsonl"), "w", encoding="utf-8")
    ef = open(os.path.join(ART, "evals.jsonl"), "w", encoding="utf-8")
    t0 = time.perf_counter()
    model.train()

    def lr_at(s):
        if s < 100:
            return 2e-3 * (s + 1) / 100
        prog = (s - 100) / max(1, steps - 100)
        return 2e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

    def eval_ids(ids, seed):
        gg = torch.Generator().manual_seed(seed)
        starts = torch.randint(0, len(ids) - ctx - 1, (63,), generator=gg)
        X = torch.stack([ids[s:s + ctx] for s in starts])
        Y = torch.stack([ids[s + 1:s + 1 + ctx] for s in starts])
        model.eval()
        tot, cnt, corr = 0.0, 0, 0
        with torch.no_grad():
            for i in range(0, 63, 21):
                lg, loss = model(X[i:i + 21], Y[i:i + 21])
                tot += float(loss) * Y[i:i + 21].numel()
                cnt += Y[i:i + 21].numel()
                corr += int((lg.argmax(-1) == Y[i:i + 21]).sum())
        model.train()
        return tot / cnt, corr / cnt

    for step in range(steps):
        lr = lr_at(step)
        for grp in opt.param_groups:
            grp["lr"] = lr
        starts = torch.randint(0, len(train_t) - ctx - 1, (16,), generator=g)
        X = torch.stack([train_t[s:s + ctx] for s in starts])
        Y = torch.stack([train_t[s + 1:s + 1 + ctx] for s in starts])
        opt.zero_grad(set_to_none=True)
        logits, loss = model(X, Y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = float((logits.argmax(-1) == Y).float().mean())
        mf.write(json.dumps({"step": step, "loss": round(float(loss), 5), "acc": round(acc, 4),
                             "ms": round((time.perf_counter() - t0) * 1000 / (step + 1), 2)}) + "\n")
        if step == 0 or (step + 1) % 100 == 0:
            mf.flush()
            print(f"step {step + 1}/{steps} loss={float(loss):.4f} acc={acc:.3f} "
                  f"ms={(time.perf_counter() - t0) * 1000 / (step + 1):.1f}", flush=True)
        if (step + 1) % 300 == 0:
            vloss, vacc = eval_ids(val_t, 999)
            tloss, tacc = eval_ids(train_t, 7)
            ef.write(json.dumps({"step": step + 1, "train_loss": tloss, "train_acc": tacc,
                                 "val_loss": vloss, "val_acc": vacc}) + "\n")
            ef.flush()
            print(f"eval {step + 1}: train {tloss:.3f}/{tacc:.3f} | val {vloss:.3f}/{vacc:.3f}",
                  flush=True)

    vloss, vacc = eval_ids(val_t, 999)
    tloss, tacc = eval_ids(train_t, 7)
    ef.write(json.dumps({"step": steps, "train_loss": tloss, "train_acc": tacc,
                         "val_loss": vloss, "val_acc": vacc, "final": True}) + "\n")
    mf.close()
    ef.close()

    # free generation
    model.eval()
    prompt = "اللغة العربية"
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids[-ctx:]])
    out = list(ids)
    with torch.no_grad():
        for _ in range(200):
            logits = model(x[:, -ctx:])[0, -1] / 0.85
            v, idx = torch.topk(logits, 40)
            probs = torch.softmax(v, -1)
            nxt = int(idx[torch.multinomial(probs, 1)])
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    sample = tokenizer.decode(out)
    open(os.path.join(ART, "sample.txt"), "w", encoding="utf-8").write(sample)
    print("SAMPLE:", sample[:300], flush=True)

    torch.save({"model": model.state_dict(),
                "config": {"vocab_size": vocab_size, "d": 144, "n_layer": 4, "n_head": 4, "ctx": ctx},
                "tokenizer": tok_path, "npar": npar,
                "final": {"train_loss": tloss, "train_acc": tacc, "val_loss": vloss, "val_acc": vacc}},
               os.path.join(MODELS, "model_1m.pt"))
    with open(os.path.join(ART, "final.json"), "w", encoding="utf-8") as f:
        json.dump({"npar": npar, "vocab": vocab_size, "corpus_chars": len(corpus),
                   "train_tokens": len(train_ids), "val_tokens": len(val_ids),
                   "final": {"train_loss": tloss, "train_acc": tacc, "val_loss": vloss, "val_acc": vacc},
                   "elapsed_s": round(time.perf_counter() - t0, 1)}, f, indent=1)
    print("BUILD_1M_DONE", flush=True)


if __name__ == "__main__":
    main()
