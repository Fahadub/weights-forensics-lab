"""Quick regularization sweep for MEMIT3 (n=5) to reach 0 side effects."""
import os
import sys
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import memit3 as M
from analyze1 import load_json, read_texts, make_windows


def run(lam):
    vocab = load_json("vocab.json")
    stoi = {c: i for i, c in enumerate(vocab)}
    train, _ = read_texts()
    ids = [stoi[c] for c in train]
    model, cfg = M.load_model()
    X, Y, starts = make_windows(ids, cfg["ctx"])
    with torch.no_grad():
        base_pred = model(X).argmax(-1)
    # same fact selection
    g = np.random.RandomState(0)
    cand = [(b, t) for b in range(4) for t in range(20, 250, 7)]
    pool = []
    with torch.no_grad():
        lg0 = model(X)
    for (b, t) in cand:
        target = int(torch.topk(torch.softmax(lg0[b, t], -1), 3).indices[1])
        pool.append(((b, t), target))
    facts = pool[:5]
    trace = []
    for layer, frac in ((1, 0.30), (2, 0.45), (3, 1.00)):
        xf = M.capture_xfinal(model, X)
        R, probs = M.optimize_R(model, xf, facts)
        keys = M.capture_keys(model, X, layer)
        K_all = keys.reshape(-1, keys.shape[-1])
        K_e = torch.stack([keys[b, t] for (b, t), _ in facts], 1)
        C0 = (K_all.T @ K_all) / len(K_all) + lam * torch.eye(K_all.shape[1])
        U = torch.linalg.solve(C0, K_e)
        G = K_e.T @ U
        dW = (frac * R.T) @ torch.linalg.solve(G, U.T)
        with torch.no_grad():
            model.blocks[layer].fc2.weight.data.add_(dW)
        with torch.no_grad():
            cur = [float(torch.softmax(model(X)[b, t], -1)[target]) for (b, t), target in facts]
        trace.append((layer, min(cur)))
    with torch.no_grad():
        pred = model(X).argmax(-1)
    fact_changed = sum(1 for (b, t), target in facts if int(pred[b, t]) != int(base_pred[b, t]))
    side = int((pred != base_pred).sum()) - fact_changed
    hit = sum(1 for (b, t), target in facts if int(pred[b, t]) == target)
    return {"lam": lam, "hits": hit, "min_prob": min(cur), "side": side, "trace": trace}


if __name__ == "__main__":
    out = []
    for lam in (0.005, 0.02, 0.05, 0.1, 0.2):
        r = run(lam)
        out.append(r)
        print(r, flush=True)
    json.dump(out, open(os.path.join(HERE, "artifacts", "memit3_sweep.json"), "w"), indent=1)
    print("SWEEP_DONE")
