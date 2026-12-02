import os, json, numpy as np
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts") + os.sep
tr = np.load(ART + "train_ids.npy")
va = np.load(ART + "val_ids.npy")
V = 56
uni = np.bincount(tr, minlength=V)
bi = np.zeros((V, V))
for a, b in zip(tr[:-1], tr[1:]):
    bi[a, b] += 1
tri = {}
for a, b, c in zip(tr[:-2], tr[1:-1], tr[2:]):
    tri.setdefault((int(a), int(b)), np.zeros(V))[int(c)] += 1
# sequential evaluation on ALL val positions (teacher forcing)
acc_u = acc_b = acc_t = 0
n = 0
seen = 0
for i in range(len(va) - 3):
    a, b, c = int(va[i]), int(va[i + 1]), int(va[i + 2])
    acc_u += int(np.argmax(uni) == c)
    acc_b += int(np.argmax(bi[a]) == c)
    arr = tri.get((a, b))
    if arr is not None:
        seen += 1
        acc_t += int(np.argmax(arr) == c)
    n += 1
print(json.dumps({"n": n, "unigram": acc_u / n, "bigram": acc_b / n,
                  "trigram": acc_t / n, "trigram_seen_frac": seen / n}, indent=1))
