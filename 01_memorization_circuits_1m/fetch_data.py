"""Fetch a real Arabic text (Arabic Wikipedia extract) and split it:
- 1000 chars  -> training text (our 1K experiment)
- 400 chars   -> held-out continuation (generalization check)
"""
import urllib.request, urllib.parse, json, re, os

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)


def fetch_extract(title):
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "format": "json",
        "redirects": "1",
        "titles": title,
    }
    url = "https://ar.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "interpretability-lab/0.1 (local research)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    page = list(data["query"]["pages"].values())[0]
    return page.get("extract", "")


def clean(t):
    t = t.replace("\u200f", "").replace("\u200e", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t


text = fetch_extract("اللغة العربية")
if not text:
    raise SystemExit("empty extract")

text = clean(text)
raw = text[:1600]
train = raw[:1000]
val = raw[1000:1400]

with open(f"{OUT}/raw.txt", "w", encoding="utf-8") as f:
    f.write(raw)
with open(f"{OUT}/train.txt", "w", encoding="utf-8") as f:
    f.write(train)
with open(f"{OUT}/val.txt", "w", encoding="utf-8") as f:
    f.write(val)

chars = sorted(set(raw))
with open(f"{OUT}/soft_vocab.json", "w", encoding="utf-8") as f:
    json.dump(chars, f, ensure_ascii=False)

print("raw_len", len(raw), "train_len", len(train), "val_len", len(val), "vocab_size", len(chars))
print("VOCAB:", "".join(chars))
print("TRAIN_SAMPLE:", train[:160])
print("VAL_SAMPLE:", val[:120])
