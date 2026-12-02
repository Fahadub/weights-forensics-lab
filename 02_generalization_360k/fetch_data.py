import urllib.request, urllib.parse, json, re, os, sys

OUT = os.path.dirname(os.path.abspath(__file__))

TITLES = ["اللغة العربية", "الرياضيات", "الفيزياء", "الكيمياء", "علم الحاسوب",
          "الطب", "التاريخ", "الجغرافيا", "الفلسفة", "الأدب", "الفلك", "الاقتصاد"]


def fetch_extract(title):
    params = {"action": "query", "prop": "extracts", "explaintext": "1", "format": "json",
              "redirects": "1", "titles": title}
    url = "https://ar.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "interpretability-lab/0.2 (local research)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    page = list(data["query"]["pages"].values())[0]
    return page.get("extract", "")


def clean(t):
    t = t.replace("\u200f", "").replace("\u200e", "")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


texts = []
for t in TITLES:
    try:
        ex = clean(fetch_extract(t))
        if len(ex) > 2000:
            texts.append(ex)
            print("fetched", t, len(ex), flush=True)
    except Exception as e:
        print("skip", t, e, flush=True)

full = " ".join(texts)
full = re.sub(r"\s+", " ", full).strip()
print("total chars", len(full), flush=True)

target = 210_000
if len(full) < target:
    print("WARNING: not enough text; using", len(full), flush=True)
    target = len(full)
full = full[:target]
train = full[:target - 10_000]
val = full[target - 10_000:]

with open(os.path.join(OUT, "raw.txt"), "w", encoding="utf-8") as f:
    f.write(full)
with open(os.path.join(OUT, "train.txt"), "w", encoding="utf-8") as f:
    f.write(train)
with open(os.path.join(OUT, "val.txt"), "w", encoding="utf-8") as f:
    f.write(val)

chars = sorted(set(full))
with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(chars, f, ensure_ascii=False)
with open(os.path.join(OUT, "config.json"), "w", encoding="utf-8") as f:
    json.dump({"vocab_size": len(chars), "d": 80, "n_layer": 4, "n_head": 4, "ctx": 256,
               "train_len": len(train), "val_len": len(val)}, f, ensure_ascii=False, indent=1)
print("train", len(train), "val", len(val), "vocab", len(chars))
print("VOCAB:", "".join(chars))
