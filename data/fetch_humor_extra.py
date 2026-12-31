"""Fetch additional human humor corpora (zero self-rating) + build matched-format rating-free controls:
  1. Jester-1 100 joke texts (paired with 19,636 human crowd ratings from corpora/jester1.csv!)
  2. Reddit r/Jokes with real behavioral upvotes (SocialGrep/one-million-reddit-jokes — FMA analogue!)
  3. Matched-format rating-free Wall 2 control: `humicro1_randswap` (same plain headlines, same edit-word pool
     shuffled to a different headline — breaks the frame WITHOUT resolving, zero funniness ratings!)
Saves corpora/manifest_extra.json for fast packing across all models.
"""
import os, json, csv, io, re, urllib.request
import numpy as np
import pyarrow.parquet as pq

os.makedirs("corpora", exist_ok=True)
rng = np.random.default_rng(42)

# 1. Jester-1 100 joke texts + exact 19,636-human crowd ratings from corpora/jester1.csv
jester_csv_url = "https://raw.githubusercontent.com/S-acharya57/Jokes-Recommendation/main/data/jester_items.csv"
print("Fetching Jester joke texts...", flush=True)
raw_txt = None
for branch in ("main", "master"):
    try:
        raw_txt = urllib.request.urlopen(jester_csv_url.replace("/main/", f"/{branch}/"), timeout=20).read().decode("utf-8", errors="replace")
        break
    except Exception as e:
        print(f"  branch {branch}: {e}")

jester_texts = {}
if raw_txt:
    reader = csv.DictReader(io.StringIO(raw_txt))
    print("  Jester CSV cols:", reader.fieldnames)
    for row in reader:
        # Handle typical column names: jokeId / jokeText
        ks = list(row.keys())
        jid = int(str(row[ks[0]]).strip())
        txt = re.sub(r"\s+", " ", str(row[ks[1]]).strip())
        if 1 <= jid <= 100:
            jester_texts[jid] = txt

print(f"  Loaded {len(jester_texts)}/100 Jester-1 joke texts")
if len(jester_texts) == 100:
    # Compute exact crowd z-mean and raw mean from corpora/jester1.csv
    raw_r = open("corpora/jester1.csv", "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="replace")
    rows = []
    for line in raw_r.splitlines():
        if not line.strip(): continue
        parts = line.split(",")
        if len(parts) < 101: continue
        vals = np.array([float(x) for x in parts[1:101]], dtype=np.float32)
        vals[vals == 99.0] = np.nan
        if np.sum(~np.isnan(vals)) >= 50:
            rows.append(vals)
    R = np.stack(rows, 0)
    Z = (R - np.nanmean(R, 1, keepdims=True)) / (np.nanstd(R, 1, keepdims=True) + 1e-6)
    crowd_z = np.nanmean(Z, 0)
    crowd_raw = np.nanmean(R, 0)
    jester_items = []
    for j in range(1, 101):
        txt = jester_texts[j]
        # Split setup vs punchline at last sentence boundary or midpoint
        sents = re.split(r"(?<=[.!?])\s+", txt)
        if len(sents) >= 2:
            pref = " ".join(sents[:-1]) + " "
            tgt = sents[-1]
        else:
            ws = txt.split(); c = max(1, len(ws) // 2)
            pref = " ".join(ws[:c]) + " "; tgt = " ".join(ws[c:])
        jester_items.append({
            "id": f"jester_{j:03d}", "joke_id": j,
            "crowd_z": float(crowd_z[j - 1]), "crowd_raw": float(crowd_raw[j - 1]),
            "prefix": pref, "target": tgt, "text": txt,
        })
    print(f"  Jester-1 top joke (z={max(x['crowd_z'] for x in jester_items):+.2f}): {max(jester_items, key=lambda x: x['crowd_z'])['text'][:90]}...")
    print(f"  Jester-1 bot joke (z={min(x['crowd_z'] for x in jester_items):+.2f}): {min(jester_items, key=lambda x: x['crowd_z'])['text'][:90]}...")
else:
    jester_items = []

# 2. Reddit r/Jokes with behavioral upvotes (SocialGrep/one-million-reddit-jokes)
red_p = "corpora/reddit_jokes_raw.parquet"
if not os.path.exists(red_p):
    print("Downloading SocialGrep/one-million-reddit-jokes parquet...", flush=True)
    url = "https://huggingface.co/api/datasets/SocialGrep/one-million-reddit-jokes/parquet/default/train/0.parquet"
    urllib.request.urlretrieve(url, red_p)
t = pq.read_table(red_p)
print(f"Reddit parquet: {len(t)} rows, cols={t.column_names}", flush=True)
titles = t["title"].to_pylist()
bodies = t["selftext"].to_pylist()
scores = t["score"].to_pylist()

cands = []
seen_t = set()
for ti, bo, sc in zip(titles, bodies, scores):
    if not ti or not bo or sc is None: continue
    ti = re.sub(r"\s+", " ", str(ti).strip())
    bo = re.sub(r"\s+", " ", str(bo).strip())
    if len(ti) < 12 or len(ti) > 160 or len(bo) < 4 or len(bo) > 200: continue
    low_b = bo.lower()
    if any(bad in low_b for bad in ("[removed]", "[deleted]", "http://", "https://", "edit:", "r/")): continue
    if ti.lower() in seen_t: continue
    seen_t.add(ti.lower())
    cands.append((ti, bo, int(sc)))
print(f"  Clean short Reddit jokes: {len(cands)}", flush=True)

# Stratified sample across upvote spectrum: 1,000 low (0-5) + 500 mid (15-80) + 500 high (200+)
low = [c for c in cands if 0 <= c[2] <= 5]
mid = [c for c in cands if 15 <= c[2] <= 80]
high = [c for c in cands if c[2] >= 200]
print(f"  Reddit pools: low={len(low)}, mid={len(mid)}, high={len(high)}")
pick = []
for pool, n in [(low, 1000), (mid, 500), (high, 500)]:
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    for i in idx:
        pick.append(pool[i])
rng.shuffle(pick)
reddit_items = [
    {"id": f"red_{i:04d}", "prefix": ti + " ", "target": bo, "score": sc, "log_score": float(np.log1p(max(0, sc)))}
    for i, (ti, bo, sc) in enumerate(pick)
]

# 3. Matched-format rating-free Wall 2 control: `humicro1_randswap`
# Same exact plain headlines & same exact edit-word pool, shuffled across headlines (ZERO funniness labels!)
M = json.load(open("corpora/manifest.json"))
H1 = M["humicro1"]
H1_all_raw = {r["id"]: r for r in json.load(open("corpora/humicroedit1.json"))}
ew_pool = [H1_all_raw[r["id"]]["edit_word"] for r in H1]
perm = rng.permutation(len(H1))
for i in range(len(H1)):
    if perm[i] == i or ew_pool[perm[i]].lower() == ew_pool[i].lower():
        perm[i] = (i + 1) % len(H1)

randswap_items = []
for i, r in enumerate(H1):
    raw_r = H1_all_raw[r["id"]]
    pl = raw_r["plain"]
    orig_w = raw_r["orig_word"]
    fake_w = ew_pool[perm[i]]
    # Replace orig_word with fake_w at the exact same slot!
    if orig_w and orig_w in pl:
        idx = pl.find(orig_w)
        fake_ed = pl[:idx] + fake_w + pl[idx + len(orig_w):]
        pref, tgt = fake_ed[:idx], fake_ed[idx:]
    else:
        ws = pl.split(); c = max(1, len(ws) // 2)
        ws[c] = fake_w
        fake_ed = " ".join(ws)
        pref, tgt = " ".join(ws[:c]) + " ", " ".join(ws[c:])
    randswap_items.append({"id": r["id"] + "_rand", "prefix": pref, "target": tgt, "fake_word": fake_w, "edited": fake_ed})

out = {"jester100": jester_items, "reddit2k": reddit_items, "humicro1_randswap": randswap_items}
json.dump(out, open("corpora/manifest_extra.json", "w"))
print(f"SAVED corpora/manifest_extra.json: jester={len(jester_items)}, reddit={len(reddit_items)}, randswap={len(randswap_items)}")
