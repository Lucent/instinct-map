"""Fetch and prepare core existing human humor datasets for humor-hash.
Datasets downloaded via huggingface_hub + pyarrow (no self-rating, zero leakage):
  1) Humicroedit (SemEval-2020, tasksource/humicroedit):
     - subtask-1: ~15,000 real news headlines with ONE word swapped, rated 0-3 by 5 judges!
     - subtask-2: paired funniness comparisons of two different 1-word edits of the EXACT same headline!
  2) New Yorker Caption Contest (jmhessel/newyorker_caption_contest, ranking split):
     - text cartoon description + two competing captions for the same cartoon, ranked by crowd votes!
  3) Short Jokes (Maximofn/short-jokes-dataset):
     - clean sample of short jokes & setup-punchline jokes for joke-vs-prose & zero-rating broken-twin lessons!
Saves clean JSON files under corpora/ so every downstream model reads the exact same stimuli.
"""
import os, json, re
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi

os.makedirs("corpora", exist_ok=True)
api = HfApi()

def read_pq(repo, path):
    fp = hf_hub_download(repo_id=repo, filename=path, repo_type="dataset")
    tbl = pq.read_table(fp)
    return tbl.to_pylist()

# 1. Humicroedit subtask-1 (single edited headlines with per-judge grades & meanGrade) & subtask-2 (pairwise)
print("=== Fetching Humicroedit ===")
h1 = []
for split, fn in [("train", "subtask-1/train-00000-of-00001.parquet"),
                  ("val", "subtask-1/validation-00000-of-00001.parquet"),
                  ("test", "subtask-1/test-00000-of-00001.parquet")]:
    rows = read_pq("tasksource/humicroedit", fn)
    print(f"  subtask-1 {split}: {len(rows)} rows, cols={list(rows[0].keys())}")
    for r in rows:
        orig = r["original"]
        # Replace <word/> with edit
        edited = re.sub(r"<[^>]+/>", r["edit"], orig)
        plain = re.sub(r"<([^>]+)/>", r"\1", orig)
        grades = [int(c) for c in str(r["grades"]) if c.isdigit()]
        h1.append({
            "id": str(r["id"]), "split": split,
            "plain": plain, "edited": edited,
            "orig_word": re.search(r"<([^>]+)/>", orig).group(1) if re.search(r"<([^>]+)/>", orig) else "",
            "edit_word": r["edit"],
            "grades": grades, "mean": float(r["meanGrade"])
        })
json.dump(h1, open("corpora/humicroedit1.json", "w"))
print(f"  Saved corpora/humicroedit1.json: {len(h1)} items; sample={h1[0]}")

h2 = []
for split, fn in [("train", "subtask-2/train.parquet"),
                  ("val", "subtask-2/validation.parquet"),
                  ("test", "subtask-2/test.parquet")]:
    rows = read_pq("tasksource/humicroedit", fn)
    print(f"  subtask-2 {split}: {len(rows)} rows, cols={list(rows[0].keys())}")
    for r in rows:
        h2.append({"split": split, **{k: v for k, v in r.items() if isinstance(v, (str, int, float, bool)) or v is None}})
json.dump(h2, open("corpora/humicroedit2.json", "w"))
print(f"  Saved corpora/humicroedit2.json: {len(h2)} items")

# 2. New Yorker Caption Contest (ranking split — text scene description + 2 captions + human winner)
print("\n=== Fetching New Yorker Caption Contest (ranking) ===")
ny_files = [s.rfilename for s in api.dataset_info("jmhessel/newyorker_caption_contest").siblings if s.rfilename.endswith(".parquet")]
rank_files = [f for f in ny_files if f.startswith("ranking/")]
print("  NYCC ranking files:", rank_files)
ny = []
for fn in rank_files:
    split = os.path.basename(fn).split("-")[0]
    rows = read_pq("jmhessel/newyorker_caption_contest", fn)
    # Strip heavy image bytes; keep text descriptions, location, uncanny, caption_choices, label!
    keep_cols = [k for k in rows[0].keys() if k != "image"]
    print(f"  NYCC {split}: {len(rows)} rows, text cols={keep_cols}")
    for r in rows:
        item = {"split": split}
        for k in keep_cols:
            v = r[k]
            if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
                item[k] = v
        ny.append(item)
json.dump(ny, open("corpora/nycc_ranking.json", "w"))
print(f"  Saved corpora/nycc_ranking.json: {len(ny)} items; sample keys={list(ny[0].keys())}")

# 3. Short Jokes (clean subset for joke vs non-joke & zero-rating broken-twin structural lessons)
print("\n=== Fetching Short Jokes ===")
sj_rows = read_pq("Maximofn/short-jokes-dataset", "data/train-00000-of-00001.parquet")
print(f"  Short jokes total: {len(sj_rows)} rows, cols={list(sj_rows[0].keys())}")
# Keep clean 2-part Q&A jokes (setup ending in ? + punchline) for zero-rating broken-twin lessons, plus general short jokes
qa = []
general = []
for r in sj_rows:
    txt = str(r["Joke"]).strip()
    if not (25 <= len(txt) <= 180): continue
    if "?" in txt and txt.count("?") == 1:
        a, b = txt.split("?", 1)
        a, b = a.strip() + "?", b.strip()
        if 12 <= len(a) <= 110 and 4 <= len(b) <= 90 and not b.startswith("http"):
            qa.append({"id": r["ID"], "setup": a, "punch": b, "full": a + " " + b})
    else:
        general.append({"id": r["ID"], "full": txt})
    if len(qa) >= 4000 and len(general) >= 4000:
        break
json.dump({"qa": qa[:4000], "general": general[:4000]}, open("corpora/shortjokes.json", "w"))
print(f"  Saved corpora/shortjokes.json: {len(qa[:4000])} Q&A pairs, {len(general[:4000])} general")
