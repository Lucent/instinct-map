"""Fetch real human emotion corpora (zero self-rating) for instinct-map:
  1. EmpatheticDialogues (32 fine-grained human emotions on real personal life stories!)
  2. GoEmotions (27 fine-grained human emotions on real Reddit comments!)
  3. dair-ai/emotion (6 core emotions — clean cross-corpus validation!)
Saves clean standardized JSON files in corpora/ with deterministic disjoint splits.
"""
import os, json, collections, urllib.request
import pyarrow.parquet as pq
import numpy as np

os.makedirs("corpora", exist_ok=True)
rng = np.random.default_rng(0)

def fetch_pq(url, local_path):
    if not os.path.exists(local_path):
        print(f"Downloading {local_path}...", flush=True)
        urllib.request.urlretrieve(url, local_path)
    return pq.read_table(local_path)

# 1. EmpatheticDialogues (32 emotions — personal life stories written by humans!)
ed_urls = [
    ("Adapting/empathetic_dialogues_v2", "https://huggingface.co/api/datasets/Adapting/empathetic_dialogues_v2/parquet/default/test/0.parquet",
     "https://huggingface.co/api/datasets/Adapting/empathetic_dialogues_v2/parquet/default/train/0.parquet"),
    ("Estwld/empathetic_dialogues_llm", "https://huggingface.co/api/datasets/Estwld/empathetic_dialogues_llm/parquet/default/test/0.parquet",
     "https://huggingface.co/api/datasets/Estwld/empathetic_dialogues_llm/parquet/default/train/0.parquet"),
]
ed_items = []
for name, u_te, u_tr in ed_urls:
    try:
        t_te = fetch_pq(u_te, f"corpora/ed_{name.split('/')[0]}_test.parquet")
        t_tr = fetch_pq(u_tr, f"corpora/ed_{name.split('/')[0]}_train.parquet")
        print(f"{name}: train={len(t_tr)}, test={len(t_te)}, cols={t_tr.column_names}", flush=True)
        print("  sample row:", {c: str(t_tr[c][0].as_py())[:120] for c in t_tr.column_names})
        cols = set(t_tr.column_names)
        # Find emotion & situation/prompt columns
        emo_c = next((c for c in ("emotion", "context", "label") if c in cols), None)
        txt_c = next((c for c in ("situation", "prompt", "chat_history", "utterance", "conversations") if c in cols), None)
        if emo_c and txt_c:
            seen = set()
            for sp, tab in (("test", t_te), ("train", t_tr)):
                emos = tab[emo_c].to_pylist()
                txts = tab[txt_c].to_pylist()
                for e, x in zip(emos, txts):
                    if not e or not x: continue
                    e_s = str(e).strip().lower()
                    x_s = x[0]["content"] if isinstance(x, list) and x and isinstance(x[0], dict) else str(x)
                    x_s = " ".join(x_s.replace("_comma_", ",").split())
                    if len(x_s) < 15 or len(x_s) > 400 or x_s.lower() in seen: continue
                    seen.add(x_s.lower())
                    ed_items.append({"split": sp, "emotion": e_s, "text": x_s})
            break
    except Exception as ex:
        print(f"  {name} failed: {ex}")

emo_counts = collections.Counter(r["emotion"] for r in ed_items)
print(f"EmpatheticDialogues clean unique situations: {len(ed_items)} across {len(emo_counts)} emotions")
print("  Top emotions:", emo_counts.most_common(35))
json.dump(ed_items, open("corpora/empathetic_dialogues.json", "w"))

# 2. GoEmotions (27 emotions + neutral on Reddit comments — single-label clean subset!)
GO_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
ge_te = fetch_pq("https://huggingface.co/api/datasets/google-research-datasets/go_emotions/parquet/simplified/test/0.parquet", "corpora/ge_test.parquet")
ge_va = fetch_pq("https://huggingface.co/api/datasets/google-research-datasets/go_emotions/parquet/simplified/validation/0.parquet", "corpora/ge_val.parquet")
ge_tr = fetch_pq("https://huggingface.co/api/datasets/google-research-datasets/go_emotions/parquet/simplified/train/0.parquet", "corpora/ge_train.parquet")
print(f"GoEmotions: train={len(ge_tr)}, val={len(ge_va)}, test={len(ge_te)}, cols={ge_tr.column_names}", flush=True)

ge_items = []
seen_g = set()
for sp, tab in (("test", ge_te), ("val", ge_va), ("train", ge_tr)):
    txts = tab["text"].to_pylist()
    labs = tab["labels"].to_pylist()
    for x, ls in zip(txts, labs):
        if not ls or len(ls) != 1: continue  # Clean single-label items!
        emo = GO_LABELS[int(ls[0])]
        x_s = " ".join(str(x).split())
        if len(x_s) < 12 or len(x_s) > 300 or x_s.lower() in seen_g: continue
        seen_g.add(x_s.lower())
        ge_items.append({"split": sp, "emotion": emo, "text": x_s})
print(f"GoEmotions clean single-label items: {len(ge_items)} across {len(set(r['emotion'] for r in ge_items))} emotions")
print("  Counts:", collections.Counter(r["emotion"] for r in ge_items).most_common(30))
json.dump(ge_items, open("corpora/go_emotions.json", "w"))

# 3. dair-ai/emotion (6 core emotions)
EM6_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
e6_te = fetch_pq("https://huggingface.co/api/datasets/dair-ai/emotion/parquet/split/test/0.parquet", "corpora/em6_test.parquet")
e6_items = [{"emotion": EM6_LABELS[int(l)], "text": " ".join(str(x).split())}
            for x, l in zip(e6_te["text"].to_pylist(), e6_te["label"].to_pylist())]
print(f"dair-ai/emotion test: {len(e6_items)} items, counts={collections.Counter(r['emotion'] for r in e6_items)}")
json.dump(e6_items, open("corpora/emotion6.json", "w"))
print("ALL DATASETS FETCHED!")
