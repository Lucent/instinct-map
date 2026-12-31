"""Download the AVA human photographic aesthetics test split (2,555 images, ~210 human raters/photo).

Downloads into corpora/ava/ (gitignored) for experiments/vision/02_ava_real_photos.py.
"""
import os
from huggingface_hub import hf_hub_download

OUT_DIR = os.environ.get("AVA_DIR", "corpora/ava")
os.makedirs(OUT_DIR, exist_ok=True)

path = hf_hub_download(
    repo_id="trojblue/AVA-aesthetics-10pct-min50-10bins",
    filename="data/test-00000-of-00002.parquet",
    repo_type="dataset",
    local_dir=OUT_DIR,
)
print(f"Downloaded AVA test parquet to: {path}")
