"""Export ~530-house balanced (Wikimedia + matched US Real-Estate tours) multi-scale
(0M -> 22M -> 86M -> 304M -> 1.1B DINOv2 -> 3B AIMv2 -> 6.7B DINOv3) interactive visualization data:
  - Visually-screened US real-estate home-tour exteriors added to all 6 coherent style islands
    (closing the photography-domain gap against glossy Nashville listings & 849 Bluff Drive)
  - Strictly neutral 12-feature post-crop photometric deconfound (luminance, contrast, DR,
    saturation, color temp, sky-blue, Laplacian sharpness, local contrast, vignette; zero labels,
    zero original aspect ratio, zero source tags)
  - Procrustes-aligned UMAP, Cosine t-SNE, and Linear PCA across all 7 models
  - Leave-one-out 6-island cosine similarities, nearest-island distances, and Top-3 neighbors
  - Independent same-domain checks: 100% Wikimedia-only AND 100% Real-Estate-only AUCs
  - MIT Place Pulse 2.0 human perception scores (beautiful, wealthy, boring, depressing)
"""
import gc
import json
import math
import os
import sys
import time
import types
import numpy as np
import torch
import torch.nn as nn
import umap
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score
from torchvision import transforms as T
from torchvision.models import vit_b_16
from transformers import AutoConfig, AutoImageProcessor, AutoModel

MODELS = [
    ("naive_vit",    "Untrained ViT", "facebook/dinov2-base",                     0.0,    True,  "dinov2"),
    ("dinov2_small", "DINOv2-Small",  "facebook/dinov2-small",                    22.0,   False, "dinov2"),
    ("dinov2_base",  "DINOv2-Base",   "facebook/dinov2-base",                     86.0,   False, "dinov2"),
    ("dinov2_large", "DINOv2-Large",  "facebook/dinov2-large",                    304.0,  False, "dinov2"),
    ("dinov2_giant", "DINOv2-Giant",  "facebook/dinov2-giant",                    1100.0, False, "dinov2"),
    ("aimv2_3b",     "AIMv2-3B",      "apple/aimv2-3B-patch14-224",               3000.0, False, "aimv2"),
    ("dinov3_7b",    "DINOv3-7B",     "facebook/dinov3-vit7b16-pretrain-lvd1689m", 6700.0, False, "dinov3"),
]

PURE_CLASSES = ["colonial", "tudor", "victorian", "greek_revival", "modernist", "ranch"]
NON_US_MCM_SUBSTR = ("druvciems", "north balwyn", "pavlovsky posad")
NASH_EXCLUDE = {36, 48, 60, 61, 63, 65, 66, 68, 69, 88, 100, 102, 106, 123, 130, 138, 139}
FEATURED_YT = ("u-icSclpo1o", "A5JKp6xWAKk", "WY-0nBYjaKs")

# Visually-screened, zero-text, zero-person, 100% US real-estate home-tour exteriors (Batches 1-3)
RE_KEPT_1 = {
    "colonial":      [1, 4, 7, 11, 17, 24, 25, 28, 35, 36, 37],
    "tudor":         [3, 10, 13, 14, 39],
    "victorian":     [8, 25, 40],
    "greek_revival": [2, 13, 16, 17, 19, 20, 23, 34, 35, 38],
    "ranch":         [2, 3, 12, 25],
    "modernist":     [2, 13, 14, 15, 19, 23, 34],
}
RE_KEPT_2 = {
    "colonial":      [0, 1, 2, 3, 5, 7, 8, 9, 11, 12, 14, 16, 21, 23],
    "tudor":         [0, 3, 6, 7, 8, 10, 12, 13, 16, 17, 20, 21, 25, 26],
    "victorian":     [6, 9, 19, 23, 25],
    "greek_revival": [0, 13, 14, 17],
    "ranch":         [5, 16, 33],
    "modernist":     [4, 6, 8, 9, 11, 12, 16, 19, 23, 29, 33, 35],
}
# Two clean single-story mid-century ranch homes returned under Batch 2 modernist query
RE_KEPT_2_AS_RANCH = [10, 22]
RE_KEPT_3 = {
    "victorian":     [14, 19, 28, 33, 34],
    "ranch":         [12, 24, 33],
}

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
auc_fn = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))


def trim_black_bars(img, thresh=14):
    """Strip black letterbox/pillarbox bars before center-cropping."""
    arr = np.asarray(img)
    mask = arr.max(axis=2) > thresh
    rows = np.where(mask.mean(axis=1) > 0.15)[0]
    cols = np.where(mask.mean(axis=0) > 0.15)[0]
    if len(rows) > 64 and len(cols) > 64:
        return img.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))
    return img


def center_crop(img, size=224):
    img = trim_black_bars(img)
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


def photo_stats_strict(im224):
    """12 strictly post-crop photometric/lens features (zero labels, zero aspect ratio, zero source tags)."""
    arr = np.asarray(im224, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 1e-4, (mx - mn) / (mx + 1e-4), 0.0)
    lap = (
        -4.0 * lum[1:-1, 1:-1]
        + lum[:-2, 1:-1] + lum[2:, 1:-1]
        + lum[1:-1, :-2] + lum[1:-1, 2:]
    )
    blue_sky = float(np.mean((b[:75] > r[:75] + 0.06) & (b[:75] > 0.45)))
    blk = lum.reshape(14, 16, 14, 16).std(axis=(1, 3)).mean()
    vig = float(lum.mean() - lum[56:168, 56:168].mean())
    return np.array([
        float(lum.mean()),
        float(lum.std()),
        float(np.percentile(lum, 95) - np.percentile(lum, 5)),
        float(sat.mean()),
        float(sat.std()),
        float(np.percentile(sat, 95)),
        float((r - b).mean()),
        float((g - 0.5 * (r + b)).mean()),
        blue_sky,
        float(np.log1p(lap.var() * 1e4)),
        float(blk),
        vig,
    ], dtype=np.float32)


def residualize_photometry(Rn, P_std):
    """Linearly project out the 12 standardized post-crop photometric features (ridge-stabilized, zero labels)."""
    X = np.concatenate([np.ones((len(P_std), 1), dtype=np.float64), P_std.astype(np.float64)], axis=1)
    reg = np.eye(X.shape[1]) * 1e-1
    reg[0, 0] = 0.0
    B = np.linalg.solve(X.T @ X + reg, X.T @ Rn.astype(np.float64))
    Rr = (Rn.astype(np.float64) - X @ B).astype(np.float32)
    return Rr / (np.linalg.norm(Rr, axis=1, keepdims=True) + 1e-8)


def extract_vision(model_name, untrained, family, images_224):
    dtype = torch.bfloat16 if family in ("aimv2", "dinov3") else torch.float16
    bs = 8 if family == "dinov3" else (12 if family == "aimv2" else (16 if "giant" in model_name else (24 if "large" in model_name else 48)))

    proc = AutoImageProcessor.from_pretrained(model_name)
    if untrained:
        torch.manual_seed(42)
        cfg = AutoConfig.from_pretrained(model_name)
        model = AutoModel.from_config(cfg).to("cuda", dtype=dtype).eval()
    else:
        model = AutoModel.from_pretrained(model_name, dtype=dtype).to("cuda").eval()

    R_all = []
    with torch.no_grad():
        for i in range(0, len(images_224), bs):
            inp = proc(images=images_224[i:i + bs], return_tensors="pt")
            pv = inp["pixel_values"].to("cuda", dtype=dtype)
            out = model(pixel_values=pv, output_hidden_states=True)
            hs = out.hidden_states
            nL = len(hs) - 1
            if family in ("dinov2", "dinov3"):
                mid_L = int(round(nL * 0.72))
                r1 = hs[mid_L + 1][:, 0, :].float().cpu().numpy()
                r2 = hs[-1][:, 0, :].float().cpu().numpy()
            else:
                mid_L = int(round(nL * 0.75))
                r1 = hs[mid_L + 1].float().mean(dim=1).cpu().numpy()
                r2 = hs[-1].float().mean(dim=1).cpu().numpy()
            r1 /= (np.linalg.norm(r1, axis=1, keepdims=True) + 1e-8)
            r2 /= (np.linalg.norm(r2, axis=1, keepdims=True) + 1e-8)
            R_all.append(np.concatenate([r1, r2], axis=1))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    R = np.concatenate(R_all, axis=0).astype(np.float32)
    return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)


def score_place_pulse(images_rgb):
    """Score all houses with MIT Place Pulse 2.0 human perception ViTs (1.17M pairwise ratings)."""
    m = types.ModuleType("Model_01")

    class Net(nn.Module):
        def __init__(self, num_class=2):
            super().__init__()
            self.model = vit_b_16(weights=None)
            num_fc = self.model.heads.head.in_features
            self.model.heads.head = nn.Sequential(
                nn.Linear(num_fc, 512, bias=True), nn.ReLU(True),
                nn.Linear(512, 256, bias=True), nn.ReLU(True),
                nn.Linear(256, num_class, bias=True),
            )

        def forward(self, x):
            return self.model(x)

    m.Net = Net
    sys.modules["Model_01"] = m

    tf = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensors = torch.stack([tf(im) for im in images_rgb])
    out = {}
    for attr in ("beautiful", "wealthy", "boring", "depressing"):
        ckpt = hf_hub_download("Jiani11/human-perception-place-pulse", f"{attr}.pth")
        net = torch.load(ckpt, map_location="cuda", weights_only=False).eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(tensors), 32):
                logits = net(tensors[i:i + 32].cuda())
                preds.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy() * 10.0)
        out[attr] = np.concatenate(preds).astype(np.float32)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    return out


def norm_2d(pts):
    c = pts - pts.mean(axis=0, keepdims=True)
    r = np.percentile(np.linalg.norm(c, axis=1), 98) + 1e-8
    return c / r


def procrustes_align_2d(src, ref):
    s = src - src.mean(axis=0, keepdims=True)
    r = ref - ref.mean(axis=0, keepdims=True)
    R_mat, _ = orthogonal_procrustes(s, r)
    aligned = s @ R_mat
    scale = np.sum(aligned * r) / (np.sum(aligned * aligned) + 1e-8)
    if scale < 0.25:
        scale = 1.0
    return norm_2d(aligned * scale)


def compute_loo_style_sims(Rn, pure_mask, pure_y_full):
    """Leave-one-out cosine similarity to the 6 coherent style centroids (Wikimedia + Real-Estate combined)."""
    C_sum = np.zeros((6, Rn.shape[1]), dtype=np.float64)
    for ci in range(6):
        C_sum[ci] = Rn[pure_mask & (pure_y_full == ci)].sum(axis=0)
    C_full = C_sum / (np.linalg.norm(C_sum, axis=1, keepdims=True) + 1e-8)
    sims = np.zeros((len(Rn), 6), dtype=np.float32)
    for i in range(len(Rn)):
        x = Rn[i].astype(np.float64)
        for ci in range(6):
            if pure_mask[i] and pure_y_full[i] == ci:
                c = C_sum[ci] - x
                c /= (np.linalg.norm(c) + 1e-8)
            else:
                c = C_full[ci]
            sims[i, ci] = float(np.dot(x, c))
    return sims


def load_re_batch(folder, kept_map, extra_ranch=None):
    man_p = os.path.expanduser(f"~/instinct-map/corpora/{folder}/raw_manifest.json")
    raw = json.load(open(man_p))
    out = []
    for cls, idxs in kept_map.items():
        sub = [x for x in raw if x["cls"] == cls]
        for i in idxs:
            if i < len(sub) and os.path.exists(sub[i]["path"]):
                x = sub[i]
                out.append({
                    "cls": cls,
                    "src": "realestate",
                    "title": x["title"].split("|")[0].strip(),
                    "creator": x.get("channel") or "Real Estate Tour",
                    "state_cat": "US Listing",
                    "url": x["url"],
                    "yt_id": x["id"],
                    "path": x["path"],
                })
    if extra_ranch:
        sub = [x for x in raw if x["cls"] == "modernist"]
        for i in extra_ranch:
            if i < len(sub) and os.path.exists(sub[i]["path"]):
                x = sub[i]
                out.append({
                    "cls": "ranch",
                    "src": "realestate",
                    "title": x["title"].split("|")[0].strip(),
                    "creator": x.get("channel") or "Real Estate Tour",
                    "state_cat": "US Listing",
                    "url": x["url"],
                    "yt_id": x["id"],
                    "path": x["path"],
                })
    return out


def main():
    t0 = time.time()
    base_root = os.path.expanduser("~/instinct-map/corpora/real_arch_wm_v4")
    man = json.load(open(os.path.join(base_root, "manifest_v4b.json")))
    cls_to_id = {c: i for i, c in enumerate(PURE_CLASSES)}

    wm_pure = [dict(x, src="wikimedia") for x in man if x["cls"] in cls_to_id]
    re_pure = (
        load_re_batch("realestate_styles_yt", RE_KEPT_1)
        + load_re_batch("realestate_styles_yt2", RE_KEPT_2, extra_ranch=RE_KEPT_2_AS_RANCH)
        + load_re_batch("realestate_styles_yt3", RE_KEPT_3)
    )
    pure_items = wm_pure + re_pure

    mcm_us = [dict(x, src="wikimedia") for x in man if x["cls"] == "mcm_diverse" and not any(s in x["title"].lower() for s in NON_US_MCM_SUBSTR)]
    mcm_mil = [dict(x, src="wikimedia") for x in man if x["cls"] == "mcm_millennium"]

    bluff_dir = os.path.expanduser("~/instinct-map/corpora/bluff_drive")
    bluff_items = []
    for fn, label in [
        ("outdoor front.jpeg", "849 Bluff Drive (Front)"),
        ("outdoor front (2).jpeg", "849 Bluff Drive (Front 3/4)"),
        ("outdoor porch.jpeg", "849 Bluff Drive (Porch & Dormers)"),
        ("outdoor pool.jpeg", "849 Bluff Drive (Rear Elevation)"),
    ]:
        fp = os.path.join(bluff_dir, fn)
        if os.path.exists(fp):
            bluff_items.append({"cls": "bluff", "src": "realestate", "title": label, "creator": "2018 MLS", "state_cat": "Knoxville, TN", "url": "", "path": fp})

    nash_man_p = os.path.expanduser("~/instinct-map/corpora/nashville_yt/raw_manifest.json")
    nash_items = []
    for x in json.load(open(nash_man_p)):
        if x["idx"] in NASH_EXCLUDE or not os.path.exists(x["path"]):
            continue
        nash_items.append({
            "cls": "nashville",
            "src": "realestate",
            "title": x["title"].split("|")[0].strip(),
            "creator": "Coleman Johns",
            "state_cat": "Nashville, TN",
            "url": x["url"],
            "yt_id": x["id"],
            "path": x["path"],
        })

    all_items = pure_items + mcm_us + mcm_mil + bluff_items + nash_items
    n_wm_p = len(wm_pure)
    n_re_p = len(re_pure)
    n_p = len(pure_items)
    n_us = len(mcm_us)
    n_mil = len(mcm_mil)
    n_bl = len(bluff_items)
    n_na = len(nash_items)
    n_all = len(all_items)
    print(f"Corpus: {n_all} US houses ({n_wm_p} WM pure + {n_re_p} RE pure = {n_p} pure | {n_us} US-Div | {n_mil} US-Mil | {n_bl} Bluff | {n_na} Nashville)")
    for c in PURE_CLASSES:
        c_wm = sum(1 for x in wm_pure if x["cls"] == c)
        c_re = sum(1 for x in re_pure if x["cls"] == c)
        print(f"  {c:14s}: {c_wm:2d} WM + {c_re:2d} RE = {c_wm + c_re:2d}")

    clss = np.array([
        "mcm_us" if x["cls"] == "mcm_diverse" else ("mcm_mil" if x["cls"] == "mcm_millennium" else x["cls"])
        for x in all_items
    ])
    srcs = np.array([x["src"] for x in all_items])
    pure_mask = np.isin(clss, PURE_CLASSES)
    pure_y_full = np.array([cls_to_id[c] if c in cls_to_id else -1 for c in clss], dtype=int)
    pure_y = pure_y_full[pure_mask]

    # 1. Build sprite sheet (24x23 tiles of 144px) + 224 crops + trimmed RGB for Place Pulse + 12 photometric stats
    tile = 144
    cols = 24
    rows = math.ceil(n_all / cols)
    sprite = Image.new("RGB", (cols * tile, rows * tile), (20, 24, 30))
    imgs_224, imgs_pp, items_meta, pstats = [], [], [], []
    for idx, x in enumerate(all_items):
        im0 = trim_black_bars(Image.open(x["path"]).convert("RGB"))
        im2 = center_crop(im0, 224)
        imgs_224.append(im2)
        imgs_pp.append(im0)
        pstats.append(photo_stats_strict(im2))
        r, c = divmod(idx, cols)
        sprite.paste(center_crop(im0, tile), (c * tile, r * tile))
        cls_clean = str(clss[idx])
        is_wm = (x["src"] == "wikimedia")
        title_clean = x["title"].rsplit(".", 1)[0].replace("_", " ") if is_wm else x["title"]
        meta = {
            "id": idx,
            "cls": cls_clean,
            "src": x["src"],
            "title": title_clean,
            "creator": x.get("creator", ""),
            "state": x.get("state_cat", "").replace("houses in ", "").replace("_", " "),
            "url": x.get("url", ""),
            "sx": c,
            "sy": r,
        }
        if x.get("yt_id"):
            meta["yt"] = x["yt_id"]
        items_meta.append(meta)

    P = np.stack(pstats)
    P_std = (P - P.mean(axis=0)) / (P.std(axis=0) + 1e-6)

    out_assets = os.path.expanduser("~/instinct-map/site/assets")
    os.makedirs(out_assets, exist_ok=True)
    sprite_path = os.path.join(out_assets, "arch_sprite.webp")
    sprite.save(sprite_path, "WEBP", quality=76, method=6)
    print(f"Sprite ready: {n_all} houses ({os.path.getsize(sprite_path)/1024:.1f} KB)")

    # 2. MIT Place Pulse 2.0 human perception scores for all houses
    print(f"Scoring all {n_all} houses with MIT Place Pulse 2.0...")
    pp = score_place_pulse(imgs_pp)
    sb, sw, sbo, sdp = pp["beautiful"], pp["wealthy"], pp["boring"], pp["depressing"]
    for idx in range(n_all):
        items_meta[idx]["pp"] = [
            round(float(sb[idx]), 2),
            round(float(sw[idx]), 2),
            round(float(sbo[idx]), 2),
            round(float(sdp[idx]), 2),
        ]

    # 3. Extract all 7 vision models (0M -> 6.7B DINOv3) with neutral 12-feature photometric deconfound
    raw_umap, raw_tsne, raw_pca, raw_sims, raw_nn, raw_stats = {}, {}, {}, {}, {}, {}
    summary_models = {}

    wm_only_mask = (srcs == "wikimedia")
    re_only_mask = (srcs == "realestate")
    src_y = (srcs == "realestate").astype(int)

    for mkey, mlabel, mname, params_m, unt, fam in MODELS:
        tm = time.time()
        Rn_raw = extract_vision(mname, unt, fam, imgs_224)
        Rn = residualize_photometry(Rn_raw, P_std)

        sims = compute_loo_style_sims(Rn, pure_mask, pure_y_full)
        raw_sims[mkey] = sims
        dists = 1.0 - np.max(sims, axis=1)

        # Raw (pre-deconfound) check + strictly same-domain checks (100% Real-Estate-only & 100% Wikimedia-only)
        sims_raw = compute_loo_style_sims(Rn_raw, pure_mask, pure_y_full)
        dists_raw = 1.0 - np.max(sims_raw, axis=1)

        # Strictly 100% Real-Estate-only centroids (only the ~101 glossy RE pure houses -> test glossy Nashville!)
        re_pure_mask = pure_mask & re_only_mask
        sims_re_only = compute_loo_style_sims(Rn, re_pure_mask, pure_y_full)
        d_re_only = 1.0 - np.max(sims_re_only, axis=1)
        re_only_nash_auc = auc_fn(d_re_only[clss == "nashville"], d_re_only[re_pure_mask])
        sims_re_raw = compute_loo_style_sims(Rn_raw, re_pure_mask, pure_y_full)
        d_re_raw = 1.0 - np.max(sims_re_raw, axis=1)
        re_only_nash_raw_auc = auc_fn(d_re_raw[clss == "nashville"], d_re_raw[re_pure_mask])

        # Strictly 100% Wikimedia-only centroids
        wm_pure_mask = pure_mask & wm_only_mask
        sims_wm_only = compute_loo_style_sims(Rn, wm_pure_mask, pure_y_full)
        d_wm_only = 1.0 - np.max(sims_wm_only, axis=1)
        wm_only_usdiv = auc_fn(d_wm_only[clss == "mcm_us"], d_wm_only[wm_pure_mask])
        wm_only_usmil = auc_fn(d_wm_only[clss == "mcm_mil"], d_wm_only[wm_pure_mask])

        # Top-3 nearest neighbors (cosine, excluding self)
        G = Rn @ Rn.T
        np.fill_diagonal(G, -2.0)
        raw_nn[mkey] = np.argsort(-G, axis=1)[:, :3].tolist()

        # Real Cosine UMAP
        um = umap.UMAP(n_neighbors=20, min_dist=0.18, metric="cosine", random_state=42)
        raw_umap[mkey] = norm_2d(um.fit_transform(Rn))

        # Cosine t-SNE
        ts = TSNE(n_components=2, metric="cosine", init="pca", perplexity=24, learning_rate="auto", max_iter=1500, random_state=42)
        raw_tsne[mkey] = norm_2d(ts.fit_transform(Rn))

        # Linear 2D PCA fit strictly on the coherent US houses
        pca = PCA(n_components=2, random_state=42).fit(Rn[pure_mask])
        raw_pca[mkey] = norm_2d(pca.transform(Rn))

        sil6 = float(silhouette_score(Rn[pure_mask], pure_y, metric="cosine"))
        sil_src = float(silhouette_score(Rn, src_y, metric="cosine"))
        sil_src_raw = float(silhouette_score(Rn_raw, src_y, metric="cosine"))

        d_pure = dists[pure_mask]
        d_us = dists[clss == "mcm_us"]
        d_mil = dists[clss == "mcm_mil"]
        d_nash = dists[clss == "nashville"]

        mask7 = np.isin(clss, PURE_CLASSES + ["nashville"])
        G7 = PURE_CLASSES + ["nashville"]
        y7 = np.array([G7.index(c) for c in clss[mask7]])
        sil7 = float(silhouette_score(Rn[mask7], y7, metric="cosine"))
        ss7 = silhouette_samples(Rn[mask7], y7, metric="cosine")
        sil_nash = float(ss7[y7 == 6].mean())

        r_beau = spearman(dists, sb)
        r_wlth = spearman(dists, sw)
        r_bw = spearman(dists, sb - sw)
        r_dep = spearman(dists, sdp)
        r_beau_raw = spearman(dists_raw, sb)
        r_beau_re = spearman(d_re_only[re_only_mask], sb[re_only_mask])
        r_beau_wm = spearman(d_wm_only[wm_only_mask], sb[wm_only_mask])

        b0 = n_p + n_us + n_mil
        n0 = b0 + n_bl
        feat = {}
        for bi, bit in enumerate(bluff_items):
            r_s = sims[b0 + bi]
            top_c = PURE_CLASSES[int(np.argmax(r_s))]
            nn_non_self = [clss[j] for j in np.argsort(-G[b0 + bi]) if clss[j] != "bluff"][:3]
            feat[bit["title"]] = {
                "dist": round(float(dists[b0 + bi]), 4),
                "pct": round(100.0 * float(np.mean(dists <= dists[b0 + bi])), 1),
                "nearest": top_c,
                "top_sim": round(float(np.max(r_s)), 3),
                "nn3": [str(c) for c in nn_non_self],
            }
        for ni, nit in enumerate(nash_items):
            if nit.get("yt_id") in FEATURED_YT:
                r_s = sims[n0 + ni]
                ord2 = np.argsort(-r_s)[:2]
                feat[nit["yt_id"]] = {
                    "title": nit["title"],
                    "dist": round(float(dists[n0 + ni]), 4),
                    "pct": round(100.0 * float(np.mean(dists <= dists[n0 + ni])), 1),
                    "top2": [[PURE_CLASSES[int(j)], round(float(r_s[j]), 3)] for j in ord2],
                }

        st_obj = {
            "label": mlabel,
            "params_m": params_m,
            "family": fam,
            "sil6": round(sil6, 3),
            "sil7": round(sil7, 3),
            "sil_nash": round(sil_nash, 3),
            "sil_src": round(sil_src, 3),
            "sil_src_raw": round(sil_src_raw, 3),
            "pca_var_exp": round(float(pca.explained_variance_ratio_.sum()), 3),
            "us_div_auc": round(auc_fn(d_us, d_pure), 3),
            "us_mil_auc": round(auc_fn(d_mil, d_pure), 3),
            "nash_auc": round(auc_fn(d_nash, d_pure), 3),
            "re_only_nash_auc": round(re_only_nash_auc, 3),
            "re_only_nash_raw_auc": round(re_only_nash_raw_auc, 3),
            "wm_only_usdiv_auc": round(wm_only_usdiv, 3),
            "wm_only_usmil_auc": round(wm_only_usmil, 3),
            "mean_dist_pure": round(float(d_pure.mean()), 4),
            "mean_dist_us": round(float(d_us.mean()), 4),
            "mean_dist_mil": round(float(d_mil.mean()), 4),
            "mean_dist_nash": round(float(d_nash.mean()), 4),
            "pp_r_beau": round(r_beau, 3),
            "pp_r_beau_raw": round(r_beau_raw, 3),
            "pp_r_beau_re": round(r_beau_re, 3),
            "pp_r_beau_wm": round(r_beau_wm, 3),
            "pp_r_wlth": round(r_wlth, 3),
            "pp_r_bw": round(r_bw, 3),
            "pp_r_dep": round(r_dep, 3),
        }
        raw_stats[mkey] = st_obj
        summary_models[mkey] = dict(st_obj, featured=feat)
        blf = feat["849 Bluff Drive (Front)"]
        print(
            f"  [{mkey:12s} | {params_m:6.0f}M] Sil6={sil6:+.3f} SrcSil={sil_src:+.3f}(raw {sil_src_raw:+.3f}) | "
            f"USDiv={st_obj['us_div_auc']:.3f} USMil={st_obj['us_mil_auc']:.3f} Nash={st_obj['nash_auc']:.3f} "
            f"(RE-only Nash={re_only_nash_auc:.3f}/raw {re_only_nash_raw_auc:.3f}) | "
            f"PP Beau={r_beau:+.3f}(raw {r_beau_raw:+.3f}, RE {r_beau_re:+.3f}) | "
            f"Bluff={blf['pct']:4.1f}%({blf['nearest'][:5]}) {blf['nn3']} [{time.time()-tm:.1f}s]"
        )

    # 4. Procrustes-align ALL 7 models to DINOv3-7B (6.7B) so every house glides smoothly into the sharpest map!
    ref_u = raw_umap["dinov3_7b"]
    ref_t = raw_tsne["dinov3_7b"]
    ref_p = raw_pca["dinov3_7b"]

    scales_out = []
    for mkey, mlabel, mname, params_m, unt, fam in MODELS:
        pu = ref_u if mkey == "dinov3_7b" else procrustes_align_2d(raw_umap[mkey], ref_u)
        pt = ref_t if mkey == "dinov3_7b" else procrustes_align_2d(raw_tsne[mkey], ref_t)
        pp2 = ref_p if mkey == "dinov3_7b" else procrustes_align_2d(raw_pca[mkey], ref_p)
        sims = raw_sims[mkey]
        dists = 1.0 - np.max(sims, axis=1)
        scales_out.append({
            "key": mkey,
            "label": mlabel,
            "params_m": params_m,
            "family": fam,
            "stats": raw_stats[mkey],
            "umap": [[round(float(x), 4), round(float(y), 4)] for x, y in pu],
            "tsne": [[round(float(x), 4), round(float(y), 4)] for x, y in pt],
            "pca": [[round(float(x), 4), round(float(y), 4)] for x, y in pp2],
            "sims": [[round(float(v), 4) for v in row] for row in sims],
            "dist": [round(float(d), 4) for d in dists],
            "nn": raw_nn[mkey],
        })

    pp_by_cls = {}
    for g in ["victorian", "tudor", "colonial", "greek_revival", "bluff", "ranch", "modernist", "nashville", "mcm_us", "mcm_mil"]:
        ix = np.where(clss == g)[0]
        if len(ix):
            pp_by_cls[g] = {
                "n": int(len(ix)),
                "beautiful": round(float(sb[ix].mean()), 2),
                "wealthy": round(float(sw[ix].mean()), 2),
                "bw": round(float((sb[ix] - sw[ix]).mean()), 2),
                "boring": round(float(sbo[ix].mean()), 2),
                "depressing": round(float(sdp[ix].mean()), 2),
            }

    payload = {
        "sprite": {"path": "assets/arch_sprite.webp", "tile": tile, "cols": cols, "rows": rows, "width": cols * tile, "height": rows * tile},
        "pure_styles": PURE_CLASSES,
        "pp_by_cls": pp_by_cls,
        "items": items_meta,
        "scales": scales_out,
    }
    out_json = os.path.expanduser("~/instinct-map/site/arch_viz_data.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    res_json = os.path.expanduser("~/instinct-map/experiments/results/vision_scale_balanced_dinov3_7b.json")
    with open(res_json, "w") as f:
        json.dump({"n_total": n_all, "n_wm_pure": n_wm_p, "n_re_pure": n_re_p, "pp_by_cls": pp_by_cls, "models": summary_models, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"\nSaved {out_json} ({os.path.getsize(out_json)/1024:.1f} KB) & {res_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
