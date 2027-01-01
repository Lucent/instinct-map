"""Experiment V4: Real-Photograph Architectural Style Islands & McMansion Scale Law
across 50x Pure Self-Supervised Vision Scale (Untrained -> DINOv2-Small 22M -> Base 86M -> Large 304M -> Giant 1.1B).

100% REAL EXTERIOR HOUSE PHOTOGRAPHS from Wikimedia Commons (100% same-source domain!) + 1,500 real human-rated AVA photos!
ZERO synthetic drawings, ZERO text supervision, ZERO McMansion training labels!

Corpus (strictly filtered to modern color exterior photographs, max 2/state & max 2/uploader for pure styles):
  - 4 Coherent US Residential Styles (~45 real houses each = ~180 houses across 35+ US states):
      1. Colonial Revival (Category:Colonial_Revival_houses_in_the_United_States subcats)
      2. Tudor Revival    (Category:Tudor_Revival_houses_in_the_United_States subcats)
      3. Victorian        (Category:Victorian_houses_in_the_United_States subcats)
      4. Greek Revival    (Category:Greek_Revival_houses_in_the_United_States subcats)
  - Real McMansions (evaluated in TWO separate splits for total transparency!):
      * McMansion-Diverse: Category:McMansions (strictly exterior finished houses across diverse US/global cities!)
      * Millennium-Mansions: Category:Millennium_mansions (25 distinct houses from Gang Mills, NY — reported separately!)

Tests across 5 vision maps (Untrained ViT + 4 DINOv2 sizes spanning 22M -> 1.1B):
  V4A. Real-Photo Architectural Style Islands ("Blob -> Islands"):
       4-style Cosine Silhouette & 5-fold CV 4-class linear style accuracy on real US house photographs.
  V4B. Zero-Label Real McMansion Uncanny-Gap Detection (trained ONLY on pure style centroids!):
       - Nearest-Style-Centroid Cosine Distance: Real McMansions vs. held-out Pure Houses (AUC & Cohen's d)
       - Style-Dialect Confusion Margin (Top1 - Top2 cosine similarity: are McMansions torn between styles?)
       - Strict Confound-Residualized Outlier AUC (controlling for brightness, contrast, saturation,
         edge density, blue-sky fraction, green-lawn fraction, and aspect ratio!)
       - Low-Level-Features-Only baseline AUC (verify separation isn't a suburban-lawn/lighting shortcut!).
  V4C. Zero-House Transfer to Real Architecture (wired ONLY on general AVA photos, ZERO houses!):
       - AVA Human Photo Beauty (Full RidgeCV & K=16 binary MLP on 1,500 AVA photos) -> Pure Houses vs McMansions!
       - Zero-Rating VIS_COH (120 intact vs 4x4 patch-shuffled AVA photos) -> Pure Houses vs McMansions!
       - Zero-Rating Clean-vs-Grain (120 clean vs noisy AVA photos) -> Pure Houses vs McMansions!
"""
import collections
import gc
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoConfig, AutoImageProcessor, AutoModel

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
cohen_d = lambda a, b: float((np.mean(a) - np.mean(b)) / (np.sqrt(0.5 * (np.var(a) + np.var(b))) + 1e-8))

MODELS = [
    ("naive_vit", "facebook/dinov2-base", 0.0, True),
    ("dinov2_small", "facebook/dinov2-small", 22.0, False),
    ("dinov2_base", "facebook/dinov2-base", 86.0, False),
    ("dinov2_large", "facebook/dinov2-large", 304.0, False),
    ("dinov2_giant", "facebook/dinov2-giant", 1100.0, False),
]

WM_PURE_CATS = {
    "colonial": "Category:Colonial_Revival_houses_in_the_United_States",
    "tudor": "Category:Tudor_Revival_houses_in_the_United_States",
    "victorian": "Category:Victorian_houses_in_the_United_States",
    "greek_revival": "Category:Greek_Revival_houses_in_the_United_States",
}

BAD_TITLE_RE = re.compile(
    r"(interior|great room|room|kitchen|bath|bedroom|fireplace|hallway|stair|doorway|"
    r"detail|sign|plaque|marker|map|chart|plan|blueprint|drawing|sketch|engraving|"
    r"postcard|habs|historic american buildings|bw|b&w|black and white|19[0-5]\d|18\d\d|"
    r"construction|under construction|demolish|ruin|burned|fire|levels adjusted|cropped|"
    r"church|chapel|hotel|inn|museum|library|bank|courthouse|school|barn|carriage|shed|"
    r"garage|gate|fence|garden|aerial|street view|row of|residential area|panoramio\.svg|\.pdf|\.tif)",
    re.IGNORECASE,
)

HEADERS = {"User-Agent": "InstinctMapResearch/1.0 (https://instinct.lucent.tools; mailto:research@lucent.tools)"}


def wm_api(params):
    params = dict(params, format="json")
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode())


def is_clean_color_photo(img):
    w, h = img.size
    if min(w, h) < 180:
        return False
    asp = w / float(h)
    if asp < 0.65 or asp > 2.25:
        return False
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    ch_diff = np.mean(
        np.abs(arr[:, :, 0] - arr[:, :, 1])
        + np.abs(arr[:, :, 1] - arr[:, :, 2])
        + np.abs(arr[:, :, 0] - arr[:, :, 2])
    ) / 3.0
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = float(np.mean((cmax - cmin) / (cmax + 1e-6)))
    if ch_diff < 0.030 or sat < 0.10:
        return False
    white_frac = float(np.mean((arr[:, :, 0] > 0.96) & (arr[:, :, 1] > 0.96) & (arr[:, :, 2] > 0.96)))
    if white_frac > 0.30:
        return False
    return True


def center_crop_224(img):
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((224, 224), Image.BICUBIC)


def compute_photo_confounds(img_orig, img_224):
    w, h = img_orig.size
    asp = float(w) / float(h)
    arr = np.asarray(img_224, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    brightness = float(gray.mean())
    contrast = float(gray.std())
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    saturation = float(np.mean((cmax - cmin) / (cmax + 1e-6)))
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    edge_density = float(gx + gy)
    top = arr[:90, :, :]
    blue_sky = float(np.mean((top[:, :, 2] > top[:, :, 0] + 0.04) & (top[:, :, 2] > 0.45)))
    bot = arr[134:, :, :]
    green_lawn = float(np.mean((bot[:, :, 1] > bot[:, :, 0] + 0.03) & (bot[:, :, 1] > bot[:, :, 2] + 0.03)))
    return [brightness, contrast, saturation, edge_density, blue_sky, green_lawn, asp]


def batch_imageinfo(titles):
    """Fetch 512px thumbnail URLs + uploader usernames for up to 50 Wikimedia files per call."""
    out = {}
    for i in range(0, len(titles), 40):
        chunk = titles[i:i + 40]
        d = wm_api({
            "action": "query",
            "titles": "|".join(chunk),
            "prop": "imageinfo",
            "iiprop": "url|user|size|mime",
            "iiurlwidth": "512",
        })
        pages = d.get("query", {}).get("pages", {})
        for pg in pages.values():
            t = pg.get("title")
            iis = pg.get("imageinfo") or []
            if t and iis:
                ii = iis[0]
                if ii.get("mime") in ("image/jpeg", "image/png"):
                    out[t] = {
                        "url": ii.get("thumburl") or ii.get("url"),
                        "page_url": ii.get("descriptionurl", ""),
                        "user": ii.get("user", "unknown"),
                        "w": ii.get("width", 0),
                        "h": ii.get("height", 0),
                    }
    return out


def fetch_or_load_wikimedia_arch(target_pure=45, target_millennium=28):
    root = os.path.expanduser("~/instinct-map/corpora/real_arch_wm_v4")
    manifest_p = os.path.join(root, "manifest.json")
    if os.path.exists(manifest_p):
        with open(manifest_p) as f:
            man = json.load(f)
        counts = collections.Counter(x["cls"] for x in man)
        if all(counts.get(k, 0) >= 35 for k in WM_PURE_CATS) and counts.get("mcm_diverse", 0) >= 12:
            print(f"Loaded cached Wikimedia real architecture corpus: {dict(counts)} (total={len(man)})")
            return man

    os.makedirs(root, exist_ok=True)
    manifest = []
    seen_titles = set()

    # 1. Pure coherent US residential house styles (sample uniformly across US state subcats, max 2/state & 2/uploader!)
    for cls, top_cat in WM_PURE_CATS.items():
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        d = wm_api({"action": "query", "list": "categorymembers", "cmtitle": top_cat, "cmtype": "subcat", "cmlimit": "80"})
        subcats = [m["title"] for m in d.get("query", {}).get("categorymembers", []) if "houses in " in m["title"].lower()]
        # Collect up to 4 candidate files from each state subcat
        cand_by_state = []
        for sc in subcats:
            ds = wm_api({"action": "query", "list": "categorymembers", "cmtitle": sc, "cmtype": "file", "cmlimit": "15"})
            fs = [
                m["title"] for m in ds.get("query", {}).get("categorymembers", [])
                if m["title"].lower().endswith((".jpg", ".jpeg", ".png"))
                and not BAD_TITLE_RE.search(m["title"])
                and m["title"] not in seen_titles
            ]
            if fs:
                cand_by_state.append((sc, fs[:4]))
        all_cands = [t for _, fs in cand_by_state for t in fs]
        infos = batch_imageinfo(all_cands)

        picked = []
        user_counts = collections.Counter()
        # Round-robin across states (max 2 per state, max 2 per uploader) for maximal geographic & camera diversity!
        for rnd in range(2):
            for sc, fs in cand_by_state:
                if len(picked) >= target_pure:
                    break
                for t in fs:
                    if len(picked) >= target_pure:
                        break
                    if t in seen_titles or t not in infos:
                        continue
                    info = infos[t]
                    if user_counts[info["user"]] >= 2:
                        continue
                    try:
                        req = urllib.request.Request(info["url"], headers=HEADERS)
                        with urllib.request.urlopen(req, timeout=15) as r:
                            raw = r.read()
                        img = Image.open(io.BytesIO(raw)).convert("RGB")
                    except Exception:
                        continue
                    if not is_clean_color_photo(img):
                        continue
                    out_p = os.path.join(cls_dir, f"{len(picked):03d}.jpg")
                    img.save(out_p, "JPEG", quality=92)
                    seen_titles.add(t)
                    user_counts[info["user"]] += 1
                    picked.append({
                        "cls": cls,
                        "title": t.replace("File:", ""),
                        "creator": info["user"],
                        "state_cat": sc.replace("Category:", ""),
                        "url": info["page_url"],
                        "path": out_p,
                    })
                    break  # Move to next state!
        print(f"  Staged {cls:14s}: {len(picked):2d} real photos across {len(set(x['state_cat'] for x in picked)):2d} states & {len(user_counts):2d} uploaders")
        manifest.extend(picked)

    # 2. Diverse Real McMansions (Category:McMansions — strictly exterior finished houses, deduplicated!)
    cls_dir = os.path.join(root, "mcm_diverse")
    os.makedirs(cls_dir, exist_ok=True)
    dm = wm_api({"action": "query", "list": "categorymembers", "cmtitle": "Category:McMansions", "cmtype": "file", "cmlimit": "100"})
    m_cands = [
        m["title"] for m in dm.get("query", {}).get("categorymembers", [])
        if m["title"].lower().endswith((".jpg", ".jpeg", ".png"))
        and not BAD_TITLE_RE.search(m["title"])
        and m["title"] not in seen_titles
    ]
    infos = batch_imageinfo(m_cands)
    picked_m = []
    for t in m_cands:
        if t not in infos:
            continue
        info = infos[t]
        try:
            req = urllib.request.Request(info["url"], headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            continue
        if not is_clean_color_photo(img):
            continue
        out_p = os.path.join(cls_dir, f"{len(picked_m):03d}.jpg")
        img.save(out_p, "JPEG", quality=92)
        seen_titles.add(t)
        picked_m.append({
            "cls": "mcm_diverse",
            "title": t.replace("File:", ""),
            "creator": info["user"],
            "state_cat": "Category:McMansions",
            "url": info["page_url"],
            "path": out_p,
        })
    print(f"  Staged {'mcm_diverse':14s}: {len(picked_m):2d} real photos from {len(set(x['creator'] for x in picked_m)):2d} uploaders")
    manifest.extend(picked_m)

    # 3. Millennium Mansions (Category:Millennium_mansions — evenly spaced across the 130 houses, reported SEPARATELY!)
    cls_dir2 = os.path.join(root, "mcm_millennium")
    os.makedirs(cls_dir2, exist_ok=True)
    dm2 = wm_api({"action": "query", "list": "categorymembers", "cmtitle": "Category:Millennium_mansions", "cmtype": "file", "cmlimit": "200"})
    m2_all = [
        m["title"] for m in dm2.get("query", {}).get("categorymembers", [])
        if m["title"].lower().endswith((".jpg", ".jpeg", ".png"))
        and not BAD_TITLE_RE.search(m["title"])
        and m["title"] not in seen_titles
    ]
    step = max(1, len(m2_all) // (target_millennium + 6))
    m2_cands = m2_all[::step][:target_millennium + 6]
    infos2 = batch_imageinfo(m2_cands)
    picked_m2 = []
    for t in m2_cands:
        if len(picked_m2) >= target_millennium:
            break
        if t not in infos2:
            continue
        info = infos2[t]
        try:
            req = urllib.request.Request(info["url"], headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            continue
        if not is_clean_color_photo(img):
            continue
        out_p = os.path.join(cls_dir2, f"{len(picked_m2):03d}.jpg")
        img.save(out_p, "JPEG", quality=92)
        seen_titles.add(t)
        picked_m2.append({
            "cls": "mcm_millennium",
            "title": t.replace("File:", ""),
            "creator": info["user"],
            "state_cat": "Category:Millennium_mansions",
            "url": info["page_url"],
            "path": out_p,
        })
    print(f"  Staged {'mcm_millennium':14s}: {len(picked_m2):2d} real photos (separate single-subdivision check)")
    manifest.extend(picked_m2)

    with open(manifest_p, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def patch_shuffle(img, rng, grid=4):
    arr = np.array(img)
    ps = 224 // grid
    patches = [arr[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] for r in range(grid) for c in range(grid)]
    perm = rng.permutation(len(patches))
    while np.all(perm == np.arange(len(patches))):
        perm = rng.permutation(len(patches))
    out = np.zeros_like(arr)
    for idx, p_i in enumerate(perm):
        r, c = divmod(idx, grid)
        out[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] = patches[p_i]
    return Image.fromarray(out)


def add_grain(img, rng):
    a = np.array(img, dtype=np.float32)
    return Image.fromarray(np.clip(a + rng.normal(0.0, 38.0, size=a.shape), 0, 255).astype(np.uint8))


def extract_dinov2(model_name, untrained, images, batch_size=32):
    proc = AutoImageProcessor.from_pretrained(model_name)
    if untrained:
        torch.manual_seed(42)
        cfg = AutoConfig.from_pretrained(model_name)
        model = AutoModel.from_config(cfg).to("cuda", dtype=torch.float16).eval()
    else:
        model = AutoModel.from_pretrained(model_name, dtype=torch.float16).to("cuda").eval()

    layers = model.encoder.layer
    nL = len(layers)
    mid_L = int(round(nL * 0.72))
    hook_layers = sorted(set([nL // 2, mid_L, nL - 1]))
    buf = {}
    hooks = []

    def make_hook(li):
        def fn(mod, inp, out):
            buf[li] = inp[0][:, 0, :].detach().float().cpu().numpy()
        return fn

    for li in hook_layers:
        mlp = layers[li].mlp
        out_lin = [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
        hooks.append(out_lin.register_forward_hook(make_hook(li)))

    R_all, M_all = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            inp = proc(images=batch, return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
            out = model(**inp, output_hidden_states=True)
            hs = out.hidden_states
            r1 = hs[mid_L + 1][:, 0, :].float().cpu().numpy()
            r2 = hs[-1][:, 0, :].float().cpu().numpy()
            r1 /= (np.linalg.norm(r1, axis=1, keepdims=True) + 1e-8)
            r2 /= (np.linalg.norm(r2, axis=1, keepdims=True) + 1e-8)
            R_all.append(np.concatenate([r1, r2], axis=1))
            M_all.append(np.concatenate([buf[li] for li in hook_layers], axis=1).astype(np.float16))

    for h in hooks:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(R_all, axis=0).astype(np.float32), np.concatenate(M_all, axis=0)


def residualize_out(score, X_conf):
    X = np.asarray(X_conf, dtype=np.float64)
    X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, np.asarray(score, dtype=np.float64), rcond=None)
    return (score - X1 @ beta).astype(np.float32)


def eval_mcm_split(Rp_n, Rm_n, pure_y, conf_p, conf_m, splits):
    """Evaluate zero-label nearest-style-centroid outlier AUC, d, confound-residualized AUC, & dialect margin."""
    out_aucs, out_ds, out_res_aucs, out_res_ds, mar_aucs = [], [], [], [], []
    n_p = len(Rp_n)
    sum_d_p = np.zeros(n_p, dtype=np.float64)
    cnt_d_p = np.zeros(n_p, dtype=np.float64)
    sum_d_m = np.zeros(len(Rm_n), dtype=np.float64)
    for tr_list, te_pure in splits:
        C = []
        for idx_c in tr_list:
            c = Rp_n[idx_c].mean(axis=0)
            c /= (np.linalg.norm(c) + 1e-8)
            C.append(c)
        C = np.stack(C, axis=0)
        sim_p = Rp_n[te_pure] @ C.T
        sim_m = Rm_n @ C.T
        d_p = 1.0 - np.max(sim_p, axis=1)
        d_m = 1.0 - np.max(sim_m, axis=1)
        sum_d_p[te_pure] += d_p
        cnt_d_p[te_pure] += 1
        sum_d_m += d_m
        out_aucs.append(auc(d_m, d_p))
        out_ds.append(cohen_d(d_m, d_p))
        d_both = np.concatenate([d_p, d_m])
        X_both = np.concatenate([conf_p[te_pure], conf_m], axis=0)
        d_res = residualize_out(d_both, X_both)
        nt = len(te_pure)
        out_res_aucs.append(auc(d_res[nt:], d_res[:nt]))
        out_res_ds.append(cohen_d(d_res[nt:], d_res[:nt]))
        sp_s = np.sort(sim_p, axis=1)
        sm_s = np.sort(sim_m, axis=1)
        mar_aucs.append(auc(sp_s[:, -1] - sp_s[:, -2], sm_s[:, -1] - sm_s[:, -2]))
    return {
        "outlier_auc": round(float(np.mean(out_aucs)), 3),
        "outlier_d": round(float(np.mean(out_ds)), 3),
        "outlier_resid_auc": round(float(np.mean(out_res_aucs)), 3),
        "outlier_resid_d": round(float(np.mean(out_res_ds)), 3),
        "margin_pure_gt_mcm_auc": round(float(np.mean(mar_aucs)), 3),
        "_md_p": sum_d_p / np.maximum(cnt_d_p, 1.0),
        "_md_m": sum_d_m / len(splits),
    }


def main():
    t0 = time.time()
    print("=" * 116)
    print("EXP V4: REAL WIKIMEDIA HOUSE PHOTOGRAPHS — ARCHITECTURAL STYLE ISLANDS & MCMANSION SCALE LAW (22M -> 1.1B)")
    print("=" * 116)

    man = fetch_or_load_wikimedia_arch(target_pure=45, target_millennium=28)
    pure_classes = ["colonial", "tudor", "victorian", "greek_revival"]
    cls_to_id = {c: i for i, c in enumerate(pure_classes)}

    pure_items = [x for x in man if x["cls"] in cls_to_id]
    mcm_div = [x for x in man if x["cls"] == "mcm_diverse"]
    mcm_mil = [x for x in man if x["cls"] == "mcm_millennium"]
    arch_items = pure_items + mcm_div + mcm_mil

    arch_imgs, arch_conf = [], []
    for x in arch_items:
        im0 = Image.open(x["path"]).convert("RGB")
        im2 = center_crop_224(im0)
        arch_imgs.append(im2)
        arch_conf.append(compute_photo_confounds(im0, im2))
    arch_conf = np.array(arch_conf, dtype=np.float32)

    n_p = len(pure_items)
    n_md = len(mcm_div)
    n_mm = len(mcm_mil)
    pure_y = np.array([cls_to_id[x["cls"]] for x in pure_items], dtype=int)
    conf_p = arch_conf[:n_p]
    conf_md = arch_conf[n_p:n_p + n_md]
    conf_mm = arch_conf[n_p + n_md:]
    print(f"Real Wikimedia Corpus: {n_p} pure houses ({dict(collections.Counter(x['cls'] for x in pure_items))}) + {n_md} diverse McMansions + {n_mm} Millennium Mansions.")

    # Low-level photographic confound baseline (Diverse McMansions vs Pure)
    Xc_div = np.concatenate([conf_p, conf_md], axis=0)
    Xc_div = (Xc_div - Xc_div.mean(0)) / (Xc_div.std(0) + 1e-8)
    y_div = np.array([0] * n_p + [1] * n_md, dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_conf = np.zeros(len(y_div), dtype=np.float32)
    for tr, te in skf.split(Xc_div, y_div):
        clf = LogisticRegression(max_iter=500).fit(Xc_div[tr], y_div[tr])
        p_conf[te] = clf.decision_function(Xc_div[te])
    lowlevel_div_auc = auc(p_conf[n_p:], p_conf[:n_p])
    print(f"Low-Level 7-Stat Photo Confound Baseline (Diverse McM vs Pure): CV AUC = {lowlevel_div_auc:.3f}")

    # Load 1,500 real human-rated AVA photos + 120 disjoint unrated photos for zero-house cues!
    tab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/ava/data/test-00000-of-00002.parquet"))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tab))
    raw_imgs = tab["image"].to_pylist()
    raw_scores = np.array(tab["mean_score"].to_pylist(), dtype=np.float32)
    dec = lambda i: center_crop_224(Image.open(io.BytesIO(raw_imgs[i]["bytes"])).convert("RGB"))

    ava_ref_clean = [dec(i) for i in perm[:120]]
    ava_ref_grain = [add_grain(im, rng) for im in ava_ref_clean]
    ava_ref_shuf = [patch_shuffle(im, rng, 4) for im in ava_ref_clean]
    idx_ava = perm[200:1700]
    ava_imgs = [dec(i) for i in idx_ava]
    y_ava = raw_scores[idx_ava]

    all_imgs = arch_imgs + ava_ref_clean + ava_ref_grain + ava_ref_shuf + ava_imgs
    sl = {}
    p = 0
    for k, lst in [("pure", pure_items), ("mcm_div", mcm_div), ("mcm_mil", mcm_mil), ("ref_c", ava_ref_clean), ("ref_g", ava_ref_grain), ("ref_s", ava_ref_shuf), ("ava", ava_imgs)]:
        sl[k] = (p, p + len(lst))
        p += len(lst)

    rng_sp = np.random.default_rng(123)
    splits = []
    for _ in range(100):
        tr_idx, te_idx = [], []
        for ci in range(4):
            idx_c = np.where(pure_y == ci)[0]
            perm_c = rng_sp.permutation(idx_c)
            n_tr = int(round(len(idx_c) * 0.65))
            tr_idx.append(perm_c[:n_tr])
            te_idx.append(perm_c[n_tr:])
        splits.append((tr_idx, np.concatenate(te_idx)))

    out = {
        "n_pure": n_p,
        "n_mcm_diverse": n_md,
        "n_mcm_millennium": n_mm,
        "class_counts": dict(collections.Counter(x["cls"] for x in arch_items)),
        "distinct_creators": {c: len(set(x["creator"] for x in arch_items if x["cls"] == c)) for c in set(x["cls"] for x in arch_items)},
        "lowlevel_confound_div_auc": round(lowlevel_div_auc, 3),
        "models": {},
    }

    print("\n" + "-" * 116)
    print(f"{'Model':13s} {'Params':>6s} | {'4StSil':>6s} {'4StAcc':>6s} | {'DivMcM':>6s} {'(Res)':>6s} {'d':>6s} {'Marg':>6s} | {'MilMcM':>6s} {'(Res)':>6s} | {'AVA->P':>6s} {'(Res)':>6s} {'K16->P':>6s} {'VISCOH':>6s}")
    print("-" * 116)

    giant_info = None
    for mkey, mname, params_m, unt in MODELS:
        bs = 16 if "giant" in mkey else (24 if "large" in mkey else 48)
        R, M = extract_dinov2(mname, unt, all_imgs, batch_size=bs)
        getR = lambda k: R[sl[k][0]:sl[k][1]]
        getM = lambda k: M[sl[k][0]:sl[k][1]]

        Rp, Rmd, Rmm = getR("pure"), getR("mcm_div"), getR("mcm_mil")
        Rp_n = Rp / (np.linalg.norm(Rp, axis=1, keepdims=True) + 1e-8)
        Rmd_n = Rmd / (np.linalg.norm(Rmd, axis=1, keepdims=True) + 1e-8)
        Rmm_n = Rmm / (np.linalg.norm(Rmm, axis=1, keepdims=True) + 1e-8)

        # V4A: 4-Style Islands (Cosine Silhouette & 5-fold CV linear accuracy)
        sil = float(silhouette_score(Rp_n, pure_y, metric="cosine"))
        skf4 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        preds4 = np.zeros(n_p, dtype=int)
        for tr, te in skf4.split(Rp_n, pure_y):
            clf4 = LogisticRegression(max_iter=500).fit(Rp_n[tr], pure_y[tr])
            preds4[te] = clf4.predict(Rp_n[te])
        acc4 = float(np.mean(preds4 == pure_y))

        # V4B: Zero-Label McMansion Outlier Geometry (Diverse AND Millennium reported separately!)
        ev_div = eval_mcm_split(Rp_n, Rmd_n, pure_y, conf_p, conf_md, splits)
        ev_mil = eval_mcm_split(Rp_n, Rmm_n, pure_y, conf_p, conf_mm, splits)

        # V4C: Zero-House Transfer (AVA Photo Beauty + K16 + VIS_COH -> Pure > Diverse McMansions!)
        R_ava = getR("ava")
        clf_ava = RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0]).fit(R_ava, y_ava)
        s_ava_p = clf_ava.predict(Rp)
        s_ava_md = clf_ava.predict(Rmd)
        s_ava_mm = clf_ava.predict(Rmm)
        ava_div_auc = auc(s_ava_p, s_ava_md)
        ava_mil_auc = auc(s_ava_p, s_ava_mm)
        s_ava_div_res = residualize_out(np.concatenate([s_ava_p, s_ava_md]), np.concatenate([conf_p, conf_md], axis=0))
        ava_div_res_auc = auc(s_ava_div_res[:n_p], s_ava_div_res[n_p:])

        M_ava = getM("ava").astype(np.float32)
        mu_a, sd_a = M_ava.mean(0), M_ava.std(0) + 1e-6
        Za = (M_ava - mu_a) / sd_a
        yc = y_ava - y_ava.mean()
        yc /= (np.linalg.norm(yc) + 1e-8)
        r_vec = (Za.T @ yc) / np.sqrt(len(y_ava))
        top16 = np.argpartition(np.abs(r_vec), -16)[-16:]
        sgn16 = np.sign(r_vec[top16]).astype(np.float32)
        s_k16_p = (((getM("pure").astype(np.float32)[:, top16] - mu_a[top16]) / sd_a[top16]) * sgn16[None, :]).mean(1)
        s_k16_md = (((getM("mcm_div").astype(np.float32)[:, top16] - mu_a[top16]) / sd_a[top16]) * sgn16[None, :]).mean(1)
        k16_div_auc = auc(s_k16_p, s_k16_md)

        v_coh = getR("ref_c").mean(0) - getR("ref_s").mean(0)
        v_coh /= (np.linalg.norm(v_coh) + 1e-8)
        vis_coh_div_auc = auc(Rp @ v_coh, Rmd @ v_coh)
        vis_coh_mil_auc = auc(Rp @ v_coh, Rmm @ v_coh)

        v_gr = getR("ref_c").mean(0) - getR("ref_g").mean(0)
        v_gr /= (np.linalg.norm(v_gr) + 1e-8)
        grain_div_auc = auc(Rp @ v_gr, Rmd @ v_gr)

        res_m = {
            "params_m": params_m,
            "n_mlp_neurons": int(M.shape[1]),
            "style_4_silhouette": round(sil, 3),
            "style_4_cv_acc": round(acc4, 3),
            "mcm_diverse": {k: v for k, v in ev_div.items() if not k.startswith("_")},
            "mcm_millennium": {k: v for k, v in ev_mil.items() if not k.startswith("_")},
            "ava_beauty_pure_gt_div_auc": round(ava_div_auc, 3),
            "ava_beauty_pure_gt_div_resid_auc": round(ava_div_res_auc, 3),
            "ava_beauty_pure_gt_mil_auc": round(ava_mil_auc, 3),
            "ava_k16_pure_gt_div_auc": round(k16_div_auc, 3),
            "vis_coh_pure_gt_div_auc": round(vis_coh_div_auc, 3),
            "vis_coh_pure_gt_mil_auc": round(vis_coh_mil_auc, 3),
            "grain_pure_gt_div_auc": round(grain_div_auc, 3),
        }
        out["models"][mkey] = res_m
        print(
            f"{mkey:13s} {params_m:5.0f}M | {sil:6.3f} {acc4:6.3f} | "
            f"{ev_div['outlier_auc']:6.3f} {ev_div['outlier_resid_auc']:6.3f} {ev_div['outlier_d']:+6.2f} {ev_div['margin_pure_gt_mcm_auc']:6.3f} | "
            f"{ev_mil['outlier_auc']:6.3f} {ev_mil['outlier_resid_auc']:6.3f} | "
            f"{ava_div_auc:6.3f} {ava_div_res_auc:6.3f} {k16_div_auc:6.3f} {vis_coh_div_auc:6.3f}"
        )

        if mkey == "dinov2_giant":
            md_p = ev_div["_md_p"]
            md_m = ev_div["_md_m"]
            per_st = {}
            for ci, st in enumerate(pure_classes):
                idx_c = np.where(pure_y == ci)[0]
                per_st[st] = {
                    "mean_dist": round(float(md_p[idx_c].mean()), 4),
                    "div_mcm_vs_style_auc": round(auc(md_m, md_p[idx_c]), 3),
                    "ava_beauty_vs_div_mcm_auc": round(auc(s_ava_p[idx_c], s_ava_md), 3),
                }
            giant_info = {
                "per_style": per_st,
                "div_mcm_mean_dist": round(float(md_m.mean()), 4),
                "top5_outlier_div_mcms": [
                    {"title": mcm_div[i]["title"], "dist": round(float(md_m[i]), 4), "url": mcm_div[i]["url"]}
                    for i in np.argsort(-md_m)[:5]
                ],
                "top5_coherent_pure": [
                    {"cls": pure_items[i]["cls"], "title": pure_items[i]["title"], "dist": round(float(md_p[i]), 4), "url": pure_items[i]["url"]}
                    for i in np.argsort(md_p)[:5]
                ],
            }

        del R, M
        gc.collect()
        torch.cuda.empty_cache()

    out["giant_breakdown"] = giant_info
    out["elapsed_s"] = round(time.time() - t0, 1)

    print("\n--- DINOv2-Giant (1.1B) Per-Style Breakdown (vs Diverse McMansions) ---")
    for st, info in giant_info["per_style"].items():
        print(f"  {st:14s}: mean_dist={info['mean_dist']:.4f} vs DivMcM={giant_info['div_mcm_mean_dist']:.4f} | Outlier AUC={info['div_mcm_vs_style_auc']:.3f} | AVA Beauty Pure>McM={info['ava_beauty_vs_div_mcm_auc']:.3f}")
    print("\nTop-5 Highest-Outlier Diverse Real McMansions (Giant 1.1B):")
    for x in giant_info["top5_outlier_div_mcms"]:
        print(f"  dist={x['dist']:.4f} | {x['title'][:68]}")
    print("\nTop-5 Tightest-Island Coherent Pure Houses (Giant 1.1B):")
    for x in giant_info["top5_coherent_pure"]:
        print(f"  dist={x['dist']:.4f} | [{x['cls']}] {x['title'][:58]}")

    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/vision_real_architecture_scale.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
