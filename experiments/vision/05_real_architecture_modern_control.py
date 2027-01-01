"""Experiment V4B: Modern Coherent US House Controls (Modernist + Suburban Ranch) vs. Strictly US-Only McMansions
across 50x Pure Self-Supervised Vision Scale (Untrained -> DINOv2-Small 22M -> Base 86M -> Large 304M -> Giant 1.1B).

Directly closes the two confounds caught in Exp V4:
  1. Geographic confound: Removes the 4 non-US photos (Russia, Australia x2, Latvia) from Category:McMansions
     so EVERY SINGLE HOUSE (all 6 coherent styles + both McMansion groups) is 100% American residential architecture!
  2. Historic-vs-Modern construction confound: Adds TWO modern/suburban coherent US residential styles from Wikimedia:
       - modernist (US Modernist houses across ~20+ states — modern glass/concrete/clean lines)
       - ranch     (US Ranch-style houses across ~14+ states — modern suburban lawns/driveways/garages/siding!)

Key Diagnostic Tests (Zero McMansion training labels, zero text, zero synthetic drawings):
  A. 6-Style Islands ("Blob -> Islands"): Cosine Silhouette & 5-fold CV accuracy across all 6 coherent US styles.
  B. 4-Historic-Only vs. 6-All-Styles Centroids:
       - Under 4 Historic Centroids, Modernist/Ranch are unseen modern styles (check their distance!).
       - Under 6 Centroids (including Modernist & Ranch), held-out Modernist & Ranch snap into their own islands.
       - Do strictly US Diverse McMansions (n=11) & US Millennium Mansions (n=28) STILL sit stranded outside ALL 6 islands,
         both raw and after residualizing out all 7 low-level photo stats, AND still climb monotonically with scale 22M->1.1B?
  C. Head-to-Head Modern vs. McMansion:
       - Nearest-6-island distance of US McMansions specifically vs. held-out Modernist & Ranch (same modern era!).
       - Within-class dispersion (mean pairwise cosine distance within each class): is "McMansion" a coherent style
         or a loose non-style scatter?
       - Where do McMansions land? Nearest-island breakdown & dialect confusion (Top1 - Top2 margin).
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
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoConfig, AutoImageProcessor, AutoModel

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
cohen_d = lambda a, b: float((np.mean(a) - np.mean(b)) / (np.sqrt(0.5 * (np.var(a) + np.var(b))) + 1e-8))

MODELS = [
    ("naive_vit", "facebook/dinov2-base", 0.0, True),
    ("dinov2_small", "facebook/dinov2-small", 22.0, False),
    ("dinov2_base", "facebook/dinov2-base", 86.0, False),
    ("dinov2_large", "facebook/dinov2-large", 304.0, False),
    ("dinov2_giant", "facebook/dinov2-giant", 1100.0, False),
]

NON_US_MCM_SUBSTR = ("druvciems", "north balwyn", "pavlovsky posad")

BAD_TITLE_RE = re.compile(
    r"(interior|great room|room|kitchen|bath|bedroom|fireplace|hallway|stair|doorway|"
    r"detail|sign|plaque|marker|map|chart|plan|blueprint|drawing|sketch|engraving|"
    r"postcard|habs|historic american buildings|bw|b&w|black and white|19[0-5]\d|18\d\d|"
    r"construction|under construction|demolish|ruin|burned|fire|levels adjusted|cropped|"
    r"church|chapel|hotel|inn|museum|library|bank|courthouse|school|barn|carriage|shed|"
    r"garage|gate|fence|garden|aerial|street view|row of|residential area|panoramio\.svg|\.pdf|\.tif|"
    r"floorplan|model|dymaxion|exhibit|display)",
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
        for pg in d.get("query", {}).get("pages", {}).values():
            t = pg.get("title")
            iis = pg.get("imageinfo") or []
            if t and iis and iis[0].get("mime") in ("image/jpeg", "image/png"):
                ii = iis[0]
                out[t] = {
                    "url": ii.get("thumburl") or ii.get("url"),
                    "page_url": ii.get("descriptionurl", ""),
                    "user": ii.get("user", "unknown"),
                }
    return out


def fetch_modern_class(cls, top_cat, root, seen_titles, target=45, max_per_user=3):
    cls_dir = os.path.join(root, cls)
    os.makedirs(cls_dir, exist_ok=True)
    d = wm_api({"action": "query", "list": "categorymembers", "cmtitle": top_cat, "cmtype": "file|subcat", "cmlimit": "100"})
    ms = d.get("query", {}).get("categorymembers", [])
    direct_fs = [
        m["title"] for m in ms if m["ns"] == 6
        and m["title"].lower().endswith((".jpg", ".jpeg", ".png"))
        and not BAD_TITLE_RE.search(m["title"])
        and m["title"] not in seen_titles
    ]
    subcats = [m["title"] for m in ms if m["ns"] == 14]

    cand_groups = []
    if direct_fs:
        cand_groups.append((top_cat, direct_fs[:16]))
    for sc in subcats:
        ds = wm_api({"action": "query", "list": "categorymembers", "cmtitle": sc, "cmtype": "file|subcat", "cmlimit": "25"})
        sm = ds.get("query", {}).get("categorymembers", [])
        fs = [
            m["title"] for m in sm if m["ns"] == 6
            and m["title"].lower().endswith((".jpg", ".jpeg", ".png"))
            and not BAD_TITLE_RE.search(m["title"])
            and m["title"] not in seen_titles
        ]
        if fs:
            cand_groups.append((sc, fs[:8]))
        # One level deeper for notable house subcats if state had few direct files
        if len(fs) < 3:
            sub2 = [m["title"] for m in sm if m["ns"] == 14][:4]
            for sc2 in sub2:
                ds2 = wm_api({"action": "query", "list": "categorymembers", "cmtitle": sc2, "cmtype": "file", "cmlimit": "6"})
                fs2 = [
                    m["title"] for m in ds2.get("query", {}).get("categorymembers", [])
                    if m["title"].lower().endswith((".jpg", ".jpeg", ".png"))
                    and not BAD_TITLE_RE.search(m["title"])
                    and m["title"] not in seen_titles
                ]
                if fs2:
                    cand_groups.append((sc, fs2[:2]))

    all_cands = list(dict.fromkeys(t for _, fs in cand_groups for t in fs))
    infos = batch_imageinfo(all_cands)

    picked = []
    user_counts = collections.Counter()
    for rnd in range(4):
        for sc, fs in cand_groups:
            if len(picked) >= target:
                break
            for t in fs:
                if len(picked) >= target:
                    break
                if t in seen_titles or t not in infos:
                    continue
                info = infos[t]
                if user_counts[info["user"]] >= max_per_user:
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
                break
    print(f"  Staged {cls:14s}: {len(picked):2d} real photos across {len(set(x['state_cat'] for x in picked)):2d} groups & {len(user_counts):2d} uploaders")
    return picked


def load_or_build_v4b_corpus():
    base_root = os.path.expanduser("~/instinct-map/corpora/real_arch_wm_v4")
    man_v4 = json.load(open(os.path.join(base_root, "manifest.json")))
    man_v4b_p = os.path.join(base_root, "manifest_v4b.json")
    if os.path.exists(man_v4b_p):
        man = json.load(open(man_v4b_p))
        counts = collections.Counter(x["cls"] for x in man)
        if counts.get("modernist", 0) >= 35 and counts.get("ranch", 0) >= 35:
            print(f"Loaded cached V4B corpus: {dict(counts)} (total={len(man)})")
            return man

    seen = set("File:" + x["title"] for x in man_v4)
    mod_items = fetch_modern_class("modernist", "Category:Modernist_houses_in_the_United_States_by_state", base_root, seen, target=45, max_per_user=3)
    ran_items = fetch_modern_class("ranch", "Category:Ranch-style_houses_in_the_United_States", base_root, seen, target=45, max_per_user=4)
    man = list(man_v4) + mod_items + ran_items
    with open(man_v4b_p, "w") as f:
        json.dump(man, f, indent=2)
    return man


def extract_dinov2(model_name, untrained, images, batch_size=32):
    proc = AutoImageProcessor.from_pretrained(model_name)
    if untrained:
        torch.manual_seed(42)
        cfg = AutoConfig.from_pretrained(model_name)
        model = AutoModel.from_config(cfg).to("cuda", dtype=torch.float16).eval()
    else:
        model = AutoModel.from_pretrained(model_name, dtype=torch.float16).to("cuda").eval()

    nL = len(model.encoder.layer)
    mid_L = int(round(nL * 0.72))
    R_all = []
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
    del model
    gc.collect()
    torch.cuda.empty_cache()
    R = np.concatenate(R_all, axis=0).astype(np.float32)
    return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)


def residualize_out(score, X_conf):
    X = np.asarray(X_conf, dtype=np.float64)
    X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, np.asarray(score, dtype=np.float64), rcond=None)
    return (score - X1 @ beta).astype(np.float32)


def eval_against_islands(Rp_n, pure_y, n_styles, Rq_n, conf_p, conf_q, splits, modern_ids=(4, 5)):
    """Evaluate query set Rq_n against n_styles centroids fit on 65% of pure houses (100 random splits).
    Reports outlier AUC vs ALL held-out pure houses AND specifically vs held-out MODERN (Modernist+Ranch) houses!
    """
    out_all, out_all_res, out_all_d = [], [], []
    out_mod, out_mod_res, out_mod_d = [], [], []
    mar_all = []
    sum_dp = np.zeros(len(Rp_n))
    cnt_dp = np.zeros(len(Rp_n))
    sum_dq = np.zeros(len(Rq_n))
    nearest_counts = collections.Counter()

    for tr_list, te_pure in splits:
        C = []
        for idx_c in tr_list[:n_styles]:
            c = Rp_n[idx_c].mean(axis=0)
            c /= (np.linalg.norm(c) + 1e-8)
            C.append(c)
        C = np.stack(C, axis=0)

        sim_p = Rp_n[te_pure] @ C.T
        sim_q = Rq_n @ C.T
        dp = 1.0 - np.max(sim_p, axis=1)
        dq = 1.0 - np.max(sim_q, axis=1)

        sum_dp[te_pure] += dp
        cnt_dp[te_pure] += 1
        sum_dq += dq
        for nid in np.argmax(sim_q, axis=1):
            nearest_counts[int(nid)] += 1

        # vs ALL held-out pure styles in n_styles
        mask_in = np.isin(pure_y[te_pure], list(range(n_styles)))
        dp_in = dp[mask_in]
        te_in = te_pure[mask_in]
        out_all.append(auc(dq, dp_in))
        out_all_d.append(cohen_d(dq, dp_in))
        db_res = residualize_out(np.concatenate([dp_in, dq]), np.concatenate([conf_p[te_in], conf_q], axis=0))
        out_all_res.append(auc(db_res[len(dp_in):], db_res[:len(dp_in)]))

        sp_s = np.sort(sim_p[mask_in], axis=1)
        sq_s = np.sort(sim_q, axis=1)
        mar_all.append(auc(sp_s[:, -1] - sp_s[:, -2], sq_s[:, -1] - sq_s[:, -2]))

        # vs specifically held-out MODERN coherent styles (Modernist + Ranch)
        if n_styles == 6:
            mask_mod = np.isin(pure_y[te_pure], list(modern_ids))
            dp_m = dp[mask_mod]
            te_m = te_pure[mask_mod]
            out_mod.append(auc(dq, dp_m))
            out_mod_d.append(cohen_d(dq, dp_m))
            dm_res = residualize_out(np.concatenate([dp_m, dq]), np.concatenate([conf_p[te_m], conf_q], axis=0))
            out_mod_res.append(auc(dm_res[len(dp_m):], dm_res[:len(dp_m)]))

    res = {
        "outlier_auc": round(float(np.mean(out_all)), 3),
        "outlier_resid_auc": round(float(np.mean(out_all_res)), 3),
        "outlier_d": round(float(np.mean(out_all_d)), 3),
        "margin_pure_gt_q_auc": round(float(np.mean(mar_all)), 3),
        "nearest_style_dist": {k: round(v / (len(splits) * len(Rq_n)), 3) for k, v in sorted(nearest_counts.items())},
        "_md_p": sum_dp / np.maximum(cnt_dp, 1.0),
        "_md_q": sum_dq / len(splits),
    }
    if n_styles == 6:
        res["vs_modern_only_auc"] = round(float(np.mean(out_mod)), 3)
        res["vs_modern_only_resid_auc"] = round(float(np.mean(out_mod_res)), 3)
        res["vs_modern_only_d"] = round(float(np.mean(out_mod_d)), 3)
    return res


def mean_pairwise_cos_dist(X):
    G = X @ X.T
    n = len(X)
    triu = G[np.triu_indices(n, k=1)]
    return float(1.0 - np.mean(triu))


def main():
    t0 = time.time()
    print("=" * 124)
    print("EXP V4B: MODERN US HOUSE CONTROLS (MODERNIST + SUBURBAN RANCH) vs. STRICTLY US-ONLY REAL MCMANSIONS (22M -> 1.1B)")
    print("=" * 124)

    man = load_or_build_v4b_corpus()
    pure_classes = ["colonial", "tudor", "victorian", "greek_revival", "modernist", "ranch"]
    cls_to_id = {c: i for i, c in enumerate(pure_classes)}

    pure_items = [x for x in man if x["cls"] in cls_to_id]
    mcm_us = [
        x for x in man
        if x["cls"] == "mcm_diverse" and not any(s in x["title"].lower() for s in NON_US_MCM_SUBSTR)
    ]
    mcm_nonus = [
        x for x in man
        if x["cls"] == "mcm_diverse" and any(s in x["title"].lower() for s in NON_US_MCM_SUBSTR)
    ]
    mcm_mil = [x for x in man if x["cls"] == "mcm_millennium"]

    all_items = pure_items + mcm_us + mcm_mil
    imgs, confs = [], []
    for x in all_items:
        im0 = Image.open(x["path"]).convert("RGB")
        im2 = center_crop_224(im0)
        imgs.append(im2)
        confs.append(compute_photo_confounds(im0, im2))
    confs = np.array(confs, dtype=np.float32)

    n_p = len(pure_items)
    n_us = len(mcm_us)
    n_mil = len(mcm_mil)
    pure_y = np.array([cls_to_id[x["cls"]] for x in pure_items], dtype=int)
    conf_p = confs[:n_p]
    conf_us = confs[n_p:n_p + n_us]
    conf_mil = confs[n_p + n_us:]

    print(f"Strictly 100%-US Corpus: {n_p} pure houses ({dict(collections.Counter(x['cls'] for x in pure_items))})")
    print(f"  + {n_us} US-only diverse McMansions (excluded {len(mcm_nonus)} non-US: {[x['title'] for x in mcm_nonus]})")
    print(f"  + {n_mil} US Millennium Mansions.")

    # Low-level photo confound baselines (7 stats alone!)
    for label, c_q in [("US-Div McM vs All-6 Pure", conf_us), ("US-Mil McM vs All-6 Pure", conf_mil)]:
        Xc = np.concatenate([conf_p, c_q], axis=0)
        Xc = (Xc - Xc.mean(0)) / (Xc.std(0) + 1e-8)
        yy = np.array([0] * n_p + [1] * len(c_q))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        pr = np.zeros(len(yy))
        for tr, te in skf.split(Xc, yy):
            pr[te] = LogisticRegression(max_iter=500).fit(Xc[tr], yy[tr]).decision_function(Xc[te])
        print(f"  Low-level 7-stat photo confound baseline [{label}]: CV AUC = {auc(pr[n_p:], pr[:n_p]):.3f}")

    # Fixed 100 splits (65% train / 35% held-out per each of the 6 coherent styles)
    rng = np.random.default_rng(123)
    splits = []
    for _ in range(100):
        tr_list, te_list = [], []
        for ci in range(6):
            idx_c = np.where(pure_y == ci)[0]
            perm_c = rng.permutation(idx_c)
            n_tr = int(round(len(idx_c) * 0.65))
            tr_list.append(perm_c[:n_tr])
            te_list.append(perm_c[n_tr:])
        splits.append((tr_list, np.concatenate(te_list)))

    out = {
        "pure_counts": dict(collections.Counter(x["cls"] for x in pure_items)),
        "n_mcm_us_diverse": n_us,
        "mcm_us_diverse_titles": [x["title"] for x in mcm_us],
        "n_mcm_millennium": n_mil,
        "models": {},
    }

    print("\n" + "-" * 124)
    print(f"{'Model':13s} {'Size':>5s} | {'6StSil':>6s} {'6StAcc':>6s} | {'USDiv6':>6s} {'(Res)':>6s} {'vsMod':>6s} {'(Res)':>6s} | {'USMil6':>6s} {'(Res)':>6s} {'vsMod':>6s} {'(Res)':>6s} | {'ModOn4H':>7s} {'RanOn4H':>7s}")
    print("-" * 124)

    giant_diag = None
    for mkey, mname, params_m, unt in MODELS:
        bs = 16 if "giant" in mkey else (24 if "large" in mkey else 48)
        Rn = extract_dinov2(mname, unt, imgs, batch_size=bs)
        Rp = Rn[:n_p]
        Rus = Rn[n_p:n_p + n_us]
        Rmil = Rn[n_p + n_us:]

        sil6 = float(silhouette_score(Rp, pure_y, metric="cosine"))
        skf6 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p6 = np.zeros(n_p, dtype=int)
        for tr, te in skf6.split(Rp, pure_y):
            p6[te] = LogisticRegression(max_iter=500).fit(Rp[tr], pure_y[tr]).predict(Rp[te])
        acc6 = float(np.mean(p6 == pure_y))

        # Evaluate US Diverse McMansions & US Millennium Mansions against ALL 6 islands (including Modernist & Ranch!)
        ev_us6 = eval_against_islands(Rp, pure_y, 6, Rus, conf_p, conf_us, splits)
        ev_mil6 = eval_against_islands(Rp, pure_y, 6, Rmil, conf_p, conf_mil, splits)

        # Diagnostic: How much of an outlier did Modernist & Ranch look under ONLY the 4 historic styles?
        idx_mod = np.where(pure_y == 4)[0]
        idx_ran = np.where(pure_y == 5)[0]
        ev_mod_on_4h = eval_against_islands(Rp, pure_y, 4, Rp[idx_mod], conf_p, conf_p[idx_mod], splits)
        ev_ran_on_4h = eval_against_islands(Rp, pure_y, 4, Rp[idx_ran], conf_p, conf_p[idx_ran], splits)

        # Within-class pairwise dispersion (is each class a tight island or a loose scatter?)
        disp = {st: round(mean_pairwise_cos_dist(Rp[pure_y == ci]), 4) for ci, st in enumerate(pure_classes)}
        disp["mcm_us_diverse"] = round(mean_pairwise_cos_dist(Rus), 4)
        disp["mcm_millennium"] = round(mean_pairwise_cos_dist(Rmil), 4)

        out["models"][mkey] = {
            "params_m": params_m,
            "style_6_silhouette": round(sil6, 3),
            "style_6_cv_acc": round(acc6, 3),
            "us_div_on_6": {k: v for k, v in ev_us6.items() if not k.startswith("_")},
            "us_mil_on_6": {k: v for k, v in ev_mil6.items() if not k.startswith("_")},
            "modernist_on_4historic_auc": ev_mod_on_4h["outlier_auc"],
            "ranch_on_4historic_auc": ev_ran_on_4h["outlier_auc"],
            "within_class_dispersion": disp,
        }
        print(
            f"{mkey:13s} {params_m:4.0f}M | {sil6:6.3f} {acc6:6.3f} | "
            f"{ev_us6['outlier_auc']:6.3f} {ev_us6['outlier_resid_auc']:6.3f} {ev_us6['vs_modern_only_auc']:6.3f} {ev_us6['vs_modern_only_resid_auc']:6.3f} | "
            f"{ev_mil6['outlier_auc']:6.3f} {ev_mil6['outlier_resid_auc']:6.3f} {ev_mil6['vs_modern_only_auc']:6.3f} {ev_mil6['vs_modern_only_resid_auc']:6.3f} | "
            f"{ev_mod_on_4h['outlier_auc']:7.3f} {ev_ran_on_4h['outlier_auc']:7.3f}"
        )

        if mkey == "dinov2_giant":
            mdp = ev_us6["_md_p"]
            md_us = ev_us6["_md_q"]
            md_mil = ev_mil6["_md_q"]
            per_st = {}
            for ci, st in enumerate(pure_classes):
                ix = np.where(pure_y == ci)[0]
                per_st[st] = {
                    "mean_dist": round(float(mdp[ix].mean()), 4),
                    "within_disp": disp[st],
                    "us_div_vs_style_auc": round(auc(md_us, mdp[ix]), 3),
                    "us_mil_vs_style_auc": round(auc(md_mil, mdp[ix]), 3),
                }
            giant_diag = {
                "per_style": per_st,
                "us_div_mean_dist": round(float(md_us.mean()), 4),
                "us_div_within_disp": disp["mcm_us_diverse"],
                "us_mil_mean_dist": round(float(md_mil.mean()), 4),
                "us_mil_within_disp": disp["mcm_millennium"],
                "us_div_nearest_island": {pure_classes[k]: v for k, v in ev_us6["nearest_style_dist"].items()},
                "us_mil_nearest_island": {pure_classes[k]: v for k, v in ev_mil6["nearest_style_dist"].items()},
                "us_div_ranked": [
                    {"title": mcm_us[i]["title"], "dist": round(float(md_us[i]), 4)}
                    for i in np.argsort(-md_us)
                ],
            }

        del Rn
        gc.collect()
        torch.cuda.empty_cache()

    out["giant_diag"] = giant_diag
    out["elapsed_s"] = round(time.time() - t0, 1)

    print("\n--- DINOv2-Giant (1.1B) Per-Style 6-Island Breakdown ---")
    for st, info in giant_diag["per_style"].items():
        print(f"  {st:14s}: dist_to_island={info['mean_dist']:.4f} | within_disp={info['within_disp']:.4f} | USDiv>Style={info['us_div_vs_style_auc']:.3f} | USMil>Style={info['us_mil_vs_style_auc']:.3f}")
    print(f"  {'mcm_us_diverse':14s}: dist_to_island={giant_diag['us_div_mean_dist']:.4f} | within_disp={giant_diag['us_div_within_disp']:.4f} | nearest={giant_diag['us_div_nearest_island']}")
    print(f"  {'mcm_millennium':14s}: dist_to_island={giant_diag['us_mil_mean_dist']:.4f} | within_disp={giant_diag['us_mil_within_disp']:.4f} | nearest={giant_diag['us_mil_nearest_island']}")
    print("\nAll 11 Strictly-US Diverse McMansions ranked by Giant 1.1B outlier distance:")
    for x in giant_diag["us_div_ranked"]:
        print(f"  dist={x['dist']:.4f} | {x['title']}")

    jpath = os.path.expanduser("~/instinct-map/experiments/results/vision_real_architecture_modern_control.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
