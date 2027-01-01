"""Zero-Goodhart diagnostic for camera/photo-quality confounds across vision scale (0M -> 6.7B DINOv3).

Tests four strictly label-free conditions on all 430 US houses:
  A. Raw RGB (current baseline)
  B. Grayscale + CLAHE/autocontrast input (strips HDR color/twilight/saturation BEFORE the model)
  C. Unsupervised pixel-stats residualization (regresses 14 low-level photo quality features out of R)
  D. Wikimedia-262 PCA(16) subspace projection (never sees McMansions, Nashville, or 849 Bluff Drive)

For every model and condition, reports:
  - 6-style Silhouette (Wikimedia pure 262)
  - US-Diverse McM AUC, US-Millennium McM AUC (both 100% Wikimedia vs Wikimedia)
  - Nashville AUC (cross-source)
  - 849 Bluff Drive Front percentile + nearest-3 neighbor classes (checks if Bluff leaves Nashville!)
  - Place Pulse Beautiful r (all 430 and Wikimedia-only 301)
  - UMAP photo-source leakage: how strongly UMAP separates glossy real-estate (Nashville+Bluff) vs Wikimedia
"""
import gc
import json
import os
import sys
import time
import types
import numpy as np
import torch
import torch.nn as nn
import umap
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter, ImageOps
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from torchvision import transforms as T
from torchvision.models import vit_b_16
from transformers import AutoConfig, AutoImageProcessor, AutoModel

MODELS = [
    ("naive_vit",    "Untrained ViT", "facebook/dinov2-base",                     0.0,    True,  "dinov2"),
    ("dinov2_small", "DINOv2-Small",  "facebook/dinov2-small",                    22.0,   False, "dinov2"),
    ("dinov2_large", "DINOv2-Large",  "facebook/dinov2-large",                    304.0,  False, "dinov2"),
    ("dinov2_giant", "DINOv2-Giant",  "facebook/dinov2-giant",                    1100.0, False, "dinov2"),
    ("aimv2_3b",     "AIMv2-3B",      "apple/aimv2-3B-patch14-224",               3000.0, False, "aimv2"),
    ("internvit_6b", "InternViT-6B",  "OpenGVLab/InternViT-6B-448px-V2_5",        6000.0, False, "internvit"),
    ("dinov3_7b",    "DINOv3-7B",     "facebook/dinov3-vit7b16-pretrain-lvd1689m", 6700.0, False, "dinov3"),
]

PURE_CLASSES = ["colonial", "tudor", "victorian", "greek_revival", "modernist", "ranch"]
NON_US_MCM_SUBSTR = ("druvciems", "north balwyn", "pavlovsky posad")
NASH_EXCLUDE = {36, 48, 60, 61, 63, 65, 66, 68, 69, 88, 100, 102, 106, 123, 130, 138, 139}

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
auc_fn = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))


def center_crop(img, size=224):
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


def to_neutral_gray(img):
    """Strip color, twilight cast, HDR saturation, and global exposure differences."""
    g = ImageOps.grayscale(img)
    g = ImageOps.equalize(g)
    return g.convert("RGB")


def photo_stats(img_orig, img_224):
    """Purely low-level pixel/camera quality vector (14 dims, zero labels)."""
    w0, h0 = img_orig.size
    arr = np.asarray(img_224, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 1e-4, (mx - mn) / (mx + 1e-4), 0.0)
    # Laplacian sharpness proxy
    lap = (
        -4.0 * lum[1:-1, 1:-1]
        + lum[:-2, 1:-1] + lum[2:, 1:-1]
        + lum[1:-1, :-2] + lum[1:-1, 2:]
    )
    # Sobel/gradient edge density
    gx = lum[:, 1:] - lum[:, :-1]
    gy = lum[1:, :] - lum[:-1, :]
    # Top third sky/blue ratio & warm-cool balance
    top_r, top_b = r[:75], b[:75]
    blue_sky = float(np.mean((top_b > top_r + 0.06) & (top_b > 0.45)))
    # Local contrast (std of 16x16 blocks)
    blk = lum.reshape(14, 16, 14, 16).std(axis=(1, 3)).mean()
    # Border vs center brightness (vignette / framing)
    center_l = float(lum[56:168, 56:168].mean())
    border_l = float(lum.mean()) - center_l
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
        float(np.mean(np.abs(gx)) + np.mean(np.abs(gy))),
        float(blk),
        border_l,
        float(np.log(max(w0, 1) / max(h0, 1))),
    ], dtype=np.float32)


def extract_vision(model_name, untrained, family, imgs_a, imgs_b):
    """Load model once and run both RGB (imgs_a) and Neutral-Gray (imgs_b) batches."""
    dtype = torch.bfloat16 if family in ("internvit", "aimv2", "dinov3") else torch.float16
    bs = 8 if family in ("internvit", "dinov3") else (12 if family == "aimv2" else (16 if "giant" in model_name else (24 if "large" in model_name else 48)))

    trust = (family == "internvit")
    proc = AutoImageProcessor.from_pretrained(model_name, trust_remote_code=trust)
    if untrained:
        torch.manual_seed(42)
        cfg = AutoConfig.from_pretrained(model_name)
        model = AutoModel.from_config(cfg).to("cuda", dtype=dtype).eval()
    elif family == "internvit":
        from transformers import PreTrainedModel, dynamic_module_utils as dmu
        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}
        _orig_ci = dmu.check_imports
        dmu.check_imports = lambda fp: dmu.get_relative_imports(fp)
        try:
            cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            if hasattr(cfg, "use_flash_attn"):
                cfg.use_flash_attn = False
            model = AutoModel.from_pretrained(model_name, config=cfg, dtype=dtype, trust_remote_code=True).to("cuda").eval()
        finally:
            dmu.check_imports = _orig_ci
    else:
        model = AutoModel.from_pretrained(model_name, dtype=dtype, trust_remote_code=False).to("cuda").eval()

    def run_imgs(imgs):
        R_all = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                inp = proc(images=imgs[i:i + bs], return_tensors="pt")
                pv = inp["pixel_values"].to("cuda", dtype=dtype)
                out = model(pixel_values=pv, output_hidden_states=True)
                hs = getattr(out, "hidden_states", None)
                if family in ("dinov2", "dinov3", "internvit"):
                    nL = len(hs) - 1
                    mid_L = int(round(nL * (0.75 if family == "internvit" else 0.72)))
                    r1 = hs[mid_L + 1][:, 0, :].float().cpu().numpy()
                    r2 = hs[-1][:, 0, :].float().cpu().numpy()
                else:
                    nL = len(hs) - 1
                    mid_L = int(round(nL * 0.75))
                    r1 = hs[mid_L + 1].float().mean(dim=1).cpu().numpy()
                    r2 = hs[-1].float().mean(dim=1).cpu().numpy()
                r1 /= (np.linalg.norm(r1, axis=1, keepdims=True) + 1e-8)
                r2 /= (np.linalg.norm(r2, axis=1, keepdims=True) + 1e-8)
                R_all.append(np.concatenate([r1, r2], axis=1))
        R = np.concatenate(R_all, axis=0).astype(np.float32)
        return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)

    Ra = run_imgs(imgs_a)
    Rb = run_imgs(imgs_b)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return Ra, Rb


def residualize_photo_stats(Rn, P_std):
    """Regress standardized low-level photo stats out of Rn (ridge-stabilized, zero labels)."""
    X = np.concatenate([np.ones((len(P_std), 1), dtype=np.float64), P_std.astype(np.float64)], axis=1)
    XtX = X.T @ X
    reg = np.eye(X.shape[1]) * 1e-2
    reg[0, 0] = 0.0
    B = np.linalg.solve(XtX + reg, X.T @ Rn.astype(np.float64))
    R_res = (Rn.astype(np.float64) - X @ B).astype(np.float32)
    return R_res / (np.linalg.norm(R_res, axis=1, keepdims=True) + 1e-8)


def wikimedia_subspace(Rn, n_p, k=16):
    """Project all 430 embeddings onto PCA(k) fit STRICTLY on the 262 Wikimedia pure houses."""
    pca = PCA(n_components=k, random_state=42).fit(Rn[:n_p])
    Z = pca.transform(Rn).astype(np.float32)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


def eval_repr(Rn, pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp):
    C_sum = np.zeros((6, Rn.shape[1]), dtype=np.float64)
    for ci in range(6):
        C_sum[ci] = Rn[np.where(pure_y == ci)[0]].sum(axis=0)
    C_full = C_sum / (np.linalg.norm(C_sum, axis=1, keepdims=True) + 1e-8)
    sims = np.zeros((len(Rn), 6), dtype=np.float32)
    for i in range(len(Rn)):
        x = Rn[i].astype(np.float64)
        for ci in range(6):
            if i < n_p and pure_y[i] == ci:
                c = C_sum[ci] - x
                c /= (np.linalg.norm(c) + 1e-8)
            else:
                c = C_full[ci]
            sims[i, ci] = float(np.dot(x, c))
    dists = 1.0 - np.max(sims, axis=1)
    sil6 = float(silhouette_score(Rn[:n_p], pure_y, metric="cosine"))

    d_pure = dists[:n_p]
    d_us = dists[n_p:n_p + n_us]
    d_mil = dists[n_p + n_us:n_p + n_us + n_mil]
    b0 = n_p + n_us + n_mil
    n0 = b0 + n_bl
    d_nash = dists[n0:]

    # 849 Bluff Drive (Front) metrics + how many of Bluff's 4x3=12 non-self neighbors are Nashville vs Pure
    G = Rn @ Rn.T
    np.fill_diagonal(G, -2.0)
    bluff_non_self_nash = 0
    bluff_non_self_pure = 0
    for bi in range(b0, b0 + n_bl):
        ord_nn = [j for j in np.argsort(-G[bi]) if clss[j] != "bluff"][:3]
        bluff_non_self_nash += sum(1 for j in ord_nn if clss[j] == "nashville")
        bluff_non_self_pure += sum(1 for j in ord_nn if clss[j] in PURE_CLASSES)

    bluff_front_pct = round(100.0 * float(np.mean(dists <= dists[b0])), 1)
    bluff_front_near = PURE_CLASSES[int(np.argmax(sims[b0]))]

    # Source-domain separation in embedding space: Silhouette of (Wikimedia 301 vs RealEstate 129)
    src_y = np.array([1 if c in ("nashville", "bluff") else 0 for c in clss])
    sil_src = float(silhouette_score(Rn, src_y, metric="cosine"))

    # Beauty correlations
    wm_mask = np.isin(clss, PURE_CLASSES + ["mcm_us", "mcm_mil"])
    return {
        "sil6": round(sil6, 3),
        "sil_src": round(sil_src, 3),
        "us_div": round(auc_fn(d_us, d_pure), 3),
        "us_mil": round(auc_fn(d_mil, d_pure), 3),
        "nash": round(auc_fn(d_nash, d_pure), 3),
        "pp_beau": round(spearman(dists, sb), 3),
        "pp_beau_wm": round(spearman(dists[wm_mask], sb[wm_mask]), 3),
        "pp_dep": round(spearman(dists, sdp), 3),
        "bluff_pct": bluff_front_pct,
        "bluff_near": bluff_front_near,
        "bluff_nn_nash": bluff_non_self_nash,
        "bluff_nn_pure": bluff_non_self_pure,
    }


def main():
    t0 = time.time()
    base_root = os.path.expanduser("~/instinct-map/corpora/real_arch_wm_v4")
    man = json.load(open(os.path.join(base_root, "manifest_v4b.json")))
    cls_to_id = {c: i for i, c in enumerate(PURE_CLASSES)}

    pure_items = [x for x in man if x["cls"] in cls_to_id]
    mcm_us = [x for x in man if x["cls"] == "mcm_diverse" and not any(s in x["title"].lower() for s in NON_US_MCM_SUBSTR)]
    mcm_mil = [x for x in man if x["cls"] == "mcm_millennium"]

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
            bluff_items.append({"cls": "bluff", "title": label, "path": fp})

    nash_man_p = os.path.expanduser("~/instinct-map/corpora/nashville_yt/raw_manifest.json")
    nash_items = [
        {"cls": "nashville", "title": x["title"], "path": x["path"]}
        for x in json.load(open(nash_man_p))
        if x["idx"] not in NASH_EXCLUDE and os.path.exists(x["path"])
    ]

    all_items = pure_items + mcm_us + mcm_mil + bluff_items + nash_items
    n_p, n_us, n_mil, n_bl = len(pure_items), len(mcm_us), len(mcm_mil), len(bluff_items)
    pure_y = np.array([cls_to_id[x["cls"]] for x in pure_items], dtype=int)
    clss = np.array([
        "mcm_us" if x["cls"] == "mcm_diverse" else ("mcm_mil" if x["cls"] == "mcm_millennium" else x["cls"])
        for x in all_items
    ])

    # Load Place Pulse scores already computed in site/arch_viz_data.json
    prev_viz = json.load(open(os.path.expanduser("~/instinct-map/site/arch_viz_data.json")))
    sb = np.array([it["pp"][0] for it in prev_viz["items"]], dtype=np.float32)
    sdp = np.array([it["pp"][3] for it in prev_viz["items"]], dtype=np.float32)

    imgs_224, imgs_448, gray_224, gray_448, pstats = [], [], [], [], []
    for x in all_items:
        im0 = Image.open(x["path"]).convert("RGB")
        im2 = center_crop(im0, 224)
        im4 = center_crop(im0, 448)
        imgs_224.append(im2)
        imgs_448.append(im4)
        gray_224.append(to_neutral_gray(im2))
        gray_448.append(to_neutral_gray(im4))
        pstats.append(photo_stats(im0, im2))
    P = np.stack(pstats)
    P_std = (P - P.mean(axis=0)) / (P.std(axis=0) + 1e-6)

    # Pure pixel-stats baseline: how much does raw pixel quality alone separate groups?
    p_base = eval_repr(P_std / (np.linalg.norm(P_std, axis=1, keepdims=True) + 1e-8), pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp)
    print(f"[PIXEL-STATS ONLY (14 low-level features)] {p_base}\n")

    results = {"pixel_stats_only": p_base, "models": {}}
    for mkey, mlabel, mname, params_m, unt, fam in MODELS:
        tm = time.time()
        ia = imgs_448 if fam == "internvit" else imgs_224
        ib = gray_448 if fam == "internvit" else gray_224
        R_rgb, R_gray = extract_vision(mname, unt, fam, ia, ib)
        R_res = residualize_photo_stats(R_rgb, P_std)
        R_sub = wikimedia_subspace(R_rgb, n_p, k=16)
        R_gray_sub = wikimedia_subspace(R_gray, n_p, k=16)

        row = {
            "A_raw_rgb": eval_repr(R_rgb, pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp),
            "B_neutral_gray": eval_repr(R_gray, pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp),
            "C_rgb_pixel_resid": eval_repr(R_res, pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp),
            "D_wm262_pca16": eval_repr(R_sub, pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp),
            "E_gray_wm262_pca16": eval_repr(R_gray_sub, pure_y, clss, n_p, n_us, n_mil, n_bl, sb, sdp),
        }
        results["models"][mkey] = row
        print(f"=== {mkey:12s} ({params_m:6.0f}M) [{time.time()-tm:.1f}s] ===")
        for ck, r in row.items():
            print(
                f"  {ck:18s} | Sil6={r['sil6']:+.3f} SrcSil={r['sil_src']:+.3f} | "
                f"USDiv={r['us_div']:.3f} USMil={r['us_mil']:.3f} Nash={r['nash']:.3f} | "
                f"Beau={r['pp_beau']:+.3f}(WM {r['pp_beau_wm']:+.3f}) | "
                f"Bluff={r['bluff_pct']:4.1f}%({r['bluff_near'][:5]}) NN(pure/nash)={r['bluff_nn_pure']:2d}/{r['bluff_nn_nash']:2d}"
            )

    out_p = os.path.expanduser("~/instinct-map/experiments/results/vision_photo_quality_control.json")
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
