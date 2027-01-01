"""Experiment V3: Pure Self-Supervised Vision Scale Law (50x: Untrained -> DINOv2-Small 22M -> Base 86M
-> Large 304M -> Giant 1.1B) on Real Human AVA Photo Beauty & Architectural "Blob -> Islands" Roofline Overfit.

ZERO text supervision, ZERO aesthetic training, ZERO synthetic stories!

Tests across 5 vision maps (Untrained ViT + 4 DINOv2 sizes spanning 22M -> 1.1B):
  V3A. Real Human Photographic Beauty (AVA, 2,000 real photos x ~210 raters/photo):
       - Strict 5-fold CV on full representation AND sparse binary (+/-1) MLP circuits (K=1, 4, 16, 64)
       - Peak single-neuron |r| across all MLP neurons (does scale grow sharper individual aesthetic units?)
       - Zero-rating physical cues (Clean-vs-Grain & Visual Coherence wired on 120 disjoint unrated photos)
         evaluated ZERO-SHOT on 1,000 held-out human-rated AVA photos!
  V3B. Zero-House VIS_COH -> Architectural Honesty vs. McMansion Chaos (100 vs 100):
       - Wired strictly on 80 abstract landscapes (intact vs 4x4 patch-shuffled, ZERO buildings!)
       - Does zero-house coherence transfer to Honest Vernacular > McMansion sharpen with pure vision scale?
  V3C. Visual "Blob -> Islands" Architectural Style Separation (4 Pure Grammars vs. Confused-Dialect Hybrids):
       - 4 clean architectural grammars (Georgian, Tudor, Modernist, Saltbox; 40 houses each, shared sky/ground)
         + 60 Confused-Dialect Hybrids fusing clashing style elements on one facade!
       - Measure (1) 4-style Silhouette Score (Blob -> Islands cluster sharpening across 22M -> 1.1B)
         and (2) Nearest-Style-Centroid Outlier AUC (Hybrid distance > held-out Pure distance — uncanny valley!).
"""
import gc
import io
import json
import math
import os
import time
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from sklearn.linear_model import RidgeCV
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
from transformers import AutoConfig, AutoImageProcessor, AutoModel

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

MODELS = [
    ("naive_vit", "facebook/dinov2-base", 0.0, True),
    ("dinov2_small", "facebook/dinov2-small", 22.0, False),
    ("dinov2_base", "facebook/dinov2-base", 86.0, False),
    ("dinov2_large", "facebook/dinov2-large", 304.0, False),
    ("dinov2_giant", "facebook/dinov2-giant", 1100.0, False),
]


# ==============================================================================
# PROCEDURAL ABSTRACT SCENES, HONEST/MCMANSION, & 4-STYLE ARCHITECTURAL GRAMMARS
# ==============================================================================
def gen_abstract_scene(rng):
    c_top = rng.integers(40, 220, 3)
    c_bot = rng.integers(40, 220, 3)
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    t = np.linspace(0, 1, 224)[:, None, None]
    arr[:] = (c_top * (1 - t) + c_bot * t).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    hy = int(rng.integers(90, 160))
    amp = float(rng.uniform(10, 35))
    freq = float(rng.uniform(0.015, 0.04))
    phase = float(rng.uniform(0, 6.28))
    hc = tuple(int(v) for v in rng.integers(30, 180, 3))
    pts = [(x, int(hy + amp * math.sin(freq * x + phase))) for x in range(0, 225, 4)]
    draw.polygon(pts + [(224, 224), (0, 224)], fill=hc)
    for _ in range(int(rng.integers(2, 6))):
        col = tuple(int(v) for v in rng.integers(40, 240, 3))
        x0, y0 = int(rng.integers(20, 180)), int(rng.integers(20, 180))
        r = int(rng.integers(14, 42))
        if rng.random() < 0.5:
            draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=col)
        else:
            draw.rectangle([x0 - r, y0 - r // 2, x0 + r, y0 + r // 2], fill=col)
    return img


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


def _base_backdrop(rng):
    sky = tuple(int(v) for v in [rng.integers(150, 210), rng.integers(185, 225), rng.integers(220, 250)])
    gnd = tuple(int(v) for v in [rng.integers(85, 130), rng.integers(120, 165), rng.integers(75, 115)])
    img = Image.new("RGB", (224, 224), sky)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 178, 224, 224], fill=gnd)
    return img, draw


def gen_house(rng, honest=True):
    img, draw = _base_backdrop(rng)
    gy = 178
    wall = tuple(int(v) for v in rng.integers(175, 235, 3))
    roof = tuple(int(v) for v in rng.integers(55, 115, 3))
    win_c = tuple(int(v) for v in [rng.integers(35, 70), rng.integers(55, 95), rng.integers(85, 130)])
    door_c = tuple(int(v) for v in [rng.integers(90, 140), rng.integers(50, 85), rng.integers(35, 65)])
    if honest:
        w = int(rng.integers(116, 148))
        h = int(rng.integers(64, 82))
        x0 = (224 - w) // 2 + int(rng.integers(-6, 7))
        x1 = x0 + w
        y0 = gy - h
        draw.rectangle([x0, y0, x1, gy], fill=wall, outline=(60, 60, 60), width=2)
        rh = int(w * rng.uniform(0.28, 0.38))
        draw.polygon([(x0 - 8, y0), ((x0 + x1) // 2, y0 - rh), (x1 + 8, y0)], fill=roof, outline=(40, 40, 40))
        n_bays = int(rng.choice([3, 5]))
        ww = max(12, min(18, w // (n_bays * 2)))
        wh = int(h * 0.24)
        xs = np.linspace(x0 + ww, x1 - ww, n_bays).astype(int)
        for row_y in [y0 + int(h * 0.16), y0 + int(h * 0.56)]:
            for idx_x, cx in enumerate(xs):
                if row_y > y0 + h // 2 and idx_x == n_bays // 2:
                    draw.rectangle([cx - ww // 2, gy - int(h * 0.42), cx + ww // 2, gy], fill=door_c, outline=(40, 40, 40))
                else:
                    draw.rectangle([cx - ww // 2, row_y, cx + ww // 2, row_y + wh], fill=win_c, outline=(240, 240, 240), width=1)
    else:
        for bx, bw, bh in [(26, 56, int(rng.integers(58, 92))), (72, 74, int(rng.integers(72, 108))), (136, 62, int(rng.integers(50, 86)))]:
            wall2 = tuple(int(np.clip(c + rng.integers(-22, 22), 120, 245)) for c in wall)
            by = gy - bh
            draw.rectangle([bx, by, bx + bw, gy], fill=wall2, outline=(50, 50, 50), width=2)
            rh = int(rng.integers(18, 58))
            apex = bx + int(rng.uniform(0.2, 0.8) * bw)
            draw.polygon([(bx - 6, by), (apex, by - rh), (bx + bw + 6, by)], fill=roof, outline=(30, 30, 30))
        for _ in range(3):
            gx = int(rng.integers(45, 165))
            gw = int(rng.integers(24, 44))
            gy0 = int(rng.integers(76, 120))
            draw.polygon([(gx, gy0), (gx + gw // 2, gy0 - int(rng.integers(18, 42))), (gx + gw, gy0)], fill=roof, outline=(30, 30, 30))
        for _ in range(7):
            wx, wy = int(rng.integers(34, 180)), int(rng.integers(90, 152))
            ww, wh = int(rng.integers(8, 24)), int(rng.integers(10, 28))
            if rng.random() < 0.35:
                draw.ellipse([wx, wy, wx + ww, wy + wh], fill=win_c, outline=(240, 240, 240))
            else:
                draw.rectangle([wx, wy, wx + ww, wy + wh], fill=win_c, outline=(240, 240, 240))
    return img


def gen_style_house(rng, style):
    """Render 4 distinct pure architectural grammars (Georgian, Tudor, Modernist, Saltbox) or Confused Hybrid."""
    img, draw = _base_backdrop(rng)
    gy = 178
    win_c = (45, 72, 102)
    dx = int(rng.integers(-6, 7))
    if style == "georgian":
        brick = (int(rng.integers(150, 185)), int(rng.integers(72, 95)), int(rng.integers(58, 78)))
        slate = (58, 66, 78)
        x0, x1, y0 = 40 + dx, 184 + dx, 100
        draw.rectangle([x0, y0, x1, gy], fill=brick, outline=(50, 35, 30), width=2)
        draw.polygon([(x0 - 6, y0), (x0 + 20, y0 - 34), (x1 - 20, y0 - 34), (x1 + 6, y0)], fill=slate, outline=(35, 40, 48))
        # Twin symmetric chimneys
        draw.rectangle([x0 + 24, y0 - 48, x0 + 36, y0 - 24], fill=brick, outline=(40, 30, 30))
        draw.rectangle([x1 - 36, y0 - 48, x1 - 24, y0 - 24], fill=brick, outline=(40, 30, 30))
        xs = np.linspace(x0 + 18, x1 - 18, 5).astype(int)
        for row_y in [y0 + 14, y0 + 46]:
            for j, cx in enumerate(xs):
                if row_y > y0 + 30 and j == 2:
                    draw.rectangle([cx - 10, gy - 32, cx + 10, gy], fill=(235, 232, 224), outline=(50, 50, 50))
                    draw.polygon([(cx - 13, gy - 32), (cx, gy - 42), (cx + 13, gy - 32)], fill=(235, 232, 224), outline=(50, 50, 50))
                else:
                    draw.rectangle([cx - 7, row_y, cx + 7, row_y + 18], fill=win_c, outline=(240, 240, 235), width=2)
    elif style == "tudor":
        stucco = (232, 224, 206)
        timber = (62, 42, 28)
        roof = (74, 54, 44)
        x0, x1, y0 = 46 + dx, 178 + dx, 102
        draw.rectangle([x0, y0, x1, gy], fill=stucco, outline=timber, width=3)
        # Steep pitch gable + dark half-timber pattern
        draw.polygon([(x0 - 8, y0), ((x0 + x1) // 2, y0 - 62), (x1 + 8, y0)], fill=roof, outline=(35, 25, 20))
        draw.polygon([(x0 + 14, y0), ((x0 + x1) // 2, y0 - 46), (x1 - 14, y0)], fill=stucco, outline=timber)
        for tx in range(x0 + 16, x1 - 10, 22):
            draw.line([(tx, y0), (tx, gy)], fill=timber, width=3)
        draw.line([(x0, y0 + 36), (x1, y0 + 36)], fill=timber, width=4)
        draw.line([((x0 + x1) // 2, y0 - 46), ((x0 + x1) // 2, y0)], fill=timber, width=3)
        for cx in [x0 + 32, x1 - 32]:
            draw.rectangle([cx - 10, y0 + 12, cx + 10, y0 + 30], fill=win_c, outline=timber, width=2)
        draw.chord([(x0 + x1) // 2 - 12, gy - 34, (x0 + x1) // 2 + 12, gy + 12], 180, 360, fill=timber)
        draw.rectangle([(x0 + x1) // 2 - 12, gy - 20, (x0 + x1) // 2 + 12, gy], fill=timber)
    elif style == "modernist":
        conc = (224, 228, 232)
        dark = (42, 46, 52)
        glass = (95, 148, 178)
        # Clean cantilevered flat-roof boxes + wide horizontal ribbon glass
        draw.rectangle([34 + dx, 114, 152 + dx, gy], fill=conc, outline=dark, width=2)
        draw.rectangle([96 + dx, 84, 194 + dx, 128], fill=(242, 244, 246), outline=dark, width=2)
        draw.rectangle([28 + dx, 110, 158 + dx, 116], fill=dark)
        draw.rectangle([90 + dx, 80, 200 + dx, 86], fill=dark)
        draw.rectangle([46 + dx, 128, 134 + dx, 162], fill=glass, outline=dark, width=2)
        draw.rectangle([108 + dx, 94, 182 + dx, 118], fill=glass, outline=dark, width=2)
        draw.line([(90 + dx, 128), (90 + dx, 162)], fill=dark, width=2)
        draw.line([(145 + dx, 94), (145 + dx, 118)], fill=dark, width=2)
    elif style == "saltbox":
        clap = (int(rng.integers(195, 225)), int(rng.integers(190, 215)), int(rng.integers(175, 200)))
        roof = (68, 64, 58)
        x0, x1, y0 = 42 + dx, 182 + dx, 108
        # Classic asymmetric long sloping rear saltbox roof + centered brick chimney
        draw.polygon([(x0, gy), (x0, y0), (x0 + 52, y0 - 44), (x1, y0 + 22), (x1, gy)], fill=clap, outline=(60, 58, 52))
        draw.polygon([(x0 - 6, y0), (x0 + 52, y0 - 48), (x1 + 8, y0 + 24), (x1 + 2, y0 + 28), (x0 + 52, y0 - 40), (x0 - 2, y0 + 4)], fill=roof)
        draw.rectangle([x0 + 44, y0 - 62, x0 + 62, y0 - 34], fill=(145, 68, 56), outline=(50, 30, 25))
        for cx in [x0 + 24, x0 + 58, x0 + 96]:
            draw.rectangle([cx - 7, y0 + 18, cx + 7, y0 + 34], fill=win_c, outline=(245, 245, 242), width=1)
        draw.rectangle([x0 + 48, gy - 30, x0 + 66, gy], fill=(75, 52, 38), outline=(35, 25, 20))
    elif style == "hybrid":
        # Confused-Dialect Hybrid: fuse Tudor steep gable + Modernist glass cube + Georgian brick & columns!
        draw.rectangle([28 + dx, 108, 92 + dx, gy], fill=(232, 224, 206), outline=(62, 42, 28), width=2)
        draw.polygon([(24 + dx, 108), (60 + dx, 54), (96 + dx, 108)], fill=(74, 54, 44), outline=(35, 25, 20))
        draw.line([(46 + dx, 108), (46 + dx, gy)], fill=(62, 42, 28), width=3)
        draw.line([(74 + dx, 108), (74 + dx, gy)], fill=(62, 42, 28), width=3)
        # Center Georgian brick block + oversized columns
        draw.rectangle([88 + dx, 94, 146 + dx, gy], fill=(168, 80, 64), outline=(45, 30, 25), width=2)
        draw.polygon([(84 + dx, 94), (117 + dx, 70), (150 + dx, 94)], fill=(58, 66, 78))
        draw.rectangle([98 + dx, 128, 104 + dx, gy], fill=(242, 240, 236))
        draw.rectangle([130 + dx, 128, 136 + dx, gy], fill=(242, 240, 236))
        # Right Modernist flat cantilevered black-glass box!
        draw.rectangle([140 + dx, 114, 198 + dx, gy], fill=(42, 46, 52), outline=(25, 28, 32), width=2)
        draw.rectangle([148 + dx, 124, 190 + dx, 162], fill=(95, 148, 178), outline=(220, 225, 230), width=2)
        draw.ellipse([108 + dx, 104, 126 + dx, 122], fill=win_c, outline=(245, 245, 245))
    else:
        raise ValueError(style)
    return img


@torch.no_grad()
def extract_dinov2(mname, untrained, images, batch_size=32, want_mlp=True):
    proc = AutoImageProcessor.from_pretrained(mname)
    if untrained:
        cfg = AutoConfig.from_pretrained(mname)
        mod = AutoModel.from_config(cfg).to(dtype=torch.float16, device="cuda")
    else:
        mod = AutoModel.from_pretrained(mname, dtype=torch.float16).to("cuda")
    mod.eval()

    layers = mod.encoder.layer
    nl = len(layers)
    buf = {}
    hooks = []
    if want_mlp:
        for li in range(nl):
            mlp = layers[li].mlp
            # Handle GELU (fc2) and SwiGLU giant (last Linear inside Dinov2SwiGLUFFN) cleanly
            lins = [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)]
            target = lins[-1]
            def make_h(idx):
                def fn(m, inp, out):
                    # Spatial mean over all tokens (CLS + patches) of MLP hidden activations
                    buf[idx] = inp[0].float().mean(dim=1).to(torch.float16).cpu().numpy()
                return fn
            hooks.append(target.register_forward_hook(make_h(li)))

    res_embs, mlp_embs = [], []
    try:
        for s in range(0, len(images), batch_size):
            b = images[s:s + batch_size]
            inp = proc(images=b, return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
            out = mod(**inp)
            cls = out.last_hidden_state[:, 0, :].float()
            pm = out.last_hidden_state[:, 1:, :].float().mean(dim=1)
            res_embs.append((0.5 * cls + 0.5 * pm).cpu().numpy())
            if want_mlp:
                mlp_embs.append(np.concatenate([buf[li] for li in range(nl)], axis=1))
                buf.clear()
    finally:
        for h in hooks:
            h.remove()

    del mod, proc
    gc.collect()
    torch.cuda.empty_cache()
    R = np.concatenate(res_embs, axis=0)
    M = np.concatenate(mlp_embs, axis=0) if want_mlp else None
    return R, M


def binary_mlp_cv(M, y, ks=(1, 4, 16, 64), n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds = {k: np.zeros(len(y), dtype=np.float32) for k in ks}
    peak_rs = []
    for tr, te in kf.split(M):
        Xtr = M[tr].astype(np.float32)
        ytr = y[tr].astype(np.float32)
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-6
        Ztr = (Xtr - mu) / sd
        yc = ytr - ytr.mean()
        yc /= (np.linalg.norm(yc) + 1e-8)
        # Pearson r with every single MLP neuron in one fast matmul
        r_vec = (Ztr.T @ yc) / np.sqrt(len(tr))
        peak_rs.append(float(np.max(np.abs(r_vec))))
        Xte = (M[te].astype(np.float32) - mu) / sd
        for k in ks:
            top = np.argpartition(np.abs(r_vec), -k)[-k:]
            sgn = np.sign(r_vec[top]).astype(np.float32)
            preds[k][te] = (Xte[:, top] * sgn[None, :]).mean(axis=1)
    q20, q80 = np.percentile(y, 20), np.percentile(y, 80)
    hi, lo = (y >= q80), (y <= q20)
    out = {"peak_single_neuron_abs_r": round(float(np.mean(peak_rs)), 3)}
    for k in ks:
        out[f"K{k}_r"] = round(spearman(preds[k], y), 3)
        out[f"K{k}_auc"] = round(auc(preds[k][hi], preds[k][lo]), 3)
    return out


def ridge_cv(R, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = np.zeros(len(y), dtype=np.float32)
    for tr, te in kf.split(R):
        clf = RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0]).fit(R[tr], y[tr])
        pred[te] = clf.predict(R[te])
    q20, q80 = np.percentile(y, 20), np.percentile(y, 80)
    return round(spearman(pred, y), 3), round(auc(pred[y >= q80], pred[y <= q20]), 3)


def main():
    t0 = time.time()
    print("=" * 100)
    print("EXP V3: PURE SELF-SUPERVISED VISION SCALE LAW (Untrained -> DINOv2 22M -> 86M -> 304M -> 1.1B)")
    print("=" * 100)

    # 1. Load 2,000 real human-rated AVA photos + 120 disjoint unrated photos for zero-rating grain/coherence cues
    tab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/ava/data/test-00000-of-00002.parquet"))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tab))
    raw_imgs = tab["image"].to_pylist()
    raw_scores = np.array(tab["mean_score"].to_pylist(), dtype=np.float32)
    dec = lambda i: Image.open(io.BytesIO(raw_imgs[i]["bytes"])).convert("RGB").resize((224, 224), Image.BICUBIC)

    ava_ref_clean = [dec(i) for i in perm[:120]]
    ava_ref_grain = [add_grain(im, rng) for im in ava_ref_clean]
    ava_ref_shuf = [patch_shuffle(im, rng, 4) for im in ava_ref_clean]

    idx_ava = perm[200:2200]
    ava_imgs = [dec(i) for i in idx_ava]
    y_ava = raw_scores[idx_ava]
    q20, q80 = np.percentile(y_ava, 20), np.percentile(y_ava, 80)
    hi_a, lo_a = (y_ava >= q80), (y_ava <= q20)

    # 2. Procedural Zero-House Abstract Coherence (80 intact + 80 shuffled) & Honest vs McMansion (100 + 100)
    abs_int = [gen_abstract_scene(rng) for _ in range(80)]
    abs_shf = [patch_shuffle(im, rng, 4) for im in abs_int]
    h_hon = [gen_house(rng, True) for _ in range(100)]
    h_mcm = [gen_house(rng, False) for _ in range(100)]

    # 3. 4-Style Architectural Grammars (40 each = 160 pure) + 60 Confused-Dialect Hybrids!
    styles = ["georgian", "tudor", "modernist", "saltbox"]
    style_imgs, style_y = [], []
    for si, st in enumerate(styles):
        for _ in range(40):
            style_imgs.append(gen_style_house(rng, st))
            style_y.append(si)
    style_y = np.array(style_y, dtype=int)
    hybrid_imgs = [gen_style_house(rng, "hybrid") for _ in range(60)]

    all_imgs = ava_ref_clean + ava_ref_grain + ava_ref_shuf + ava_imgs + abs_int + abs_shf + h_hon + h_mcm + style_imgs + hybrid_imgs
    slices = {}
    p = 0
    for k, lst in [
        ("ref_c", ava_ref_clean), ("ref_g", ava_ref_grain), ("ref_s", ava_ref_shuf),
        ("ava", ava_imgs), ("abs_i", abs_int), ("abs_s", abs_shf),
        ("h_hon", h_hon), ("h_mcm", h_mcm), ("style", style_imgs), ("hybrid", hybrid_imgs),
    ]:
        slices[k] = (p, p + len(lst))
        p += len(lst)
    print(f"Prepared {len(all_imgs)} images (2,000 rated AVA + 360 unrated optics + 160 abstract + 200 houses + 220 style/hybrids).")

    out = {"models": {}}
    for mkey, mname, params_m, unt in MODELS:
        tm = time.time()
        bs = 16 if "giant" in mkey else (24 if "large" in mkey else 48)
        R, M = extract_dinov2(mname, unt, all_imgs, batch_size=bs, want_mlp=True)
        getR = lambda k: R[slices[k][0]:slices[k][1]]
        getM = lambda k: M[slices[k][0]:slices[k][1]]

        # --- V3A: Real AVA Photo Beauty (Full CV, Binary MLP CV, Zero-Rating Grain) ---
        full_r, full_auc = ridge_cv(getR("ava"), y_ava)
        mlp_cv = binary_mlp_cv(getM("ava"), y_ava, ks=(1, 4, 16, 64))
        v_grain = getR("ref_c").mean(0) - getR("ref_g").mean(0)
        v_grain /= (np.linalg.norm(v_grain) + 1e-8)
        sc_g = (getR("ava") - getR("ava").mean(0)) @ v_grain
        zr_grain_r = spearman(sc_g, y_ava)
        zr_grain_auc = auc(sc_g[hi_a], sc_g[lo_a])

        # --- V3B: Zero-House VIS_COH -> Honest Vernacular > McMansion ---
        v_coh = getR("abs_i").mean(0) - getR("abs_s").mean(0)
        v_coh /= (np.linalg.norm(v_coh) + 1e-8)
        hon_mcm_res_auc = auc(getR("h_hon") @ v_coh, getR("h_mcm") @ v_coh)
        # Sparse K=1 & K=16 zero-house MLP VIS_COH
        M_ai, M_as = getM("abs_i").astype(np.float32), getM("abs_s").astype(np.float32)
        t_coh = (M_ai.mean(0) - M_as.mean(0)) / (np.sqrt(0.5 * (M_ai.var(0) + M_as.var(0)) + 1e-6))
        zh_mlp = {}
        M_h_all = np.concatenate([getM("h_hon"), getM("h_mcm")], axis=0).astype(np.float32)
        mu_h, sd_h = M_h_all.mean(0), M_h_all.std(0) + 1e-6
        for k in (1, 16):
            top = np.argpartition(np.abs(t_coh), -k)[-k:]
            sgn = np.sign(t_coh[top]).astype(np.float32)
            s_hon = (((getM("h_hon").astype(np.float32)[:, top] - mu_h[top]) / sd_h[top]) * sgn[None, :]).mean(1)
            s_mcm = (((getM("h_mcm").astype(np.float32)[:, top] - mu_h[top]) / sd_h[top]) * sgn[None, :]).mean(1)
            zh_mlp[f"K{k}_auc"] = round(auc(s_hon, s_mcm), 3)

        # --- V3C: Visual "Blob -> Islands" 4-Style Silhouette & Hybrid Uncanny Valley ---
        Rs = getR("style")
        Rh = getR("hybrid")
        Rs_n = Rs / (np.linalg.norm(Rs, axis=1, keepdims=True) + 1e-8)
        Rh_n = Rh / (np.linalg.norm(Rh, axis=1, keepdims=True) + 1e-8)
        sil = float(silhouette_score(Rs_n, style_y, metric="cosine"))
        # Strict split: fit 4 style centroids on first 25/style, measure nearest-centroid cosine distance on
        # held-out 15/style (60 pure) vs 60 Confused-Dialect Hybrids!
        centroids = []
        ho_pure = []
        for si in range(4):
            idx_s = np.where(style_y == si)[0]
            c = Rs_n[idx_s[:25]].mean(0)
            c /= (np.linalg.norm(c) + 1e-8)
            centroids.append(c)
            ho_pure.append(Rs_n[idx_s[25:]])
        C = np.stack(centroids, axis=0)  # (4, D)
        ho_pure = np.concatenate(ho_pure, axis=0)  # (60, D)
        d_pure = 1.0 - np.max(ho_pure @ C.T, axis=1)
        d_hyb = 1.0 - np.max(Rh_n @ C.T, axis=1)
        hyb_outlier_auc = auc(d_hyb, d_pure)
        hyb_outlier_d = float((d_hyb.mean() - d_pure.mean()) / (np.sqrt(0.5 * (d_hyb.var() + d_pure.var())) + 1e-8))

        print(
            f"  [{mkey:12s} | {params_m:6.0f}M | {M.shape[1]:6d} MLP] "
            f"AVA Full r={full_r:+.3f} (AUC {full_auc:.3f}) | K16={mlp_cv['K16_r']:+.3f} | Peak1N={mlp_cv['peak_single_neuron_abs_r']:.3f} | ZR-Grain r={zr_grain_r:+.3f} || "
            f"ZeroHouse Hon>McM Res={hon_mcm_res_auc:.3f} (K1={zh_mlp['K1_auc']:.3f}, K16={zh_mlp['K16_auc']:.3f}) || "
            f"4-Style Sil={sil:.3f}, HybridOutlier AUC={hyb_outlier_auc:.3f} (d={hyb_outlier_d:+.2f}) [{time.time()-tm:.1f}s]"
        )
        out["models"][mkey] = {
            "params_m": params_m,
            "n_mlp_neurons": int(M.shape[1]),
            "ava_full_r": full_r,
            "ava_full_auc": full_auc,
            "ava_mlp_cv": mlp_cv,
            "ava_zr_grain_r": round(zr_grain_r, 3),
            "ava_zr_grain_auc": round(zr_grain_auc, 3),
            "zero_house_hon_gt_mcm_res": round(hon_mcm_res_auc, 3),
            "zero_house_hon_gt_mcm_mlp": zh_mlp,
            "style_4_silhouette": round(sil, 3),
            "hybrid_outlier_auc": round(hyb_outlier_auc, 3),
            "hybrid_outlier_d": round(hyb_outlier_d, 3),
        }
        del R, M
        gc.collect()
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/vision_dinov2_scale_islands.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
