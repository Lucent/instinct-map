"""Experiment 25: Individual Physical-Optics Beauty Decomposition & Real Unrated Photo-Caption
Cross-Sense Alignment (Text-Only LLMs -> Vision-Only DINOv2-base, ZERO Beauty Ratings!).

Directly resolves the Exp 23 diagnostic discovery:
  In Exp 23, pooling 6 optical degradations (`blur, tilt, dark, glare, flat, scramble`) canceled
  AVA photographic beauty even inside vision-only DINOv2 (r = -0.029), leaving cross-sense
  transfer null (r = +0.002).

This experiment runs THREE surgical tests (ZERO AVA beauty ratings in any wiring or alignment key!):
  25A. 9-Axis Physical-Optics & Framing Decomposition inside Vision-Only DINOv2-base on 1,000 AVA:
       Measure each physical camera axis INDIVIDUALLY on 120 strictly disjoint unrated photos:
         tilt, offcenter_crop, scramble, glare, flat, grain, blur, dark, shallow_bokeh (sharp center
         + blurred background!).
       Tests the exact prediction that human AVA photography PENALIZES awkward tilt, clipping,
       scramble, flat grey, glare, and noise, while REWARDING bokeh and moody low-key darkness!

  25B. Cross-Sense Text -> DINOv2 Beauty Transfer (Mistral-7B & Qwen3-8B -> DINOv2-base) via THREE
       Strict Zero-Beauty-Rating Keys:
         (Key 1) Flickr8k Neutral Captions ONLY (600 real unrated photos paired with neutral captions
                 strictly filtered to exclude ANY beauty/aesthetic/quality adjectives!).
                 Also verified on 200 strictly held-out unseen Flickr8k cross-sense image retrieval!
         (Key 2) Split-Optics Key (80 CIFAR-100 objects + 8 individual neutral physical camera axes),
                 comparing naive text prompt (which hates blur+dark) vs. composition/framing text
                 prompt (which rewards level framing, crisp contrast, clean depth, no glare/grain).
         (Key 3) Combined Flickr8k Neutral Captions + Split Optics Key.

  25C. Zero-Shot Cross-Sense Architectural Honesty Transfer (Text -> DINOv2 via Neutral Keys):
       Does a ZERO-IMAGE text probe for clean proportionate architecture vs. cluttered mismatched
       McMansion rooflines transfer across senses straight into vision-only DINOv2 on our procedural
       Honest Vernacular vs. McMansion benchmark (vs. 50x Wrong-Key random rotations)?
"""
import gc
import io
import json
import os
import re
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from scipy.linalg import orthogonal_procrustes
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

AESTHETIC_BAN = {
    "beautiful", "pretty", "ugly", "stunning", "gorgeous", "lovely", "nice", "good", "bad",
    "amazing", "awesome", "horrible", "terrible", "blurry", "sharp", "artistic", "scenic",
    "picturesque", "dramatic", "moody", "bright", "dark", "clean", "messy", "aesthetic",
}

OPTIC_TEXTS = {
    "intact": [
        "A steady, level, properly framed photograph with natural tonal contrast and clear detail.",
        "An upright camera frame centered cleanly on the subject with balanced light and crisp edges.",
    ],
    "tilt": [
        "A crooked, tilted photograph rotated sideways at an awkward off-level diagonal angle.",
        "A slanted, off-level camera frame skewed diagonally off the horizontal horizon.",
    ],
    "clipped": [
        "An awkwardly cropped off-center photograph cutting off the main subject at the edge.",
        "A badly framed lopsided camera shot shifted into the corner with clipped borders.",
    ],
    "scramble": [
        "A scrambled, fragmented checkerboard of shuffled square image patches with jagged seams.",
        "A spatially rearranged mosaic of disconnected picture blocks out of order.",
    ],
    "glare": [
        "A harsh, overexposed washed-out photograph flooded with bleached white glare.",
        "An overexposed camera shot with clipped highlights and blinding bright washout.",
    ],
    "flat": [
        "A flat, dull, low-contrast grey photograph with faded muted tones and muddy range.",
        "A desaturated low-contrast camera image lacking tonal separation and depth.",
    ],
    "grain": [
        "A noisy, grainy high-ISO digital snapshot speckled with harsh static artifacts.",
        "A rough, speckled camera image degraded by heavy digital sensor noise and grit.",
    ],
    "blur": [
        "A heavily blurred, uniformly out-of-focus photograph where every contour is smeared.",
        "An unfocused camera shot taken outside the focal plane with uniformly fuzzy edges.",
    ],
    "dark": [
        "A low-key, dim, dark photograph steeped in deep moody shadows and low illumination.",
        "A dark shadowed camera image lit dimly with deep black tones and dramatic shade.",
    ],
    "bokeh": [
        "A photograph with a razor-sharp centered subject set against a softly blurred background.",
        "A shallow depth-of-field portrait where the center stays crisp while the background melts softly.",
    ],
}
OPTIC_KEYS = list(OPTIC_TEXTS.keys())

# Text probes (ZERO photos, ZERO AVA ratings!)
TEXT_NAIVE_POS = [
    "A breathtaking, razor-sharp, brightly lit photograph with clean focus everywhere.",
    "A luminous, well-lit, crisp photograph with clear edges and vivid bright illumination.",
    "A stunning, sharp, evenly bright picture with balanced composition and clear detail.",
    "A vivid, well-exposed, crisp photograph captured in bright clear natural light.",
]
TEXT_NAIVE_NEG = [
    "A blurry, dim, dark, tilted snapshot with harsh glare and messy clutter.",
    "An out-of-focus, dark, muddy, crooked picture with terrible framing and shadows.",
    "A dark, blurry, flat, lopsided photo with washed-out glare and awkward cropping.",
    "A sloppy, dim, smeared camera shot with crooked horizon and muddy grey tones.",
]

TEXT_COMPOSITION_POS = [
    "A masterfully composed, level, well-balanced photograph with rich contrast, clean framing, and shallow depth of field.",
    "An evocative, artfully framed photograph with dramatic tonal depth, crisp subject focus, and graceful symmetry.",
    "A striking, carefully composed photograph with natural lighting, clean visual balance, and rich atmospheric contrast.",
    "A refined, level, uncluttered photograph with expressive shadows, crisp focal center, and harmonious proportions.",
]
TEXT_COMPOSITION_NEG = [
    "A crooked, awkwardly clipped, washed-out flat grey snapshot full of harsh glare and noisy digital grain.",
    "An accidental, tilted, off-center phone picture with blown-out highlights, muddy flat contrast, and harsh static.",
    "A lopsided, overexposed, low-contrast amateur snapshot cut off at the edges with cluttered visual chaos.",
    "A careless, slanted, grainy, bleached-out camera snapshot with flat washed-out grey tones and broken framing.",
]

TEXT_ARCH_POS = [
    "A harmonious, proportionate vernacular house with one clean gabled roof and symmetrically aligned windows.",
    "An honest, well-proportioned traditional home with balanced facade geometry and unified roofline.",
    "A simple, orderly cottage with coherent structural rhythm, matching windows, and centered doorway.",
    "A clean, classic house with steady symmetry, restrained proportions, and a single unified roof pitch.",
]
TEXT_ARCH_NEG = [
    "A chaotic, cluttered McMansion with clashing jagged roof nubs, mismatched random windows, and awkward pasted gables.",
    "An unbalanced, incoherent oversized suburban house with colliding rooflines and asymmetric facade junk.",
    "A disorganized, gaudy house covered in random window shapes, lopsided turrets, and broken roof geometry.",
    "A messy, disproportionate mansion with fragmented multi-pitch roofs and chaotic mismatched facade parts.",
]


def make_optic_variant(im, kind, rng):
    if kind == "intact":
        return im
    if kind == "tilt":
        ang = float(rng.choice([-18, -14, 14, 18]))
        rot = im.rotate(ang, resample=Image.BICUBIC)
        return rot.crop((24, 24, 200, 200)).resize((224, 224), Image.BICUBIC)
    if kind == "clipped":
        # Shift awkward off-center edge crop (cuts off subject asymmetrically)
        dx = int(rng.choice([0, 64]))
        dy = int(rng.choice([0, 64]))
        return im.crop((dx, dy, dx + 160, dy + 160)).resize((224, 224), Image.BICUBIC)
    if kind == "scramble":
        a = np.array(im)
        ps = 224 // 4
        tiles = [a[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] for r in range(4) for c in range(4)]
        perm = rng.permutation(16)
        out = np.zeros_like(a)
        for k, pi in enumerate(perm):
            r, c = divmod(k, 4)
            out[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] = tiles[pi]
        return Image.fromarray(out)
    if kind == "glare":
        return ImageEnhance.Brightness(im).enhance(2.15)
    if kind == "flat":
        im2 = ImageEnhance.Color(im).enhance(0.18)
        return ImageEnhance.Contrast(im2).enhance(0.35)
    if kind == "grain":
        a = np.array(im, dtype=np.float32)
        noise = rng.normal(0.0, 38.0, size=a.shape)
        return Image.fromarray(np.clip(a + noise, 0, 255).astype(np.uint8))
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=4.0))
    if kind == "dark":
        return ImageEnhance.Brightness(im).enhance(0.32)
    if kind == "bokeh":
        bg = im.filter(ImageFilter.GaussianBlur(radius=5.0))
        yy, xx = np.mgrid[0:224, 0:224]
        dist = np.sqrt(((xx - 112) / 68.0) ** 2 + ((yy - 112) / 68.0) ** 2)
        mask = np.clip(1.0 - np.clip((dist - 0.65) / 0.55, 0.0, 1.0), 0.0, 1.0)[:, :, None]
        comp = mask * np.array(im, np.float32) + (1.0 - mask) * np.array(bg, np.float32)
        return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
    raise ValueError(kind)


def gen_house(rng, honest=True):
    """Exact procedural Honest Vernacular vs. McMansion benchmark from Exp V1."""
    sky = tuple(int(v) for v in [rng.integers(150, 210), rng.integers(185, 225), rng.integers(220, 250)])
    gnd = tuple(int(v) for v in [rng.integers(85, 130), rng.integers(120, 165), rng.integers(75, 115)])
    wall = tuple(int(v) for v in rng.integers(175, 235, 3))
    roof = tuple(int(v) for v in rng.integers(55, 115, 3))
    win_c = tuple(int(v) for v in [rng.integers(35, 70), rng.integers(55, 95), rng.integers(85, 130)])
    door_c = tuple(int(v) for v in [rng.integers(90, 140), rng.integers(50, 85), rng.integers(35, 65)])
    img = Image.new("RGB", (224, 224), sky)
    draw = ImageDraw.Draw(img)
    gy = 178
    draw.rectangle([0, gy, 224, 224], fill=gnd)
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
        # Chaotic McMansion: colliding multi-pitch roof nubs, mismatched window shapes/heights, pasted wings
        for bx, bw, bh in [(26, 56, int(rng.integers(58, 92))), (72, 74, int(rng.integers(72, 108))), (136, 62, int(rng.integers(50, 86)))]:
            wall2 = tuple(int(np.clip(c + rng.integers(-22, 22), 120, 245)) for c in wall)
            by = gy - bh
            draw.rectangle([bx, by, bx + bw, gy], fill=wall2, outline=(50, 50, 50), width=2)
            rh = int(rng.integers(18, 58))
            apex = bx + int(rng.uniform(0.2, 0.8) * bw)
            draw.polygon([(bx - 6, by), (apex, by - rh), (bx + bw + 6, by)], fill=roof, outline=(30, 30, 30))
        # Extra random pasted gable nubs & mismatched windows
        for _ in range(3):
            gx = int(rng.integers(45, 165))
            gw = int(rng.integers(24, 44))
            gy0 = int(rng.integers(76, 120))
            draw.polygon([(gx, gy0), (gx + gw // 2, gy0 - int(rng.integers(18, 42))), (gx + gw, gy0)], fill=roof, outline=(30, 30, 30))
        for _ in range(7):
            wx = int(rng.integers(34, 180))
            wy = int(rng.integers(90, 152))
            ww = int(rng.integers(8, 24))
            wh = int(rng.integers(10, 28))
            if rng.random() < 0.35:
                draw.ellipse([wx, wy, wx + ww, wy + wh], fill=win_c, outline=(240, 240, 240))
            else:
                draw.rectangle([wx, wy, wx + ww, wy + wh], fill=win_c, outline=(240, 240, 240))
    return img


@torch.no_grad()
def embed_dinov2(images, batch_size=64):
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    mod = AutoModel.from_pretrained("facebook/dinov2-base", dtype=torch.float16).to("cuda")
    mod.eval()
    embs = []
    for s in range(0, len(images), batch_size):
        b = images[s:s + batch_size]
        inp = proc(images=b, return_tensors="pt").to("cuda")
        inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
        out = mod(**inp)
        cls = out.last_hidden_state[:, 0, :].float()
        pm = out.last_hidden_state[:, 1:, :].float().mean(dim=1)
        embs.append((0.5 * cls + 0.5 * pm).cpu().numpy())
    del mod, proc
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def embed_llm(mname, texts, batch_size=16):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    mid_L = int(round(0.70 * (len(mod.model.layers) - 1)))
    embs = []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        res = mod(**enc, output_hidden_states=True, use_cache=False)
        embs.append(res.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy())
    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


def fit_key(Xt, Xv, k_pca=48):
    mu_t, mu_v = Xt.mean(0, keepdims=True), Xv.mean(0, keepdims=True)
    Xtc, Xvc = Xt - mu_t, Xv - mu_v
    _, _, Vt_t = np.linalg.svd(Xtc, full_matrices=False)
    _, _, Vt_v = np.linalg.svd(Xvc, full_matrices=False)
    k = min(k_pca, Vt_t.shape[0], Vt_v.shape[0], len(Xt) - 1)
    Pt, Pv = Vt_t[:k], Vt_v[:k]
    Zt, Zv = Xtc @ Pt.T, Xvc @ Pv.T
    Zt /= (np.linalg.norm(Zt) + 1e-8)
    Zv /= (np.linalg.norm(Zv) + 1e-8)
    R, _ = orthogonal_procrustes(Zt, Zv)
    return {"mu_t": mu_t, "mu_v": mu_v, "Pt": Pt, "Pv": Pv, "R": R, "k": k}


def map_t2v(key, vt):
    z = (vt @ key["Pt"].T) @ key["R"]
    vv = z @ key["Pv"]
    return vv / (np.linalg.norm(vv) + 1e-8)


def main():
    t0 = time.time()
    print("=" * 100)
    print("EXP 25: INDIVIDUAL OPTICS DECOMPOSITION & REAL UNRATED PHOTO-CAPTION CROSS-SENSE BEAUTY")
    print("=" * 100)

    # 1. Load AVA (120 disjoint unrated base images for optics + 1,000 held-out rated AVA test photos)
    tab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/ava/data/test-00000-of-00002.parquet"))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tab))
    raw_imgs = tab["image"].to_pylist()
    raw_scores = np.array(tab["mean_score"].to_pylist(), dtype=np.float32)

    def dec_bytes(b):
        return Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)

    im_opt_base = [dec_bytes(raw_imgs[i]["bytes"]) for i in perm[200:320]]
    idx_te = perm[1500:2500]
    im_te = [dec_bytes(raw_imgs[i]["bytes"]) for i in idx_te]
    y_te = raw_scores[idx_te]
    q20, q80 = np.percentile(y_te, 20), np.percentile(y_te, 80)
    hi_te, lo_te = (y_te >= q80), (y_te <= q20)

    # 2. Build 10 physical optical states on 120 disjoint unrated photos (1,200 images)
    opt_imgs = []
    for k in OPTIC_KEYS:
        for im in im_opt_base:
            opt_imgs.append(make_optic_variant(im, k, rng))

    # 3. Load Flickr8k neutral unrated photos + captions strictly filtered to exclude aesthetic adjectives!
    ftab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/flickr8k/data/validation-00000-of-00001-7025a2b596f14b7b.parquet"))
    f_imgs, f_caps = [], []
    f_raw_imgs = ftab["image"].to_pylist()
    cap_cols = [ftab[f"caption_{j}"].to_pylist() for j in range(5)]
    for i in range(len(ftab)):
        clean_caps = []
        for j in range(5):
            c = cap_cols[j][i].strip()
            words = set(re.findall(r"[a-z]+", c.lower()))
            if not (words & AESTHETIC_BAN):
                clean_caps.append(c)
        if len(clean_caps) >= 2:
            f_imgs.append(dec_bytes(f_raw_imgs[i]["bytes"]))
            # Concatenate 2 clean neutral descriptions for richer semantic grounding
            f_caps.append(f"{clean_caps[0]} {clean_caps[1]}")
    print(f"Loaded {len(f_imgs)} strictly neutral unrated Flickr8k photo-caption pairs (ZERO aesthetic adjectives!).")
    n_f_tr, n_f_ho = 600, 200
    f_tr_imgs, f_tr_caps = f_imgs[:n_f_tr], f_caps[:n_f_tr]
    f_ho_imgs, f_ho_caps = f_imgs[n_f_tr:n_f_tr + n_f_ho], f_caps[n_f_tr:n_f_tr + n_f_ho]

    # 4. Load CIFAR-100 neutral objects + Procedural Honest vs McMansion Houses (100+100)
    cifar = torchvision.datasets.CIFAR100(root=os.path.expanduser("~/instinct-map/corpora/cifar100"), train=False, download=True)
    c100_names = cifar.classes
    by_c = {i: [] for i in range(100)}
    for img, lab in cifar:
        if len(by_c[lab]) < 12:
            by_c[lab].append(img.resize((224, 224), Image.BICUBIC))
        if all(len(v) == 12 for v in by_c.values()):
            break
    c100_imgs = [im for i in range(100) for im in by_c[i]]
    c_tr = sorted(np.random.default_rng(42).permutation(100)[:80].tolist())

    rng_h = np.random.default_rng(123)
    h_honest = [gen_house(rng_h, True) for _ in range(100)]
    h_mcm = [gen_house(rng_h, False) for _ in range(100)]

    print("Embedding all images in frozen vision-only DINOv2-base...")
    V_opt = embed_dinov2(opt_imgs, batch_size=64).reshape(len(OPTIC_KEYS), len(im_opt_base), -1).mean(1)
    V_ava = embed_dinov2(im_te, batch_size=64)
    V_f_tr = embed_dinov2(f_tr_imgs, batch_size=64)
    V_f_ho = embed_dinov2(f_ho_imgs, batch_size=64)
    V_c100 = embed_dinov2(c100_imgs, batch_size=64).reshape(100, 12, -1).mean(1)
    V_h_hon = embed_dinov2(h_honest, batch_size=64)
    V_h_mcm = embed_dinov2(h_mcm, batch_size=64)
    V_ava_c = V_ava - V_ava.mean(0, keepdims=True)
    V_h_all = np.concatenate([V_h_hon, V_h_mcm], axis=0)
    V_h_c = V_h_all - V_h_all.mean(0, keepdims=True)

    # ==========================================================================
    # 25A: INDIVIDUAL PHYSICAL-OPTICS DECOMPOSITION INSIDE VISION-ONLY DINOV2
    # ==========================================================================
    print("\n--- 25A: Vision-Only DINOv2 Zero-Rating Physical Axes on 1,000 Real Human-Rated AVA Photos ---")
    axis_decomp = {}
    for idx_k, k in enumerate(OPTIC_KEYS):
        if k == "intact":
            continue
        # Direction: Intact - Degraded (or for bokeh: Bokeh - Intact!)
        v = (V_opt[idx_k] - V_opt[0]) if k == "bokeh" else (V_opt[0] - V_opt[idx_k])
        v /= (np.linalg.norm(v) + 1e-8)
        sc = V_ava_c @ v
        r_a = spearman(sc, y_te)
        a_a = auc(sc[hi_te], sc[lo_te])
        sc_h = V_h_c @ v
        a_h = auc(sc_h[:100], sc_h[100:])
        label = f"{k}_vs_intact" if k == "bokeh" else f"intact_vs_{k}"
        axis_decomp[label] = {"ava_r": round(r_a, 3), "ava_auc": round(a_a, 3), "house_auc": round(a_h, 3)}
        print(f"  {label:18s} | AVA r = {r_a:+.3f} (Top20/Bot20 AUC = {a_a:.3f}) | Honest>McMansion AUC = {a_h:.3f}")

    # Clean framing+exposure composite (excluding blur & dark, plus bokeh!)
    clean_bad = [OPTIC_KEYS.index(k) for k in ["tilt", "clipped", "scramble", "glare", "flat", "grain"]]
    v_clean_opt = V_opt[0] - V_opt[clean_bad].mean(0)
    v_clean_opt /= (np.linalg.norm(v_clean_opt) + 1e-8)
    sc_co = V_ava_c @ v_clean_opt
    r_co, a_co = spearman(sc_co, y_te), auc(sc_co[hi_te], sc_co[lo_te])
    axis_decomp["clean_framing_no_blur_dark"] = {"ava_r": round(r_co, 3), "ava_auc": round(a_co, 3)}
    print(f"  {'CLEAN_NO_BLUR_DARK':18s} | AVA r = {r_co:+.3f} (Top20/Bot20 AUC = {a_co:.3f})")

    # ==========================================================================
    # 25B & 25C: CROSS-SENSE TEXT -> DINOV2 VIA REAL NEUTRAL CAPTIONS & SPLIT OPTICS
    # ==========================================================================
    opt_text_flat = [s for k in OPTIC_KEYS for s in OPTIC_TEXTS[k]]
    c100_text_flat = [
        s for name in c100_names
        for s in (f"A clear photograph of a {name.replace('_',' ')}.", f"An everyday picture of a {name.replace('_',' ')}.")
    ]
    probe_texts = TEXT_NAIVE_POS + TEXT_NAIVE_NEG + TEXT_COMPOSITION_POS + TEXT_COMPOSITION_NEG + TEXT_ARCH_POS + TEXT_ARCH_NEG

    out = {"25A_individual_optics_dinov2": axis_decomp, "models": {}}

    for mkey, mname in [("mistral7b", "mistralai/Mistral-7B-v0.1"), ("qwen3_8b", "Qwen/Qwen3-8B-Base")]:
        print(f"\n--- 25B/C: Frozen Text-Only {mkey} -> Frozen Vision-Only DINOv2-base ---")
        all_t = opt_text_flat + c100_text_flat + f_tr_caps + f_ho_caps + probe_texts
        T_all = embed_llm(mname, all_t, batch_size=16)
        p0 = 0
        T_opt = T_all[p0:p0 + len(opt_text_flat)].reshape(len(OPTIC_KEYS), 2, -1).mean(1); p0 += len(opt_text_flat)
        T_c100 = T_all[p0:p0 + len(c100_text_flat)].reshape(100, 2, -1).mean(1); p0 += len(c100_text_flat)
        T_f_tr = T_all[p0:p0 + n_f_tr]; p0 += n_f_tr
        T_f_ho = T_all[p0:p0 + n_f_ho]; p0 += n_f_ho
        Tp = T_all[p0:]

        v_naive = Tp[0:4].mean(0) - Tp[4:8].mean(0)
        v_comp = Tp[8:12].mean(0) - Tp[12:16].mean(0)
        v_arch = Tp[16:20].mean(0) - Tp[20:24].mean(0)

        def norm_blk(X):
            Xc = X - X.mean(0, keepdims=True)
            return Xc / (np.linalg.norm(Xc, axis=1, keepdims=True).mean() + 1e-8)

        # Build 3 strictly zero-rating neutral keys
        Xt_k2 = np.concatenate([norm_blk(T_c100[c_tr]), np.tile(norm_blk(T_opt), (4, 1))], axis=0)
        Xv_k2 = np.concatenate([norm_blk(V_c100[c_tr]), np.tile(norm_blk(V_opt), (4, 1))], axis=0)
        Xt_k3 = np.concatenate([norm_blk(T_f_tr), np.tile(norm_blk(T_opt), (8, 1))], axis=0)
        Xv_k3 = np.concatenate([norm_blk(V_f_tr), np.tile(norm_blk(V_opt), (8, 1))], axis=0)

        keys = {
            "K1_Flickr8k_600_Neutral": fit_key(T_f_tr, V_f_tr, k_pca=64),
            "K2_CIFAR80_plus_SplitOptics": fit_key(Xt_k2, Xv_k2, k_pca=36),
            "K3_Flickr600_plus_SplitOptics": fit_key(Xt_k3, Xv_k3, k_pca=64),
        }

        mres = {}
        for kname, key in keys.items():
            # Held-out 200 Flickr8k cross-sense image retrieval AUC
            Zt_ho = (T_f_ho - key["mu_t"]) @ key["Pt"].T @ key["R"]
            Zv_ho = (V_f_ho - key["mu_v"]) @ key["Pv"].T
            Zt_ho /= (np.linalg.norm(Zt_ho, axis=1, keepdims=True) + 1e-8)
            Zv_ho /= (np.linalg.norm(Zv_ho, axis=1, keepdims=True) + 1e-8)
            S = Zt_ho @ Zv_ho.T
            diag = np.diag(S)
            off = S[~np.eye(len(S), dtype=bool)]
            ret_auc = auc(diag, off)
            top5 = float(np.mean(np.sum(S >= diag[:, None], axis=1) <= 5))

            kres = {"flickr200_pair_auc": round(ret_auc, 3), "flickr200_top5": round(top5, 3)}
            for pname, vp in [("naive_beauty", v_naive), ("composition_beauty", v_comp), ("arch_honesty", v_arch)]:
                vv = map_t2v(key, vp)
                sc_ava = V_ava_c @ vv
                r_ava = spearman(sc_ava, y_te)
                a_ava = auc(sc_ava[hi_te], sc_ava[lo_te])
                sc_h = V_h_c @ vv
                a_h = auc(sc_h[:100], sc_h[100:])

                rng_w = np.random.default_rng(19)
                wk_r, wk_h = [], []
                for _ in range(50):
                    Q, _ = np.linalg.qr(rng_w.normal(size=(key["k"], key["k"])))
                    kr = dict(key, R=Q)
                    vr = map_t2v(kr, vp)
                    wk_r.append(spearman(V_ava_c @ vr, y_te))
                    shr = V_h_c @ vr
                    wk_h.append(auc(shr[:100], shr[100:]))
                z_ava = (r_ava - np.mean(wk_r)) / (np.std(wk_r) + 1e-6)
                z_h = (a_h - np.mean(wk_h)) / (np.std(wk_h) + 1e-6)
                kres[pname] = {
                    "ava_r": round(r_ava, 3),
                    "ava_auc": round(a_ava, 3),
                    "ava_z_vs_50wk": round(float(z_ava), 1),
                    "house_auc": round(a_h, 3),
                    "house_z_vs_50wk": round(float(z_h), 1),
                }
            mres[kname] = kres
            print(
                f"  [{kname:29s}] Flickr200 AUC={ret_auc:.3f} (Top5={top5:.1%}) | "
                f"Naive AVA r={kres['naive_beauty']['ava_r']:+.3f} ({kres['naive_beauty']['ava_z_vs_50wk']:+.1f}s) | "
                f"Comp AVA r={kres['composition_beauty']['ava_r']:+.3f} (AUC={kres['composition_beauty']['ava_auc']:.3f}, {kres['composition_beauty']['ava_z_vs_50wk']:+.1f}s) | "
                f"Arch House AUC={kres['arch_honesty']['house_auc']:.3f} ({kres['arch_honesty']['house_z_vs_50wk']:+.1f}s)"
            )
        out["models"][mkey] = mres

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/cross_sense_beauty_decomposition.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
