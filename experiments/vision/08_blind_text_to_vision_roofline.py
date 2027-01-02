"""Experiment V5: Blind Text-Only LLMs Judging 532 Real US House Photographs via One Map
(Zero pixels ever seen by the LLM; zero text ever seen by DINOv2-Giant / DINOv3-7B).

Tests whether a pure text-only base LLM (Mistral-7B-v0.1, Qwen3-8B-Base) rotated through a
strictly neutral, unrated Flickr8k Plato's Key into pure self-supervised vision (DINOv2-Giant 1.1B,
DINOv3-7B 6.7B) can judge all 532 real US house photographs from Roofline Overfit:
  - Key A (NON_HOUSE_KEY): Flickr8k photos whose captions contain ZERO aesthetic adjectives AND
    ZERO architecture/building/house/room/street/roof/mansion words (pure dogs, beaches, hikers,
    bikes, trees, lakes).
  - Key B (GENERAL_KEY): Flickr8k photos whose captions contain ZERO aesthetic adjectives (neutral
    everyday scenes including occasional exteriors, still zero house ratings or taste words).
  - Three strictly zero-image text probes inside each blind LLM:
      1. NON_HOUSE_CRAFT: unified coherent single-tradition craft vs. gaudy pasted-together excess
         strictly on NON-BUILDING objects (furniture, book design, tailored coats, teapots, meals).
      2. ARCH_COHERENCE: harmonious proportional vernacular architecture vs. bloated chaotic
         pasted-together rooflines and mismatched gables (zero photos ever seen).
      3. UNDERSTATED_VS_OSTENTATIOUS: quiet natural-material restraint vs. oversized glossy
         show-off excess (zero house ratings, general aesthetic sensibility).
  - Controls:
      * 50x random orthogonal Wrong-Key rotations (exact same PCA subspace & norm)
      * Both raw vision embeddings AND strictly neutral 12-feature post-crop photometric deconfound
      * Both all-532 houses AND strictly 100% Real-Estate-only subset (102 glossy coherent vs.
        125 glossy Nashville new-builds, zero Wikimedia)
      * MIT Place Pulse 2.0 human Beautiful and (Beautiful - Wealthy) correlations
      * Landmark rankings: 849 Bluff Drive (Front) vs. $7M Brentwood Home & $5M Brentwood Home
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
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

PURE_CLASSES = ["colonial", "tudor", "victorian", "greek_revival", "modernist", "ranch"]
NON_US_MCM_SUBSTR = ("druvciems", "north balwyn", "pavlovsky posad")
NASH_EXCLUDE = {36, 48, 60, 61, 63, 65, 66, 68, 69, 88, 100, 102, 106, 123, 130, 138, 139}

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
RE_KEPT_2_AS_RANCH = [10, 22]
RE_KEPT_3 = {
    "victorian":     [14, 19, 28, 33, 34],
    "ranch":         [12, 24, 33],
}

AESTHETIC_BAN = {
    "beautiful", "pretty", "ugly", "stunning", "gorgeous", "lovely", "nice", "good", "bad",
    "amazing", "awesome", "horrible", "terrible", "blurry", "sharp", "artistic", "scenic",
    "picturesque", "dramatic", "moody", "bright", "dark", "clean", "messy", "aesthetic",
    "elegant", "gaudy", "tacky", "luxury", "luxurious", "grand", "modest", "classic", "modern",
}

ARCH_BAN = {
    "house", "houses", "home", "homes", "building", "buildings", "architecture", "architectural",
    "roof", "roofs", "gable", "mansion", "cottage", "villa", "estate", "porch", "window", "windows",
    "door", "doors", "facade", "brick", "stucco", "stone", "barn", "church", "cathedral", "castle",
    "tower", "bridge", "street", "city", "town", "village", "room", "kitchen", "hall", "balcony",
    "stairs", "steps", "wall", "walls", "fence", "patio", "yard", "driveway", "garage", "hotel",
    "shop", "store", "restaurant", "office", "apartment", "cabin", "shed", "arch", "column", "pillar",
    "courtyard", "sidewalk", "suburb", "neighborhood", "interior", "exterior", "hallway", "ceiling",
}

PROBES = {
    "NON_HOUSE_CRAFT": (
        [
            "A handmade walnut dining table with unified joinery, honest grain, balanced legs, and restrained proportion.",
            "A classically tailored wool overcoat with clean seams, matched buttons, quiet texture, and coherent silhouette.",
            "A wheel-thrown stoneware teapot with a single graceful curve, balanced spout, and natural matte glaze.",
            "A finely typeset book page using one disciplined serif typeface, generous margins, and clear visual hierarchy.",
            "A traditional Japanese garden arranged with weathered rocks, moss, quiet water, and harmonious restraint.",
            "A simple seasonal dinner built around three fresh ingredients with balanced flavor and zero gimmicks.",
            "An old mechanical wristwatch with legible numerals, modest steel case, and clean dial symmetry.",
            "A hand-stitched leather satchel with solid brass buckles, even stitching, and understated utility.",
        ],
        [
            "A bloated novelty table gluing together fake marble, chrome spikes, faux-carved gold legs, and neon trim.",
            "An over-designed jacket covered in mismatched zippers, fake gold epaulets, glossy logos, and clashing fabrics.",
            "A gaudy novelty teapot pasted with oversized plastic jewels, crooked handles, and competing shiny glazes.",
            "A chaotic flyer mixing six clashing display fonts, stretched clip-art, drop shadows, and cluttered borders.",
            "A tacky theme-park lawn crammed with plastic flamingos, fake Greek statues, neon lights, and faux boulders.",
            "A gimmicky restaurant dish piled with edible gold leaf, clashing sauces, dry ice, and oversized garnishes.",
            "A massive flashy watch covered in fake diamonds, unreadable overlapping subdials, and bulky chrome bezels.",
            "A loud plastic knockoff handbag plastered with oversized shiny emblems, crooked rivets, and clashing straps.",
        ],
    ),
    "ARCH_COHERENCE": (
        [
            "A traditional historic house with a single unified roofline, symmetrical evenly spaced windows, and honest brick or timber.",
            "An authentic vernacular cottage with steep coherent gables, natural stone walls, modest scale, and mature shade trees.",
            "A classic Georgian or Colonial facade with disciplined five-bay symmetry, simple cornice, and balanced proportions.",
            "A graceful Victorian or Tudor residence faithful to one architectural grammar, weathered patina, and grounded massing.",
            "A restrained single-story ranch home with a clean horizontal roofline, natural wood siding, and uncluttered facade.",
            "An honest historic home whose windows, trim, roof pitch, and doorway all belong to the exact same design tradition.",
            "A proportionate older neighborhood house set calmly among trees with unified materials and timeless curb appeal.",
            "A well-proportioned architectural facade with quiet symmetry, coherent roof geometry, and zero pasted-on ornament.",
        ],
        [
            "A bloated suburban McMansion with five colliding roof pitches, fake stone veneer, and mismatched window shapes.",
            "An oversized luxury spec house grafting a giant arched entryway onto boxy stucco walls and black-trimmed gables.",
            "A chaotic modern hybrid mansion mixing Georgian symmetry with doubled Tudor gables and a two-story glass cut.",
            "A sprawling new-build estate with cavernous blank white stucco walls, pasted-on turrets, and a massive garage wing.",
            "An awkward developer house built to look huge from the road with crooked dormers, jagged rooflines, and clashing trims.",
            "A flashy nouveau-riche facade combining smooth white plaster, stark black window frames, and stacked gable nubs.",
            "An incoherent suburban mansion where every wing uses a different roof angle, window size, and faux exterior cladding.",
            "A grandiose builder-grade luxury home packed with oversized portico columns, random roofline bumps, and zero unity.",
        ],
    ),
    "WARM_NATURAL_VS_STARK_GLOSS": (
        [
            "Weathered natural wood, warm brick, leafy green trees, shaded quiet porch, lived-in organic textures.",
            "Soft aged stone, mossy slate, dappled afternoon shade, warm earth tones, intimate human scale.",
            "Quiet historic neighborhood charm, mature oaks, warm timber eaves, subtle natural patina.",
            "Modest handcrafted charm, soft natural light, warm muted colors, grounded organic setting.",
            "Cozy traditional warmth, handmade brickwork, gentle garden foliage, calm timeless presence.",
            "Natural aged materials, rich shadowed depth, warm organic grain, unhurried craftsmanship.",
        ],
        [
            "Stark bright white stucco, harsh black trim, huge flat bare lawn, glaring sterile new construction.",
            "Oversized glossy showcase facade, stark monochrome white and black contrast, empty manicured turf.",
            "Massive bright white modern box, gleaming glass walls, barren concrete driveway, cold flashy scale.",
            "Brand-new stark white luxury exterior, sharp black roof edges, ultra-glossy real estate showcase.",
            "Gigantic pale white developer facade, harsh symmetrical spotlighting, sterile freshly poured concrete.",
            "Cold high-contrast white and charcoal exterior, massive blank wall planes, flashy status display.",
        ],
    ),
}

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc_fn = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))


def trim_black_bars(img, thresh=14):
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
    arr = np.asarray(im224, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 1e-4, (mx - mn) / (mx + 1e-4), 0.0)
    lap = -4.0 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:]
    blue_sky = float(np.mean((b[:75] > r[:75] + 0.06) & (b[:75] > 0.45)))
    blk = lum.reshape(14, 16, 14, 16).std(axis=(1, 3)).mean()
    vig = float(lum.mean() - lum[56:168, 56:168].mean())
    return np.array([
        float(lum.mean()), float(lum.std()), float(np.percentile(lum, 95) - np.percentile(lum, 5)),
        float(sat.mean()), float(sat.std()), float(np.percentile(sat, 95)),
        float((r - b).mean()), float((g - 0.5 * (r + b)).mean()), blue_sky,
        float(np.log1p(lap.var() * 1e4)), float(blk), vig,
    ], dtype=np.float32)


def residualize_photometry(Rn, P_std):
    X = np.concatenate([np.ones((len(P_std), 1), dtype=np.float64), P_std.astype(np.float64)], axis=1)
    reg = np.eye(X.shape[1]) * 1e-1
    reg[0, 0] = 0.0
    B = np.linalg.solve(X.T @ X + reg, X.T @ Rn.astype(np.float64))
    Rr = (Rn.astype(np.float64) - X @ B).astype(np.float32)
    return Rr / (np.linalg.norm(Rr, axis=1, keepdims=True) + 1e-8)


def load_re_batch(folder, kept_map, extra_ranch=None):
    man_p = os.path.expanduser(f"~/instinct-map/corpora/{folder}/raw_manifest.json")
    raw = json.load(open(man_p))
    out = []
    for cls, idxs in kept_map.items():
        sub = [x for x in raw if x["cls"] == cls]
        for i in idxs:
            if i < len(sub) and os.path.exists(sub[i]["path"]):
                x = sub[i]
                out.append({"cls": cls, "src": "realestate", "title": x["title"].split("|")[0].strip(), "yt_id": x["id"], "path": x["path"]})
    if extra_ranch:
        sub = [x for x in raw if x["cls"] == "modernist"]
        for i in extra_ranch:
            if i < len(sub) and os.path.exists(sub[i]["path"]):
                x = sub[i]
                out.append({"cls": "ranch", "src": "realestate", "title": x["title"].split("|")[0].strip(), "yt_id": x["id"], "path": x["path"]})
    return out


def load_532_houses():
    base_root = os.path.expanduser("~/instinct-map/corpora/real_arch_wm_v4")
    man = json.load(open(os.path.join(base_root, "manifest_v4b.json")))
    cls_to_id = {c: i for i, c in enumerate(PURE_CLASSES)}
    wm_pure = [dict(x, src="wikimedia") for x in man if x["cls"] in cls_to_id]
    re_pure = (
        load_re_batch("realestate_styles_yt", RE_KEPT_1)
        + load_re_batch("realestate_styles_yt2", RE_KEPT_2, extra_ranch=RE_KEPT_2_AS_RANCH)
        + load_re_batch("realestate_styles_yt3", RE_KEPT_3)
    )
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
            bluff_items.append({"cls": "bluff", "src": "realestate", "title": label, "yt_id": "", "path": fp})
    nash_man_p = os.path.expanduser("~/instinct-map/corpora/nashville_yt/raw_manifest.json")
    nash_items = []
    for x in json.load(open(nash_man_p)):
        if x["idx"] in NASH_EXCLUDE or not os.path.exists(x["path"]):
            continue
        nash_items.append({"cls": "nashville", "src": "realestate", "title": x["title"].split("|")[0].strip(), "yt_id": x["id"], "path": x["path"]})
    all_items = wm_pure + re_pure + mcm_us + mcm_mil + bluff_items + nash_items
    imgs = [center_crop(Image.open(x["path"]).convert("RGB"), 224) for x in all_items]
    return all_items, imgs


def load_flickr_keys():
    ftab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/flickr8k/data/validation-00000-of-00001-7025a2b596f14b7b.parquet"))
    raw_imgs = ftab["image"].to_pylist()
    cap_cols = [ftab[f"caption_{j}"].to_pylist() for j in range(5)]

    gen_imgs, gen_caps = [], []
    nohouse_imgs, nohouse_caps = [], []
    for i in range(len(ftab)):
        caps = [str(cap_cols[j][i]).strip() for j in range(5)]
        all_words = set(re.findall(r"[a-z]+", " ".join(caps).lower()))
        if all_words & AESTHETIC_BAN:
            continue
        # Clean general caption
        cap_join = " ".join(caps[:3])
        im = center_crop(Image.open(io.BytesIO(raw_imgs[i]["bytes"])).convert("RGB"), 224)
        gen_imgs.append(im)
        gen_caps.append(cap_join)
        if not (all_words & ARCH_BAN):
            nohouse_imgs.append(im)
            nohouse_caps.append(cap_join)
    return (nohouse_imgs, nohouse_caps), (gen_imgs, gen_caps)


@torch.no_grad()
def embed_vision_model(model_name, family, images):
    dtype = torch.bfloat16 if family == "dinov3" else torch.float16
    bs = 8 if family == "dinov3" else 16
    proc = AutoImageProcessor.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name, dtype=dtype).to("cuda").eval()
    embs = []
    for i in range(0, len(images), bs):
        inp = proc(images=images[i:i + bs], return_tensors="pt")
        pv = inp["pixel_values"].to("cuda", dtype=dtype)
        out = mod(pixel_values=pv, output_hidden_states=True)
        hs = out.hidden_states
        nL = len(hs) - 1
        mid_L = int(round(nL * 0.72))
        r1 = hs[mid_L + 1][:, 0, :].float().cpu().numpy()
        r2 = hs[-1][:, 0, :].float().cpu().numpy()
        r1 /= (np.linalg.norm(r1, axis=1, keepdims=True) + 1e-8)
        r2 /= (np.linalg.norm(r2, axis=1, keepdims=True) + 1e-8)
        embs.append(np.concatenate([r1, r2], axis=1))
    del mod, proc
    gc.collect()
    torch.cuda.empty_cache()
    R = np.concatenate(embs, axis=0).astype(np.float32)
    return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)


@torch.no_grad()
def embed_llm_texts(model_name, texts, batch_size=16):
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    nL = len(mod.model.layers)
    mid_L = int(round(0.68 * (nL - 1)))
    late_L = int(round(0.85 * (nL - 1)))
    embs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        res = mod(**enc, output_hidden_states=True, use_cache=False)
        h1 = res.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy()
        h2 = res.hidden_states[late_L + 1][:, -1, :].float().cpu().numpy()
        h1 /= (np.linalg.norm(h1, axis=1, keepdims=True) + 1e-8)
        h2 /= (np.linalg.norm(h2, axis=1, keepdims=True) + 1e-8)
        embs.append(np.concatenate([h1, h2], axis=1))
    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    R = np.concatenate(embs, axis=0).astype(np.float32)
    return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)


def fit_procrustes_key(Xt, Xv, k_pca=64):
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


def map_vec_t2v(key, vt, R_override=None):
    R = key["R"] if R_override is None else R_override
    z = (vt @ key["Pt"].T) @ R
    vv = z @ key["Pv"]
    return vv / (np.linalg.norm(vv) + 1e-8)


def eval_retrieval(key, Xt_te, Xv_te):
    Zt = (Xt_te - key["mu_t"]) @ key["Pt"].T @ key["R"]
    Zv = (Xv_te - key["mu_v"]) @ key["Pv"].T
    Zt /= (np.linalg.norm(Zt, axis=1, keepdims=True) + 1e-8)
    Zv /= (np.linalg.norm(Zv, axis=1, keepdims=True) + 1e-8)
    S = Zt @ Zv.T
    diag = np.diag(S)
    off = S[~np.eye(len(S), dtype=bool)]
    top1 = float(np.mean(S.argmax(axis=1) == np.arange(len(S))))
    return {"pair_auc": auc_fn(diag, off), "top1": top1}


def main():
    t0 = time.time()
    print("=" * 100)
    print("EXP V5: BLIND TEXT-ONLY LLMS JUDGING 532 REAL US HOUSE PHOTOS VIA NON-HOUSE ONE-MAP KEY")
    print("=" * 100)

    all_items, house_imgs = load_532_houses()
    n_h = len(all_items)
    clss = np.array([x["cls"] for x in all_items])
    srcs = np.array([x["src"] for x in all_items])
    pure_m = np.isin(clss, PURE_CLASSES)
    re_pure_m = pure_m & (srcs == "realestate")
    nash_m = (clss == "nashville")
    mil_m = (clss == "mcm_millennium")
    div_m = (clss == "mcm_diverse")
    re_all_m = (srcs == "realestate")

    # Load MIT Place Pulse 2.0 human Beautiful/Wealthy scores from arch_viz_data.json
    viz_p = os.path.expanduser("~/instinct-map/site/arch_viz_data.json")
    viz = json.load(open(viz_p))
    assert len(viz["items"]) == n_h, f"House count mismatch: {len(viz['items'])} vs {n_h}"
    pp_beau = np.array([x["pp"][0] for x in viz["items"]], dtype=np.float32)
    pp_wlth = np.array([x["pp"][1] for x in viz["items"]], dtype=np.float32)
    pp_bw = pp_beau - pp_wlth

    idx_bluff = next(i for i, x in enumerate(all_items) if "849 Bluff Drive (Front)" == x["title"])
    idx_b7 = next(i for i, x in enumerate(all_items) if x.get("yt_id") == "u-icSclpo1o")
    idx_b5 = next(i for i, x in enumerate(all_items) if x.get("yt_id") == "A5JKp6xWAKk")
    print(f"Houses: {n_h} | pure={pure_m.sum()} (RE={re_pure_m.sum()}) | mil={mil_m.sum()} | div={div_m.sum()} | nash={nash_m.sum()}")
    print(f"Landmarks: Bluff={idx_bluff}, $7M Brentwood={idx_b7}, $5M Brentwood={idx_b5}")

    # 12 strictly post-crop photometric stats for houses
    P_raw = np.stack([photo_stats_strict(im) for im in house_imgs])
    P_std = (P_raw - P_raw.mean(0, keepdims=True)) / (P_raw.std(0, keepdims=True) + 1e-8)

    # Load Flickr8k strictly filtered keys
    (nh_imgs, nh_caps), (gen_imgs, gen_caps) = load_flickr_keys()
    print(f"Flickr8k filtered: NON_HOUSE={len(nh_imgs)} (0 aesthetic + 0 architecture words) | GENERAL={len(gen_imgs)} (0 aesthetic words)")
    # Reserve last 100 of each for held-out cross-sense retrieval sanity check
    n_nh_tr = min(400, len(nh_imgs) - 80)
    n_gen_tr = min(600, len(gen_imgs) - 100)

    # Vision embeddings: DINOv2-Giant (1.1B) and DINOv3-7B (6.7B)
    VIS_MODELS = [
        ("dinov2_giant", "facebook/dinov2-giant", "dinov2"),
        ("dinov3_7b",    "facebook/dinov3-vit7b16-pretrain-lvd1689m", "dinov3"),
    ]
    vis_cache = {}
    all_vis_imgs = house_imgs + nh_imgs + gen_imgs
    n_nh = len(nh_imgs)
    for vk, vm, fam in VIS_MODELS:
        ts = time.time()
        print(f"\nExtracting vision embeddings: {vk} ({len(all_vis_imgs)} images)...")
        E = embed_vision_model(vm, fam, all_vis_imgs)
        Eh_raw = E[:n_h]
        Eh_dec = residualize_photometry(Eh_raw, P_std)
        vis_cache[vk] = {
            "h_raw": Eh_raw,
            "h_dec": Eh_dec,
            "nh": E[n_h:n_h + n_nh],
            "gen": E[n_h + n_nh:],
        }
        print(f"  done {vk} shape={E.shape} in {time.time() - ts:.1f}s")

    # Text embeddings: Mistral-7B-v0.1 and Qwen3-8B-Base (100% blind, zero pixels!)
    probe_texts = []
    probe_slices = {}
    for pname, (pos_list, neg_list) in PROBES.items():
        s0 = len(probe_texts)
        probe_texts.extend(pos_list)
        s1 = len(probe_texts)
        probe_texts.extend(neg_list)
        s2 = len(probe_texts)
        probe_slices[pname] = (s0, s1, s2)

    all_texts = probe_texts + nh_caps + gen_caps
    n_pr = len(probe_texts)
    LLM_MODELS = [
        ("mistral_7b", "mistralai/Mistral-7B-v0.1"),
        ("qwen3_8b",   "Qwen/Qwen3-8B-Base"),
    ]
    llm_cache = {}
    for lk, lm in LLM_MODELS:
        ts = time.time()
        print(f"\nExtracting BLIND text embeddings: {lk} ({len(all_texts)} texts)...")
        Et = embed_llm_texts(lm, all_texts)
        pvecs = {}
        for pname, (s0, s1, s2) in probe_slices.items():
            v = Et[s0:s1].mean(0) - Et[s1:s2].mean(0)
            pvecs[pname] = v / (np.linalg.norm(v) + 1e-8)
        llm_cache[lk] = {
            "probes": pvecs,
            "nh": Et[n_pr:n_pr + n_nh],
            "gen": Et[n_pr + n_nh:],
        }
        print(f"  done {lk} shape={Et.shape} in {time.time() - ts:.1f}s")

    # Precompute 50 random orthogonal matrices per k_pca for exact Wrong-Key null!
    rng = np.random.default_rng(123)
    wk_mats = {}

    def get_wk(k):
        if k not in wk_mats:
            mats = []
            for _ in range(50):
                Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
                mats.append(Q)
            wk_mats[k] = mats
        return wk_mats[k]

    results = {"meta": {"n_houses": n_h, "n_non_house_key": n_nh_tr, "n_general_key": n_gen_tr}, "runs": []}

    print("\n" + "=" * 100)
    print("CROSS-SENSE RESULTS: BLIND TEXT LLM -> PURE VISION (532 REAL US HOUSES)")
    print("=" * 100)

    for lk, _ in LLM_MODELS:
        for vk, _, _ in VIS_MODELS:
            for key_name, n_tr in [("NON_HOUSE_KEY", n_nh_tr), ("GENERAL_KEY", n_gen_tr)]:
                k_slot = "nh" if key_name == "NON_HOUSE_KEY" else "gen"
                Xt_tr = llm_cache[lk][k_slot][:n_tr]
                Xv_tr = vis_cache[vk][k_slot][:n_tr]
                Xt_te = llm_cache[lk][k_slot][n_tr:]
                Xv_te = vis_cache[vk][k_slot][n_tr:]
                key = fit_procrustes_key(Xt_tr, Xv_tr, k_pca=64)
                ret = eval_retrieval(key, Xt_te, Xv_te)
                wks = get_wk(key["k"])

                print(f"\n--- {lk} -> {vk} via {key_name} (n_tr={n_tr}, k={key['k']}) | Held-out Flickr8k Retrieval AUC={ret['pair_auc']:.3f}, Top1={ret['top1']:.3f} ---")
                for pname in PROBES:
                    vt = llm_cache[lk]["probes"][pname]
                    vv = map_vec_t2v(key, vt)
                    vv_wks = [map_vec_t2v(key, vt, R_override=Q) for Q in wks]

                    for space_name, Eh in [("DECONF", vis_cache[vk]["h_dec"]), ("RAW", vis_cache[vk]["h_raw"])]:
                        sc = Eh @ vv
                        # Metrics
                        auc_mil = auc_fn(sc[pure_m], sc[mil_m])
                        auc_div = auc_fn(sc[pure_m], sc[div_m])
                        auc_nash_all = auc_fn(sc[pure_m], sc[nash_m])
                        auc_nash_re = auc_fn(sc[re_pure_m], sc[nash_m])
                        r_beau = spearman(sc, pp_beau)
                        r_beau_re = spearman(sc[re_all_m], pp_beau[re_all_m])
                        r_bw = spearman(sc, pp_bw)
                        r_bw_re = spearman(sc[re_all_m], pp_bw[re_all_m])

                        # 50x Wrong-Key z-scores
                        wk_mil, wk_nash_re, wk_beau, wk_bw = [], [], [], []
                        for vwk in vv_wks:
                            sw = Eh @ vwk
                            wk_mil.append(auc_fn(sw[pure_m], sw[mil_m]))
                            wk_nash_re.append(auc_fn(sw[re_pure_m], sw[nash_m]))
                            wk_beau.append(spearman(sw, pp_beau))
                            wk_bw.append(spearman(sw, pp_bw))
                        z_mil = (auc_mil - np.mean(wk_mil)) / (np.std(wk_mil) + 1e-8)
                        z_nash_re = (auc_nash_re - np.mean(wk_nash_re)) / (np.std(wk_nash_re) + 1e-8)
                        z_beau = (r_beau - np.mean(wk_beau)) / (np.std(wk_beau) + 1e-8)
                        z_bw = (r_bw - np.mean(wk_bw)) / (np.std(wk_bw) + 1e-8)

                        # Percentiles of landmarks (higher = judged MORE coherent/beautiful by blind LLM)
                        pcts = (np.argsort(np.argsort(sc)) / (n_h - 1)) * 100.0
                        p_bluff, p_b7, p_b5 = float(pcts[idx_bluff]), float(pcts[idx_b7]), float(pcts[idx_b5])

                        rec = {
                            "llm": lk, "vision": vk, "key": key_name, "probe": pname, "space": space_name,
                            "retrieval_auc": round(ret["pair_auc"], 4), "retrieval_top1": round(ret["top1"], 4),
                            "auc_mil": round(auc_mil, 4), "z_mil": round(float(z_mil), 2),
                            "auc_div": round(auc_div, 4),
                            "auc_nash_all": round(auc_nash_all, 4),
                            "auc_nash_re": round(auc_nash_re, 4), "z_nash_re": round(float(z_nash_re), 2),
                            "r_beau": round(r_beau, 4), "z_beau": round(float(z_beau), 2),
                            "r_beau_re": round(r_beau_re, 4),
                            "r_bw": round(r_bw, 4), "z_bw": round(float(z_bw), 2),
                            "r_bw_re": round(r_bw_re, 4),
                            "pct_bluff": round(p_bluff, 1), "pct_b7m": round(p_b7, 1), "pct_b5m": round(p_b5, 1),
                        }
                        results["runs"].append(rec)
                        if space_name == "DECONF":
                            print(
                                f"  [{pname:27s}] Mil={auc_mil:.3f}({z_mil:+.1f}s) | Div={auc_div:.3f} | "
                                f"NashRE={auc_nash_re:.3f}({z_nash_re:+.1f}s) | Beau={r_beau:+.3f}({z_beau:+.1f}s) | "
                                f"B-W={r_bw:+.3f}({z_bw:+.1f}s, RE={r_bw_re:+.3f}) | "
                                f"Bluff={p_bluff:4.1f}% vs $7M={p_b7:4.1f}% $5M={p_b5:4.1f}%"
                            )

    out_p = os.path.expanduser("~/instinct-map/experiments/results/vision_blind_text_to_roofline.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
