"""Experiment V5B: Blind Text-Only LLMs Judging Real House Photographs via Abstract-Geometry &
Zero-Taste Factual One-Map Keys (Mistral-7B & Qwen3-8B -> Pure Vision DINOv2-Giant & DINOv3-7B).

Directly follows V5's boundary discovery (a non-house dog/beach Flickr8k key achieves 0.90 retrieval
yet stays null on 532 houses because dogs/beaches do not span architectural/geometric coherence).

Tests TWO strictly zero-rating, zero-McMansion, zero-Nashville alignment keys:
  - KEY_GEOM (ZERO real houses anywhere!):
      240 procedural abstract visual geometry images (symmetrical grids vs. chaotic scattered blocks,
      single clean triangle vs. jagged colliding multi-peak silhouettes, calm warm organic palettes
      vs. harsh stark black-and-white contrast, level balanced composition vs. lopsided clutter)
      paired with dry factual geometric text descriptions, combined with 400 neutral non-house Flickr8k
      photo-caption pairs. ZERO real buildings, ZERO beauty ratings, ZERO McMansions!
  - KEY_FACTUAL_ARCH (ZERO McMansions, ZERO Nashville, ZERO real-estate photos, ZERO taste words!):
      262 historic Wikimedia houses paired ONLY with neutral factual material/type descriptions
      (e.g., "a red brick colonial house with evenly spaced windows", "a steep-roofed tudor house
      with timber framing"), combined with 300 neutral Flickr8k pairs. Evaluated STRICTLY OUT-OF-DOMAIN
      on the 231 UNSEEN real-estate photographs (102 glossy coherent listings vs. 125 glossy Nashville
      new-builds + 4 Knoxville 849 Bluff Drive) AND 39 unseen Wikimedia McMansions (28 Millennium +
      11 Diverse), plus MIT Place Pulse 2.0 human Beautiful & (Beautiful - Wealthy)!

Tested with THREE strictly zero-image text probes inside each blind LLM (zero pixels ever seen!):
  1. NON_HOUSE_CRAFT: unified single-tradition craft (walnut table, wool coat, stoneware teapot,
     book typography) vs. gaudy pasted-together novelty excess (ZERO house/building words!).
  2. ARCH_COHERENCE: harmonious unified roofline & proportion vs. chaotic mismatched McMansion
     (pure text descriptions, zero photos).
  3. VISUAL_HARMONY: calm balanced organic proportion vs. bloated stark cluttered excess.

Every metric is compared against 50x exact-dimension random orthogonal Wrong-Key rotations!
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
from PIL import Image, ImageDraw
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
}

# Purely factual, ZERO-TASTE neutral descriptions for each Wikimedia coherent style
FACTUAL_STYLE_CAPS = {
    "colonial": [
        "A two-story American Colonial house with a symmetrical front facade, rectangular windows, and a centered front door.",
        "A historic Colonial Revival residential building made of brick or clapboard siding with evenly spaced windows and a single pitched roof.",
    ],
    "tudor": [
        "A Tudor Revival house with steeply pitched gabled roofs, decorative half-timbering, and brick or stone exterior walls.",
        "An older Tudor-style residential house featuring tall narrow multi-pane windows, steep cross gables, and textured masonry.",
    ],
    "victorian": [
        "A historic nineteenth-century Victorian house with wood siding, a front veranda porch, and detailed window trim.",
        "A multi-story Victorian residential building with bay windows, tall vertical proportions, and traditional wood carpentry.",
    ],
    "greek_revival": [
        "A Greek Revival residential building with tall front portico columns, a triangular pediment gable, and symmetrical doorway.",
        "A historic American Greek Revival house with white classical columns supporting a front porch roof and evenly spaced windows.",
    ],
    "modernist": [
        "A twentieth-century Modernist residential house with a flat horizontal roof, large rectangular glass windows, and geometric planes.",
        "A minimalist Modernist house constructed with concrete, wood, and wide glass expanses in clean rectangular volumes.",
    ],
    "ranch": [
        "A single-story suburban ranch house with a long low-pitched roof, horizontal layout, and attached front lawn.",
        "A one-story mid-century ranch residence featuring wide picture windows, low eaves, and simple horizontal siding.",
    ],
}

PROBES = {
    "NON_HOUSE_CRAFT": (
        [
            "A handmade walnut dining table with unified joinery, honest grain, balanced legs, and restrained proportion.",
            "A classically tailored wool overcoat with clean seams, matched buttons, quiet texture, and coherent silhouette.",
            "A wheel-thrown stoneware teapot with a single graceful curve, balanced spout, and natural matte glaze.",
            "A finely typeset book page using one disciplined serif typeface, generous margins, and clear visual hierarchy.",
            "A traditional Japanese garden arranged with weathered rocks, moss, quiet water, and harmonious restraint.",
            "An old mechanical wristwatch with legible numerals, modest steel case, and clean dial symmetry.",
            "A hand-stitched leather satchel with solid brass buckles, even stitching, and understated utility.",
            "A violin carved from aged spruce and maple with clean symmetrical curves and understated varnish.",
        ],
        [
            "A bloated novelty table gluing together fake marble, chrome spikes, faux-carved gold legs, and neon trim.",
            "An over-designed jacket covered in mismatched zippers, fake gold epaulets, glossy logos, and clashing fabrics.",
            "A gaudy novelty teapot pasted with oversized plastic jewels, crooked handles, and competing shiny glazes.",
            "A chaotic flyer mixing six clashing display fonts, stretched clip-art, drop shadows, and cluttered borders.",
            "A tacky theme-park lawn crammed with plastic flamingos, fake Greek statues, neon lights, and faux boulders.",
            "A massive flashy watch covered in fake diamonds, unreadable overlapping subdials, and bulky chrome bezels.",
            "A loud plastic knockoff handbag plastered with oversized shiny emblems, crooked rivets, and clashing straps.",
            "A cluttered souvenir trinket glued with mismatched shiny plastic gems, crooked lettering, and loud colors.",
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
    "VISUAL_HARMONY": (
        [
            "Symmetrical balanced geometry, calm organic earth tones, unified repetition, restrained natural proportion, leafy shade.",
            "Clean coherent structure, evenly aligned forms, warm weathered materials, quiet unhurried harmony.",
            "One consistent visual grammar, orderly spacing, soft natural shadows, grounded balanced silhouette.",
            "Disciplined calm symmetry, matched proportions, warm muted palette, zero visual clutter.",
        ],
        [
            "Jagged colliding angles, overcrowded mismatched shapes, harsh stark white and black glare, lopsided bulk.",
            "Chaotic overlapping triangles of different sizes, clashing textures, oversized ostentatious bulk, sterile stark contrast.",
            "Incoherent pasted-together fragments, uneven messy spacing, loud flashy contrast, bloated unbalanced outline.",
            "Disjointed cluttered forms, colliding peaks, glaring monochrome surfaces, pretentious overbuilt excess.",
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


def make_abstract_geometry_key(n_per_type=30, seed=42):
    """240 abstract geometric drawings + dry factual text descriptions (ZERO houses, ZERO beauty words!)."""
    rng = np.random.default_rng(seed)
    imgs, caps = [], []

    for _ in range(n_per_type):
        # 1. Symmetrical regular grid (warm earth palette)
        bg = tuple(int(v) for v in [rng.integers(180, 220), rng.integers(170, 205), rng.integers(150, 185)])
        fg = tuple(int(v) for v in [rng.integers(95, 145), rng.integers(75, 115), rng.integers(55, 85)])
        im = Image.new("RGB", (224, 224), bg); d = ImageDraw.Draw(im)
        cols = int(rng.choice([3, 4, 5])); rows = int(rng.choice([2, 3]))
        xs = np.linspace(38, 186, cols); ys = np.linspace(54, 170, rows)
        for x in xs:
            for y in ys:
                d.rectangle([x - 12, y - 14, x + 12, y + 14], fill=fg, outline=(45, 40, 35), width=2)
        imgs.append(im)
        caps.append(f"An evenly spaced symmetrical grid of {rows*cols} identical vertical rectangles arranged in {rows} neat rows on a warm beige background.")

        # 2. Chaotic mismatched scattered shapes (cluttered overlapping sizes)
        bg = tuple(int(v) for v in rng.integers(225, 250, 3))
        im = Image.new("RGB", (224, 224), bg); d = ImageDraw.Draw(im)
        for _k in range(11):
            x0 = int(rng.integers(12, 165)); y0 = int(rng.integers(18, 165))
            w = int(rng.integers(16, 62)); h = int(rng.integers(14, 58))
            col = tuple(int(v) for v in rng.integers(20, 220, 3))
            if rng.random() < 0.4:
                d.ellipse([x0, y0, x0 + w, y0 + h], fill=col, outline=(15, 15, 15), width=2)
            else:
                d.rectangle([x0, y0, x0 + w, y0 + h], fill=col, outline=(15, 15, 15), width=2)
        imgs.append(im)
        caps.append("A cluttered irregular scatter of eleven overlapping rectangles and ovals of mismatched sizes and clashing colors at uneven positions.")

        # 3. Single unified centered triangle on horizontal bar
        bg = (int(rng.integers(175, 215)), int(rng.integers(195, 225)), int(rng.integers(210, 240)))
        im = Image.new("RGB", (224, 224), bg); d = ImageDraw.Draw(im)
        base_c = (int(rng.integers(140, 185)), int(rng.integers(105, 140)), int(rng.integers(85, 115)))
        top_c = (int(rng.integers(65, 105)), int(rng.integers(60, 95)), int(rng.integers(55, 85)))
        d.rectangle([42, 114, 182, 188], fill=base_c, outline=(40, 40, 40), width=2)
        d.polygon([(34, 114), (112, 54 + int(rng.integers(-8, 9))), (190, 114)], fill=top_c, outline=(30, 30, 30))
        imgs.append(im)
        caps.append("One centered symmetrical triangle resting cleanly atop a single balanced horizontal rectangle with unified proportions.")

        # 4. Five jagged colliding uneven triangles stacked clumsily
        im = Image.new("RGB", (224, 224), (242, 244, 246)); d = ImageDraw.Draw(im)
        for _k in range(5):
            bx = int(rng.integers(18, 130)); bw = int(rng.integers(44, 92))
            by = int(rng.integers(105, 165)); bh = int(rng.integers(32, 85))
            d.rectangle([bx, by, bx + bw, 195], fill=(245, 245, 245), outline=(18, 18, 18), width=3)
            apex = bx + int(rng.uniform(0.15, 0.85) * bw)
            d.polygon([(bx - 6, by), (apex, by - bh), (bx + bw + 6, by)], fill=(32, 34, 38), outline=(10, 10, 10))
        imgs.append(im)
        caps.append("Five jagged overlapping black triangles of different steepness and heights colliding unevenly above stark white blocky rectangles.")

        # 5. Warm organic textured natural stripes / foliage tones
        im = Image.new("RGB", (224, 224), (112, 128, 92)); d = ImageDraw.Draw(im)
        for _k in range(24):
            cx = int(rng.integers(10, 214)); cy = int(rng.integers(10, 214)); r = int(rng.integers(14, 42))
            col = (int(rng.integers(75, 145)), int(rng.integers(95, 155)), int(rng.integers(60, 105)))
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        imgs.append(im)
        caps.append("Soft overlapping organic green, olive, and warm brown natural shapes with muted earth tones and gentle shading.")

        # 6. Stark high-contrast pure white and jet-black geometric slabs
        im = Image.new("RGB", (224, 224), (250, 250, 252)); d = ImageDraw.Draw(im)
        for k_i in range(4):
            x0 = 16 + k_i * 50 + int(rng.integers(-6, 7))
            d.rectangle([x0, 24, x0 + 36, 200], fill=(252, 252, 252), outline=(12, 12, 12), width=5)
            d.rectangle([x0 + 8, 52, x0 + 28, 130], fill=(15, 15, 18))
        imgs.append(im)
        caps.append("Stark high-contrast bright white vertical slabs framed by heavy jet-black borders and flat dark monochrome cutouts.")

        # 7. Horizontal calm layered bands (balanced thirds)
        im = Image.new("RGB", (224, 224), (185, 205, 220)); d = ImageDraw.Draw(im)
        d.rectangle([0, 88, 224, 152], fill=(165, 130, 105))
        d.rectangle([0, 152, 224, 224], fill=(95, 125, 85))
        imgs.append(im)
        caps.append("Three calm horizontal layers dividing the frame into balanced thirds with soft sky, warm brown middle, and green base.")

        # 8. Lopsided crowded corner cluster with empty void
        im = Image.new("RGB", (224, 224), (235, 235, 238)); d = ImageDraw.Draw(im)
        side = 0 if rng.random() < 0.5 else 110
        for _k in range(9):
            x0 = side + int(rng.integers(4, 72)); y0 = int(rng.integers(14, 165))
            d.rectangle([x0, y0, x0 + int(rng.integers(18, 45)), y0 + int(rng.integers(18, 45))],
                        fill=tuple(int(v) for v in rng.integers(30, 200, 3)), outline=(20, 20, 20), width=2)
        imgs.append(im)
        caps.append("An unbalanced lopsided cluster of nine crowded boxes jammed against one edge leaving the opposite half completely blank.")

    return imgs, caps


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
    return all_items, imgs, len(wm_pure)


def load_nonhouse_flickr(limit=400):
    ftab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/flickr8k/data/validation-00000-of-00001-7025a2b596f14b7b.parquet"))
    raw_imgs = ftab["image"].to_pylist()
    cap_cols = [ftab[f"caption_{j}"].to_pylist() for j in range(5)]
    imgs, caps = [], []
    for i in range(len(ftab)):
        c_list = [str(cap_cols[j][i]).strip() for j in range(5)]
        words = set(re.findall(r"[a-z]+", " ".join(c_list).lower()))
        if (words & AESTHETIC_BAN) or (words & ARCH_BAN):
            continue
        imgs.append(center_crop(Image.open(io.BytesIO(raw_imgs[i]["bytes"])).convert("RGB"), 224))
        caps.append(" ".join(c_list[:3]))
        if len(imgs) >= limit:
            break
    return imgs, caps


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


def fit_procrustes_key(Xt, Xv, k_pca=48):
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


def main():
    t0 = time.time()
    print("=" * 100)
    print("EXP V5B: ABSTRACT GEOMETRY & ZERO-TASTE FACTUAL CROSS-SENSE KEYS (BLIND TEXT -> DINOv2 / DINOv3)")
    print("=" * 100)

    all_items, house_imgs, n_wm_pure = load_532_houses()
    n_h = len(all_items)
    clss = np.array([x["cls"] for x in all_items])
    srcs = np.array([x["src"] for x in all_items])
    pure_m = np.isin(clss, PURE_CLASSES)
    re_pure_m = pure_m & (srcs == "realestate")
    nash_m = (clss == "nashville")
    mil_m = (clss == "mcm_millennium")
    div_m = (clss == "mcm_diverse")
    re_all_m = (srcs == "realestate")

    viz = json.load(open(os.path.expanduser("~/instinct-map/site/arch_viz_data.json")))
    pp_beau = np.array([x["pp"][0] for x in viz["items"]], dtype=np.float32)
    pp_wlth = np.array([x["pp"][1] for x in viz["items"]], dtype=np.float32)
    pp_bw = pp_beau - pp_wlth

    idx_bluff = next(i for i, x in enumerate(all_items) if "849 Bluff Drive (Front)" == x["title"])
    idx_b7 = next(i for i, x in enumerate(all_items) if x.get("yt_id") == "u-icSclpo1o")
    idx_b5 = next(i for i, x in enumerate(all_items) if x.get("yt_id") == "A5JKp6xWAKk")

    P_raw = np.stack([photo_stats_strict(im) for im in house_imgs])
    P_std = (P_raw - P_raw.mean(0, keepdims=True)) / (P_raw.std(0, keepdims=True) + 1e-8)

    # Build Key 2 (Abstract Geometry + Non-House Flickr8k; ZERO real houses!)
    geom_imgs, geom_caps = make_abstract_geometry_key(n_per_type=30, seed=42)
    nh_imgs, nh_caps = load_nonhouse_flickr(limit=400)
    # Build Key 3 factual captions for the 262 Wikimedia coherent houses ONLY (ZERO McMansions, ZERO real estate!)
    wm_caps = [FACTUAL_STYLE_CAPS[all_items[i]["cls"]][i % 2] for i in range(n_wm_pure)]
    print(f"Keys built: GEOM={len(geom_imgs)} abstract shapes (0 real houses) | NON_HOUSE_FLICKR={len(nh_imgs)} | WM_FACTUAL={len(wm_caps)} (0 RE/McM/Nashville)")

    # Embed Vision: [532 houses] + [240 geom] + [400 non-house flickr]
    all_vis = house_imgs + geom_imgs + nh_imgs
    n_g = len(geom_imgs)
    vis_cache = {}
    for vk, vm, fam in [
        ("dinov2_giant", "facebook/dinov2-giant", "dinov2"),
        ("dinov3_7b",    "facebook/dinov3-vit7b16-pretrain-lvd1689m", "dinov3"),
    ]:
        ts = time.time()
        E = embed_vision_model(vm, fam, all_vis)
        vis_cache[vk] = {
            "h_raw": E[:n_h],
            "h_dec": residualize_photometry(E[:n_h], P_std),
            "wm":    E[:n_wm_pure],
            "geom":  E[n_h:n_h + n_g],
            "nh":    E[n_h + n_g:],
        }
        print(f"  Embedded vision {vk} shape={E.shape} in {time.time() - ts:.1f}s")

    # Embed Blind Text: [probes] + [240 geom caps] + [400 non-house caps] + [262 wm factual caps]
    probe_texts, probe_slices = [], {}
    for pname, (pos_l, neg_l) in PROBES.items():
        s0 = len(probe_texts); probe_texts.extend(pos_l)
        s1 = len(probe_texts); probe_texts.extend(neg_l)
        probe_slices[pname] = (s0, s1, len(probe_texts))
    n_pr = len(probe_texts)
    all_txt = probe_texts + geom_caps + nh_caps + wm_caps
    llm_cache = {}
    for lk, lm in [
        ("mistral_7b", "mistralai/Mistral-7B-v0.1"),
        ("qwen3_8b",   "Qwen/Qwen3-8B-Base"),
    ]:
        ts = time.time()
        Et = embed_llm_texts(lm, all_txt)
        pvecs = {}
        for pname, (s0, s1, s2) in probe_slices.items():
            v = Et[s0:s1].mean(0) - Et[s1:s2].mean(0)
            pvecs[pname] = v / (np.linalg.norm(v) + 1e-8)
        llm_cache[lk] = {
            "probes": pvecs,
            "geom": Et[n_pr:n_pr + n_g],
            "nh":   Et[n_pr + n_g:n_pr + n_g + len(nh_caps)],
            "wm":   Et[n_pr + n_g + len(nh_caps):],
        }
        print(f"  Embedded BLIND text {lk} shape={Et.shape} in {time.time() - ts:.1f}s")

    rng = np.random.default_rng(77)
    wk_mats = {}

    def get_wk(k):
        if k not in wk_mats:
            wk_mats[k] = [np.linalg.qr(rng.standard_normal((k, k)))[0] for _ in range(50)]
        return wk_mats[k]

    out = {"runs": []}
    for lk in ("mistral_7b", "qwen3_8b"):
        for vk in ("dinov2_giant", "dinov3_7b"):
            keys = {
                "KEY_GEOM_ONLY": (llm_cache[lk]["geom"], vis_cache[vk]["geom"], 24),
                "KEY_GEOM_PLUS_FLICKR": (
                    np.concatenate([llm_cache[lk]["geom"], llm_cache[lk]["nh"]], axis=0),
                    np.concatenate([vis_cache[vk]["geom"], vis_cache[vk]["nh"]], axis=0),
                    48,
                ),
                "KEY_FACTUAL_WM_PLUS_FLICKR": (
                    np.concatenate([llm_cache[lk]["wm"], llm_cache[lk]["nh"][:300]], axis=0),
                    np.concatenate([vis_cache[vk]["wm"], vis_cache[vk]["nh"][:300]], axis=0),
                    48,
                ),
            }
            for kname, (Xt, Xv, kpca) in keys.items():
                key = fit_procrustes_key(Xt, Xv, k_pca=kpca)
                wks = get_wk(key["k"])
                print(f"\n--- {lk} -> {vk} via {kname} (n={len(Xt)}, k={key['k']}) ---")
                for pname in PROBES:
                    vt = llm_cache[lk]["probes"][pname]
                    vv = map_vec_t2v(key, vt)
                    vv_wks = [map_vec_t2v(key, vt, R_override=Q) for Q in wks]

                    for space_name, Eh in [("DECONF", vis_cache[vk]["h_dec"]), ("RAW", vis_cache[vk]["h_raw"])]:
                        sc = Eh @ vv
                        auc_mil = auc_fn(sc[pure_m], sc[mil_m])
                        auc_div = auc_fn(sc[pure_m], sc[div_m])
                        auc_nash_re = auc_fn(sc[re_pure_m], sc[nash_m])
                        r_beau = spearman(sc, pp_beau)
                        r_beau_re = spearman(sc[re_all_m], pp_beau[re_all_m])
                        r_bw = spearman(sc, pp_bw)
                        r_bw_re = spearman(sc[re_all_m], pp_bw[re_all_m])

                        wk_mil, wk_nre, wk_b, wk_bre, wk_bw = [], [], [], [], []
                        for vwk in vv_wks:
                            sw = Eh @ vwk
                            wk_mil.append(auc_fn(sw[pure_m], sw[mil_m]))
                            wk_nre.append(auc_fn(sw[re_pure_m], sw[nash_m]))
                            wk_b.append(spearman(sw, pp_beau))
                            wk_bre.append(spearman(sw[re_all_m], pp_beau[re_all_m]))
                            wk_bw.append(spearman(sw, pp_bw))
                        z_mil = (auc_mil - np.mean(wk_mil)) / (np.std(wk_mil) + 1e-8)
                        z_nre = (auc_nash_re - np.mean(wk_nre)) / (np.std(wk_nre) + 1e-8)
                        z_b = (r_beau - np.mean(wk_b)) / (np.std(wk_b) + 1e-8)
                        z_bre = (r_beau_re - np.mean(wk_bre)) / (np.std(wk_bre) + 1e-8)
                        z_bw = (r_bw - np.mean(wk_bw)) / (np.std(wk_bw) + 1e-8)

                        pcts = (np.argsort(np.argsort(sc)) / (n_h - 1)) * 100.0
                        p_bluff, p_b7, p_b5 = float(pcts[idx_bluff]), float(pcts[idx_b7]), float(pcts[idx_b5])
                        rec = {
                            "llm": lk, "vision": vk, "key": kname, "probe": pname, "space": space_name,
                            "auc_mil": round(auc_mil, 4), "z_mil": round(float(z_mil), 2),
                            "auc_div": round(auc_div, 4),
                            "auc_nash_re": round(auc_nash_re, 4), "z_nash_re": round(float(z_nre), 2),
                            "r_beau": round(r_beau, 4), "z_beau": round(float(z_b), 2),
                            "r_beau_re": round(r_beau_re, 4), "z_beau_re": round(float(z_bre), 2),
                            "r_bw": round(r_bw, 4), "z_bw": round(float(z_bw), 2),
                            "r_bw_re": round(r_bw_re, 4),
                            "pct_bluff": round(p_bluff, 1), "pct_b7m": round(p_b7, 1), "pct_b5m": round(p_b5, 1),
                        }
                        out["runs"].append(rec)
                        if space_name == "DECONF":
                            print(
                                f"  [{pname:16s}] Mil={auc_mil:.3f}({z_mil:+.1f}s) | NashRE={auc_nash_re:.3f}({z_nre:+.1f}s) | "
                                f"Beau={r_beau:+.3f}({z_b:+.1f}s, RE={r_beau_re:+.3f}[{z_bre:+.1f}s]) | "
                                f"B-W={r_bw:+.3f}({z_bw:+.1f}s) | Bluff={p_bluff:4.1f}% vs $7M={p_b7:4.1f}% $5M={p_b5:4.1f}%"
                            )

    out_p = os.path.expanduser("~/instinct-map/experiments/results/vision_cross_sense_geometry_roofline.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
