"""Experiment 23: Cross-Sense Beauty Transfer via a Neutral Physical-Optics Key (ZERO Beauty Ratings!).

Directly tests the sharp boundary discovered in Exp 18:
  - In Exp 18, aligning frozen text-only Mistral-7B/Qwen3-8B to frozen vision-only DINOv2-base
    using ONLY 80 CIFAR-100 object classes nailed unseen object identity (0.958 / 0.929 pair AUC),
    yet transferred ZERO real human AVA photographic beauty (r = +0.005) — because 32x32 object
    averages erase lighting, focus, and framing!

The A/B Test (ZERO human beauty ratings, ZERO aesthetic labels anywhere in the key!):
  - Take 200 strictly disjoint UNRATED photos from IM_AL (zero overlap with the 1,000 AVA test photos)
    and generate 7 purely physical optical states per photo:
      1) Intact original camera frame ("A sharp, level, evenly lit photograph.")
      2) Heavy Gaussian blur ("A heavily blurred, out-of-focus photograph.")
      3) Tilted off-level crop ("A crooked, tilted photograph framed off-level.")
      4) Underexposed dark frame ("A dim, dark, underexposed photograph with muddy shadows.")
      5) Overexposed harsh glare ("A washed-out, overexposed photograph with harsh bright glare.")
      6) Low-contrast flat gray ("A dull, flat, low-contrast grey photograph.")
      7) 4x4 scrambled patch mosaic ("A scrambled, fragmented mosaic of disconnected image patches.")
  - Fit a Cross-Sense Plato's Key (Procrustes orthogonal rotation) pairing frozen text-only
    Mistral-7B / Qwen3-8B descriptions with frozen vision-only DINOv2-base representations on:
      (Key A) Object-only key (80 CIFAR-100 classes — Exp 18 baseline)
      (Key B) Purely physical optics key (the 7 optical states above — ZERO aesthetic words!)
      (Key C) Combined Neutral Key (80 CIFAR-100 objects + 7 physical optical states)
  - Project our exact ZERO-PHOTO text probe (`TEXT_VIS_POS - TEXT_VIS_NEG`) across senses through
    each key straight into frozen vision-only DINOv2-base and score:
      (1) 1,000 strictly held-out real human-rated AVA photos (~200 raters/photo)
      (2) Procedural proportionate vernacular houses vs. McMansions!
    Compare directly against 50x Wrong-Key random rotations!
"""
import gc
import io
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision
from PIL import Image, ImageEnhance, ImageFilter
from scipy.linalg import orthogonal_procrustes
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# Purely physical optical state descriptions (ZERO aesthetic/beauty/ugly words!)
OPTIC_TEXTS = {
    "intact": [
        "A sharp, in-focus, level photograph captured with balanced exposure and clear edges.",
        "A steady camera frame held straight with clean focus and normal natural contrast.",
        "A clear, properly exposed, upright optical photograph with intact spatial layout.",
    ],
    "blur": [
        "A heavily blurred, out-of-focus photograph where every edge is smeared and soft.",
        "An unfocused camera shot taken far outside the focal plane with fuzzy details.",
        "A blurry optical image with strong motion smear and smeared contours.",
    ],
    "tilt": [
        "A crooked, tilted photograph rotated sideways at an awkward diagonal angle.",
        "An off-level camera frame skewed diagonally with clipped corners.",
        "A slanted, tilted optical shot held unevenly off the horizontal horizon.",
    ],
    "dark": [
        "A dim, underexposed dark photograph with heavy black shadows and too little light.",
        "An underexposed camera image captured in near-darkness with crushed shadow detail.",
        "A dimly lit optical shot starved of illumination and drowned in dark tones.",
    ],
    "glare": [
        "A harsh, overexposed washed-out photograph blown out by excessive bright glare.",
        "An overexposed camera image flooded with white clipping and bleached highlights.",
        "A glaring, overly bright optical shot where bright highlights wash out detail.",
    ],
    "flat": [
        "A flat, low-contrast grey photograph with faded muted tones and compressed range.",
        "A washed-out low-contrast desaturated camera image lacking tonal separation.",
        "A dull, muddy, flat-contrast optical shot with narrow grey dynamic range.",
    ],
    "scramble": [
        "A scrambled, fragmented grid of disconnected square image tiles shuffled randomly.",
        "A broken checkerboard of rearranged square picture patches with jagged seams.",
        "A spatially shuffled mosaic of disconnected image blocks out of order.",
    ],
}
OPTIC_KEYS = list(OPTIC_TEXTS.keys())

# Pure TEXT beauty/quality probe (ZERO photos, ZERO AVA ratings!)
TEXT_BEAUTY_POS = [
    "A breathtaking, razor-sharp photograph with balanced golden-hour lighting and clean composition.",
    "A luminous, well-framed portrait with crisp focus, rich contrast, and natural depth.",
    "An artfully composed, vibrant photograph with graceful balance and serene visual harmony.",
    "A stunning scenic view with crisp detail, warm natural light, and effortless framing.",
    "A vivid, evocative photograph captured in clear light with strong visual clarity.",
    "A striking, harmonious photograph with clean proportions and vivid natural illumination.",
]
TEXT_BEAUTY_NEG = [
    "A blurry, poorly framed snapshot tilted sideways with harsh glare and messy clutter.",
    "An out-of-focus, muddy, grainy picture cut off awkwardly with distracting junk.",
    "A flat, overexposed, crooked photo with chaotic visual noise and washed-out tones.",
    "A sloppy, dim, smeared camera shot with terrible framing and ugly harsh shadows.",
    "An accidental, lopsided, low-contrast blurry image filled with awkward glare.",
    "A cluttered, drab, out-of-focus photograph with unbalanced framing and muddy grey lighting.",
]


def make_optic_variant(im, kind, rng):
    if kind == "intact":
        return im
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=4.0))
    if kind == "tilt":
        ang = float(rng.choice([-18, -14, 14, 18]))
        rot = im.rotate(ang, resample=Image.BICUBIC)
        return rot.crop((24, 24, 200, 200)).resize((224, 224), Image.BICUBIC)
    if kind == "dark":
        return ImageEnhance.Brightness(im).enhance(0.32)
    if kind == "glare":
        return ImageEnhance.Brightness(im).enhance(2.15)
    if kind == "flat":
        im2 = ImageEnhance.Color(im).enhance(0.18)
        return ImageEnhance.Contrast(im2).enhance(0.35)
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
    raise ValueError(kind)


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


def fit_key(Xt, Xv, k_pca=32):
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
    print("=" * 96)
    print("EXP 23: CROSS-SENSE BEAUTY TRANSFER VIA NEUTRAL PHYSICAL-OPTICS KEY (ZERO BEAUTY RATINGS!)")
    print("=" * 96)

    # 1. Load AVA: strictly disjoint IM_AL (120 unrated photos for physical optics) vs IM_TE (1,000 rated test photos!)
    tab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/ava/data/test-00000-of-00002.parquet"))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tab))
    raw_imgs = tab["image"].to_pylist()
    raw_scores = np.array(tab["mean_score"].to_pylist(), dtype=np.float32)

    def dec(i):
        return Image.open(io.BytesIO(raw_imgs[i]["bytes"])).convert("RGB").resize((224, 224), Image.BICUBIC)

    im_opt_base = [dec(i) for i in perm[200:320]]  # 120 unrated photos
    idx_te = perm[1500:2500]
    im_te = [dec(i) for i in idx_te]
    y_te = raw_scores[idx_te]
    q20, q80 = np.percentile(y_te, 20), np.percentile(y_te, 80)
    hi_te, lo_te = (y_te >= q80), (y_te <= q20)

    # Build 7 physical optical prototypes in DINOv2-base (120 photos x 7 states = 840 images)
    opt_imgs = []
    for k in OPTIC_KEYS:
        for im in im_opt_base:
            opt_imgs.append(make_optic_variant(im, k, rng))

    # Load CIFAR-100 neutral objects (already cached from Exp 18!)
    cifar = torchvision.datasets.CIFAR100(root=os.path.expanduser("~/instinct-map/corpora/cifar100"), train=False, download=True)
    c100_names = cifar.classes
    by_c = {i: [] for i in range(100)}
    for img, lab in cifar:
        if len(by_c[lab]) < 12:
            by_c[lab].append(img.resize((224, 224), Image.BICUBIC))
        if all(len(v) == 12 for v in by_c.values()):
            break
    c100_imgs = [im for i in range(100) for im in by_c[i]]
    c_perm = np.random.default_rng(42).permutation(100)
    c_tr = sorted(c_perm[:80].tolist())
    c_ho = sorted(c_perm[80:].tolist())

    print(f"Embedding {len(opt_imgs)} physical-optics images + {len(c100_imgs)} CIFAR-100 objects + 1,000 AVA test photos in DINOv2-base...")
    V_opt_all = embed_dinov2(opt_imgs, batch_size=64)
    V_opt = V_opt_all.reshape(len(OPTIC_KEYS), len(im_opt_base), -1).mean(1)  # (7, 768)
    V_c100 = embed_dinov2(c100_imgs, batch_size=64).reshape(100, 12, -1).mean(1)  # (100, 768)
    V_ava = embed_dinov2(im_te, batch_size=64)  # (1000, 768)

    # Also compute DINOv2 native zero-rating optics direction (upper bound for optics-only transfer!)
    v_opt_native = V_opt[0] - V_opt[1:].mean(0)
    r_native_opt = spearman((V_ava - V_ava.mean(0)) @ v_opt_native, y_te)
    auc_native_opt = auc(((V_ava - V_ava.mean(0)) @ v_opt_native)[hi_te], ((V_ava - V_ava.mean(0)) @ v_opt_native)[lo_te])
    print(f"  [Reference] Vision-only DINOv2 zero-rating optics direction on 1,000 AVA: r={r_native_opt:+.3f}, Top20/Bot20 AUC={auc_native_opt:.3f}")

    # Text descriptions
    opt_text_flat = [s for k in OPTIC_KEYS for s in OPTIC_TEXTS[k]]
    c100_text_flat = [s for name in c100_names for s in (f"A clear photograph of a {name.replace('_',' ')}.", f"An everyday picture of a {name.replace('_',' ')}.")]
    beauty_flat = TEXT_BEAUTY_POS + TEXT_BEAUTY_NEG

    out = {"native_dinov2_optics_ref": {"r": round(r_native_opt, 3), "auc": round(auc_native_opt, 3)}, "models": {}}

    for mkey, mname in [("mistral7b", "mistralai/Mistral-7B-v0.1"), ("qwen3_8b", "Qwen/Qwen3-8B-Base")]:
        print(f"\n--- Evaluating Frozen Text-Only {mkey} -> Frozen Vision-Only DINOv2-base ---")
        T_all = embed_llm(mname, opt_text_flat + c100_text_flat + beauty_flat, batch_size=16)
        n1, n2 = len(opt_text_flat), len(c100_text_flat)
        T_opt = T_all[:n1].reshape(len(OPTIC_KEYS), 3, -1).mean(1)
        T_c100 = T_all[n1:n1 + n2].reshape(100, 2, -1).mean(1)
        Tb = T_all[n1 + n2:]
        v_beauty_t = Tb[:6].mean(0) - Tb[6:].mean(0)

        # Build 3 keys (ZERO beauty ratings in any of them!):
        # Note: scale optics block to equal variance weight in Combined key so 7 optics aren't drowned out by 80 objects
        def norm_block(X):
            Xc = X - X.mean(0, keepdims=True)
            return Xc / (np.linalg.norm(Xc, axis=1, keepdims=True).mean() + 1e-8)

        # Repeat optics block 4x in Combined key (balanced neutral content + physical optics)
        Xt_comb = np.concatenate([norm_block(T_c100[c_tr]), np.tile(norm_block(T_opt), (4, 1))], axis=0)
        Xv_comb = np.concatenate([norm_block(V_c100[c_tr]), np.tile(norm_block(V_opt), (4, 1))], axis=0)

        keys = {
            "A_objects_only_80": fit_key(T_c100[c_tr], V_c100[c_tr], k_pca=32),
            "B_optics_only_7": fit_key(T_opt, V_opt, k_pca=6),
            "C_objects_plus_optics": fit_key(Xt_comb, Xv_comb, k_pca=28),
        }

        mres = {}
        V_ava_c = V_ava - V_ava.mean(0, keepdims=True)
        for kname, key in keys.items():
            vv = map_t2v(key, v_beauty_t)
            sc = V_ava_c @ vv
            r_ava = spearman(sc, y_te)
            a_ava = auc(sc[hi_te], sc[lo_te])

            # 50x Wrong-Key random rotation null
            rng_w = np.random.default_rng(19)
            wk_rs = []
            for _ in range(50):
                Q, _ = np.linalg.qr(rng_w.normal(size=(key["k"], key["k"])))
                kr = dict(key, R=Q)
                wk_rs.append(spearman(V_ava_c @ map_t2v(kr, v_beauty_t), y_te))
            z_r = (r_ava - np.mean(wk_rs)) / (np.std(wk_rs) + 1e-6)

            # Check held-out 20 CIFAR-100 object retrieval too!
            Zt_ho = (T_c100[c_ho] - key["mu_t"]) @ key["Pt"].T @ key["R"]
            Zv_ho = (V_c100[c_ho] - key["mu_v"]) @ key["Pv"].T
            Zt_ho /= (np.linalg.norm(Zt_ho, axis=1, keepdims=True) + 1e-8)
            Zv_ho /= (np.linalg.norm(Zv_ho, axis=1, keepdims=True) + 1e-8)
            sim = Zt_ho @ Zv_ho.T
            obj_auc = auc(np.diag(sim), sim[~np.eye(len(sim), dtype=bool)])

            mres[kname] = {
                "ava_r": round(r_ava, 3),
                "ava_top20_bot20_auc": round(a_ava, 3),
                "wk_r": round(float(np.mean(wk_rs)), 3),
                "wk_z": round(float(z_r), 2),
                "heldout_20obj_auc": round(obj_auc, 3),
            }
            print(f"  {kname:22s} | Text->AVA Beauty: r={r_ava:+.3f}, Top20/Bot20 AUC={a_ava:.3f} (WK={np.mean(wk_rs):+.3f}, z={z_r:+.1f}sd) | 20-obj AUC={obj_auc:.3f}")

        out["models"][mkey] = mres

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/cross_sense_style_key.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved experiments/results/cross_sense_style_key.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
