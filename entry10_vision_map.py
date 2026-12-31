"""Instinct-Map Entry 10: Third Modality (Vision) — Visual Coherence Self-Location, "Roofline Overfit"
(Architectural Honesty vs. McMansion Chaos), Khosla Privileged Axes, & Cross-Family Vision Plato's Key!

Tests whether the EXACT same Instincts-Over-One-Map architecture discovered in Hearing (melody-hash) and
Language (humor-hash / instinct-map) holds inside frozen VISION models — including a 100% PURE SELF-SUPERVISED
vision map with ZERO text supervision (`facebook/dinov2-base`), two independent CLIP vision encoders
(`CLIP-ViT-B/32` LAION-2B and `CLIP-ViT-L/14` OpenAI), and an UNTRAINED random-weight ViT (`naive`)!

Three pre-registered tests (ZERO aesthetic ratings, ZERO architectural labels for wiring!):
  (10A) ZERO-ARCHITECTURE VISUAL COHERENCE (`VIS_COH`) -> ZERO-SHOT "ROOFLINE OVERFIT" TRANSFER:
        Wire a 64-bit (+/-1) MLP Visual Coherence circuit strictly on INTACT vs. PATCH-SHUFFLED abstract
        geometric/landscape compositions (exact same pixel histogram & color statistics, ZERO houses/buildings!).
        Test ZERO-SHOT whether that pure Visual Coherence circuit separates:
          - Honest Vernacular Architecture (proportionate gabled roofs, aligned windows, coherent structural rhythm)
            vs. Chaotic McMansion Rooflines (clashing multi-pitch nubs, mismatched windows, pasted fake gables)!
          - Coherent Balanced Symmetry vs. Fractured Structural Chaos!
  (10B) KHOSLA PRIVILEGED AXES IN FROZEN VISION MLP NEURONS:
        Compare top-64 (+/-1) MLP neurons in the NATURAL post-GELU MLP basis vs. a RANDOM ORTHOGONAL ROTATION
        of the exact same layer on DINOv2-base, CLIP-ViT-B/32, CLIP-ViT-L/14, and Untrained ViT!
  (10C) CROSS-FAMILY VISION PLATO'S KEY (DINOv2-base <-> CLIP-ViT-B/32 <-> CLIP-ViT-L/14):
        Cut an orthogonal Procrustes rotation strictly on 240 UNLABELED NEUTRAL VISUAL SCENES (zero buildings!)
        and carry the frozen Visual Coherence & Roofline Honesty instincts across completely unrelated vision
        families (including pure-vision DINOv2 <-> vision-language CLIP!), vs. 50x Wrong-Key & Untrained!

Fixed marks BEFORE running:
  (a) Pure zero-architecture VIS_COH (64b MLP) transfers ZERO-SHOT to Honest Architecture > McMansion Chaos
      at AUC >= 0.70 in trained vision maps while Untrained ViT sits near chance (<= 0.58).
  (b) Cross-family Vision Plato's Key (DINOv2 <-> CLIP) retains >= 75% of native Roofline & Coherence AUC
      vs. 50x Wrong-Key (~0.50) and Untrained.
"""
import os, gc, time, math
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModel, AutoImageProcessor, CLIPVisionModel

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# PROCEDURAL 224x224 VISUAL BENCHMARKS (ZERO TEXT, PIXEL-STATS MATCHED!)
# ==============================================================================
def gen_abstract_scene(rng):
    """Structured multi-scale abstract natural/geometric composition (ZERO buildings!)."""
    img = Image.new("RGB", (224, 224))
    draw = ImageDraw.Draw(img)
    # Smooth sky-to-ground gradient
    c_top = rng.integers(40, 220, 3)
    c_bot = rng.integers(40, 220, 3)
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    t = np.linspace(0, 1, 224)[:, None, None]
    arr[:] = (c_top * (1 - t) + c_bot * t).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # Smooth organic horizon/hill wave
    hy = int(rng.integers(90, 160))
    amp = float(rng.uniform(10, 35))
    freq = float(rng.uniform(0.015, 0.04))
    phase = float(rng.uniform(0, 6.28))
    hc = tuple(int(v) for v in rng.integers(30, 180, 3))
    pts = [(x, int(hy + amp * math.sin(freq * x + phase))) for x in range(0, 225, 4)]
    draw.polygon(pts + [(224, 224), (0, 224)], fill=hc)
    # Coherent repeated geometric motif (sun/orbs/arcs/stripes)
    n_obj = int(rng.integers(2, 6))
    for _ in range(n_obj):
        col = tuple(int(v) for v in rng.integers(40, 240, 3))
        x0, y0 = int(rng.integers(20, 180)), int(rng.integers(20, 180))
        r = int(rng.integers(14, 42))
        if rng.random() < 0.5:
            draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=col)
        else:
            draw.rectangle([x0 - r, y0 - r // 2, x0 + r, y0 + r // 2], fill=col)
    return img

def patch_shuffle(img, rng, grid=4):
    """Exact patch shuffle (4x4 = 16 patches): identical pixel histogram & local texture, broken global coherence!"""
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

def gen_house(rng, honest=True):
    """Render Honest Vernacular Architecture vs. McMansion Roofline Chaos (matched palette, sky, scale!)."""
    # Shared sky & ground backdrop so background NEVER confounds the test!
    sky = tuple(int(v) for v in [rng.integers(150, 210), rng.integers(185, 225), rng.integers(220, 250)])
    gnd = tuple(int(v) for v in [rng.integers(85, 130), rng.integers(120, 165), rng.integers(75, 115)])
    wall = tuple(int(v) for v in rng.integers(175, 235, 3))
    roof = tuple(int(v) for v in rng.integers(55, 115, 3))
    trim = tuple(int(v) for v in rng.integers(225, 250, 3))
    win_c = tuple(int(v) for v in [rng.integers(35, 70), rng.integers(55, 95), rng.integers(85, 130)])
    door_c = tuple(int(v) for v in [rng.integers(90, 140), rng.integers(50, 85), rng.integers(35, 65)])

    img = Image.new("RGB", (224, 224), sky)
    draw = ImageDraw.Draw(img)
    gy = 178
    draw.rectangle([0, gy, 224, 224], fill=gnd)

    if honest:
        # Clean proportionate vernacular house: unified footprint, single coherent roof pitch,
        # symmetrically aligned identical windows, centered entry with matched lintels.
        w = int(rng.integers(116, 148))
        h = int(rng.integers(64, 82))
        x0 = (224 - w) // 2 + int(rng.integers(-6, 7))
        x1 = x0 + w
        y0 = gy - h
        draw.rectangle([x0, y0, x1, gy], fill=wall, outline=(60, 60, 60), width=2)
        # Single honest gabled roof with clean overhang
        rh = int(w * rng.uniform(0.28, 0.38))
        draw.polygon([(x0 - 8, y0), ((x0 + x1) // 2, y0 - rh), (x1 + 8, y0)], fill=roof, outline=(40, 40, 40))
        # Aligned regular window grid (2 stories x 3 or 5 bays, exact matching size & height!)
        n_bays = int(rng.choice([3, 5]))
        ww = max(12, min(18, w // (n_bays * 2)))
        wh = int(h * 0.24)
        xs = np.linspace(x0 + ww, x1 - ww, n_bays).astype(int)
        for row_y in [y0 + int(h * 0.16), y0 + int(h * 0.56)]:
            for bi, cx in enumerate(xs):
                if row_y > y0 + h * 0.4 and bi == n_bays // 2:
                    # Centered front door
                    dw, dh = ww + 4, int(h * 0.40)
                    draw.rectangle([cx - dw // 2, gy - dh, cx + dw // 2, gy], fill=door_c, outline=trim, width=2)
                else:
                    draw.rectangle([cx - ww // 2, row_y, cx + ww // 2, row_y + wh], fill=win_c, outline=trim, width=2)
                    draw.line([(cx, row_y), (cx, row_y + wh)], fill=trim, width=1)
                    draw.line([(cx - ww // 2, row_y + wh // 2), (cx + ww // 2, row_y + wh // 2)], fill=trim, width=1)
    else:
        # McMansion Roofline Overfit: clashing overlapping massing blocks, 4-5 conflicting roof pitches & nubs,
        # mismatched window shapes (round/tall/tiny/wide at random heights!), pasted fake turret/columns!
        n_blocks = int(rng.integers(3, 5))
        blocks = []
        for bi in range(n_blocks):
            bw = int(rng.integers(38, 86))
            bh = int(rng.integers(45, 92))
            bx = int(rng.integers(24, 200 - bw))
            blocks.append((bx, gy - bh, bx + bw, gy, bw, bh))
        for bx0, by0, bx1, by1, bw, bh in blocks:
            w2 = tuple(int(np.clip(c + rng.integers(-22, 23), 120, 245)) for c in wall)
            draw.rectangle([bx0, by0, bx1, by1], fill=w2, outline=(60, 60, 60), width=2)
            # Clashing roof styles: steep pointy nub, flat/shed, asymmetric peak, nested gable-on-gable!
            r_style = int(rng.integers(0, 4))
            rh = int(bw * rng.uniform(0.18, 0.85))
            r2 = tuple(int(np.clip(c + rng.integers(-18, 19), 30, 140)) for c in roof)
            if r_style == 0:
                px = int(bx0 + bw * rng.uniform(0.2, 0.8))
                draw.polygon([(bx0 - 4, by0), (px, by0 - rh), (bx1 + 4, by0)], fill=r2, outline=(35, 35, 35))
            elif r_style == 1:
                draw.polygon([(bx0 - 3, by0), (bx0 + bw // 4, by0 - rh), (bx1 - bw // 6, by0 - rh // 2), (bx1 + 3, by0)], fill=r2, outline=(35, 35, 35))
            elif r_style == 2:
                # Nested double-nub gable
                draw.polygon([(bx0 - 4, by0), ((bx0 + bx1) // 2, by0 - rh), (bx1 + 4, by0)], fill=r2, outline=(35, 35, 35))
                draw.polygon([(bx0 + 8, by0 + 10), ((bx0 + bx1) // 2 + 5, by0 - rh // 2), (bx1 - 6, by0 + 10)], fill=r2, outline=trim)
            else:
                draw.polygon([(bx0, by0), (bx1, by0 - rh // 2), (bx1, by0)], fill=r2, outline=(35, 35, 35))
        # Mismatched random windows scattered across blocks (different sizes, heights, arches/circles!)
        for _ in range(int(rng.integers(7, 12))):
            bx0, by0, bx1, by1, bw, bh = blocks[int(rng.integers(0, len(blocks)))]
            ww = int(rng.integers(8, 28))
            wh = int(rng.integers(9, 34))
            wx = int(rng.integers(bx0 + 3, max(bx0 + 4, bx1 - ww - 3)))
            wy = int(rng.integers(by0 + 4, max(by0 + 5, gy - wh - 6)))
            if rng.random() < 0.28:
                draw.ellipse([wx, wy, wx + ww, wy + ww], fill=win_c, outline=trim, width=2)
            else:
                draw.rectangle([wx, wy, wx + ww, wy + wh], fill=win_c, outline=trim, width=2)
        # Off-center oversized lawyer-foyer entrance
        dx = int(rng.integers(55, 165))
        draw.rectangle([dx - 11, gy - 34, dx + 11, gy], fill=door_c, outline=trim, width=2)
        draw.pieslice([dx - 13, gy - 46, dx + 13, gy - 22], 180, 360, fill=win_c, outline=trim, width=2)
    return img

def gen_symmetry_pair(rng, coherent=True):
    """Symmetric harmonic geometric mandala vs fractured broken symmetry (same elements!)."""
    bg = tuple(int(v) for v in rng.integers(25, 65, 3))
    img = Image.new("RGB", (224, 224), bg)
    draw = ImageDraw.Draw(img)
    cx, cy = 112, 112
    n_arms = int(rng.choice([4, 6, 8]))
    for ring in range(3):
        rad = 26 + ring * 28
        sz = int(rng.integers(8, 18))
        col = tuple(int(v) for v in rng.integers(100, 250, 3))
        for k in range(n_arms):
            if coherent:
                ang = 2 * math.pi * k / n_arms
                r_use = rad; s_use = sz
            else:
                ang = float(rng.uniform(0, 2 * math.pi))
                r_use = float(rng.uniform(12, 95)); s_use = int(rng.integers(5, 24))
            x = int(cx + r_use * math.cos(ang))
            y = int(cy + r_use * math.sin(ang))
            if ring % 2 == 0:
                draw.ellipse([x - s_use, y - s_use, x + s_use, y + s_use], fill=col)
            else:
                draw.rectangle([x - s_use, y - s_use, x + s_use, y + s_use], fill=col)
    return img

# Build all visual datasets deterministically (ZERO overlap between abstract wiring, alignment, & roofline test!)
rng = np.random.default_rng(42)
IMG_STD    = [gen_abstract_scene(rng) for _ in range(120)]
IMG_COH_P  = [gen_abstract_scene(rng) for _ in range(80)]
IMG_COH_N  = [patch_shuffle(im, rng, grid=4) for im in IMG_COH_P]

IMG_ALIGN  = [gen_abstract_scene(rng) for _ in range(240)]  # strictly disjoint neutral scenes for Vision Plato's Key!

IMG_HONEST = [gen_house(rng, honest=True)  for _ in range(80)]
IMG_MCMAN  = [gen_house(rng, honest=False) for _ in range(80)]

IMG_SYM_P  = [gen_symmetry_pair(rng, coherent=True)  for _ in range(60)]
IMG_SYM_N  = [gen_symmetry_pair(rng, coherent=False) for _ in range(60)]

print(f"Generated visual benchmarks: STD={len(IMG_STD)}, COH={len(IMG_COH_P)}x2, ALIGN={len(IMG_ALIGN)}, ROOFLINE={len(IMG_HONEST)}x2, SYM={len(IMG_SYM_P)}x2", flush=True)

# Load 3 completely unrelated vision families + 1 untrained control!
# Try downloading facebook/dinov2-base (pure self-supervised vision, ZERO text!); fallback cleanly if offline
VISION_SPECS = [
    ("dinov2_base",   "facebook/dinov2-base",                     "dinov2"),
    ("clip_vit_b32",  "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",    "clip"),
    ("clip_vit_l14",  "openai/clip-vit-large-patch14",            "clip"),
    ("naive_vit",     "facebook/dinov2-base",                     "naive_dinov2"),
]

def load_vision_model(tag, mid, kind):
    if kind in ("dinov2", "naive_dinov2"):
        proc = AutoImageProcessor.from_pretrained(mid)
        if kind == "dinov2":
            mod = AutoModel.from_pretrained(mid, dtype=torch.float16).cuda().eval()
        else:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(mid)
            torch.manual_seed(0)
            mod = AutoModel.from_config(cfg).to(dtype=torch.float16, device="cuda").eval()
        layers = mod.encoder.layer
        get_fc2 = lambda lay: lay.mlp.fc2
        def run_fn(imgs, bs=32):
            pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device="cuda", dtype=torch.float16)
            outs = []
            for st in range(0, len(imgs), bs):
                o = mod(pixel_values=pix[st:st + bs], output_hidden_states=True)
                outs.append(o.hidden_states[round(len(layers) * 0.75)][:, 0].float().cpu().numpy())
            return np.concatenate(outs, 0)
        return mod, layers, get_fc2, run_fn, proc
    elif kind == "clip":
        proc = AutoImageProcessor.from_pretrained(mid)
        mod = CLIPVisionModel.from_pretrained(mid, dtype=torch.float16).cuda().eval()
        vm = getattr(mod, "vision_model", mod)
        layers = vm.encoder.layers
        get_fc2 = lambda lay: lay.mlp.fc2
        def run_fn(imgs, bs=32):
            pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device="cuda", dtype=torch.float16)
            outs = []
            for st in range(0, len(imgs), bs):
                o = mod(pixel_values=pix[st:st + bs], output_hidden_states=True)
                outs.append(o.hidden_states[round(len(layers) * 0.75)][:, 0].float().cpu().numpy())
            return np.concatenate(outs, 0)
        return mod, layers, get_fc2, run_fn, proc

PLATO_V = {}

for tag, mid, kind in VISION_SPECS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 10 VISION MAP: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    try:
        mod, layers, get_fc2, run_fn, _ = load_vision_model(tag, mid, kind)
    except Exception as e:
        print(f"  SKIP {tag}: {e}", flush=True)
        continue
    nl = len(layers)
    dm = get_fc2(layers[0]).in_features
    print(f"  Loaded {tag} in {time.time()-t0:.1f}s | layers={nl}, d_mlp={dm}, total={nl*dm:,} MLP neurons", flush=True)

    @torch.no_grad()
    def extract_mlp_and_res(imgs, bs=32):
        N = len(imgs)
        M = np.empty((N, nl, dm), dtype=np.float16)
        buf = [None] * nl
        hooks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    # CLS token (position 0) post-GELU MLP activation (mean over patches + CLS gives rich spatial signal!)
                    buf[l_i] = inp[0].float().mean(1).cpu().numpy().astype(np.float16)
                return fn
            hooks.append(get_fc2(lay).register_forward_pre_hook(mk(li)))
        res_list = []
        try:
            for st in range(0, N, bs):
                r_b = run_fn(imgs[st:st + bs], bs=bs)
                res_list.append(r_b)
                for li in range(nl): M[st:st + len(r_b), li] = buf[li]
        finally:
            for h in hooks: h.remove()
        return M, np.concatenate(res_list, 0)

    M_std, R_std = extract_mlp_and_res(IMG_STD)
    mu_m = M_std.astype(np.float32).mean(0); sd_m = M_std.astype(np.float32).std(0) + 1e-4
    M_cp, R_cp = extract_mlp_and_res(IMG_COH_P)
    M_cn, R_cn = extract_mlp_and_res(IMG_COH_N)
    M_ho, R_ho = extract_mlp_and_res(IMG_HONEST)
    M_mc, R_mc = extract_mlp_and_res(IMG_MCMAN)
    M_sp, R_sp = extract_mlp_and_res(IMG_SYM_P)
    M_sn, R_sn = extract_mlp_and_res(IMG_SYM_N)
    _,    R_al = extract_mlp_and_res(IMG_ALIGN)

    # 1. Wire VIS_COH strictly from INTACT vs PATCH-SHUFFLED abstract scenes (ZERO buildings, ZERO symmetry!)
    Z_coh = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        d = (M_cp[:, li].astype(np.float32) - M_cn[:, li].astype(np.float32)) / sd_m[li]
        Z_coh[li] = d.mean(0) / (d.std(0) + 1e-6)

    # Also compute supervised Roofline map (split 40 train / 40 held-out test!) solely for native roofline ceiling & Plato's Key!
    Z_roof = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        p = M_ho[:40, li].astype(np.float32) / sd_m[li]
        n = M_mc[:40, li].astype(np.float32) / sd_m[li]
        Z_roof[li] = (p.mean(0) - n.mean(0)) / (np.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)

    def topk_v(Z, K):
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    def score_v(M_arr, ns, sg):
        v = np.zeros(len(M_arr), np.float32)
        for (li, ni), s in zip(ns, sg):
            v += s * ((M_arr[:, li, ni].astype(np.float32) - mu_m[li, ni]) / sd_m[li, ni])
        return v / np.sqrt(len(ns))

    print("  [10A] ZERO-ARCHITECTURE VISUAL COHERENCE (VIS_COH) -> ZERO-SHOT ROOFLINE & SYMMETRY TRANSFER:")
    for K in (1, 4, 16, 64, 256):
        ns, sg = topk_v(Z_coh, K)
        a_roof = auc(score_v(M_ho, ns, sg), score_v(M_mc, ns, sg))
        a_sym  = auc(score_v(M_sp, ns, sg), score_v(M_sn, ns, sg))
        print(f"    VIS_COH MLP K={K:3d} (ZERO houses!) | Zero-Shot Honest>McMansion AUC={a_roof:.3f} | Zero-Shot Sym>Chaos AUC={a_sym:.3f}")
    # Random 64 control (10 draws)
    rg = np.random.default_rng(7)
    rr, rs = [], []
    for _ in range(10):
        rns = [(int(rg.integers(0, nl)), int(rg.integers(0, dm))) for _ in range(64)]
        rsg = [float(rg.choice([-1, 1])) for _ in range(64)]
        rr.append(auc(score_v(M_ho, rns, rsg), score_v(M_mc, rns, rsg)))
        rs.append(auc(score_v(M_sp, rns, rsg), score_v(M_sn, rns, rsg)))
    print(f"    10x RANDOM 64 MLP                 | Honest>McMansion={np.mean(rr):.3f}+-{np.std(rr):.3f} | Sym>Chaos={np.mean(rs):.3f}+-{np.std(rs):.3f}")
    ns_rf, sg_rf = topk_v(Z_roof, 64)
    print(f"    Held-out Roofline MLP K=64        | Honest>McMansion (te 40v40) AUC={auc(score_v(M_ho[40:], ns_rf, sg_rf), score_v(M_mc[40:], ns_rf, sg_rf)):.3f} | -> Sym={auc(score_v(M_sp, ns_rf, sg_rf), score_v(M_sn, ns_rf, sg_rf)):.3f}")

    # [10B] Khosla Privileged Axes on peak VIS_COH layer!
    best_l = int(np.argmax([np.sort(np.abs(Z_coh[l]))[-64:].mean() for l in range(nl)]))
    Xcp = (M_cp[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    Xcn = (M_cn[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    Xho = (M_ho[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    Xmc = (M_mc[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    Xsp = (M_sp[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    Xsn = (M_sn[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    def k_vis(cp, cn, ho, mc, sp, sn):
        d = cp - cn; t = d.mean(0) / (d.std(0) + 1e-6)
        top = np.argsort(np.abs(t))[-64:]; sg = np.sign(t[top])
        kurt = float(np.mean((t / (np.std(t) + 1e-8)) ** 4) - 3.0)
        return auc(ho[:, top] @ sg, mc[:, top] @ sg), auc(sp[:, top] @ sg, sn[:, top] @ sg), kurt
    nat_v = k_vis(Xcp, Xcn, Xho, Xmc, Xsp, Xsn)
    Q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((dm, dm)).astype(np.float32))
    rot_v = k_vis(Xcp @ Q, Xcn @ Q, Xho @ Q, Xmc @ Q, Xsp @ Q, Xsn @ Q)
    print(f"  [10B] KHOSLA PRIVILEGED AXES on Layer L{best_l+1:02d}/{nl} ({dm} MLP neurons):")
    print(f"    NATURAL MLP basis : Honest>McMansion={nat_v[0]:.3f} | Sym>Chaos={nat_v[1]:.3f} | t-kurtosis={nat_v[2]:+.2f}")
    print(f"    ROTATED MLP basis : Honest>McMansion={rot_v[0]:.3f} | Sym>Chaos={rot_v[1]:.3f} | t-kurtosis={rot_v[2]:+.2f}")

    PLATO_V[tag] = dict(R_al=R_al, R_cp=R_cp, R_cn=R_cn, R_ho=R_ho, R_mc=R_mc, R_sp=R_sp, R_sn=R_sn)
    del mod; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# [10C] CROSS-FAMILY VISION PLATO'S KEY (DINOv2 <-> CLIP-ViT-B/32 <-> CLIP-ViT-L/14)!
# ==============================================================================
print("\n================================================================================================")
print("ENTRY 10C: CROSS-FAMILY VISION PLATO'S KEY (Cut STRICTLY on 240 Disjoint Abstract Scenes!)")
print("================================================================================================", flush=True)
K_PC = 64
PROJ = {}
for tag, d in PLATO_V.items():
    mu = d["R_al"].mean(0)
    Xc = d["R_al"] - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:K_PC].T
    A_p = Xc @ V
    sc = float(np.sqrt((A_p ** 2).mean()) + 1e-8)
    tf = lambda X, m=mu, v=V, s=sc: ((X - m) @ v) / s
    # Dense native directions: (1) VIS_COH from abstract intact-shuf, (2) Roofline from ho[:40]-mc[:40]
    wc = (tf(d["R_cp"]) - tf(d["R_cn"])).mean(0); wc /= (np.linalg.norm(wc) + 1e-8)
    wr = (tf(d["R_ho"][:40]) - tf(d["R_mc"][:40])).mean(0); wr /= (np.linalg.norm(wr) + 1e-8)
    PROJ[tag] = dict(A=tf(d["R_al"]), ho=tf(d["R_ho"][40:]), mc=tf(d["R_mc"][40:]), sp=tf(d["R_sp"]), sn=tf(d["R_sn"]), wc=wc, wr=wr)
    print(f"  Native {tag:14s} | Roofline(te)={auc(PROJ[tag]['ho']@wr, PROJ[tag]['mc']@wr):.3f} | ZeroShot VIS_COH->Roof={auc(PROJ[tag]['ho']@wc, PROJ[tag]['mc']@wc):.3f} ->Sym={auc(PROJ[tag]['sp']@wc, PROJ[tag]['sn']@wc):.3f}")

tags = list(PROJ.keys())
rg_wk = np.random.default_rng(99)
for ta in tags:
    for tb in tags:
        if ta == tb: continue
        # Orthogonal Procrustes strictly on 240 neutral abstract scenes!
        U, _, Vt = np.linalg.svd(PROJ[ta]["A"].T @ PROJ[tb]["A"])
        R = U @ Vt
        # Unsupervised KeyCos on held-out houses (never seen during alignment!)
        Ha = np.vstack([PROJ[ta]["ho"], PROJ[ta]["mc"]]) @ R
        Hb = np.vstack([PROJ[tb]["ho"], PROJ[tb]["mc"]])
        kc = float(np.mean(np.sum(Ha * Hb, 1) / (np.linalg.norm(Ha, axis=1) * np.linalg.norm(Hb, axis=1) + 1e-8)))
        # Transfer Model A's Roofline & VIS_COH directions -> Model B!
        wr_ab = R.T @ PROJ[ta]["wr"]
        wc_ab = R.T @ PROJ[ta]["wc"]
        a_rf = auc(PROJ[tb]["ho"] @ wr_ab, PROJ[tb]["mc"] @ wr_ab)
        a_zs = auc(PROJ[tb]["ho"] @ wc_ab, PROJ[tb]["mc"] @ wc_ab)
        a_sy = auc(PROJ[tb]["sp"] @ wc_ab, PROJ[tb]["sn"] @ wc_ab)
        # 50x Wrong-Key null
        wks = []
        for _ in range(50):
            Q, _ = np.linalg.qr(rg_wk.standard_normal((K_PC, K_PC)).astype(np.float32))
            w_r = Q.T @ PROJ[ta]["wr"]
            wks.append(auc(PROJ[tb]["ho"] @ w_r, PROJ[tb]["mc"] @ w_r))
        print(f"  {ta:13s} -> {tb:13s} | KeyCos={kc:+.3f} | Roof={a_rf:.3f} (50x WK={np.mean(wks):.3f}+-{np.std(wks):.3f}) | VIS_COH->Roof={a_zs:.3f} ->Sym={a_sy:.3f}")

print("\nDONE Entry 10 Vision!")
