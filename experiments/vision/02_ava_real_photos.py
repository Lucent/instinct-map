"""Instinct-Map Entry 13: Real Human Photographic Beauty (AVA, 2,555 Photos x ~200 Human Raters Each!)
Across Pure-Vision DINOv2-base (ZERO Text!), CLIP-ViT-B/32, CLIP-ViT-L/14, and Untrained naive_vit!

Takes Vision from procedural houses straight onto REAL HUMAN PHOTOGRAPHY (AVA dataset, min 50 human raters/photo):
  (13A) ZERO-RATING STRUCTURAL ANCHORS -> ZERO-SHOT REAL HUMAN VISUAL BEAUTY (1,000 Held-Out AVA Photos!):
        Wire 64-bit (+/-1) MLP circuits using ZERO human beauty ratings on 200 disjoint AVA photos:
          1) VIS_COH     : Intact photo vs. 4x4 patch-shuffled photo (spatial coherence)
          2) VIS_CLARITY : Intact photo vs. Gaussian-blurred + noisy photo (visual clarity/production quality)
          3) VIS_BALANCE : Upright intact photo vs. tilted/off-kilter cropped photo (compositional balance)
        Test ZERO-SHOT correlation (Spearman r) & Top-20% vs Bottom-20% beauty AUC on 1,000 strictly held-out
        real human-rated AVA photos vs. 10x random 64-MLP controls & Untrained naive_vit!
  (13B) TINY BINARY (+/-1) BEAUTY CIRCUITS (K=1, 4, 16, 64, 256 bits) + KHOSLA PRIVILEGED AXES ON REAL AVA:
        Train strictly on 800 AVA train photos, evaluate on 1,000 strictly held-out AVA test photos!
        Compare natural post-GELU MLP basis vs. random orthogonal rotation on real human visual beauty!
  (13C) CROSS-FAMILY REAL-PHOTO VISION PLATO'S KEY (DINOv2-base <-> CLIP-ViT-B/32 <-> CLIP-ViT-L/14):
        Cut orthogonal Procrustes strictly on 500 UNRATED real AVA photos (ZERO beauty labels!),
        carry Model A's frozen visual beauty readout into Model B on 1,000 strictly held-out AVA photos,
        test 2-hop transitivity (A -> B -> C), and compare against 50x Wrong-Key & Untrained naive_vit!

Fixed marks BEFORE running:
  (a) On (13B), <= 64 binary (+/-1) MLP neurons predict real human AVA beauty at r >= +.45 (Top20>Bot20 >= 0.78)
      in DINOv2-base (pure vision, zero text!) and CLIP-L/14, while naive_vit <= +.15.
  (b) On (13A), zero-rating structural visual anchors correlate positively with real human AVA beauty (r >= +.15)
      in trained models, beating random 64-MLP and naive_vit.
  (c) On (13C), cross-family Vision Plato's Key (including pure-vision DINOv2 <-> CLIP!) retains >= 75% of native
      beauty r on 1,000 untouched AVA photos with 2-hop transitivity >= 90%, vs 50x Wrong-Key (~0.00) & naive_vit.
"""
import io, gc, time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFilter
import torch
from transformers import AutoModel, AutoImageProcessor, CLIPVisionModel, AutoConfig

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# 1. Load 2,500 real human-rated AVA photographs cleanly into 4 STRICTLY DISJOINT splits!
t0 = time.time()
tab = pq.read_table("corpora/ava/data/test-00000-of-00002.parquet")
N_all = len(tab)
rng = np.random.default_rng(42)
perm = rng.permutation(N_all)

raw_imgs = tab["image"].to_pylist()
raw_scores = np.array(tab["mean_score"].to_pylist(), dtype=np.float32)
raw_votes = np.array(tab["total_votes"].to_pylist(), dtype=np.int32)

def decode_rgb(idx):
    b = raw_imgs[idx]["bytes"]
    im = Image.open(io.BytesIO(b)).convert("RGB")
    return im.resize((224, 224), Image.BICUBIC)

# 4 strictly disjoint splits (ZERO image overlap!):
#   - STD/ANCHOR: 200 photos (for standardization & zero-rating VIS_COH / VIS_CLARITY / VIS_BALANCE)
#   - ALIGN     : 500 unrated photos (ONLY for cutting Vision Plato's Key!)
#   - TRAIN     : 800 rated photos (for supervised beauty probes & tiny +/-1 MLP circuits)
#   - TEST      : 1000 strictly held-out rated photos (ALL final evaluations!)
idx_anc = perm[0:200]
idx_al  = perm[200:700]
idx_tr  = perm[700:1500]
idx_te  = perm[1500:2500]

print(f"Decoding 2,500 real AVA photographs (mean votes={raw_votes.mean():.0f}/photo, score range {raw_scores.min():.2f}..{raw_scores.max():.2f})...", flush=True)
IM_ANC = [decode_rgb(i) for i in idx_anc]
IM_AL  = [decode_rgb(i) for i in idx_al]
IM_TR  = [decode_rgb(i) for i in idx_tr]
IM_TE  = [decode_rgb(i) for i in idx_te]
y_tr = raw_scores[idx_tr]
y_te = raw_scores[idx_te]
q20, q80 = np.percentile(y_te, 20), np.percentile(y_te, 80)
te_hi = y_te >= q80; te_lo = y_te <= q20

# Build zero-rating structural corruptions strictly on IM_ANC (ZERO ratings ever used!)
def patch_shuf(im, r_g, grid=4):
    a = np.array(im); ps = 224 // grid
    ps_l = [a[r*ps:(r+1)*ps, c*ps:(c+1)*ps] for r in range(grid) for c in range(grid)]
    p = r_g.permutation(len(ps_l))
    out = np.zeros_like(a)
    for k, pi in enumerate(p):
        r, c = divmod(k, grid); out[r*ps:(r+1)*ps, c*ps:(c+1)*ps] = ps_l[pi]
    return Image.fromarray(out)

def blur_noisy(im, r_g):
    b = im.filter(ImageFilter.GaussianBlur(radius=3.5))
    a = np.array(b, dtype=np.float32) + r_g.normal(0, 14.0, (224, 224, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def tilt_crop(im, r_g):
    ang = float(r_g.choice([-16, -12, 12, 16]))
    rot = im.rotate(ang, resample=Image.BICUBIC, fillcolor=(40, 40, 40))
    return rot.crop((18, 18, 206, 206)).resize((224, 224), Image.BICUBIC)

rg_c = np.random.default_rng(7)
IM_ANC_SHUF = [patch_shuf(im, rg_c, 4) for im in IM_ANC]
IM_ANC_BLUR = [blur_noisy(im, rg_c)    for im in IM_ANC]
IM_ANC_TILT = [tilt_crop(im, rg_c)     for im in IM_ANC]
print(f"Prepared all 2,500 AVA photos + structural corruptions in {time.time()-t0:.1f}s!", flush=True)

VISION_SPECS = [
    ("dinov2_base",  "facebook/dinov2-base",                  "dinov2"),
    ("clip_vit_b32", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "clip"),
    ("clip_vit_l14", "openai/clip-vit-large-patch14",         "clip"),
    ("naive_vit",    "facebook/dinov2-base",                  "naive_dinov2"),
]

def load_vmod(mid, kind):
    proc = AutoImageProcessor.from_pretrained(mid)
    if kind == "dinov2":
        mod = AutoModel.from_pretrained(mid, dtype=torch.float16).cuda().eval()
        layers = mod.encoder.layer
    elif kind == "naive_dinov2":
        cfg = AutoConfig.from_pretrained(mid)
        torch.manual_seed(0)
        mod = AutoModel.from_config(cfg).to(dtype=torch.float16, device="cuda").eval()
        layers = mod.encoder.layer
    else:
        mod = CLIPVisionModel.from_pretrained(mid, dtype=torch.float16).cuda().eval()
        layers = getattr(mod, "vision_model", mod).encoder.layers
    return mod, layers, proc

def fit_ridge_k(X, y, lam=1.0):
    mu = X.mean(0); Xc = X - mu; K = Xc @ Xc.T
    a = lam * np.trace(K) / len(K)
    w = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), y - y.mean())
    return w / (np.linalg.norm(w) + 1e-12)

PLATO = {}

for tag, mid, kind in VISION_SPECS:
    tm = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 13 REAL AVA PHOTOGRAPHY: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    mod, layers, proc = load_vmod(mid, kind)
    nl = len(layers); dm = layers[0].mlp.fc2.in_features
    res_l = round(nl * 0.75)

    @torch.no_grad()
    def extract_all(imgs, need_mlp=True, bs=48):
        N = len(imgs)
        M = np.empty((N, nl, dm), dtype=np.float16) if need_mlp else None
        R = []
        buf = [None] * nl; hooks = []
        if need_mlp:
            for li, lay in enumerate(layers):
                def mk(l_i):
                    def fn(m, inp): buf[l_i] = inp[0].float().mean(1).cpu().numpy().astype(np.float16)
                    return fn
                hooks.append(lay.mlp.fc2.register_forward_pre_hook(mk(li)))
        try:
            for st in range(0, N, bs):
                pix = proc(images=imgs[st:st + bs], return_tensors="pt")["pixel_values"].to(device="cuda", dtype=torch.float16)
                o = mod(pixel_values=pix, output_hidden_states=True)
                R.append(o.hidden_states[res_l][:, 0].float().cpu().numpy())
                if need_mlp:
                    for li in range(nl): M[st:st + len(pix), li] = buf[li]
        finally:
            for h in hooks: h.remove()
        return M, np.concatenate(R, 0)

    M_anc,  R_anc  = extract_all(IM_ANC,      True)
    M_shuf, _      = extract_all(IM_ANC_SHUF, True)
    M_blur, _      = extract_all(IM_ANC_BLUR, True)
    M_tilt, _      = extract_all(IM_ANC_TILT, True)
    _,      R_al   = extract_all(IM_AL,       False)
    M_tr,   R_tr   = extract_all(IM_TR,       True)
    M_te,   R_te   = extract_all(IM_TE,       True)

    mu_m = M_anc.astype(np.float32).mean(0); sd_m = M_anc.astype(np.float32).std(0) + 1e-4

    # Wire 3 ZERO-RATING structural visual anchors (ZERO human ratings!)
    def paired_z(Ma, Mb):
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            d = (Ma[:, li].astype(np.float32) - Mb[:, li].astype(np.float32)) / sd_m[li]
            Z[li] = d.mean(0) / (d.std(0) + 1e-6)
        return Z

    Z_coh  = paired_z(M_anc, M_shuf)
    Z_clar = paired_z(M_anc, M_blur)
    Z_bal  = paired_z(M_anc, M_tilt)
    ng = lambda G: G / (np.std(G) + 1e-8)
    Z_struct = ng(Z_coh) + ng(Z_clar) + ng(Z_bal)

    # Wire supervised beauty MLP map STRICTLY on M_tr (800 train photos!)
    yt_z = (y_tr - y_tr.mean()) / (y_tr.std() + 1e-8)
    Z_sup = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        x = (M_tr[:, li].astype(np.float32) - mu_m[li]) / sd_m[li]
        xc = x - x.mean(0)
        Z_sup[li] = (xc * yt_z[:, None]).mean(0) / (xc.std(0) + 1e-8)

    def eval_mlp_Z(Z, K):
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        v = np.zeros(len(M_te), np.float32)
        for i in idx:
            li, ni = int(i // dm), int(i % dm)
            v += float(np.sign(fl[i])) * ((M_te[:, li, ni].astype(np.float32) - mu_m[li, ni]) / sd_m[li, ni])
        return rc(v, y_te), auc(v[te_hi], v[te_lo]), v

    print("  [13A] ZERO-RATING STRUCTURAL ANCHORS -> ZERO-SHOT REAL HUMAN AVA BEAUTY (1,000 Held-Out Photos!):")
    for anm, Za in [("VIS_COH (intact>shuf)   ", Z_coh), ("VIS_CLARITY (sharp>blur)", Z_clar),
                    ("VIS_BALANCE (level>tilt)", Z_bal), ("3-Anchor STRUCT (zero-r)", Z_struct)]:
        r16, a16, _ = eval_mlp_Z(Za, 16)
        r64, a64, _ = eval_mlp_Z(Za, 64)
        r256, a256, _ = eval_mlp_Z(Za, 256)
        print(f"    {anm} | K=16: r={r16:+.3f} (AUC={a16:.3f}) | K=64: r={r64:+.3f} (AUC={a64:.3f}) | K=256: r={r256:+.3f} (AUC={a256:.3f})")

    # 10x Random 64-MLP control
    rg = np.random.default_rng(7)
    rr, ra = [], []
    for _ in range(10):
        v = np.zeros(len(M_te), np.float32)
        for _ in range(64):
            li, ni = int(rg.integers(0, nl)), int(rg.integers(0, dm))
            v += float(rg.choice([-1, 1])) * ((M_te[:, li, ni].astype(np.float32) - mu_m[li, ni]) / sd_m[li, ni])
        rr.append(rc(v, y_te)); ra.append(auc(v[te_hi], v[te_lo]))
    print(f"    10x RANDOM 64 MLP        | r={np.mean(rr):+.3f}+-{np.std(rr):.3f} (AUC={np.mean(ra):.3f}+-{np.std(ra):.3f})")

    print("  [13B] SUPERVISED BINARY (+/-1) BEAUTY MLP CIRCUITS (800 train -> 1,000 held-out AVA photos!):")
    for K in (1, 4, 16, 64, 256):
        rk_, ak_, _ = eval_mlp_Z(Z_sup, K)
        print(f"    Beauty MLP K={K:3d} (+/-1)  | Held-out AVA r={rk_:+.3f} | Top20>Bot20 AUC={ak_:.3f}")
    # Full dense residual ceiling (strictly 800 train -> 1,000 test!)
    rmu, rsd = R_al.mean(0), R_al.std(0) + 1e-5
    w_res = fit_ridge_k((R_tr - rmu) / rsd, y_tr, lam=2.0)
    pr_res = ((R_te - rmu) / rsd) @ w_res
    print(f"    Full Dense Residual ({R_te.shape[1]}-D)| Held-out AVA r={rc(pr_res, y_te):+.3f} | Top20>Bot20 AUC={auc(pr_res[te_hi], pr_res[te_lo]):.3f}")

    # Khosla privileged axes on peak beauty MLP layer!
    best_l = int(np.argmax([np.sort(np.abs(Z_sup[l]))[-64:].mean() for l in range(nl)]))
    Xtr_l = (M_tr[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    Xte_l = (M_te[:, best_l].astype(np.float32) - mu_m[best_l]) / sd_m[best_l]
    def k_ava(Xtr, Xte):
        xc = Xtr - Xtr.mean(0); corr = (xc * yt_z[:, None]).mean(0) / (xc.std(0) + 1e-8)
        top = np.argsort(np.abs(corr))[-64:]; sg = np.sign(corr[top])
        sc = Xte[:, top] @ sg
        kurt = float(np.mean((corr / (np.std(corr) + 1e-8)) ** 4) - 3.0)
        return rc(sc, y_te), auc(sc[te_hi], sc[te_lo]), kurt
    nat_a = k_ava(Xtr_l, Xte_l)
    Q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((dm, dm)).astype(np.float32))
    rot_a = k_ava(Xtr_l @ Q, Xte_l @ Q)
    print(f"  [13B-Khosla] Layer L{best_l+1:02d}/{nl} ({dm} MLP neurons, top-64 +/-1):")
    print(f"    NATURAL MLP basis : AVA r={nat_a[0]:+.3f} | Top20>Bot20={nat_a[1]:.3f} | corr-kurtosis={nat_a[2]:+.2f}")
    print(f"    ROTATED MLP basis : AVA r={rot_a[0]:+.3f} | Top20>Bot20={rot_a[1]:.3f} | corr-kurtosis={rot_a[2]:+.2f}")

    PLATO[tag] = dict(R_al=R_al, R_tr=R_tr, R_te=R_te)
    print(f"  Finished {tag} in {time.time()-tm:.1f}s!", flush=True)
    del mod, M_anc, M_shuf, M_blur, M_tilt, M_tr, M_te; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# [13C] CROSS-FAMILY REAL-PHOTO VISION PLATO'S KEY (500 UNRATED PHOTOS -> 1,000 TEST PHOTOS!)
# ==============================================================================
print("\n================================================================================================")
print("ENTRY 13C: CROSS-FAMILY REAL-PHOTO VISION PLATO'S KEY (Cut STRICTLY on 500 UNRATED AVA Photos!)")
print("================================================================================================", flush=True)
K_PC = 128
PROJ = {}
for tag, d in PLATO.items():
    mu = d["R_al"].mean(0); Xc = d["R_al"] - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:K_PC].T; A_p = Xc @ V; sc = float(np.sqrt((A_p ** 2).mean()) + 1e-8)
    tf = lambda X, m=mu, v=V, s=sc: ((X - m) @ v) / s
    Xtr_p = tf(d["R_tr"]); Xte_p = tf(d["R_te"])
    w_b = fit_ridge_k(Xtr_p, y_tr, lam=2.0)
    pr_n = Xte_p @ w_b
    PROJ[tag] = dict(A=tf(d["R_al"]), tr=Xtr_p, te=Xte_p, w=w_b, nat_r=rc(pr_n, y_te), nat_a=auc(pr_n[te_hi], pr_n[te_lo]))
    print(f"  Native {tag:13s} ({K_PC}-D) | Held-out AVA r={PROJ[tag]['nat_r']:+.3f} | Top20>Bot20 AUC={PROJ[tag]['nat_a']:.3f}")

tags = list(PROJ.keys())
ROTS = {}
rg_wk = np.random.default_rng(99)
tr_rets = []
for ta in tags:
    for tb in tags:
        if ta == tb: continue
        U, _, Vt = np.linalg.svd(PROJ[ta]["A"].T @ PROJ[tb]["A"])
        R = U @ Vt; ROTS[(ta, tb)] = R
        # Unsupervised KeyCos on 1,000 held-out AVA test photos!
        Ha = PROJ[ta]["te"] @ R; Hb = PROJ[tb]["te"]
        kc = float(np.mean(np.sum(Ha * Hb, 1) / (np.linalg.norm(Ha, axis=1) * np.linalg.norm(Hb, axis=1) + 1e-8)))
        # Carry Model A's frozen beauty instinct -> Model B!
        pr_ab = PROJ[tb]["te"] @ (R.T @ PROJ[ta]["w"])
        r_ab = rc(pr_ab, y_te); a_ab = auc(pr_ab[te_hi], pr_ab[te_lo])
        ret = 100.0 * r_ab / max(PROJ[tb]["nat_r"], 1e-5)
        # 50x Wrong-Key null
        wks = [rc(PROJ[tb]["te"] @ (np.linalg.qr(rg_wk.standard_normal((K_PC, K_PC)).astype(np.float32))[0].T @ PROJ[ta]["w"]), y_te) for _ in range(50)]
        print(f"  {ta:13s} -> {tb:13s} | KeyCos={kc:+.3f} | AVA r={r_ab:+.3f} ({ret:5.1f}% ret) | AUC={a_ab:.3f} | 50x WK={np.mean(wks):+.3f}+-{np.std(wks):.3f}")
        if ta != "naive_vit" and tb != "naive_vit": tr_rets.append(ret)

# 2-Hop Transitivity across all 6 ordered triangles of the 3 trained vision families!
trained = [t for t in tags if t != "naive_vit"]
hop_ratios = []
for a in trained:
    for b in trained:
        for c in trained:
            if len({a, b, c}) < 3: continue
            r1 = rc(PROJ[c]["te"] @ (ROTS[(a, c)].T @ PROJ[a]["w"]), y_te)
            r2 = rc(PROJ[c]["te"] @ ((ROTS[(a, b)] @ ROTS[(b, c)]).T @ PROJ[a]["w"]), y_te)
            hop_ratios.append(100.0 * r2 / max(r1, 1e-5))
            print(f"  2-Hop {a:12s} -> {b:12s} -> {c:12s} | r2={r2:+.3f} vs 1-hop r1={r1:+.3f} ({100*r2/max(r1,1e-5):5.1f}%)")
print(f"\nSUMMARY REAL-PHOTO VISION PLATO'S KEY: Mean 1-hop retention = {np.mean(tr_rets):.1f}% | Mean 2-hop/1-hop = {np.mean(hop_ratios):.1f}%!")
print("DONE Entry 13!")
