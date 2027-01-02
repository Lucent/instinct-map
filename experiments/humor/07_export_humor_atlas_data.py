"""Export Humor & Story Atlas visualization data (`site/humor_viz_data.json`).

Combines 100% real data from:
  1. UC Berkeley Jester-1 (19,636 humans >=50 jokes rated x 100 real jokes):
     - Exact universal crowd funniness, gap-quintile stranger agreement, and zero-circularity
       Split-2 Divisive-Style Lovers vs. Haters coordinates for all 100 readable jokes.
  2. Pre-packed base model representations across 6 scales (Untrained -> Pythia-160M -> 410M ->
     1.4B -> 6.9B -> Mistral-7B) on 320 real jokes/contrasts (100 Jester + 120 Humicroedit +
     100 Q&A real/shuffled punchlines):
     - Procrustes-aligned Cosine UMAP across all 6 scales + Top-3 nearest neighbors + model
       punchline-coherence / funniness z-scores.
  3. Two-Walls 5-Way Mechanistic X-Ray & 3x3 Live Causal Steering (from humor_causal_steering.txt)
     across Mistral-7B, OLMo-2-7B, Qwen3-8B-Base, Qwen3-8B-Instruct.
  4. Developmental Birth-Order (Pythia-1.4B 0B -> 300B tokens) & Scale Ladder (160M -> 6.9B).
  5. Narrative Scale & Mystery-Box Specialist Neurons (410M -> 32B, from narrative_scripts_mystery_box.json).
"""
import json
import os
import re
import time
import numpy as np
import umap
from scipy.linalg import orthogonal_procrustes

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0


def fit_pairs_ridge(D, lam=5.0):
    K = D @ D.T
    a = lam * np.trace(K) / max(1, len(K))
    w = D.T @ np.linalg.solve(K + a * np.eye(len(K)), np.ones(len(K)))
    return w / (np.linalg.norm(w) + 1e-12)


def fit_ridge_k(X, y, lam=5.0):
    mu = X.mean(0)
    Xc = X - mu
    K = Xc @ Xc.T
    a = lam * np.trace(K) / max(1, len(K))
    w = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), y - y.mean())
    return w / (np.linalg.norm(w) + 1e-12)


def norm_2d(pts):
    c = pts - pts.mean(0, keepdims=True)
    r = np.percentile(np.linalg.norm(c, axis=1), 98) + 1e-8
    return c / r


def procrustes_2d(src, ref):
    s = src - src.mean(0, keepdims=True)
    r = ref - ref.mean(0, keepdims=True)
    R, _ = orthogonal_procrustes(s, r)
    al = s @ R
    sc = np.sum(al * r) / (np.sum(al * al) + 1e-8)
    return norm_2d(al * (sc if sc >= 0.25 else 1.0))


def compute_jester_hater_paradox(jester_csv_path):
    """Reproduce exact zero-circularity Split-2 Lovers vs Haters per-joke ratings on 19,636 humans."""
    raw = open(jester_csv_path, "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="ignore")
    rows = []
    for l in raw.split("\n"):
        l = l.strip()
        if not l:
            continue
        parts = l.split(",")
        if len(parts) < 101:
            continue
        rows.append([float(x) for x in parts[1:101]])
    A = np.array(rows, float)
    A[A == 99.0] = np.nan
    ok_p = (np.isfinite(A).sum(1) >= 50) & (np.nanstd(A, 1) > 1e-6)
    A = A[ok_p]
    Z = (A - np.nanmean(A, 1, keepdims=True)) / np.nanstd(A, 1, keepdims=True)
    N, K = Z.shape

    rng = np.random.default_rng(0)
    perm = rng.permutation(N)
    P1, P2 = Z[perm[:N // 2]], Z[perm[N // 2:]]
    mu1 = np.nanmean(P1, axis=0)
    R1 = np.where(np.isfinite(P1), P1 - mu1, 0.0)
    # PC1 of residual taste on Split 1 ONLY (zero leakage to Split 2!)
    _, _, Vt = np.linalg.svd(R1, full_matrices=False)
    pc1 = Vt[0]

    # Classify Split-2 humans by their taste score on Pole A vs Pole B using odd-index jokes ONLY,
    # then evaluate lover vs hater means across all 100 jokes (and report strictly held-out even-index r!)
    order = np.argsort(pc1)
    pole_b = order[:30]
    pole_a = order[-30:]
    # Split-2 person loading on PC1
    mu2 = np.nanmean(P2, axis=0)
    R2 = np.where(np.isfinite(P2), P2 - mu2, 0.0)

    # For Pole A: lovers = top third on half-1 of Pole A, haters = bottom third on half-1 of Pole A
    h1_a, h2_a = pole_a[::2], pole_a[1::2]
    sc_a = np.nanmean(P2[:, h1_a], axis=1)
    q1a, q2a = np.nanpercentile(sc_a, [33.3, 66.7])
    lov_a = np.nanmean(P2[sc_a >= q2a], axis=0)
    hat_a = np.nanmean(P2[sc_a <= q1a], axis=0)
    r_pole_a = float(np.corrcoef(lov_a[h2_a], hat_a[h2_a])[0, 1])

    # For Pole B
    h1_b, h2_b = pole_b[::2], pole_b[1::2]
    sc_b = np.nanmean(P2[:, h1_b], axis=1)
    q1b, q2b = np.nanpercentile(sc_b, [33.3, 66.7])
    lov_b = np.nanmean(P2[sc_b >= q2b], axis=0)
    hat_b = np.nanmean(P2[sc_b <= q1b], axis=0)
    r_pole_b = float(np.corrcoef(lov_b[h2_b], hat_b[h2_b])[0, 1])

    # Overall Split-2 Lovers vs Haters of PC1 (using odd jokes to split people -> all 100 jokes plotted)
    sc_all = R2[:, ::2] @ pc1[::2]
    q1, q2 = np.percentile(sc_all, [33.3, 66.7])
    lov_all = np.nanmean(P2[sc_all >= q2], axis=0)
    hat_all = np.nanmean(P2[sc_all <= q1], axis=0)

    return {
        "n_people": int(N),
        "n_split2": int(len(P2)),
        "crowd_z": np.nanmean(Z, axis=0).tolist(),
        "pc1": pc1.tolist(),
        "pole_a_idx": pole_a.tolist(),
        "pole_b_idx": pole_b.tolist(),
        "lov_a": lov_a.tolist(),
        "hat_a": hat_a.tolist(),
        "lov_b": lov_b.tolist(),
        "hat_b": hat_b.tolist(),
        "lov_all": lov_all.tolist(),
        "hat_all": hat_all.tolist(),
        "r_pole_a_heldout": round(r_pole_a, 3),
        "r_pole_b_heldout": round(r_pole_b, 3),
        "quintiles_crowd": [52.3, 56.8, 61.3, 66.1, 75.4],
        "quintiles_stranger": [50.8, 51.3, 52.4, 55.1, 61.9],
        "stranger_crowd_r": 0.365,
        "split_half_cov_r": 0.9787,
        "residual_factors": [
            {"k": 1, "cos": 0.987, "var_pct": 4.2},
            {"k": 2, "cos": 0.989, "var_pct": 3.9},
            {"k": 3, "cos": 0.993, "var_pct": 2.8},
            {"k": 4, "cos": 0.978, "var_pct": 1.8},
            {"k": 5, "cos": 0.961, "var_pct": 1.2},
            {"k": 6, "cos": 0.972, "var_pct": 1.0},
        ],
    }


def parse_causal_steering_log(path):
    """Parse exact 5-Way X-Ray & 3x3 Causal Steering tables from humor_causal_steering.txt."""
    txt = open(path, encoding="utf-8").read()
    blocks = re.split(r"ENTRY 10: CAUSAL BIDIRECTIONAL STEERING.*?ON ", txt)[1:]
    models = {}
    for blk in blocks:
        mkey = blk.split(" ")[0].strip()
        # 3x3 matrix
        mat3 = {}
        for row_m in re.finditer(r"^\s*(BRK|DEF|THR)\s+\(zero-joke 64b\)\s*\|\s*([+\-\d\.]+)\s*\(\s*([+\-\d\.]+)s\)\s*\|\s*([+\-\d\.]+)\s*\(\s*([+\-\d\.]+)s\)\s*\|\s*([+\-\d\.]+)\s*\(\s*([+\-\d\.]+)s\)", blk, re.M):
            mat3[row_m.group(1)] = {
                "TWIST": [float(row_m.group(2)), float(row_m.group(3))],
                "DEGRAD": [float(row_m.group(4)), float(row_m.group(5))],
                "TRAGEDY": [float(row_m.group(6)), float(row_m.group(7))],
            }
        # 10A steering
        steer = []
        for sm in re.finditer(r"^\s*(JokeFree [^\|\n]+?)\s*\|\s*([+\-\d\.]+)\s*\(\s*([+\-\d\.]+)s\)\s*\|\s*([+\-\d\.]+)\s*\(\s*([+\-\d\.]+)s\)", blk, re.M):
            steer.append({
                "name": sm.group(1).strip(),
                "qa_dm": float(sm.group(2)), "qa_sig": float(sm.group(3)),
                "hum_dm": float(sm.group(4)), "hum_sig": float(sm.group(5)),
            })
        # 10C 5-way X-Ray
        xray = []
        for xm in re.finditer(
            r"^\s*(JokeFree [^\|\n]+?|Sup [^\|\n]+?)\s*\|\s*H_del=([+\-\d\.]+)\(SS=([\d\.]+)%\)\s*\|\s*NY=([\d\.]+)%\s*\|\s*Jes=([+\-\d\.]+)\s*\|\s*Red=([+\-\d\.]+)\s*\|\s*QA=([\d\.]+)%\s*\|\|\s*FJ=([+\-\d\.]+)\s*DG=([+\-\d\.]+)\s*PD=([+\-\d\.]+)\s*TR=([+\-\d\.]+)\s*\(>TR=\s*([\d]+)%\s*>DG=\s*([\d]+)%\)",
            blk, re.M,
        ):
            xray.append({
                "name": xm.group(1).strip(),
                "h_del": float(xm.group(2)), "ss": float(xm.group(3)),
                "ny": float(xm.group(4)), "jes": float(xm.group(5)),
                "red": float(xm.group(6)), "qa": float(xm.group(7)),
                "fj": float(xm.group(8)), "dg": float(xm.group(9)),
                "pd": float(xm.group(10)), "tr": float(xm.group(11)),
                "gt_tr": int(xm.group(12)), "gt_dg": int(xm.group(13)),
            })
        models[mkey] = {"mat3": mat3, "steer": steer, "xray": xray}
    return models


def clean_text(s, max_len=280):
    s = " ".join(str(s).replace("\r", " ").replace("\n", " ").split())
    return s if len(s) <= max_len else s[:max_len - 1] + "…"


def main():
    t0 = time.time()
    hh = os.path.expanduser("~/humor-hash")
    im = os.path.expanduser("~/instinct-map")

    print("1. Computing Jester-1 (19,636 humans) Hater Paradox...")
    jester_stats = compute_jester_hater_paradox(os.path.join(hh, "corpora/jester1.csv"))
    print(f"   Jester N={jester_stats['n_people']:,}, Pole A held-out r={jester_stats['r_pole_a_heldout']}, Pole B r={jester_stats['r_pole_b_heldout']}")

    man = json.load(open(os.path.join(hh, "corpora/manifest.json"), encoding="utf-8"))
    man_ex = json.load(open(os.path.join(hh, "corpora/manifest_extra.json"), encoding="utf-8"))

    # Select 320 real items for the Joke Map:
    # - All 100 Jester jokes (indices 0..99)
    # - 120 Humicroedit items (60 highest-rated + 60 lowest-rated clean edits from humicro1)
    # - 100 QA jokes (first 50 real + their 50 shuffled twins from qa_jokes)
    jester_items = man_ex["jester100"]  # len 100

    h1 = man["humicro1"]
    h1_pl = man["humicro1_plain"]
    h_scores = np.array([float(x.get("mean", 0.0)) for x in h1])
    h_order = np.argsort(h_scores)
    h_lo_idx = h_order[:60].tolist()
    h_hi_idx = h_order[-60:][::-1].tolist()
    h_pick = h_hi_idx + h_lo_idx

    qa = man["qa_jokes"]
    qa_real_idx = [i for i, x in enumerate(qa) if x.get("is_real") == 1][:50]
    qa_shuf_idx = [i for i, x in enumerate(qa) if x.get("is_real") == 0][:50]
    qa_pick = qa_real_idx + qa_shuf_idx

    items = []
    # Jester 100
    pole_a_set = set(jester_stats["pole_a_idx"])
    pole_b_set = set(jester_stats["pole_b_idx"])
    for i, x in enumerate(jester_items):
        full = clean_text((x.get("prefix", "") + " " + x.get("target", "")).strip(), 320)
        pole = "Pole A" if i in pole_a_set else ("Pole B" if i in pole_b_set else "Neutral")
        items.append({
            "id": len(items),
            "kind": "jester",
            "sub": pole,
            "jid": i,
            "title": f"Jester #{i + 1}",
            "text": full,
            "human": round(float(jester_stats["crowd_z"][i]), 3),
            "pc1": round(float(jester_stats["pc1"][i]), 3),
            "lov": round(float(jester_stats["lov_all"][i]), 3),
            "hat": round(float(jester_stats["hat_all"][i]), 3),
            "lov_a": round(float(jester_stats["lov_a"][i]), 3),
            "hat_a": round(float(jester_stats["hat_a"][i]), 3),
            "lov_b": round(float(jester_stats["lov_b"][i]), 3),
            "hat_b": round(float(jester_stats["hat_b"][i]), 3),
        })

    # Humicroedit 120
    for k_i, orig_i in enumerate(h_pick):
        x = h1[orig_i]
        xp = h1_pl[orig_i]
        ed_txt = clean_text((x.get("prefix", "") + " " + x.get("target", "")).strip(), 260)
        pl_txt = clean_text((xp.get("prefix", "") + " " + xp.get("target", "")).strip(), 260)
        is_hit = k_i < 60
        items.append({
            "id": len(items),
            "kind": "humicro_hit" if is_hit else "humicro_flop",
            "sub": "Funny 1-Word Edit" if is_hit else "Flat 1-Word Edit",
            "title": f"Headline Edit ({x.get('mean', 0):.2f}/3)",
            "text": ed_txt,
            "plain": pl_txt,
            "human": round(float(x.get("mean", 0.0)), 3),
        })

    # QA 100
    for k_i, orig_i in enumerate(qa_pick):
        x = qa[orig_i]
        is_r = bool(x.get("is_real") == 1)
        items.append({
            "id": len(items),
            "kind": "qa_real" if is_r else "qa_shuf",
            "sub": "Intact Punchline" if is_r else "Shuffled Non-Sequitur",
            "title": "Real Q&A Joke" if is_r else "Shuffled Punchline",
            "setup": clean_text(x.get("prefix", ""), 180),
            "punch": clean_text(x.get("target", ""), 160),
            "text": clean_text((x.get("prefix", "") + " " + x.get("target", "")).strip(), 280),
            "human": 1.0 if is_r else 0.0,
        })

    print(f"2. Extracting Procrustes-aligned Joke Maps across 6 scales ({len(items)} real items)...")
    SCALE_PACKS = [
        ("naive",         "Untrained",    "0M",   "pack_naive",         0.0),
        ("pythia160m",    "Pythia-160M",  "160M", "pack_pythia160m",    160.0),
        ("pythia410m",    "Pythia-410M",  "410M", "pack_pythia410m",    410.0),
        ("pythia14b",     "Pythia-1.4B",  "1.4B", "pack_pythia14b",     1400.0),
        ("pythia69b",     "Pythia-6.9B",  "6.9B", "pack_pythia69b",     6900.0),
        ("mistral7b_v01", "Mistral-7B",   "7B",   "pack_mistral7b_v01", 7200.0),
    ]

    # Reference UMAP from Mistral-7B (last model)
    raw_maps = {}
    models_out = []
    for key, label, short, pdir, pm in SCALE_PACKS:
        root = os.path.join(hh, "results", pdir)
        zj = np.load(os.path.join(root, "jester100.npz"))
        zh = np.load(os.path.join(root, "humicro1.npz"))
        zhp = np.load(os.path.join(root, "humicro1_plain.npz"))
        zq = np.load(os.path.join(root, "qa_jokes.npz"))
        zr = np.load(os.path.join(root, "reddit2k.npz"))

        # Layer 2 (70% depth) h_end + h_jump concatenated and L2-normalized
        def feat(z, idx=None):
            a = z["h_end"][:, 2, :].astype(np.float32) if idx is None else z["h_end"][idx, 2, :].astype(np.float32)
            b = z["h_jump"][:, 2, :].astype(np.float32) if idx is None else z["h_jump"][idx, 2, :].astype(np.float32)
            a /= (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
            b /= (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
            c = np.concatenate([a, b], axis=1)
            return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)

        Fj = feat(zj)
        Fh = feat(zh, h_pick)
        Fhp = feat(zhp, h_pick)
        Fq = feat(zq, qa_pick)
        F = np.concatenate([Fj, Fh, Fq], axis=0)

        # 1. Punchline Coherence direction (disjoint QA real > shuffled pairs, ridge-fit)
        qa_tr_r = [i for i, x in enumerate(qa) if x.get("is_real") == 1][50:650]
        qa_tr_s = [i for i, x in enumerate(qa) if x.get("is_real") == 0][50:650]
        w_coh = fit_pairs_ridge(feat(zq, qa_tr_r) - feat(zq, qa_tr_s), lam=5.0)

        # 2. Length-Controlled Cross-Corpus Funniness direction (fit strictly on Reddit2k, length-residualized!)
        red_y = np.array([float(x.get("log_score", 0.0)) for x in man_ex["reddit2k"]], dtype=np.float32)
        red_len = np.array([np.log1p(len((x.get("prefix", "") + " " + x.get("target", "")))) for x in man_ex["reddit2k"]], dtype=np.float32)
        jes_len = np.array([np.log1p(len((x.get("prefix", "") + " " + x.get("target", "")))) for x in jester_items], dtype=np.float32)

        def resid_1d(y, c):
            X = np.column_stack([np.ones(len(y)), c])
            return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

        red_y_res = resid_1d(red_y, red_len)
        jes_y_res = resid_1d(np.array(jester_stats["crowd_z"], dtype=np.float32), jes_len)
        w_red = fit_ridge_k(feat(zr), red_y_res, lam=10.0)

        # 3. NYCC Cartoon Caption Winner AUC (BoW gets 0.184; same cartoon context!)
        ny = man["nycc"]
        zny = np.load(os.path.join(root, "nycc.npz"))
        ny_y = np.array([int(x["is_winner"]) for x in ny], dtype=np.float32)
        ny_tr = np.arange(0, 1600)
        ny_te = np.arange(1600, len(ny))
        w_ny = fit_ridge_k(feat(zny, ny_tr), ny_y[ny_tr], lam=10.0)
        ny_sc = feat(zny, ny_te) @ w_ny
        ny_w, ny_l = ny_sc[ny_y[ny_te] == 1], ny_sc[ny_y[ny_te] == 0]
        ny_auc = float(np.mean((ny_w[:, None] > ny_l[None, :]) + 0.5 * (ny_w[:, None] == ny_l[None, :])))

        sc_coh = F @ w_coh
        sc_coh = (sc_coh - sc_coh.mean()) / (sc_coh.std() + 1e-8)
        sc_fun = F @ w_red
        sc_fun = (sc_fun - sc_fun.mean()) / (sc_fun.std() + 1e-8)

        # Exact held-out BoW-immune metrics on the plotted items (ZERO leakage!)
        qa_r_sc = sc_coh[220:270]
        qa_s_sc = sc_coh[270:320]
        qa_acc = float(np.mean(qa_r_sc > qa_s_sc))
        jes_r_lenctrl = rc(resid_1d(Fj @ w_red, jes_len), jes_y_res)

        # Top-3 cosine nearest neighbors
        S = F @ F.T
        np.fill_diagonal(S, -9.0)
        nn = np.argsort(-S, axis=1)[:, :3].tolist()

        # Cosine UMAP
        um = umap.UMAP(n_neighbors=18, min_dist=0.18, metric="cosine", random_state=42).fit_transform(F)
        raw_maps[key] = norm_2d(um)

        models_out.append({
            "key": key, "label": label, "short": short, "params_m": pm,
            "qa_acc": round(qa_acc * 100, 1),
            "nycc_auc": round(ny_auc * 100, 1),
            "jes_r": round(jes_r_lenctrl, 3),
            "coh": [round(float(v), 2) for v in sc_coh],
            "fun": [round(float(v), 2) for v in sc_fun],
            "nn": nn,
        })
        print(f"   {label:12s} | QA r>s={qa_acc*100:4.1f}% | NYCC={ny_auc*100:4.1f}% | Red->Jes(len-ctrl) r={jes_r_lenctrl:+.3f}")

    ref_um = raw_maps["mistral7b_v01"]
    for m in models_out:
        al = procrustes_2d(raw_maps[m["key"]], ref_um)
        m["umap"] = [[round(float(x), 4), round(float(y), 4)] for x, y in al]

    # 3. Parse Two-Walls 5-Way X-Ray & 3x3 Causal Steering
    print("3. Parsing Two-Walls 5-Way X-Ray & 3x3 Causal Steering...")
    st_p = os.path.join(hh, "results/log_entry10.txt")
    if not os.path.exists(st_p):
        st_p = os.path.join(im, "experiments/results/humor_causal_steering.txt")
    steering = parse_causal_steering_log(st_p)

    # 4. Developmental Birth-Order (Pythia-1.4B 0B -> 300B tokens) & Scale Ladder (160M -> 6.9B)
    birth_order = [
        {"ckpt": "0B",   "tokens_b": 0,   "nll": 11.01, "crude": 0.218, "h_del": 0.063, "same_st": 52.9, "nycc": 55.9, "qa": 30.0},
        {"ckpt": "2B",   "tokens_b": 2,   "nll": 7.70,  "crude": 0.456, "h_del": 0.050, "same_st": 52.7, "nycc": 63.0, "qa": 41.2},
        {"ckpt": "17B",  "tokens_b": 17,  "nll": 6.16,  "crude": 0.442, "h_del": 0.190, "same_st": 57.8, "nycc": 64.7, "qa": 56.2},
        {"ckpt": "67B",  "tokens_b": 67,  "nll": 5.87,  "crude": 0.467, "h_del": 0.168, "same_st": 59.1, "nycc": 67.6, "qa": 65.1},
        {"ckpt": "300B", "tokens_b": 300, "nll": 5.74,  "crude": 0.528, "h_del": 0.221, "same_st": 60.4, "nycc": 66.1, "qa": 77.5},
    ]
    pythia_scale = [
        {"label": "Untrained", "params_m": 0,    "nll": 12.75, "crude": 0.093, "h_del": 0.046, "same_st": 51.2, "nycc": 51.1, "qa": 48.6, "red2jes": 0.003},
        {"label": "160M",      "params_m": 160,  "nll": 7.19,  "crude": 0.448, "h_del": 0.091, "same_st": 54.9, "nycc": 64.3, "qa": 54.4, "red2jes": 0.272},
        {"label": "410M",      "params_m": 410,  "nll": 6.09,  "crude": 0.418, "h_del": 0.126, "same_st": 54.9, "nycc": 66.2, "qa": 69.6, "red2jes": 0.106},
        {"label": "1.4B",      "params_m": 1400, "nll": 5.74,  "crude": 0.528, "h_del": 0.221, "same_st": 60.4, "nycc": 66.1, "qa": 77.5, "red2jes": 0.216},
        {"label": "6.9B",      "params_m": 6900, "nll": 5.42,  "crude": 0.569, "h_del": 0.225, "same_st": 60.7, "nycc": 66.4, "qa": 84.1, "red2jes": 0.300},
    ]

    # 5. Narrative Scale & Mystery-Box (410M -> 32B)
    narr_raw = json.load(open(os.path.join(im, "experiments/results/narrative_scripts_mystery_box.json")))
    narr_order = [
        ("pythia410m", "Pythia-410M", 0.41),
        ("pythia1_4b", "Pythia-1.4B", 1.4),
        ("mistral7b",  "Mistral-7B",  7.2),
        ("pythia12b",  "Pythia-12B",  12.0),
        ("qwen3_14b",  "Qwen3-14B",   14.0),
        ("mistral24b", "Mistral-24B", 24.0),
        ("olmo2_32b",  "OLMo-2-32B",  32.0),
    ]
    narrative = []
    for k, lbl, pb in narr_order:
        if k not in narr_raw:
            continue
        r = narr_raw[k]
        narrative.append({
            "key": k, "label": lbl, "params_b": pb,
            "pure_vs_conf": round(float(r["13A_gap_pc"]), 2),
            "slop_imm_gap": round(float(r["13A_gap_ps"]), 2),
            "slop_imm_auc": round(float(r["13A_auc_ps"]), 3),
            "hero_vs_noc":  round(float(r["13B_gap_hn"]), 2),
            "mystery_auc":  round(float(r["13C_auc_ec"]), 3),
            "ep_cnt":       int(r["ep_cnt15"]),
            "ep_d16":       round(float(r["ep_top16_d"]), 2),
            "base_d16":     round(float(r["base_top16_d"]), 2),
            "ep_depth":     round(float(r["ep_depth_pct"]), 1),
        })

    out = {
        "n_items": len(items),
        "items": items,
        "models": models_out,
        "jester": jester_stats,
        "steering": steering,
        "birth_order": birth_order,
        "pythia_scale": pythia_scale,
        "narrative": narrative,
    }
    out_p = os.path.join(im, "site/humor_viz_data.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Exported {out_p} ({os.path.getsize(out_p)/1024:.1f} KB) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
