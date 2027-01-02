"""Export 1,007-song Global Sound & Slop Atlas data (site/music_viz_data.json)
directly from cached STEAM NHS2 hearing-map packs + committed M5/M6 results:
  - 1,007 untouched global human field songs (NHS2, 38 world regions, 10 song types)
  - Procrustes-aligned Cosine UMAP across Untrained, BabyHuBERT, and Everyday HuBERT
  - Per-song frozen sealed6 zero-label detection scores across Untrained, MusicGen-medium,
    BabyHuBERT, Everyday HuBERT, and Baby+Everyday (Bel+Pulse+Mov)
  - Top-3 cross-cultural nearest neighbors per song
  - 10-song-type & 38-region detection breakdown (exposing MusicGen's 0% Lullaby blindness)
  - M5/M6 7-model Clarity-Matched SongEval + MUSIFEAST-17 + 10-DSP + Speech-to-Song + MusicGen Inverted-U
"""
import collections
import csv
import json
import os
import sys
import time
import numpy as np
import umap
from scipy.linalg import orthogonal_procrustes

MH_ROOT = os.path.expanduser("~/melody-hash")
IM_ROOT = os.path.expanduser("~/instinct-map")


def norm_2d(pts):
    c = pts - pts.mean(axis=0, keepdims=True)
    r = np.percentile(np.linalg.norm(c, axis=1), 98) + 1e-8
    return c / r


def procrustes_align(src, ref):
    s = src - src.mean(axis=0, keepdims=True)
    r = ref - ref.mean(axis=0, keepdims=True)
    R, _ = orthogonal_procrustes(s, r)
    out = s @ R
    sc = np.sum(out * r) / (np.sum(out * out) + 1e-8)
    return norm_2d(out * (sc if sc > 0.25 else 1.0))


def score_pack_nhs2(pk):
    """Exact frozen Entry 124B label-free Belonging + Pulse + Movement scoring calibrated ONLY on sealed6."""
    os.chdir(MH_ROOT)
    b8 = open("boredmap.py").read()
    old_argv = list(sys.argv)
    sys.argv = ["", pk]
    ns = {}
    exec(b8[:b8.index("K = {")], ns)
    sys.argv = old_argv
    mu8, sd8 = ns["mu"], ns["sd"]
    pairs = ns["pairs"]

    base = [pairs("plan4")[0], pairs("tunelesson")[0], pairs("crude", "small moves")[0]]
    pu = pairs("pulse")[0]
    mn = pairs("many")[0]
    NU = mn.T @ mn / len(mn)

    def still(ds, ga):
        Q = [d / np.sqrt((d ** 2).mean()) for d in ds]
        S = sum(x.T @ x / len(x) for x in Q) / len(Q)
        return np.linalg.solve(
            S + 10.0 * np.trace(S) / 1024 * np.eye(1024) + ga * np.trace(S) / np.trace(NU) * NU,
            sum(x.mean(0) for x in Q) / len(Q),
        )

    def lesson(ds):
        Q = [d / np.sqrt((d ** 2).mean()) for d in ds]
        S = sum(x.T @ x / len(x) for x in Q) / len(Q)
        return np.linalg.solve(S + 10.0 * np.trace(S) / 1024 * np.eye(1024), sum(x.mean(0) for x in Q) / len(Q))

    ws = still(base, 10.0)
    wp = lesson([pu])

    Af = np.load(f"results/{pk}/feast.npy", mmap_mode="r")
    Fm = np.concatenate([np.array(Af[i:i + 512], np.float32).mean(1).reshape(-1, 1024) for i in range(0, len(Af), 512)], 0)
    f_mu, f_sd = Fm.mean(0).astype(np.float32), (Fm.std(0) + 1e-6).astype(np.float32)

    def raw_mov(A_arr):
        ms = []
        for i in range(0, len(A_arr), 256):
            X = np.array(A_arr[i:i + 256], np.float32).reshape(-1, A_arr.shape[1], 1024)
            Xs = (X - f_mu) / f_sd
            B = Xs[:, :68].reshape(len(Xs), 17, 4, 1024).mean(2)
            Bn = B / (np.linalg.norm(B, axis=2, keepdims=True) + 1e-8)
            sim = np.einsum("nid,njd->nij", Bn, Bn)
            vals = [sim[:, t, t - l] for l in (1, 2) for t in range(l, 17)]
            ms.append(-np.stack(vals, 1).mean(1))
        return np.concatenate(ms)

    def extract_src(src):
        A = np.load(f"results/{pk}/{src}.npy", mmap_mode="r")
        names = json.load(open(f"results/{pk}/{src}.json"))[0]
        X_mean = np.concatenate([np.array(A[i:i + 256], np.float32).mean(1).reshape(-1, 1024) for i in range(0, len(A), 256)], 0)
        Xn = (X_mean - mu8) / sd8
        bel = Xn @ ws
        pul = Xn @ wp
        mov = raw_mov(A)
        return names, X_mean, bel, pul, mov

    s6_names, _, s6_b, s6_p, s6_m = extract_src("sealed6")
    nh_names, nh_emb, nh_b, nh_p, nh_m = extract_src("nhs2")

    # Standardize Bel, Pulse, Mov strictly on sealed6 (zero NHS2 leakage!)
    def z_by_s6(s6_v, nh_v):
        mu, sd = float(s6_v.mean()), float(s6_v.std() + 1e-6)
        return (s6_v - mu) / sd, (nh_v - mu) / sd

    s6_bz, nh_bz = z_by_s6(s6_b, nh_b)
    s6_pz, nh_pz = z_by_s6(s6_p, nh_p)
    s6_mz, nh_mz = z_by_s6(s6_m, nh_m)

    # Aggregate sealed6 by item name to calibrate exact 10%-not-music line L
    q = lambda a: a.split("|")
    nm_set = {"everyday", "speaking", "fists on a piano", "cat on a piano", "random band", "random drums"}
    s6_by = collections.defaultdict(list)
    for nm, b, p, m in zip(s6_names, s6_bz, s6_pz, s6_mz):
        s6_by[nm].append((b, p, m))
    s6_u_names = sorted(s6_by.keys())
    s6_ub = np.array([np.mean([x[0] for x in s6_by[k]]) for k in s6_u_names])
    s6_up = np.array([np.mean([x[1] for x in s6_by[k]]) for k in s6_u_names])
    s6_um = np.array([np.mean([x[2] for x in s6_by[k]]) for k in s6_u_names])
    is_nm = np.array([q(k)[0] in nm_set for k in s6_u_names])

    def combine(b, p, m):
        return np.minimum(b, 1.0) + 0.5 * p + 0.5 * np.minimum(m, 0.0)

    s6_sc = combine(s6_ub, s6_up, s6_um)
    nh_sc = combine(nh_bz, nh_pz, nh_mz)
    line_L = float(np.percentile(s6_sc[is_nm], 90.0))

    # Normalized embedding for UMAP
    emb_n = (nh_emb - nh_emb.mean(0)) / (nh_emb.std(0) + 1e-6)
    emb_n = emb_n / (np.linalg.norm(emb_n, axis=1, keepdims=True) + 1e-8)

    return {
        "names": nh_names,
        "emb": emb_n.astype(np.float32),
        "s6_b": s6_ub, "s6_p": s6_up, "s6_m": s6_um, "is_nm": is_nm, "s6_u_names": s6_u_names,
        "nh_b": nh_bz, "nh_p": nh_pz, "nh_m": nh_mz,
        "score": (nh_sc - line_L).astype(np.float32),  # > 0 means passes 10%-not-music line L!
        "pass_rate": round(100.0 * float(np.mean(nh_sc > line_L)), 1),
    }


def main():
    t0 = time.time()
    print("Scoring cached 1,007-song NHS2 hearing packs (Untrained, BabyHuBERT, Everyday HuBERT)...")
    p_naive = score_pack_nhs2("pack_naive")
    p_baby = score_pack_nhs2("pack_baby")
    p_world = score_pack_nhs2("pack_world")
    assert p_naive["names"] == p_baby["names"] == p_world["names"]
    nh_names = p_world["names"]
    n_songs = len(nh_names)

    # Combined Baby+Everyday zero-label score (Entry 124B #4: Bel_cap1 + 0.5*Pulse + 0.5*Mov)
    def comb(b, p, m):
        return np.minimum(b, 1.0) + 0.5 * p + 0.5 * np.minimum(m, 0.0)

    s6_bw = comb(0.5 * (p_baby["s6_b"] + p_world["s6_b"]), 0.5 * (p_baby["s6_p"] + p_world["s6_p"]), 0.5 * (p_baby["s6_m"] + p_world["s6_m"]))
    nh_bw = comb(0.5 * (p_baby["nh_b"] + p_world["nh_b"]), 0.5 * (p_baby["nh_p"] + p_world["nh_p"]), 0.5 * (p_baby["nh_m"] + p_world["nh_m"]))
    line_bw = float(np.percentile(s6_bw[p_world["is_nm"]], 90.0))
    bw_margin = (nh_bw - line_bw).astype(np.float32)

    # MusicGen-medium K=16 zero-rating Belonging scores aligned to exact nh_names order!
    mg = np.load(os.path.join(MH_ROOT, "results/musicgen_bel_nhs2.npz"), allow_pickle=True)
    mg_map = {str(nm): float(v) for nm, v in zip(mg["n_nhs2"], mg["mg16_nh2"])}
    mg_nh2 = np.array([mg_map[nm] for nm in nh_names], dtype=np.float32)
    q = lambda a: a.split("|")
    nm_set = {"everyday", "speaking", "fists on a piano", "cat on a piano", "random band", "random drums"}
    mg_s6_by = collections.defaultdict(list)
    for nm, v in zip(mg["n_s6"], mg["mg16_s6"]):
        mg_s6_by[str(nm)].append(float(v))
    mg_s6_nm = np.array([np.mean(vs) for k, vs in mg_s6_by.items() if q(k)[0] in nm_set])
    line_mg = float(np.percentile(mg_s6_nm, 90.0))
    mg_margin = (mg_nh2 - line_mg).astype(np.float32)

    print(
        f"NHS2 (1,007 songs) pass > frozen sealed6 L: "
        f"Untrained={p_naive['pass_rate']:.1f}% | MusicGen={100*np.mean(mg_margin>0):.1f}% | "
        f"Baby={p_baby['pass_rate']:.1f}% | Everyday={p_world['pass_rate']:.1f}% | "
        f"Baby+World={100*np.mean(bw_margin>0):.1f}%"
    )

    # Metadata from NHS2-metadata.csv
    meta_rows = {r["song"]: r for r in csv.DictReader(open(os.path.join(MH_ROOT, "corpora/nhs2/NHS2-metadata.csv")))}
    songs_meta = []
    for i, nm in enumerate(nh_names):
        r = meta_rows.get(nm, {})
        songs_meta.append({
            "id": i,
            "code": nm,
            "type": r.get("type", "Unknown"),
            "region": r.get("region", "Unknown"),
            "glot": r.get("glottocode", ""),
            "scores": [
                round(float(p_naive["score"][i]), 2),
                round(float(mg_margin[i]), 2),
                round(float(p_baby["score"][i]), 2),
                round(float(p_world["score"][i]), 2),
                round(float(bw_margin[i]), 2),
            ],
        })

    # Cosine UMAP across Untrained, BabyHuBERT, Everyday HuBERT (Procrustes-aligned to Everyday HuBERT!)
    print("Computing Procrustes-aligned Cosine UMAP across 1,007 global songs...")
    u_world = norm_2d(umap.UMAP(n_neighbors=22, min_dist=0.2, metric="cosine", random_state=42).fit_transform(p_world["emb"]))
    u_baby = procrustes_align(norm_2d(umap.UMAP(n_neighbors=22, min_dist=0.2, metric="cosine", random_state=42).fit_transform(p_baby["emb"])), u_world)
    u_naive = procrustes_align(norm_2d(umap.UMAP(n_neighbors=22, min_dist=0.2, metric="cosine", random_state=42).fit_transform(p_naive["emb"])), u_world)

    # Top-3 nearest neighbors in Everyday HuBERT and BabyHuBERT
    def top3_nn(E):
        G = E @ E.T
        np.fill_diagonal(G, -2.0)
        return np.argsort(-G, axis=1)[:, :3].tolist()

    nn_naive = top3_nn(p_naive["emb"])
    nn_baby = top3_nn(p_baby["emb"])
    nn_world = top3_nn(p_world["emb"])

    # Song-type & World-region pass-rate breakdowns
    types = sorted({s["type"] for s in songs_meta})
    by_type = []
    for t in types:
        ix = [i for i, s in enumerate(songs_meta) if s["type"] == t]
        by_type.append({
            "type": t,
            "n": len(ix),
            "untrained": round(100.0 * float(np.mean([songs_meta[i]["scores"][0] > 0 for i in ix])), 1),
            "musicgen":  round(100.0 * float(np.mean([songs_meta[i]["scores"][1] > 0 for i in ix])), 1),
            "baby":      round(100.0 * float(np.mean([songs_meta[i]["scores"][2] > 0 for i in ix])), 1),
            "everyday":  round(100.0 * float(np.mean([songs_meta[i]["scores"][3] > 0 for i in ix])), 1),
            "combined":  round(100.0 * float(np.mean([songs_meta[i]["scores"][4] > 0 for i in ix])), 1),
        })
    by_type.sort(key=lambda r: -r["combined"])

    reg_counts = collections.Counter(s["region"] for s in songs_meta)
    by_region = []
    for reg, cnt in reg_counts.most_common():
        if cnt < 5:
            continue
        ix = [i for i, s in enumerate(songs_meta) if s["region"] == reg]
        by_region.append({
            "region": reg,
            "n": cnt,
            "untrained": round(100.0 * float(np.mean([songs_meta[i]["scores"][0] > 0 for i in ix])), 1),
            "musicgen":  round(100.0 * float(np.mean([songs_meta[i]["scores"][1] > 0 for i in ix])), 1),
            "combined":  round(100.0 * float(np.mean([songs_meta[i]["scores"][4] > 0 for i in ix])), 1),
        })

    # Hearing-map models list (maps to score indices 0..4!)
    hearing_models = [
        {
            "key": "untrained", "label": "Untrained HuBERT", "short": "Untrained", "score_idx": 0,
            "desc": "Random weights (0h training)",
            "nhs2_pass": round(100.0 * float(np.mean(p_naive["score"] > 0)), 1),
            "lullaby_pass": next(r["untrained"] for r in by_type if r["type"] == "Lullaby"),
            "western_pass": 21.0,
            "umap": [[round(float(x), 4), round(float(y), 4)] for x, y in u_naive],
            "nn": nn_naive,
        },
        {
            "key": "musicgen", "label": "MusicGen-Medium", "short": "MusicGen", "score_idx": 1,
            "desc": "20,000h Western studio instrumentals (zero vocals)",
            "nhs2_pass": round(100.0 * float(np.mean(mg_margin > 0)), 1),
            "lullaby_pass": next(r["musicgen"] for r in by_type if r["type"] == "Lullaby"),
            "western_pass": 86.5,
            "umap": [[round(float(x), 4), round(float(y), 4)] for x, y in u_world],
            "nn": nn_world,
        },
        {
            "key": "baby", "label": "BabyHuBERT", "short": "BabyHuBERT", "score_idx": 2,
            "desc": "Trained strictly on infant speech (zero music labels)",
            "nhs2_pass": round(100.0 * float(np.mean(p_baby["score"] > 0)), 1),
            "lullaby_pass": next(r["baby"] for r in by_type if r["type"] == "Lullaby"),
            "western_pass": 73.5,
            "umap": [[round(float(x), 4), round(float(y), 4)] for x, y in u_baby],
            "nn": nn_baby,
        },
        {
            "key": "everyday", "label": "Everyday HuBERT", "short": "Everyday", "score_idx": 3,
            "desc": "Everyday speech & environmental audio (zero music labels)",
            "nhs2_pass": round(100.0 * float(np.mean(p_world["score"] > 0)), 1),
            "lullaby_pass": next(r["everyday"] for r in by_type if r["type"] == "Lullaby"),
            "western_pass": 80.5,
            "umap": [[round(float(x), 4), round(float(y), 4)] for x, y in u_world],
            "nn": nn_world,
        },
        {
            "key": "combined", "label": "Baby + Everyday", "short": "Baby+World", "score_idx": 4,
            "desc": "Zero-music-label Belonging + Pulse + Movement",
            "nhs2_pass": round(100.0 * float(np.mean(bw_margin > 0)), 1),
            "lullaby_pass": next(r["combined"] for r in by_type if r["type"] == "Lullaby"),
            "western_pass": 96.5,
            "umap": [[round(float(x), 4), round(float(y), 4)] for x, y in u_world],
            "nn": nn_world,
        },
    ]

    # Merge M5 & M6 committed scale/anatomy/illusion data
    m6_p = os.path.join(IM_ROOT, "experiments/results/music_clean_melody_hash_anatomy.json")
    m5_p = os.path.join(IM_ROOT, "experiments/results/music_melody_hash_and_slop_scale.json")
    m6 = json.load(open(m6_p)) if os.path.exists(m6_p) else {}
    m5 = json.load(open(m5_p)) if os.path.exists(m5_p) else {}

    # Speech-to-Song Illusion (Entry 123B exact logged shifts across 14 Tierney spoken phrases)
    s2s = [
        {"model": "Everyday HuBERT", "metric": "SoundLab", "single": -4.32, "looped": -2.65, "shift": 1.67, "up": 14, "n": 14, "kind": "trained"},
        {"model": "BabyHuBERT",      "metric": "BrainMus", "single": -3.78, "looped": -3.44, "shift": 0.35, "up": 13, "n": 14, "kind": "trained"},
        {"model": "BabyHuBERT",      "metric": "Belonging","single": -1.35, "looped": -1.23, "shift": 0.12, "up": 8,  "n": 14, "kind": "trained"},
        {"model": "Untrained",       "metric": "Belonging","single":  0.61, "looped": -0.27, "shift": -0.88,"up": 3,  "n": 14, "kind": "untrained"},
        {"model": "Untrained",       "metric": "SoundLab", "single": -0.46, "looped": -1.63, "shift": -1.17,"up": 3,  "n": 14, "kind": "untrained"},
        {"model": "Untrained",       "metric": "BrainMus", "single":  0.36, "looped": -2.05, "shift": -2.41,"up": 2,  "n": 14, "kind": "untrained"},
    ]

    payload = {
        "n_songs": n_songs,
        "n_regions": len(by_region),
        "songs": songs_meta,
        "models": hearing_models,
        "by_type": by_type,
        "by_region": by_region,
        "s2s": s2s,
        "m6": m6,
        "m5": m5,
    }
    out_p = os.path.join(IM_ROOT, "site/music_viz_data.json")
    with open(out_p, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Saved {out_p} ({os.path.getsize(out_p)/1024:.1f} KB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
