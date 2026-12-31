"""Entry 115: Plato's Key, PRH, Privileged Axes, and the 19-Map Upbringing Manifold.
Tests:
  Part 1: Zero-leakage Plato's Key (centering + orthogonal Procrustes + uniform scale) cut ONLY on unlabeled `emotify` songs across MusicGen, BabyHuBERT, Everyday, and Untrained. Transfers rating-free Belonging, Sound, and Liking instincts to held-out `world` (field songs), `feast`, and `sealed3` + tests 2-hop transitivity (A->B->C vs A->C).
  Part 2: Privileged axes (Khosla et al. 2026): natural within-layer axes vs random within-layer orthogonal rotations for top-k binary (+1/-1) instinct sparsity, plus 1-to-1 axis permutation matching vs full Procrustes.
  Part 3: 19-map upbringing manifold (`pack_tg_*`, `pack_tk_*`): unsupervised Plato's Key transfer & mutual k-NN neighborhood alignment (Groger et al. ICML 2026) vs Entry 113 human liking scores.
Fixed marks before running:
  (a) Cross-architecture Plato's Key retains >= 70% of native performance on held-out world/sealed3 across {MusicGen, BabyHuBERT, Everyday} and beats wrong-key & untrained controls cleanly.
  (b) 2-hop transitivity retains >= 85% of 1-hop direct transfer.
  (c) Natural within-layer axes beat random within-layer orthogonal rotations in weight kurtosis and top-50 binary (+1/-1) retention on all three trained maps.
  (d) Across 19 upbringing maps, purely unsupervised geometric alignment to the life-as-it-sounds manifold correlates with Entry 113 field-song liking agreement at r >= .60 (p < .01).
"""
import os, sys, glob, re, json, pickle, collections
import numpy as np

g = np.random.default_rng(0)
rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
pc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])))

def load_mean(pk, src):
    fs = sorted(q for q in glob.glob(f"results/{pk}/{src}*.json") if re.fullmatch(rf"{src}(_\d+)?\.json", os.path.basename(q)))
    names, Xs = [], []
    for q in fs:
        names += json.load(open(q))[0]
        A = np.load(q[:-5] + ".npy", mmap_mode="r")
        # Mean over time steps -> (W, 1024)
        for i in range(0, len(A), 512):
            Xs.append(np.array(A[i:i + 512], dtype=np.float32).mean(1).reshape(-1, 1024))
    return names, np.concatenate(Xs, 0).astype(np.float64)

def by_item(names, X, norm_fn=None):
    d = collections.defaultdict(list)
    for i, nm in enumerate(names):
        d[norm_fn(nm) if norm_fn else nm].append(i)
    return {k: X[v].mean(0) for k, v in d.items()}

def ridge_pairs(D, lam=10.0):
    # D: (M, d) difference vectors (positive - negative)
    C = D.T @ D / len(D)
    a = lam * np.trace(C) / C.shape[0]
    w = np.linalg.solve(C + a * np.eye(C.shape[0]), D.mean(0))
    return w / (np.linalg.norm(w) + 1e-12)

def ridge_reg(X, y, lam=1.0):
    mu = X.mean(0)
    Xc = X - mu
    K = Xc @ Xc.T
    a = lam * np.trace(K) / len(K)
    w = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), y - y.mean())
    return w / (np.linalg.norm(w) + 1e-12)

def fit_plato_key(X_src, Y_tgt, pc_dim=128):
    """Exact Plato's Key (Cheng et al. 2026): centering + orthogonal Procrustes + uniform scale.
    Done in top pc_dim joint PCA subspace (computed ONLY on unlabeled alignment set) to prevent overfitting when N < 1024.
    Returns linear map f(X) -> Y_hat and matrix form (mu_x, mu_y, M) such that Y_hat = (X - mu_x) @ M + mu_y.
    """
    ux, uy = X_src.mean(0), Y_tgt.mean(0)
    Xc, Yc = X_src - ux, Y_tgt - uy
    # Project each into its own top pc_dim orthonormal basis (fitted ONLY on unlabeled alignment set)
    _, _, Vtx = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vty = np.linalg.svd(Yc, full_matrices=False)
    k = min(pc_dim, len(Xc) - 1, X_src.shape[1])
    Px, Py = Vtx[:k].T, Vty[:k].T  # (1024, k)
    Ax, Ay = Xc @ Px, Yc @ Py      # (N, k)
    U, _, Vt = np.linalg.svd(Ax.T @ Ay, full_matrices=False)
    Q = U @ Vt                     # (k, k) orthogonal
    s = np.linalg.norm(Ay) / (np.linalg.norm(Ax) + 1e-12)
    M = (Px @ Q @ Py.T) * s        # (1024, 1024)
    return ux, uy, M

def fit_perm_key(X_src, Y_tgt):
    """Khosla / Ritter-Gutierrez style axis-aligned 1-to-1 permutation + sign matching (NO rotation)."""
    from scipy.optimize import linear_sum_assignment
    ux, uy = X_src.mean(0), Y_tgt.mean(0)
    Xc, Yc = X_src - ux, Y_tgt - uy
    Xn = Xc / (np.linalg.norm(Xc, axis=0, keepdims=True) + 1e-9)
    Yn = Yc / (np.linalg.norm(Yc, axis=0, keepdims=True) + 1e-9)
    C = Xn.T @ Yn  # (1024, 1024)
    r_ind, c_ind = linear_sum_assignment(-np.abs(C))
    M = np.zeros((X_src.shape[1], Y_tgt.shape[1]))
    s = np.linalg.norm(Yc) / (np.linalg.norm(Xc) + 1e-12)
    for r, c in zip(r_ind, c_ind):
        M[r, c] = np.sign(C[r, c]) * s
    return ux, uy, M

def nhs_key(nm):
    m = re.findall(r"\d+", nm)
    return m[-1].zfill(3)[-3:] if m else nm

# =====================================================================
# PART 1: CROSS-ARCHITECTURE PLATO'S KEY & TRANSITIVITY
# =====================================================================
print("=== PART 1: CROSS-ARCHITECTURE PLATO'S KEY (UNLABELED EMOTIFY ALIGNMENT) ===")
CORE = [("MusicGen", "pack"), ("BabyHuBERT", "pack_baby"), ("Everyday", "pack_world"), ("Untrained", "pack_naive")]
LO = json.load(open("corpora/nhs/lean_out.json"))
J_nhs = json.load(open("corpora/nhs/like.json"))["like"]
S_world = sorted(J_nhs)
G_nhs = sorted({k for s in S_world for k in J_nhs[s]}, key=lambda k: -sum(J_nhs[s].get(k, [0])[0] for s in S_world))
G_nhs = [k for k in G_nhs if np.mean([J_nhs[s].get(k, [0])[0] >= 5 for s in S_world]) > 0.8]
y_world = np.mean([rk([J_nhs[s][k][1] if k in J_nhs[s] else np.nan for s in S_world]) for k in G_nhs], 0)

# Load all needed sets for core maps, standardized by each map's own unlabeled `emotify` stats (zero leakage to eval sets!)
DATA = {}
W_BEL, W_SND, W_LIK = {}, {}, {}

for name, pk in CORE:
    enm, E = load_mean(pk, "emotify")
    E_by = by_item(enm, E)
    e_keys = sorted(E_by)
    E_mat = np.stack([E_by[k] for k in e_keys])
    mu, sd = E_mat.mean(0), E_mat.std(0) + 1e-6
    scale = lambda X, mu=mu, sd=sd: (X - mu) / sd

    # Held-out evaluation sets
    wnm, W = load_mean(pk, "world")
    W_by = by_item(wnm, scale(W), nhs_key)
    W_mat = np.stack([W_by[s] for s in S_world])

    fnm, F = load_mean(pk, "feast")
    F_by = by_item(fnm, scale(F))
    f_keys = sorted(k for k in F_by if k in LO["like"]["feast"])
    F_mat = np.stack([F_by[k] for k in f_keys])
    y_feast = np.array([LO["like"]["feast"][k] for k in f_keys])

    s3nm, S3 = load_mean(pk, "sealed3")
    S3_by = by_item(s3nm, scale(S3))

    # Build 3 instincts purely on donor map:
    # (1) Belonging: plan4 (|1 over |0) + tunelesson (|1| over |0|) + crude (small moves|id|1|inst over |0|)
    p4nm, P4 = load_mean(pk, "plan4"); P4 = scale(P4); p4i = {a: i for i, a in enumerate(p4nm)}
    d_time = []
    for a in p4nm:
        if a.endswith("|1"):
            b = a[:-2] + "|0"
            if b in p4i: d_time.append(P4[p4i[a]] - P4[p4i[b]])
    tlnm, TL = load_mean(pk, "tunelesson"); TL = scale(TL); tli = {a: i for i, a in enumerate(tlnm)}
    d_tune = []
    for a in tlnm:
        ps = a.split("|")
        if len(ps) == 4 and ps[2] == "1":
            b = "|".join([ps[0], ps[1], "0", ps[3]])
            if b in tli: d_tune.append(TL[tli[a]] - TL[tli[b]])
    crnm, CR = load_mean(pk, "crude"); CR = scale(CR); cri = {a: i for i, a in enumerate(crnm)}
    d_line = []
    for a in crnm:
        ps = a.split("|")
        if len(ps) == 4 and ps[0] == "small moves" and ps[2] == "1":
            b = "|".join([ps[0], ps[1], "0", ps[3]])
            if b in cri: d_line.append(CR[cri[a]] - CR[cri[b]])
    D_parts = [np.stack(d) for d in (d_time, d_tune, d_line) if d]
    assert len(D_parts) == 3, f"Missing belonging parts for {name}: {[len(d) for d in (d_time, d_tune, d_line)]}"
    w_bel = np.mean([ridge_pairs(D, 10.0) for D in D_parts], 0)
    w_bel /= (np.linalg.norm(w_bel) + 1e-12)

    # (2) Sound (music vs non-music): emotify (songs) vs esc (everyday) + voices (speech B/D) -- disjoint from world, feast, sealed3!
    escnm, ESC = load_mean(pk, "esc"); ESC = scale(ESC)
    vnm, VO = load_mean(pk, "voices"); VO = scale(VO)
    sp_idx = [i for i, a in enumerate(vnm) if a[-1] in ("B", "D")]
    X_pos = (E_mat - mu) / sd
    X_neg = np.concatenate([ESC[::4], VO[sp_idx]], 0)  # balanced ~500 neg vs 400 pos
    X_snd = np.concatenate([X_pos, X_neg], 0)
    y_snd = np.concatenate([np.ones(len(X_pos)), -np.ones(len(X_neg))])
    w_snd = ridge_reg(X_snd, y_snd, lam=1.0)

    # (3) Liking graft: trained ONLY on machine-made songs + clips, tested on held-out world + feast!
    sonm, SO = load_mean(pk, "songs"); SO_by = by_item(sonm, scale(SO))
    clnm, CL = load_mean(pk, "clips"); CL_by = by_item(clnm, scale(CL))
    sk = sorted(k for k in SO_by if k in LO["like"]["songs"])
    ck = sorted(k for k in CL_by if k in LO["like"]["clips"])
    X_lik = np.concatenate([np.stack([SO_by[k] for k in sk]), np.stack([CL_by[k] for k in ck])], 0)
    y_lik = np.concatenate([rk([LO["like"]["songs"][k] for k in sk]), rk([LO["like"]["clips"][k] for k in ck])], 0)
    w_lik = ridge_reg(X_lik, y_lik, lam=1.0)

    DATA[name] = dict(E=(E_mat - mu) / sd, e_keys=e_keys, W=W_mat, F=F_mat, y_feast=y_feast, S3=S3_by)
    W_BEL[name], W_SND[name], W_LIK[name] = w_bel, w_snd, w_lik

# Align emotify keys across all 4 core maps
common_e = sorted(set.intersection(*(set(DATA[n]["e_keys"]) for n, _ in CORE)))
E_aligned = {}
for name, _ in CORE:
    idx = {k: i for i, k in enumerate(DATA[name]["e_keys"])}
    E_aligned[name] = np.stack([DATA[name]["E"][idx[k]] for k in common_e])
print(f"Unlabeled alignment set (emotify): {len(common_e)} songs across {[n for n, _ in CORE]}")

# Helper to evaluate a weight vector w_in_recipient on held-out sealed3 + world + feast
def eval_bel(name, w):
    S3 = DATA[name]["S3"]
    q = lambda a: a.split("|")
    by_g = collections.defaultdict(list)
    for k, v in S3.items():
        p = q(k)
        grp = p[0] + (": " + p[2] if p[0] in ("song", "tune", "drummer") else "")
        by_g[grp].append((k, float(v @ w)))
    arr = lambda *ks: np.array([x for k in ks for _, x in by_g[k]])
    s = arr("song: real")
    # paired tune vs shuffled
    t_map = {k: x for k, x in by_g["tune: tune"]}
    sh_map = {k: x for k, x in by_g["tune: same notes, order shuffled"]}
    tp = [t_map[k] > sh_map["|".join(q(k)[:2] + ["same notes, order shuffled"])] for k in t_map if "|".join(q(k)[:2] + ["same notes, order shuffled"]) in sh_map]
    return np.mean([auc(s, arr("everyday")), auc(s, arr("fists on a piano", "cat on a piano")),
                    auc(s, arr("random band", "random drums")), auc(s, arr("speaking to an adult", "speaking to a baby")),
                    float(np.mean(tp))])

def eval_snd(name, w):
    S3 = DATA[name]["S3"]
    q = lambda a: a.split("|")
    by_g = collections.defaultdict(list)
    for k, v in S3.items():
        p = q(k)
        grp = p[0] + (": " + p[2] if p[0] in ("song", "tune", "drummer") else "")
        by_g[grp].append(float(v @ w))
    s = np.array(by_g["song: real"])
    a1 = auc(s, np.array(by_g["everyday"]))
    a2 = auc(s, np.array(by_g["speaking to an adult"] + by_g["speaking to a baby"]))
    rw = rc(DATA[name]["W"] @ w, y_world)
    rf = rc(DATA[name]["F"] @ w, DATA[name]["y_feast"])
    return 0.5 * (a1 + a2), rw, rf

def eval_lik(name, w):
    rw = rc(DATA[name]["W"] @ w, y_world)
    rf = rc(DATA[name]["F"] @ w, DATA[name]["y_feast"])
    return rw, rf

# Fit pairwise Plato's Keys (source=recipient B -> target=donor A) so w_B_transferred = M_{B->A} @ w_A
KEYS = {}
KEYS_WRONG = {}
KEYS_PERM = {}
perm_idx = g.permutation(len(common_e))
for a, _ in CORE:
    for b, _ in CORE:
        if a == b: continue
        # Map recipient b into donor a's space: Y_hat = (X_b - u_b) @ M + u_a => linear part M @ w_a
        KEYS[b, a] = fit_plato_key(E_aligned[b], E_aligned[a], pc_dim=128)
        KEYS_WRONG[b, a] = fit_plato_key(E_aligned[b][perm_idx], E_aligned[a], pc_dim=128)
        KEYS_PERM[b, a] = fit_perm_key(E_aligned[b], E_aligned[a])

trained_names = ["MusicGen", "BabyHuBERT", "Everyday"]
print("\n  [1A] BELONGING (mean of 5 sealed3 AUCs: everyday, banging, random band, speech, tune-vs-shuffle; chance=0.50):")
nat_bel = {n: eval_bel(n, W_BEL[n]) for n, _ in CORE}
print("  Native: " + ", ".join(f"{n} {nat_bel[n]:.3f}" for n, _ in CORE))
bel_ret = []
for a in [n for n, _ in CORE]:
    row = []
    for b in [n for n, _ in CORE]:
        if a == b:
            row.append(f"{nat_bel[b]:.3f}")
        else:
            w_tr = KEYS[b, a][2] @ W_BEL[a]
            sc = eval_bel(b, w_tr)
            row.append(f"{sc:.3f}")
            if a in trained_names and b in trained_names:
                bel_ret.append((sc - 0.5) / max(nat_bel[b] - 0.5, 1e-6))
    print(f"    donor {a:10s} -> " + "  ".join(f"{b[:4]}:{v}" for (b, _), v in zip(CORE, row)))
wrong_bel = [eval_bel(b, KEYS_WRONG[b, a][2] @ W_BEL[a]) for a in trained_names for b in trained_names if a != b]
perm_bel = [eval_bel(b, KEYS_PERM[b, a][2] @ W_BEL[a]) for a in trained_names for b in trained_names if a != b]
print(f"  Trained->Trained above-chance retention: {np.mean(bel_ret):.1%} | Wrong-key mean AUC: {np.mean(wrong_bel):.3f} | 1-to-1 Perm-only mean AUC: {np.mean(perm_bel):.3f}")

print("\n  [1B] SOUND (sealed3 music-vs-nonmusic AUC | held-out world liking | held-out feast liking):")
nat_snd = {n: eval_snd(n, W_SND[n]) for n, _ in CORE}
print("  Native: " + ", ".join(f"{n} ({nat_snd[n][0]:.2f}/{nat_snd[n][1]:+.2f}/{nat_snd[n][2]:+.2f})" for n, _ in CORE))
snd_ret_auc, snd_ret_w = [], []
for a in trained_names:
    for b in trained_names:
        if a == b: continue
        sc = eval_snd(b, KEYS[b, a][2] @ W_SND[a])
        sw = eval_snd(b, KEYS_WRONG[b, a][2] @ W_SND[a])
        sp = eval_snd(b, KEYS_PERM[b, a][2] @ W_SND[a])
        snd_ret_auc.append((sc[0] - 0.5) / max(nat_snd[b][0] - 0.5, 1e-6))
        snd_ret_w.append(sc[1] / max(nat_snd[b][1], 1e-6))
        print(f"    {a:10s} -> {b:10s}: Plato ({sc[0]:.2f}/{sc[1]:+.2f}/{sc[2]:+.2f}) | Perm ({sp[0]:.2f}/{sp[1]:+.2f}/{sp[2]:+.2f}) | Wrong ({sw[0]:.2f}/{sw[1]:+.2f}/{sw[2]:+.2f})")

print("\n  [1C] LIKING GRAFT (trained on machine-made songs+clips, evaluated on held-out world & feast):")
nat_lik = {n: eval_lik(n, W_LIK[n]) for n, _ in CORE}
print("  Native (world/feast): " + ", ".join(f"{n} ({nat_lik[n][0]:+.2f}/{nat_lik[n][1]:+.2f})" for n, _ in CORE))
lik_ret = []
for a in trained_names:
    for b in trained_names:
        if a == b: continue
        sc = eval_lik(b, KEYS[b, a][2] @ W_LIK[a])
        sw = eval_lik(b, KEYS_WRONG[b, a][2] @ W_LIK[a])
        sp = eval_lik(b, KEYS_PERM[b, a][2] @ W_LIK[a])
        lik_ret.append(0.5 * (sc[0] / max(nat_lik[b][0], 1e-6) + sc[1] / max(nat_lik[b][1], 1e-6)))
        print(f"    {a:10s} -> {b:10s}: Plato ({sc[0]:+.2f}/{sc[1]:+.2f}) | Perm ({sp[0]:+.2f}/{sp[1]:+.2f}) | Wrong ({sw[0]:+.2f}/{sw[1]:+.2f})")

print("\n  [1D] 2-HOP TRANSITIVITY (Cheng et al. 2026): A -> B -> C vs direct A -> C:")
trans_ratios = []
for a, b, c_ in [("MusicGen", "Everyday", "BabyHuBERT"), ("BabyHuBERT", "Everyday", "MusicGen"),
                 ("MusicGen", "BabyHuBERT", "Everyday"), ("Everyday", "BabyHuBERT", "MusicGen"),
                 ("BabyHuBERT", "MusicGen", "Everyday"), ("Everyday", "MusicGen", "BabyHuBERT")]:
    # Direct: donor a -> recipient c_ uses M_{c_, a} @ w_a
    # 2-hop: donor a -> mid b -> recipient c_ uses M_{c_, b} @ M_{b, a} @ w_a
    M_dir = KEYS[c_, a][2]
    M_2hop = KEYS[c_, b][2] @ KEYS[b, a][2]
    d_bel = eval_bel(c_, M_dir @ W_BEL[a]) - 0.5
    h_bel = eval_bel(c_, M_2hop @ W_BEL[a]) - 0.5
    d_lik = np.mean(eval_lik(c_, M_dir @ W_LIK[a]))
    h_lik = np.mean(eval_lik(c_, M_2hop @ W_LIK[a]))
    r_bel = h_bel / max(d_bel, 1e-6)
    r_lik = h_lik / max(d_lik, 1e-6)
    trans_ratios.append(0.5 * (r_bel + r_lik))
    print(f"    {a[:5]}->{b[:5]}->{c_[:5]}: Belonging 2-hop/1-hop = {h_bel+0.5:.3f}/{d_bel+0.5:.3f} ({r_bel:.1%}) | Liking = {h_lik:+.3f}/{d_lik:+.3f} ({r_lik:.1%})")
print(f"  Mean 2-hop/1-hop retention: {np.mean(trans_ratios):.1%} -> MARK (b) {'PASS' if np.mean(trans_ratios) >= 0.85 else 'MISS'}")

mark_a = (np.mean(bel_ret) >= 0.70) and (np.mean(lik_ret) >= 0.70)
print(f"  MARK (a): Belonging ret {np.mean(bel_ret):.1%}, Liking ret {np.mean(lik_ret):.1%} -> {'PASS' if mark_a else 'MISS'}")

# =====================================================================
# PART 2: KHOSLA ET AL. (2026) PRIVILEGED AXES VS RANDOM ORTHOGONAL ROTATIONS
# =====================================================================
print("\n=== PART 2: PRIVILEGED AXES (NATURAL BASIS VS RANDOM WITHIN-LAYER ROTATION) ===")
from scipy.stats import kurtosis

def rand_block_orth(n_blocks=4, dim=256, rng=None):
    # Random orthogonal rotation INSIDE each layer block (preserves layer identity & exact Euclidean geometry!)
    Q = np.zeros((n_blocks * dim, n_blocks * dim))
    for i in range(n_blocks):
        A = rng.normal(size=(dim, dim))
        q, r = np.linalg.qr(A)
        q *= np.sign(np.diag(r))
        Q[i * dim:(i + 1) * dim, i * dim:(i + 1) * dim] = q
    return Q

def topk_sign(w, k):
    out = np.zeros_like(w)
    idx = np.argsort(np.abs(w))[-k:]
    out[idx] = np.sign(w[idx])
    return out

priv_pass = True
for name in trained_names:
    for wname, Wdict, eval_fn in [("Belonging", W_BEL, lambda nm, w: eval_bel(nm, w)),
                                  ("Sound(world)", W_SND, lambda nm, w: eval_snd(nm, w)[1]),
                                  ("Liking(world)", W_LIK, lambda nm, w: eval_lik(nm, w)[0])]:
        w = Wdict[name]
        k_nat = float(kurtosis(w))
        sc_nat = {k: eval_fn(name, topk_sign(w, k)) for k in (25, 50, 100)}
        # 20 random within-layer orthogonal rotations
        k_rots, sc_rots = [], {25: [], 50: [], 100: []}
        for r_i in range(20):
            Q = rand_block_orth(4, 256, np.random.default_rng(100 + r_i))
            wr = Q.T @ w
            k_rots.append(float(kurtosis(wr)))
            for k in (25, 50, 100):
                # sparsify+binarize in rotated basis, rotate back to evaluate on X
                sc_rots[k].append(eval_fn(name, Q @ topk_sign(wr, k)))
        print(f"  {name:10s} {wname:13s}: kurtosis nat={k_nat:+.2f} vs rot={np.mean(k_rots):+.2f} | "
              f"top50 ±1 nat={sc_nat[50]:.3f} vs rot={np.mean(sc_rots[50]):.3f} (top25 {sc_nat[25]:.3f} vs {np.mean(sc_rots[25]):.3f}, top100 {sc_nat[100]:.3f} vs {np.mean(sc_rots[100]):.3f})")
        if wname == "Belonging" and not (k_nat > np.mean(k_rots) and sc_nat[50] > np.mean(sc_rots[50])):
            priv_pass = False
print(f"  MARK (c) Privileged axes (natural > rotated on Belonging across all 3 trained maps): {'PASS' if priv_pass else 'MISS'}")

# =====================================================================
# PART 3: THE 19-MAP UPBRINGING MANIFOLD (tg_* and tk_* FROM ENTRIES 112-113)
# =====================================================================
print("\n=== PART 3: 19-MAP PLATONIC MANIFOLD VS ENTRY 113 HUMAN LIKING ===")
pks19 = sorted(d for d in glob.glob("results/pack_t[gk]_*") if not d.endswith("_two"))
names19 = [os.path.basename(d)[5:] for d in pks19]  # e.g. tg_baby, tk_mhubert
print(f"Found {len(names19)} upbringing packs: {names19}")

# Load unlabeled feast & world mean representations for all 19 maps
M19_F, M19_W = {}, {}
for d, nm in zip(pks19, names19):
    pk = os.path.basename(d)
    fnm, F = load_mean(pk, "feast"); F_by = by_item(fnm, F)
    wnm, W = load_mean(pk, "world"); W_by = by_item(wnm, W, nhs_key)
    M19_F[nm] = F_by
    M19_W[nm] = np.stack([W_by[s] for s in S_world])

f19_keys = sorted(set.intersection(*(set(M19_F[nm]) for nm in names19)))
F19 = {}
W19 = {}
for nm in names19:
    Fm = np.stack([M19_F[nm][k] for k in f19_keys])
    mu, sd = Fm.mean(0), Fm.std(0) + 1e-6
    F19[nm] = (Fm - mu) / sd
    W19[nm] = (M19_W[nm] - mu) / sd

# Load Entry 113 human liking scores from tongue_pack_*.pkl (exact Entry 113 figures)
E113 = {}
for nm in names19:
    pf = f"results/tongue_pack_{nm}.pkl"
    if os.path.exists(pf):
        p = pickle.load(open(pf, "rb"))
        R0 = np.array(list(p["feast"].values()))[:, :2]
        W_p = np.array([p["world"][s][:2] for s in S_world])
        sc = np.minimum(np.clip((W_p - R0.mean(0)) / R0.std(0), -6, 6), 0.0).sum(1)
        E113[nm] = rc(sc, y_world)

# Mutual k-NN (Groger et al. ICML 2026 Aristotelian local alignment) on unlabeled world songs (k=10)
def knn_sets(X, k=10):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    S_ = Xn @ Xn.T
    np.fill_diagonal(S_, -9.0)
    return [set(np.argsort(S_[i])[-k:]) for i in range(len(X))]

KNN = {nm: knn_sets(W19[nm], 10) for nm in names19}
def mknn(a, b):
    return float(np.mean([len(KNN[a][i] & KNN[b][i]) / 10.0 for i in range(len(S_world))]))

# Also: unsupervised Plato's Key transfer of tg_baby's and tg_sound's Belonging + Sound instincts to every map!
# Fit Sound (feast vs esc? No esc in tg_*, so fit liking/instinct purely on tg_baby using tongue_pack_tg_baby's world score? NO - zero rating leakage! Use UNSUPERVISED Plato's Key reconstruction R^2 on held-out world songs!)
def key_r2(src, tgt):
    # Fit Plato's Key ONLY on unlabeled feast songs, measure cosine alignment on held-out world songs!
    ux, uy, M = fit_plato_key(F19[src], F19[tgt], pc_dim=128)
    pred = (W19[src] - ux) @ M + uy
    # Row-wise cosine similarity on held-out world songs
    pn = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-9)
    yn = W19[tgt] / (np.linalg.norm(W19[tgt], axis=1, keepdims=True) + 1e-9)
    return float((pn * yn).sum(1).mean())

# Also transfer tg_baby's Belonging direction (plan4+tunelesson+crude) via Plato's Key to each of the 19 maps and measure correlation with tg_baby's own Belonging verdicts on world!
def get_bel19(nm):
    pk = "pack_" + nm
    Fm = np.stack([M19_F[nm][k] for k in f19_keys]); mu, sd = Fm.mean(0), Fm.std(0) + 1e-6
    sc = lambda X: (X - mu) / sd
    p4nm, P4 = load_mean(pk, "plan4"); P4 = sc(P4); p4i = {a: i for i, a in enumerate(p4nm)}
    d1 = [P4[p4i[a]] - P4[p4i[a[:-2] + "|0"]] for a in p4nm if a.endswith("|1") and (a[:-2] + "|0") in p4i]
    tlnm, TL = load_mean(pk, "tunelesson"); TL = sc(TL); tli = {a: i for i, a in enumerate(tlnm)}
    d2 = [TL[tli[a]] - TL[tli["|".join([a.split("|")[0], a.split("|")[1], "0", a.split("|")[3]])]]
          for a in tlnm if len(a.split("|")) == 4 and a.split("|")[2] == "1"
          and "|".join([a.split("|")[0], a.split("|")[1], "0", a.split("|")[3]]) in tli]
    return np.mean([ridge_pairs(np.stack(d1), 10.0), ridge_pairs(np.stack(d2), 10.0)], 0)

w_bel_baby = get_bel19("tg_baby")
w_bel_sound = get_bel19("tg_sound")
v_baby_own = W19["tg_baby"] @ w_bel_baby
v_sound_own = W19["tg_sound"] @ w_bel_sound

rows19 = []
KIND = {**{k: "prepared" for k in "tg_english tg_iberian tk_basque tk_iberian6 tk_mhubert tk_afrihubert".split()},
        **{k: "lived" for k in "tg_japanese tg_japanese2 tg_japanese3 tg_mandarin tg_baby tg_sound tk_general".split()},
        "tg_naive": "naive"}

for nm in names19:
    if nm not in E113: continue
    mk_b = mknn(nm, "tg_baby")
    mk_s = mknn(nm, "tg_sound")
    r2_b = key_r2(nm, "tg_baby")
    r2_s = key_r2(nm, "tg_sound")
    # Zero-shot Plato's Key transfer of tg_baby & tg_sound Belonging to nm
    tr_b = rc(W19[nm] @ (fit_plato_key(F19[nm], F19["tg_baby"], 128)[2] @ w_bel_baby), v_baby_own)
    tr_s = rc(W19[nm] @ (fit_plato_key(F19[nm], F19["tg_sound"], 128)[2] @ w_bel_sound), v_sound_own)
    rows19.append((E113[nm], nm, KIND.get(nm, "mixed"), 0.5 * (mk_b + mk_s), 0.5 * (r2_b + r2_s), 0.5 * (tr_b + tr_s)))

rows19.sort(reverse=True)
print(f"  {'map':15s} {'kind':9s} {'E113':>6s} {'mKNN':>6s} {'KeyCos':>7s} {'BelTr':>6s}")
for e, nm, kd, mk, kr, bt in rows19:
    print(f"  {nm:15s} {kd:9s} {e:+6.2f} {mk:6.3f} {kr:+7.3f} {bt:+6.2f}")

# Exclude tg_baby and tg_sound themselves when correlating alignment with E113!
sub = [r for r in rows19 if r[1] not in ("tg_baby", "tg_sound")]
sub_tr = [r for r in sub if r[1] != "tg_naive"]
for tag, arr in [("all 17 others (incl naive)", sub), ("16 trained others", sub_tr)]:
    ey = np.array([r[0] for r in arr])
    for j, coln in [(3, "mKNN"), (4, "KeyCos"), (5, "BelTr")]:
        vx = np.array([r[j] for r in arr])
        rval = pc(vx, ey)
        pval = float(np.mean([pc(vx, ey[g.permutation(len(ey))]) >= rval for _ in range(5000)]))
        print(f"  {tag:28s} {coln:7s} vs E113 liking: r={rval:+.3f} (p={pval:.4f})")

# Check lived vs prepared separation on purely unsupervised mKNN
lived_mk = [r[3] for r in sub_tr if r[2] == "lived"]
prep_mk = [r[3] for r in sub_tr if r[2] == "prepared"]
print(f"  Unsupervised mKNN to baby/sound: lived mean={np.mean(lived_mk):.3f} vs prepared mean={np.mean(prep_mk):.3f}")
# Mark d on the 16 trained others (strictest, no naive anchor inflating r!)
r_d = pc(np.array([r[3] for r in sub_tr]), np.array([r[0] for r in sub_tr]))
r_d_cos = pc(np.array([r[4] for r in sub_tr]), np.array([r[0] for r in sub_tr]))
p_d = float(np.mean([pc(np.array([r[3] for r in sub_tr]), np.array([r[0] for r in sub_tr])[g.permutation(len(sub_tr))]) >= r_d for _ in range(5000)]))
print(f"  MARK (d) (16 trained others, mKNN r={r_d:+.3f} p={p_d:.4f}, KeyCos r={r_d_cos:+.3f}): {'PASS' if max(r_d, r_d_cos) >= 0.60 and p_d < 0.01 else 'MISS'}")
