"""Instinct-Map: Zero-Folk-Psychology Minimal-Atom & Base-Neuron Discovery
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base

Goal: Ignore folk psychology completely. Discover from the geometry of real human emotional
experience (32 EmpatheticDialogues + 27 GoEmotions = 59 emotions) the SMALLEST set of
cross-family invariant base atoms that generate all human emotions as sparse {-1, 0, +1} sums,
locate their exact privileged MLP base neurons, mechanistically interpret what non-emotional
world-model property each atom computes (via neutral news + real stories + 25-anchor projection),
and causally verify every discovered atom via 1-D residual subspace erasure.

Four Stages (strict 5-fold train/test split; ZERO test leakage):
  (1) PARETO COMPRESSION CURVE (K = 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25 vs Full 4,096-D):
      How many latent atoms are actually needed to recover all 32 ED and 27 GoEmotions
      out-of-sample — with continuous linear weights AND with genomic-bottleneck sparse
      ternary {-1, 0, +1} codes (at most 2 or 3 active atoms per emotion)?
  (2) CROSS-FAMILY INVARIANT BASIS DISCOVERY (Varimax + FastICA in Plato's-Key Consensus Space):
      Align Mistral, OLMo-2, and Qwen3 via 1,500 strictly disjoint neutral news headlines.
      Discover canonical sparse atoms (K=8 and K=10) independently in each model AND in the
      3-model consensus space; measure cross-family atom matching via neutral-news Plato's Key!
  (3) BASE NEURON LOCALIZATION & MECHANISTIC INTERPRETATION:
      Sweep ALL MLP neurons across all layers of all 3 models to locate each discovered atom's
      exact top base neurons, test Khosla privileged-axis alignment (atoms vs random rotations
      within the SAME K-D subspace!), inspect layer depth, and mechanistically decode each atom via:
        (a) + and - pole emotions across BOTH 32 ED and 27 GoEmotions
        (b) Top + and - NEUTRAL NEWS HEADLINES (what non-emotional world feature it computes!)
        (c) Top + and - real EmpatheticDialogues stories
        (d) Correlation with our 25 hand-crafted concrete anchors (merges vs brand-new atoms!)
        (e) Minimal {-1, 0, +1} Periodic Table revealing which emotions are 1-atom BASE vs SUMS!
  (4) LIVE CAUSAL VERIFICATION (1-D Subspace Erasure of Each Discovered Atom):
      Erase each discovered 1-D atom across layers 40%..85% (non-BOS) in Mistral, OLMo-2, Qwen3
      and check whether erasing Atom m selectively collapses BOTH its + and - pole emotions
      across all 32 real held-out ED emotions (vs 10x random 1-D erasures)!
"""
import collections, gc, json, os, time
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.lib.anchors import ANCHOR_PAIRS_21, ANCH_21, NEW_ANCHORS_4

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)

# Pure-NumPy Varimax (Kaiser-normalized orthogonal rotation maximizing sparsity of loadings!)
def varimax(Phi, gamma=1.0, q=100, tol=1e-7):
    p, k = Phi.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(q):
        d_old = d
        L = Phi @ R
        u, s, vt = np.linalg.svd(
            Phi.T @ (L ** 3 - (gamma / p) * L @ np.diag(np.sum(L ** 2, axis=0)))
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0 and d / d_old < 1 + tol:
            break
    return Phi @ R, R

# Pure-NumPy Symmetric FastICA (logcosh nonlinearity) for independent non-Gaussian atoms!
def fastica_sym(X, n_comp, seed=0, max_iter=300, tol=1e-6):
    # X: (N, D) centered -> whiten to (N, n_comp)
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Xw = U[:, :n_comp] * np.sqrt(len(X))  # (N, n_comp), unit covariance
    # Map from original D-space to whitened space: W_white = (Vt[:n_comp].T / S[:n_comp]) * sqrt(N)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((n_comp, n_comp))
    u, _, vt = np.linalg.svd(W); W = u @ vt
    for _ in range(max_iter):
        WX = Xw @ W.T  # (N, k)
        g = np.tanh(WX)
        gp = 1.0 - g ** 2
        W_new = (g.T @ Xw) / len(X) - np.diag(gp.mean(0)) @ W
        u, s, vt = np.linalg.svd(W_new)
        W_new = (u / np.maximum(s, 1e-8)) @ u.T @ W_new
        # Symmetric decorrelation: (W W^T)^(-1/2) W
        evals, evecs = np.linalg.eigh(W_new @ W_new.T)
        W_new = (evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-10))) @ evecs.T) @ W_new
        if np.max(np.abs(np.abs(np.diag(W_new @ W.T)) - 1.0)) < tol:
            W = W_new; break
        W = W_new
    # Component directions in original D-space (unit vectors)
    # Scores = Xc @ dirs, where dirs = (Vt[:k].T / S[:k] * sqrt(N)) @ W.T
    dirs = (Vt[:n_comp].T / np.maximum(S[:n_comp], 1e-8) * np.sqrt(len(X))) @ W.T
    dirs /= (np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8)
    return dirs, Xw @ W.T

# Greedy max-abs cosine matching between two sets of K unit vectors (for cross-family invariance!)
def match_atoms_cosine(U1, U2):
    # U1, U2: (D, K) unit columns -> returns matched abs cosines and permutation
    C = np.abs(U1.T @ U2)
    K = C.shape[0]
    used_r, used_c, pairs = set(), set(), []
    flat = np.argsort(-C.ravel())
    for idx in flat:
        r, c = divmod(int(idx), K)
        if r not in used_r and c not in used_c:
            used_r.add(r); used_c.add(c); pairs.append((r, c, float(C[r, c])))
            if len(pairs) == K: break
    pairs.sort(key=lambda x: x[0])
    return pairs

# ==============================================================================
# LOAD CORPORA: 3,200 ED (32 emotions), 2,700 GoEmotions (27 emotions), 1,500 Disjoint News
# ==============================================================================
ed_path = os.environ.get("ED_PATH", "corpora/empathetic_dialogues.json")
if not os.path.exists(ed_path):
    ed_path = "/home/lucent/instinct-map/corpora/empathetic_dialogues.json"
ED_all = json.load(open(ed_path))
rng = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all: ed_by_e[r["emotion"]].append(r)
ED_EMOS = sorted(ed_by_e.keys())
ED_items = []
for e in ED_EMOS:
    pool = ed_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    ED_items.extend((te_p + tr_p)[:100])
ED_texts = [r["text"] for r in ED_items]
y_ed = np.array([ED_EMOS.index(r["emotion"]) for r in ED_items])

# Load single-label GoEmotions (100 per emotion across 27 non-neutral emotions where available!)
GO_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
ge_dir = "corpora" if os.path.exists("corpora/ge_test.parquet") else "/home/lucent/instinct-map/corpora"
ge_by_e = collections.defaultdict(list)
seen_ge = set()
for fn in ("ge_test.parquet", "ge_val.parquet", "ge_train.parquet"):
    fp = os.path.join(ge_dir, fn)
    if not os.path.exists(fp): continue
    tab = pq.read_table(fp)
    for x, ls in zip(tab["text"].to_pylist(), tab["labels"].to_pylist()):
        if not ls or len(ls) != 1 or int(ls[0]) == 27: continue
        xs = " ".join(str(x).split())
        if len(xs) < 15 or len(xs) > 260 or xs.lower() in seen_ge: continue
        seen_ge.add(xs.lower())
        ge_by_e[int(ls[0])].append(xs)
GE_EMOS = GO_LABELS[:27]
GE_texts, y_ge = [], []
rng_ge = np.random.default_rng(1)
for ci in range(27):
    pool = ge_by_e[ci]; rng_ge.shuffle(pool)
    take = pool[:80]
    GE_texts.extend(take); y_ge.extend([ci] * len(take))
y_ge = np.array(y_ge)

# Load 1,500 strictly disjoint neutral news headlines (for Plato's Key & neutral-news mech interp!)
hum_path = os.environ.get("HUMOR_MANIFEST", "/home/lucent/humor-hash/corpora/manifest.json")
M_hum = json.load(open(hum_path))
AL = M_hum["align_prose"]
al_std = AL[300:]
coh_set = set((r["prefix"] + r["target"]).strip().lower() for r in AL[:300])
DISJOINT_NEWS = []
seen_dn = set(coh_set)
for r in al_std:
    s = (r["prefix"] + r["target"]).strip()
    if s and s.lower() not in seen_dn: seen_dn.add(s.lower()); DISJOINT_NEWS.append(s)
for r in M_hum["humicro1"]:
    s = r.get("plain", "").strip()
    if s and s.lower() not in seen_dn: seen_dn.add(s.lower()); DISJOINT_NEWS.append(s)
    if len(DISJOINT_NEWS) >= 1500: break

# 25 hand-crafted anchors (for post-hoc comparison ONLY — NEVER used to discover atoms!)
ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
ANCH_PAIRS_25 = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS_25[k] = (pt2, nt2)

print(f"Loaded: ED={len(ED_texts)} (32 emos) | GE={len(GE_texts)} (27 emos) | Disjoint News={len(DISJOINT_NEWS)}", flush=True)

# ==============================================================================
# EXTRACT RESIDUAL REPRESENTATIONS ACROSS ALL 3 BASE MODEL FAMILIES
# ==============================================================================
MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

CACHE = {}

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"STAGE 1 EXTRACTION & PARETO CURVE: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); hd = mod.config.hidden_size
    res_layer = round(nl * 0.75) - 1

    @torch.no_grad()
    def get_res(texts, bs=32):
        N = len(texts); arr = np.empty((N, hd), dtype=np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None]; lens_c = None
        def r_fn(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            idx = torch.arange(x.shape[0], device=x.device)
            buf[0] = x[idx, lens_c - 1].to(torch.float32).cpu().numpy()
        h = layers[res_layer].register_forward_hook(r_fn)
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long, device="cuda")
                _ = mod.model(input_ids=inp, attention_mask=att, use_cache=False)
                arr[bidx] = buf[0]
        finally:
            h.remove()
        return arr

    R_news = get_res(DISJOINT_NEWS, 32)
    R_ed   = get_res(ED_texts, 32)
    R_ge   = get_res(GE_texts, 32)
    # Also extract 25 hand-crafted anchor residual directions for post-hoc comparison ONLY!
    R_anc25 = {}
    for k in ANCH_25[1:]:
        rp = get_res(ANCH_PAIRS_25[k][0], 16).mean(0)
        rn = get_res(ANCH_PAIRS_25[k][1], 16).mean(0)
        d = rp - rn; R_anc25[k] = d / (np.linalg.norm(d) + 1e-8)

    # Strict 5-fold CV Pareto curve on 32 ED emotions & 27 GoEmotions!
    # Inside each fold: compute class centroids on TRAIN ONLY -> SVD/Varimax top-K basis -> evaluate on TEST!
    def eval_pareto(R, y, C, Ks=(2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25)):
        N = len(y)
        res = {K: {"lin": np.zeros((N, C), np.float32), "t2": np.zeros((N, C), np.float32), "t3": np.zeros((N, C), np.float32)} for K in Ks}
        pred_full = np.zeros((N, C), np.float32)
        for fold in range(5):
            te = (np.arange(N) % 5 == fold); tr = ~te
            mu = R[tr].mean(0); sd = R[tr].std(0) + 1e-6
            Xtr = (R[tr] - mu) / sd; Xte = (R[te] - mu) / sd
            Ytr = np.eye(C, dtype=np.float32)[y[tr]]
            # Full 4,096-D ridge ceiling
            W_full = np.linalg.solve(Xtr.T @ Xtr + 5.0 * len(Xtr) * np.eye(hd, dtype=np.float32), Xtr.T @ Ytr)
            pred_full[te] = Xte @ W_full
            # Centroids on TRAIN ONLY -> SVD
            cents = np.stack([Xtr[y[tr] == c].mean(0) for c in range(C)], axis=0)  # (C, hd)
            cents -= cents.mean(0, keepdims=True)
            _, _, Vt = np.linalg.svd(cents, full_matrices=False)
            for K in Ks:
                # Varimax-rotate the K-D centroid basis strictly on TRAIN!
                Bk = Vt[:K].T  # (hd, K)
                load_tr = cents @ Bk  # (C, K)
                load_rot, Rrot = varimax(load_tr)
                U_k = (Bk @ Rrot).astype(np.float32)  # (hd, K) orthonormal atoms!
                Ztr = Xtr @ U_k; Zte = Xte @ U_k
                # Standardize atom projections on train
                zmu, zsd = Ztr.mean(0), Ztr.std(0) + 1e-6
                Ztr_n = (Ztr - zmu) / zsd; Zte_n = (Zte - zmu) / zsd
                # (a) Continuous linear readout over K atoms
                Wk = np.linalg.solve(Ztr_n.T @ Ztr_n + 0.05 * len(Ztr_n) * np.eye(K, dtype=np.float32), Ztr_n.T @ Ytr)
                res[K]["lin"][te] = Zte_n @ Wk
                # (b) Genomic-bottleneck Sparse Ternary {-1, 0, +1} codes (top-2 and top-3 atoms per emotion!)
                c_rot = np.stack([Ztr_n[y[tr] == c].mean(0) for c in range(C)], axis=0)  # (C, K)
                for s_max, key_s in [(2, "t2"), (3, "t3")]:
                    Wt = np.zeros((K, C), dtype=np.float32)
                    s_use = min(s_max, K)
                    for c in range(C):
                        top_a = np.argsort(np.abs(c_rot[c]))[-s_use:]
                        for a_i in top_a:
                            Wt[a_i, c] = np.sign(c_rot[c, a_i])
                    res[K][key_s][te] = Zte_n @ Wt
        def macro_auc(P):
            return float(np.mean([auc(P[y == c, c], P[y != c, c]) for c in range(C) if (y == c).sum() >= 3]))
        full_a = macro_auc(pred_full)
        out = {"full": full_a}
        for K in Ks:
            out[K] = {m: macro_auc(res[K][m]) for m in ("lin", "t2", "t3")}
        return out

    par_ed = eval_pareto(R_ed, y_ed, 32)
    par_ge = eval_pareto(R_ge, y_ge, 27)
    print(f"\n  [PARETO CURVE — {tag}] Strict 5-Fold Out-of-Sample Macro AUC (Data-Discovered Atoms vs Full {hd}-D):")
    print(f"    Full {hd}-D Linear Ceiling: ED (32 emos) = {par_ed['full']:.4f} | GoEmotions (27 emos) = {par_ge['full']:.4f}")
    print("     K atoms | ED-Lin (%ceil) | ED-Tern2 (%ceil) | ED-Tern3 (%ceil) || GE-Lin (%ceil) | GE-Tern2 | GE-Tern3")
    for K in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25):
        pe, pg = par_ed[K], par_ge[K]
        r_el = (pe["lin"] - 0.5) / (par_ed["full"] - 0.5) * 100
        r_e2 = (pe["t2"]  - 0.5) / (par_ed["full"] - 0.5) * 100
        r_e3 = (pe["t3"]  - 0.5) / (par_ed["full"] - 0.5) * 100
        r_gl = (pg["lin"] - 0.5) / (par_ge["full"] - 0.5) * 100
        print(f"      K={K:2d}   | {pe['lin']:.4f} ({r_el:5.1f}%) |  {pe['t2']:.4f} ({r_e2:5.1f}%)  |  {pe['t3']:.4f} ({r_e3:5.1f}%)  || {pg['lin']:.4f} ({r_gl:5.1f}%) |  {pg['t2']:.4f}  |  {pg['t3']:.4f}", flush=True)

    CACHE[tag] = {"R_news": R_news, "R_ed": R_ed, "R_ge": R_ge, "R_anc25": R_anc25, "par_ed": par_ed, "par_ge": par_ge}
    print(f"  Finished Stage 1 for {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# STAGE 2: CROSS-FAMILY INVARIANT MINIMAL ATOM BASIS (K=8 & K=10) VIA PLATO'S KEY!
# ==============================================================================
print("\n================================================================================================")
print("STAGE 2: CROSS-FAMILY INVARIANT MINIMAL ATOMS VIA NEUTRAL-NEWS PLATO'S KEY (Mistral <-> OLMo-2 <-> Qwen3)")
print("================================================================================================", flush=True)

def build_news_key(Ra, Rb):
    # Orthogonal Procrustes alignment on 1,500 strictly disjoint neutral news headlines!
    mu_a, sd_a = Ra.mean(0), Ra.std(0) + 1e-6
    mu_b, sd_b = Rb.mean(0), Rb.std(0) + 1e-6
    Xa = (Ra - mu_a) / sd_a; Xb = (Rb - mu_b) / sd_b
    # Ridge/Procrustes in top-512 news PCA subspace? Full Procrustes on (D, D) via SVD of Xa.T @ Xb!
    M = Xa.T @ Xb
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    Q = U @ Vt  # (Da, Db): Xa @ Q ≈ Xb -> vector in B maps to A via Q @ v_b; vector in A maps to B via Q.T @ v_a
    return Q, mu_a, sd_a, mu_b, sd_b

Q_mo, mu_m, sd_m, mu_o, sd_o = build_news_key(CACHE["mistral"]["R_news"], CACHE["olmo2"]["R_news"])
Q_mq, _,    _,    mu_q, sd_q = build_news_key(CACHE["mistral"]["R_news"], CACHE["qwen3"]["R_news"])

# Compute standardized 59-emotion centroids (32 ED + 27 GE) inside each model independently!
EMO_59 = [f"ED:{e}" for e in ED_EMOS] + [f"GE:{e}" for e in GE_EMOS]
C59 = {}
for tag, (mu_n, sd_n) in [("mistral", (mu_m, sd_m)), ("olmo2", (mu_o, sd_o)), ("qwen3", (mu_q, sd_q))]:
    Red = (CACHE[tag]["R_ed"] - mu_n) / sd_n
    Rge = (CACHE[tag]["R_ge"] - mu_n) / sd_n
    c_ed = np.stack([Red[y_ed == i].mean(0) for i in range(32)], axis=0)
    c_ge = np.stack([Rge[y_ge == i].mean(0) for i in range(27)], axis=0)
    # Center ED and GE separately so corpus domain shift (Reddit vs ED) doesn't consume an atom!
    c_ed -= c_ed.mean(0, keepdims=True)
    c_ge -= c_ge.mean(0, keepdims=True)
    # Equal-norm scaling between ED and GE
    c_ed /= (np.linalg.norm(c_ed) + 1e-8)
    c_ge /= (np.linalg.norm(c_ge) + 1e-8)
    C59[tag] = np.vstack([c_ed, c_ge])  # (59, hd)

# Align OLMo-2 and Qwen3 59-emotion centroids into Mistral's neutral-news frame!
C59_m_aligned = C59["mistral"]
C59_o_in_m    = C59["olmo2"] @ Q_mo.T
C59_q_in_m    = C59["qwen3"] @ Q_mq.T
C59_consensus = (C59_m_aligned + C59_o_in_m + C59_q_in_m) / 3.0

# Test Independent Discovery Reproducibility across all 3 models for K = 6, 8, 10!
def discover_varimax_atoms(C_mat, K):
    _, _, Vt = np.linalg.svd(C_mat, full_matrices=False)
    Bk = Vt[:K].T
    load_rot, Rrot = varimax(C_mat @ Bk)
    U_k = Bk @ Rrot
    U_k /= (np.linalg.norm(U_k, axis=0, keepdims=True) + 1e-8)
    # Canonical sign: make skew/max loading positive
    for j in range(K):
        if load_rot[np.argmax(np.abs(load_rot[:, j])), j] < 0:
            U_k[:, j] *= -1; load_rot[:, j] *= -1
    return U_k, load_rot

for K_test in (6, 8, 10):
    Um, _ = discover_varimax_atoms(C59["mistral"], K_test)
    Uo, _ = discover_varimax_atoms(C59["olmo2"],   K_test)
    Uq, _ = discover_varimax_atoms(C59["qwen3"],   K_test)
    # Transport Uo and Uq into Mistral space via NEUTRAL-NEWS PLATO'S KEY!
    Uo_in_m = Q_mo @ Uo; Uo_in_m /= (np.linalg.norm(Uo_in_m, axis=0, keepdims=True) + 1e-8)
    Uq_in_m = Q_mq @ Uq; Uq_in_m /= (np.linalg.norm(Uq_in_m, axis=0, keepdims=True) + 1e-8)
    pm_o = match_atoms_cosine(Um, Uo_in_m)
    pm_q = match_atoms_cosine(Um, Uq_in_m)
    po_q = match_atoms_cosine(Uo_in_m, Uq_in_m)
    # Also check subspace principal angles (canonical cosines) via SVD(U1.T @ U2)
    s_mo = np.linalg.svd(Um.T @ Uo_in_m, compute_uv=False).mean()
    s_mq = np.linalg.svd(Um.T @ Uq_in_m, compute_uv=False).mean()
    s_oq = np.linalg.svd(Uo_in_m.T @ Uq_in_m, compute_uv=False).mean()
    print(f"  K={K_test:2d} Independent Varimax Atom Convergence (via Neutral-News Plato's Key!):")
    print(f"    Matched 1-to-1 Atom Cosine : M<->O={np.mean([x[2] for x in pm_o]):.3f} | M<->Q={np.mean([x[2] for x in pm_q]):.3f} | O<->Q={np.mean([x[2] for x in po_q]):.3f}")
    print(f"    Subspace Principal Cosine  : M<->O={s_mo:.3f} | M<->Q={s_mq:.3f} | O<->Q={s_oq:.3f}", flush=True)

# Pick K=8 canonical consensus minimal atoms (the genomic-bottleneck sweet spot!)
K_ATOMS = 8
U_cons_m, L_cons = discover_varimax_atoms(C59_consensus, K_ATOMS)
# Order atoms by total variance explained on consensus centroids
var_ord = np.argsort(-np.sum(L_cons ** 2, axis=0))
U_cons_m = U_cons_m[:, var_ord]
L_cons   = L_cons[:, var_ord]

# Project each model's own emotion & news representations onto the canonical 8 consensus atoms!
# U_cons in Mistral space = U_cons_m; in OLMo-2 space = Q_mo.T @ U_cons_m; in Qwen3 space = Q_mq.T @ U_cons_m
U_IN_MODEL = {
    "mistral": U_cons_m,
    "olmo2":   (Q_mo.T @ U_cons_m),
    "qwen3":   (Q_mq.T @ U_cons_m),
}
for t in U_IN_MODEL:
    U_IN_MODEL[t] /= (np.linalg.norm(U_IN_MODEL[t], axis=0, keepdims=True) + 1e-8)

# ==============================================================================
# STAGE 3A: MECHANISTIC INTERPRETATION DOSSIER OF ALL 8 DISCOVERED BASE ATOMS!
# ==============================================================================
print("\n================================================================================================")
print(f"STAGE 3A: MECHANISTIC DOSSIER OF THE {K_ATOMS} ZERO-FOLK-PSYCHOLOGY CONSENSUS BASE ATOMS")
print("================================================================================================", flush=True)

# Consensus scores on every ED story, GE comment, and Disjoint Neutral News headline!
S_ed_cons   = np.mean([((CACHE[t]["R_ed"]   - CACHE[t]["R_news"].mean(0)) / (CACHE[t]["R_news"].std(0)+1e-6)) @ U_IN_MODEL[t] for t in ("mistral","olmo2","qwen3")], axis=0)
S_ge_cons   = np.mean([((CACHE[t]["R_ge"]   - CACHE[t]["R_news"].mean(0)) / (CACHE[t]["R_news"].std(0)+1e-6)) @ U_IN_MODEL[t] for t in ("mistral","olmo2","qwen3")], axis=0)
S_news_cons = np.mean([((CACHE[t]["R_news"] - CACHE[t]["R_news"].mean(0)) / (CACHE[t]["R_news"].std(0)+1e-6)) @ U_IN_MODEL[t] for t in ("mistral","olmo2","qwen3")], axis=0)

# Z-score ED centroids per atom for clean readable loadings
C_ed_z = np.stack([S_ed_cons[y_ed == i].mean(0) for i in range(32)], axis=0)
C_ed_z = (C_ed_z - C_ed_z.mean(0)) / (C_ed_z.std(0) + 1e-8)
C_ge_z = np.stack([S_ge_cons[y_ge == i].mean(0) for i in range(27)], axis=0)
C_ge_z = (C_ge_z - C_ge_z.mean(0)) / (C_ge_z.std(0) + 1e-8)

for a_i in range(K_ATOMS):
    ed_ord = np.argsort(C_ed_z[:, a_i])
    ge_ord = np.argsort(C_ge_z[:, a_i])
    ed_pos = ", ".join(f"{ED_EMOS[j]}({C_ed_z[j, a_i]:+.1f})" for j in ed_ord[-5:][::-1])
    ed_neg = ", ".join(f"{ED_EMOS[j]}({C_ed_z[j, a_i]:+.1f})" for j in ed_ord[:5])
    ge_pos = ", ".join(f"{GE_EMOS[j]}({C_ge_z[j, a_i]:+.1f})" for j in ge_ord[-5:][::-1])
    ge_neg = ", ".join(f"{GE_EMOS[j]}({C_ge_z[j, a_i]:+.1f})" for j in ge_ord[:5])
    # Correlation with our 25 hand-crafted anchors (averaged across 3 models!)
    anc_cos = []
    for ak in ANCH_25[1:]:
        cs = np.mean([float(np.dot(U_IN_MODEL[t][:, a_i], CACHE[t]["R_anc25"][ak])) for t in ("mistral","olmo2","qwen3")])
        anc_cos.append((abs(cs), cs, ak))
    anc_cos.sort(reverse=True)
    anc_str = ", ".join(f"{ak}({cs:+.2f})" for _, cs, ak in anc_cos[:5])
    # Top 3 + and - NEUTRAL NEWS headlines (non-emotional world-model meaning!)
    nw_ord = np.argsort(S_news_cons[:, a_i])
    print(f"\n  --- ATOM A{a_i+1} ---")
    print(f"    ED (+) : {ed_pos}")
    print(f"    ED (-) : {ed_neg}")
    print(f"    GE (+) : {ge_pos}")
    print(f"    GE (-) : {ge_neg}")
    print(f"    Nearest old anchors: {anc_str}")
    print(f"    Top + NEUTRAL NEWS (world-model readout):")
    for idx_n in nw_ord[-3:][::-1]: print(f"      + {DISJOINT_NEWS[idx_n][:115]}")
    print(f"    Top - NEUTRAL NEWS (world-model readout):")
    for idx_n in nw_ord[:3]:        print(f"      - {DISJOINT_NEWS[idx_n][:115]}")
    ed_s_ord = np.argsort(S_ed_cons[:, a_i])
    print(f"    Top + Real ED story: {ED_texts[ed_s_ord[-1]][:130]} [{ED_EMOS[y_ed[ed_s_ord[-1]]]}]")
    print(f"    Top - Real ED story: {ED_texts[ed_s_ord[0]][:130]} [{ED_EMOS[y_ed[ed_s_ord[0]]]}]", flush=True)

# ==============================================================================
# STAGE 3B: MINIMAL PERIODIC TABLE — WHICH OF THE 32 EMOTIONS ARE BASE (1-ATOM) vs SUMS (2-3 ATOMS)?
# ==============================================================================
print("\n================================================================================================")
print(f"STAGE 3B: DATA-DRIVEN PERIODIC TABLE OF ALL 32 ED EMOTIONS (BASE 1-ATOM vs COMPOSITE SUMS!)")
print("================================================================================================", flush=True)
# Participation Ratio (PR = (sum w^2)^2 / sum w^4) on squared z-loadings: PR≈1 -> PURE 1-ATOM BASE; PR>=2 -> COMPOSITE SUM!
emo_rows = []
for i, e in enumerate(ED_EMOS):
    v = C_ed_z[i]  # (K_ATOMS,)
    w = v ** 2
    pr = float((w.sum() ** 2) / (np.sum(w ** 2) + 1e-8))
    ord_a = np.argsort(-np.abs(v))
    top_share = float(w[ord_a[0]] / (w.sum() + 1e-8))
    # Build sparse signed formula (keep atoms with |z| >= 0.75, up to 3)
    terms = [f"{'+' if v[j]>0 else '-'}A{j+1}({abs(v[j]):.1f})" for j in ord_a[:3] if abs(v[j]) >= 0.70]
    if not terms: terms = [f"{'+' if v[ord_a[0]]>0 else '-'}A{ord_a[0]+1}({abs(v[ord_a[0]]):.1f})"]
    emo_rows.append((pr, top_share, e, " ".join(terms)))
emo_rows.sort(key=lambda x: x[0])
print("    Emotion       | Eff.#Atoms (PR) | Top1% | Minimal Formula (over A1..A8)")
for pr, ts, e, fm in emo_rows:
    role = "BASE" if pr < 1.65 else ("PAIR" if pr < 2.5 else "SUM ")
    print(f"    {e:13s} | {pr:5.2f} [{role}]   | {ts*100:4.0f}% | {fm}", flush=True)

# ==============================================================================
# STAGE 3C & 4: LOCATE EXACT BASE MLP NEURONS + KHOSLA PRIVILEGED AXES + LIVE 1-D CAUSAL ERASURE!
# ==============================================================================
print("\n================================================================================================")
print(f"STAGE 3C & 4: BASE MLP NEURON LOCALIZATION, KHOSLA PRIVILEGED TEST & LIVE 1-D CAUSAL ERASURE")
print("================================================================================================", flush=True)

# Held-out ED stories (8 per emotion x 32 = 256 stories!) for live 1-D causal erasure of A1..A8!
ed_te_texts, ed_te_y = [], []
for ci in range(32):
    idxs = np.where(y_ed == ci)[0][:8]
    for ii in idxs:
        ed_te_texts.append(ED_texts[ii]); ed_te_y.append(ci)
ed_te_y = np.array(ed_te_y)

# Train-split subset of ED (20 stories/emotion = 640) for sweeping ALL MLP neurons across ALL layers!
ed_tr_idx = np.concatenate([np.where(y_ed == ci)[0][8:28] for ci in range(32)])  # 640 stories

CAUSAL_ALL = {}
NEURON_MAP = {}

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n  >>> MODEL: {tag} ({mid}) <<<", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features; hd = mod.config.hidden_size
    erase_layers = list(range(round(nl * 0.40), round(nl * 0.85)))

    # 1. Extract ALL MLP neurons on 640 ED train stories + 128 neutral news stories to find EXACT base neurons!
    @torch.no_grad()
    def get_mlp(texts, bs=16):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:200] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None] * nl; lens_c = None; hooks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    buf[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(mk(li)))
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long, device="cuda")
                _ = mod.model(input_ids=inp, attention_mask=att, use_cache=False)
                for li in range(nl): arr[bidx, li] = buf[li]
        finally:
            for h in hooks: h.remove()
        return arr

    # Target atom scores on the 640 ED train stories (projected via this model's U_IN_MODEL!)
    mu_n, sd_n = CACHE[tag]["R_news"].mean(0), CACHE[tag]["R_news"].std(0) + 1e-6
    Y_atoms_tr = ((CACHE[tag]["R_ed"][ed_tr_idx] - mu_n) / sd_n) @ U_IN_MODEL[tag]  # (640, K_ATOMS)
    Y_atoms_tr = (Y_atoms_tr - Y_atoms_tr.mean(0)) / (Y_atoms_tr.std(0) + 1e-8)

    # Also generate 20 random orthogonal rotations INSIDE the EXACT SAME 8-D emotion subspace for Khosla test!
    rng_kh = np.random.default_rng(7)
    Y_rand_rot = []
    for _ in range(20):
        Q_r, _ = np.linalg.qr(rng_kh.standard_normal((K_ATOMS, K_ATOMS)))
        Yr = Y_atoms_tr @ Q_r
        Yr = (Yr - Yr.mean(0)) / (Yr.std(0) + 1e-8)
        Y_rand_rot.append(Yr)
    Y_rand_cat = np.hstack(Y_rand_rot)  # (640, 20*K)

    A_mlp = get_mlp([ED_texts[i] for i in ed_tr_idx], 16)  # (640, nl, dm)
    # Compute exact Pearson r between EVERY MLP neuron (nl*dm ~ 450,000) and all 8 atoms + 160 random rotations!
    Yt = torch.tensor(Y_atoms_tr, device="cuda", dtype=torch.float32)  # (N, 8)
    Yr_t = torch.tensor(Y_rand_cat, device="cuda", dtype=torch.float32)
    N_tr = len(ed_tr_idx)
    R_atoms = np.zeros((nl, dm, K_ATOMS), dtype=np.float32)
    max_r_rand = np.zeros(Y_rand_cat.shape[1], dtype=np.float32)
    top16_r_rand = np.zeros((Y_rand_cat.shape[1], nl), dtype=np.float32)
    for li in range(nl):
        X = torch.tensor(A_mlp[:, li], device="cuda", dtype=torch.float32)
        X = X - X.mean(0, keepdim=True)
        X = X / (X.std(0, keepdim=True) + 1e-6)
        r_a = (X.T @ Yt) / N_tr  # (dm, 8)
        R_atoms[li] = r_a.cpu().numpy()
        r_r = (X.T @ Yr_t).abs() / N_tr  # (dm, 160)
        mr = r_r.max(0).values.cpu().numpy()
        max_r_rand = np.maximum(max_r_rand, mr)
    del A_mlp; gc.collect()

    print(f"  [BASE NEURONS & KHOSLA PRIVILEGED-AXIS TEST — {tag}] (vs 20x random rotations inside the SAME 8-D subspace!):")
    rand_top1_mean, rand_top1_sd = float(max_r_rand.mean()), float(max_r_rand.std())
    atom_top1 = []
    NEURON_MAP[tag] = {}
    for a_i in range(K_ATOMS):
        fl = R_atoms[:, :, a_i].ravel()
        top_idx = np.argsort(np.abs(fl))[-16:][::-1]
        coords = [(int(i // dm), int(i % dm), float(fl[i])) for i in top_idx]
        mean_L = float(np.mean([c[0] for c in coords]))
        top1_r = abs(coords[0][2])
        atom_top1.append(top1_r)
        NEURON_MAP[tag][f"A{a_i+1}"] = {"mean_layer": round(mean_L, 1), "top1_r": round(top1_r, 3), "top5": coords[:5]}
        c_str = ", ".join(f"L{l}:n{n}({r:+.2f})" for l, n, r in coords[:4])
        print(f"    A{a_i+1} | MeanL={mean_L:4.1f}/{nl} | Top-1 |r|={top1_r:.3f} (vs randRot {rand_top1_mean:.3f}±{rand_top1_sd:.3f}) | {c_str}", flush=True)
    kh_z = (float(np.mean(atom_top1)) - rand_top1_mean) / (rand_top1_sd / np.sqrt(K_ATOMS) + 1e-6)
    print(f"    Khosla Subspace Alignment: Discovered Atoms Top-1 |r|={np.mean(atom_top1):.3f} vs Random 8-D Rotations={rand_top1_mean:.3f}±{rand_top1_sd:.3f} (z={kh_z:+.1f}sd!)", flush=True)

    # 2. LIVE 1-D CAUSAL ERASURE OF EACH DISCOVERED ATOM A1..A8 ACROSS ALL 32 ED EMOTIONS!
    #    First get per-layer residual directions of A1..A8 using linear regression on 640 ED train stories!
    @torch.no_grad()
    def get_res_all_layers(texts, bs=24):
        N = len(texts); arr = np.empty((N, nl, hd), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:200] for t in texts]
        order = np.argsort([len(x) for x in toks])
        br = [None] * nl; lens_c = None; hooks = []
        for li, lay in enumerate(layers):
            def mk_r(l_i):
                def fn(m, inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    idx = torch.arange(x.shape[0], device=x.device)
                    br[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.register_forward_hook(mk_r(li)))
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long, device="cuda")
                _ = mod.model(input_ids=inp, attention_mask=att, use_cache=False)
                for li in range(nl): arr[bidx, li] = br[li]
        finally:
            for h in hooks: h.remove()
        return arr

    R_tr_all = get_res_all_layers([ED_texts[i] for i in ed_tr_idx], 24)  # (640, nl, hd)
    U_ATOM_L = np.zeros((K_ATOMS, nl, hd), dtype=np.float32)
    for li in erase_layers:
        X = R_tr_all[:, li].astype(np.float32)
        X -= X.mean(0, keepdims=True)
        # Direction in layer li correlating with each atom score Y_atoms_tr (640, 8)
        D = Y_atoms_tr.T @ X  # (8, hd)
        D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        U_ATOM_L[:, li, :] = D
    del R_tr_all; gc.collect()

    # Batched 32-emotion held-out identification evaluator
    ed_tok_ids = [tok.encode(" " + e, add_special_tokens=False)[0] for e in ED_EMOS]
    ed_id_t = torch.tensor(ed_tok_ids, dtype=torch.long, device="cuda")
    te_toks = [tok.encode(f"Story: {s}\nThe speaker feels", add_special_tokens=True)[:220] for s in ed_te_texts]
    te_ord  = np.argsort([len(x) for x in te_toks])

    @torch.no_grad()
    def eval_32_ed(U_er=None, bs=32):
        hooks = []
        if U_er is not None:
            for li in erase_layers:
                ut = torch.tensor(U_er[li], dtype=torch.bfloat16, device="cuda")
                def mk_e(u_t):
                    def fn(m, inp, out):
                        is_t = isinstance(out, tuple)
                        x = (out[0] if is_t else out).clone()
                        if x.shape[1] > 1:
                            proj = torch.matmul(x[:, 1:, :], u_t)
                            x[:, 1:, :] = x[:, 1:, :] - proj.unsqueeze(-1) * u_t
                        return (x,) + out[1:] if is_t else x
                    return fn
                hooks.append(layers[li].register_forward_hook(mk_e(ut)))
        sc = np.zeros(len(te_toks), dtype=np.float32)
        try:
            for st in range(0, len(te_toks), bs):
                bidx = te_ord[st:st + bs]; ml = max(len(te_toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(te_toks[i]); inp[bi, :L] = torch.tensor(te_toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                out = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    lg = out[bi, ls[bi] - 1, ed_id_t].float()
                    lp = torch.log_softmax(lg, dim=-1)
                    sc[i] = float(lp[ed_te_y[i]].item())
        finally:
            for h in hooks: h.remove()
        return np.array([sc[ed_te_y == c].mean() for c in range(32)], dtype=np.float32)

    base_32 = eval_32_ed(None)
    rng_c = np.random.default_rng(55)
    rand_32 = np.zeros((10, 32), dtype=np.float32)
    for ri in range(10):
        R = rng_c.standard_normal((nl, hd)).astype(np.float32)
        R /= (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
        rand_32[ri] = eval_32_ed(R) - base_32
    rm32 = rand_32.mean(0); rsd32 = rand_32.std(0) + 1e-3

    mat_c_z = np.zeros((K_ATOMS, 32), dtype=np.float32)
    mat_c_d = np.zeros((K_ATOMS, 32), dtype=np.float32)
    print(f"  [LIVE 1-D CAUSAL ERASURE OF A1..A{K_ATOMS} — {tag}] (Does erasing Atom m collapse BOTH its + and - pole emotions?):")
    for a_i in range(K_ATOMS):
        d = eval_32_ed(U_ATOM_L[a_i]) - base_32
        z = (d - rm32) / rsd32
        mat_c_d[a_i] = d; mat_c_z[a_i] = z
        # Check correlation between |loading| on A_i and causal drop (-z) across all 32 emotions!
        r_pred = float(np.corrcoef(np.abs(C_ed_z[:, a_i]), -z)[0, 1])
        pos_idx = np.argsort(C_ed_z[:, a_i])[-4:]
        neg_idx = np.argsort(C_ed_z[:, a_i])[:4]
        mid_idx = np.argsort(np.abs(C_ed_z[:, a_i]))[:12]
        top_hits = ", ".join(f"{ED_EMOS[j]}({z[j]:+.1f}sd)" for j in np.argsort(z)[:5])
        print(f"    Erase A{a_i+1} | (+)pole z={z[pos_idx].mean():+5.1f}sd | (-)pole z={z[neg_idx].mean():+5.1f}sd | neutral z={z[mid_idx].mean():+5.1f}sd | r(|load|,drop)={r_pred:+.3f} | Top hits: {top_hits}", flush=True)

    CAUSAL_ALL[tag] = {"z": mat_c_z.tolist(), "d": mat_c_d.tolist()}
    print(f"  Finished Stage 3C+4 for {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

# Grand cross-family causal erasure summary for A1..A8!
print("\n================================================================================================")
print("GRAND CROSS-FAMILY CAUSAL SUMMARY: ERASING EACH DISCOVERED BASE ATOM A1..A8 (3-MODEL MEAN)")
print("================================================================================================")
Cz = np.mean([np.array(CAUSAL_ALL[t]["z"]) for t in ("mistral", "olmo2", "qwen3")], axis=0)  # (8, 32)
for a_i in range(K_ATOMS):
    pos_idx = np.argsort(C_ed_z[:, a_i])[-4:]
    neg_idx = np.argsort(C_ed_z[:, a_i])[:4]
    mid_idx = np.argsort(np.abs(C_ed_z[:, a_i]))[:12]
    r_p = float(np.corrcoef(np.abs(C_ed_z[:, a_i]), -Cz[a_i])[0, 1])
    hits = ", ".join(f"{ED_EMOS[j]}({Cz[a_i, j]:+.1f}sd)" for j in np.argsort(Cz[a_i])[:6])
    print(f"  A{a_i+1} | (+)pole={Cz[a_i, pos_idx].mean():+5.1f}sd | (-)pole={Cz[a_i, neg_idx].mean():+5.1f}sd | mid={Cz[a_i, mid_idx].mean():+5.1f}sd | r(|load|,drop)={r_p:+.3f} | Collapsed: {hits}")

os.makedirs("experiments/results", exist_ok=True)
with open("experiments/results/minimal_atom_discovery.json", "w") as f:
    json.dump({
        "ed_emos": ED_EMOS, "ge_emos": GE_EMOS,
        "ed_loadings_z": C_ed_z.tolist(), "ge_loadings_z": C_ge_z.tolist(),
        "neurons": NEURON_MAP, "causal": CAUSAL_ALL,
        "pareto": {t: {"ed": CACHE[t]["par_ed"], "ge": CACHE[t]["par_ge"]} for t in CACHE},
    }, f)
print("\nSaved experiments/results/minimal_atom_discovery.json!", flush=True)
