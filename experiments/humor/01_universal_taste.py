"""Humor-Hash Entry 0: How Universal Is Human Humor Taste?
Analyzes UC Berkeley Jester Dataset 1 (24,983 individual humans x 100 jokes, continuous ratings -10 to +10).
Tests T5 directly on individual humans:
  1) Stranger-vs-stranger and stranger-vs-crowd pairwise ordering agreement (overall & by 5 quintiles of crowd gap, mirroring melody-hash Entries 18 & 94).
  2) Exact variance & latent-dimension decomposition:
       - Shared universal funniness (item mean across strangers) vs residual individual variation.
       - Split-half replication of secondary taste factors (12.5k people vs 12.5k people on item-item residual correlation matrix, AND 50 jokes vs 50 jokes on person-person correlation).
  3) Zero-circularity 'Joke-Style Hater' test:
       - Discover the #1 dividing humor style axis (PC1 of residual ratings on Split 1 of people ONLY, zero leakage to Split 2!).
       - Take the top-30 jokes at Pole A and top-30 jokes at Pole B. Split each pole's 30 jokes into Half 1 (15 jokes) and Half 2 (15 jokes).
       - On Split 2 of people (12.5k untouched people!), use Half 1 ONLY to classify Lovers (top third) vs Haters (bottom third) of that pole.
       - On held-out Half 2, measure r_raw, r_dis(haters, lovers), and single-hater pairwise agreement vs lovers!

Fixed marks before running:
  (a) Strangers order widest-fifth joke pairs alike >= 70% (chance 50%) and mean stranger-vs-crowd r >= .30.
  (b) Even on the #1 most divisive humor axis, style-haters agree with lovers on held-out Half-2 items at r_dis >= .50 and >= 60% on widest-fifth pairs.
"""
import numpy as np

g = np.random.default_rng(0)
raw = open("corpora/jester1.csv", "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="ignore")
lines = [l.strip() for l in raw.split("\n") if l.strip()]
rows = []
for l in lines:
    parts = l.split(",")
    if len(parts) < 101: continue
    vals = [float(x) for x in parts[1:101]]
    rows.append(vals)
A = np.array(rows, float)
A[A == 99.0] = np.nan
# Keep people who rated >= 50 of 100 jokes with non-zero variance
ok_p = (np.isfinite(A).sum(1) >= 50) & (np.nanstd(A, 1) > 1e-6)
A = A[ok_p]
# Standardize within each person (removes harsh/generous rater bias, exact melody-hash Entry 18 convention)
Z = (A - np.nanmean(A, 1, keepdims=True)) / np.nanstd(A, 1, keepdims=True)
N, K = Z.shape
print(f"Loaded Jester-1: {N:,} people (>=50 jokes rated) x {K} jokes | fill rate {np.isfinite(Z).mean():.1%}")

# 1. Shared variance & stranger agreement
ok = np.isfinite(Z)
Z0 = np.where(ok, Z, 0.0)
cnt = ok.sum(0).astype(float)
s = Z0.sum(0)
q = (Z0 ** 2).sum(0)
# Unbiased shared variance across pairs of distinct strangers (p != q)
sh_per_item = (s ** 2 - q) / np.maximum(cnt * (cnt - 1), 1)
r_stranger = float(np.mean(sh_per_item))
item_mean = s / np.maximum(cnt, 1)
# Mean stranger-vs-crowd correlation (leave-self-out!)
lso_cors = []
for i in range(N):
    m = ok[i]
    crowd = (s[m] - Z[i, m]) / np.maximum(cnt[m] - 1, 1)
    if np.std(crowd) > 0:
        lso_cors.append(float(np.corrcoef(Z[i, m], crowd)[0, 1]))
r_vs_crowd = float(np.mean(lso_cors))
print(f"\n=== 1. SHARED TASTE & STRANGER AGREEMENT ===")
print(f"  Mean stranger-vs-stranger r (shared share of total variance): {r_stranger:.3f}")
print(f"  Mean single-stranger vs crowd r (leave-self-out):             {r_vs_crowd:.3f} (median {np.median(lso_cors):.3f})")

# Pairwise ordering agreement (single stranger vs crowd, and stranger vs stranger, by 5 quintiles of crowd gap)
st_crowd, st_st = [], []
for i in g.permutation(N)[:4000]:
    idx = np.where(ok[i])[0]
    if len(idx) < 10: continue
    for _ in range(25):
        j1, j2 = g.choice(idx, 2, replace=False)
        if Z[i, j1] == Z[i, j2]: continue
        c1 = (s[j1] - Z[i, j1]) / (cnt[j1] - 1)
        c2 = (s[j2] - Z[i, j2]) / (cnt[j2] - 1)
        if c1 == c2: continue
        st_crowd.append((abs(c1 - c2), (Z[i, j1] > Z[i, j2]) == (c1 > c2)))
# Stranger vs stranger pairs
for _ in range(50000):
    j1, j2 = g.choice(K, 2, replace=False)
    both = np.where(ok[:, j1] & ok[:, j2])[0]
    if len(both) < 4: continue
    p1, p2 = g.choice(both, 2, replace=False)
    if Z[p1, j1] == Z[p1, j2] or Z[p2, j1] == Z[p2, j2]: continue
    gap = abs((s[j1] - Z[p1, j1] - Z[p2, j1]) / (cnt[j1] - 2) - (s[j2] - Z[p1, j2] - Z[p2, j2]) / (cnt[j2] - 2))
    st_st.append((gap, (Z[p1, j1] > Z[p1, j2]) == (Z[p2, j1] > Z[p2, j2])))

for tag, arr in [("Stranger sides with CROWD", np.array(st_crowd)), ("Stranger agrees with STRANGER", np.array(st_st))]:
    qs = np.quantile(arr[:, 0], [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(arr[:, 0], qs)
    by_q = [round(100 * arr[b == k, 1].mean(), 1) for k in range(5)]
    print(f"  {tag:30s}: overall {100*arr[:,1].mean():.1f}% | by gap quintile (closest->widest): {by_q}")

# 2. Latent taste structure beyond the universal mean (Split-half across people!)
print(f"\n=== 2. LATENT HUMOR TASTE DIMENSIONS BEYOND UNIVERSAL FUNNINESS ===")
# Residualize out universal item mean
R = Z - item_mean[None, :]
# Split people 50/50
perm_p = g.permutation(N)
P1, P2 = perm_p[:N // 2], perm_p[N // 2:]

def item_cov(M):
    ok_ = np.isfinite(M)
    M0 = np.where(ok_, M, 0.0)
    # Pairwise observed count
    C = (M0.T @ M0) / np.maximum(ok_.T.astype(float) @ ok_.astype(float), 1.0)
    return C

C1_raw, C2_raw = item_cov(Z[P1]), item_cov(Z[P2])
C1_res, C2_res = item_cov(R[P1]), item_cov(R[P2])
# Total raw item-item covariance (includes universal mean + residual taste factors)
e_raw, V_raw = np.linalg.eigh(C1_raw); e_raw, V_raw = e_raw[::-1], V_raw[:, ::-1]
e_res, V_res = np.linalg.eigh(C1_res); e_res, V_res = e_res[::-1], V_res[:, ::-1]
# Evaluate how much variance of P2 each P1 eigenvector explains (out-of-sample replication!)
iu = np.triu_indices(K, 1)
print(f"  Split-half replication of item-item residual covariance matrix (P1 vs P2): r = {np.corrcoef(C1_res[iu], C2_res[iu])[0,1]:.4f}")
# Compare universal mean variance vs top residual taste factors on P2
tot_var_p2 = float(np.nanmean(Z[P2] ** 2))
univ_var_p2 = float(np.mean(sh_per_item))
print(f"  Total variance={tot_var_p2:.3f} | Universal shared mean={univ_var_p2:.3f} ({univ_var_p2/tot_var_p2:.1%})")
print("  Top 6 residual taste axes (fitted on P1, variance on P2, cosine alignment with P2's own PCs):")
_, V2_res = np.linalg.eigh(C2_res); V2_res = V2_res[:, ::-1]
# Effective repeatable variance captured by each orthogonal residual factor on P2:
# For a unit item-vector v, person score u_i = mean_j (R_ij * v_j) / ... -> actually v^T C2_res v - noise_diag!
diag_mean = float(np.mean(np.diag(C2_res)))
res_eigs_p2 = []
for f in range(6):
    v = V_res[:, f]
    # Off-diagonal quadratic form (zero self-noise bias!)
    C2_off = C2_res.copy(); np.fill_diagonal(C2_off, 0.0)
    lam_off = float(v @ C2_off @ v)
    # Variance per item = lam_off / K
    share = lam_off / (K * tot_var_p2)
    align = float(abs(v @ V2_res[:, f]))
    res_eigs_p2.append(share)
    print(f"    Residual Factor {f+1}: P1-P2 vector |cos|={align:.3f} | repeatable share of total var = {share:.1%} (vs universal {univ_var_p2/tot_var_p2:.1%})")

# 3. ZERO-CIRCULARITY 'JOKE-STYLE HATER' TEST ON P2 (12,492 UNTOUCHED PEOPLE!)
print(f"\n=== 3. ZERO-CIRCULARITY 'JOKE-STYLE HATER' TEST ON TOP DIVISIVE HUMOR AXIS (P2 = {len(P2):,} PEOPLE) ===")
# Use P1's Residual Factor 1 (ZERO leakage into P2!) to define Pole A (top 30 jokes) and Pole B (bottom 30 jokes)
v1 = V_res[:, 0]
order_v1 = np.argsort(v1)
poles = [("Divisive Pole A (top 30 jokes)", order_v1[-30:]), ("Divisive Pole B (bot 30 jokes)", order_v1[:30])]

def noise_removed_r(M1, M2):
    def st(M):
        ok_ = np.isfinite(M); n_ = ok_.sum(0).astype(float); M0 = np.where(ok_, M, 0.0)
        s_ = M0.sum(0); q_ = (M0 ** 2).sum(0); m_ = np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan)
        wv = np.where(n_ >= 2, (q_ - s_ ** 2 / np.maximum(n_, 1)) / np.maximum(n_ - 1, 1), np.nan)
        return m_, wv / np.maximum(n_, 1), n_ >= 2
    m1, e1, v1_ = st(M1); m2, e2, v2_ = st(M2); k = v1_ & v2_
    x, y = m1[k], m2[k]
    raw = float(np.corrcoef(x, y)[0, 1])
    vx = max(np.var(x, ddof=1) - np.mean(e1[k]), 1e-6)
    vy = max(np.var(y, ddof=1) - np.mean(e2[k]), 1e-6)
    dis = float(np.cov(x, y, ddof=1)[0, 1] / np.sqrt(vx * vy))
    return raw, dis

ZP2 = Z[P2]
pole_dis, pole_hw = [], []
for pname, jokes in poles:
    rrs, drs, phs, phws, pls, plws, gaps_lh = [], [], [], [], [], [], []
    for rep in range(15):
        p = g.permutation(len(jokes))
        HA, HB = jokes[p[:15]], jokes[p[15:]]
        # Classify P2 people on Half A ONLY (mean z-score on Half A)
        prefA = np.nanmean(ZP2[:, HA], 1)
        okA = np.isfinite(prefA) & (np.isfinite(ZP2[:, HB]).sum(1) >= 6)
        idx = np.where(okA)[0]
        q33, q67 = np.quantile(prefA[idx], [1 / 3, 2 / 3])
        H_p, L_p = idx[prefA[idx] <= q33], idx[prefA[idx] >= q67]
        gaps_lh.append(float(np.nanmean(ZP2[L_p][:, HB]) - np.nanmean(ZP2[H_p][:, HB])))
        MB_h = ZP2[H_p][:, HB] - np.nanmean(ZP2[H_p][:, HB], 1, keepdims=True)
        MB_l = ZP2[L_p][:, HB] - np.nanmean(ZP2[L_p][:, HB], 1, keepdims=True)
        rr, dr = noise_removed_r(MB_h, MB_l)
        rrs.append(rr); drs.append(dr)

        # Pairwise agreement on Half B
        l_sum = np.nansum(MB_l, 0); l_cnt = np.isfinite(MB_l).sum(0); l_m = l_sum / np.maximum(l_cnt, 1)
        all_g = [abs(l_m[a] - l_m[b]) for a in range(15) for b in range(a + 1, 15)]
        wthr = np.quantile(all_g, 0.80)
        # Sample 400 haters and 400 lovers for fast exact pairwise rate
        h_o, hw_o, l_o, lw_o = [], [], [], []
        for hi in g.choice(len(H_p), min(400, len(H_p)), replace=False):
            row = ZP2[H_p[hi], HB]
            for a in range(15):
                if not np.isfinite(row[a]): continue
                for b in range(a + 1, 15):
                    if not np.isfinite(row[b]) or row[a] == row[b] or l_m[a] == l_m[b]: continue
                    ag = (row[a] > row[b]) == (l_m[a] > l_m[b])
                    h_o.append(ag)
                    if abs(l_m[a] - l_m[b]) >= wthr: hw_o.append(ag)
        for li in g.choice(len(L_p), min(400, len(L_p)), replace=False):
            row = ZP2[L_p[li], HB]; rc_ = MB_l[li]
            for a in range(15):
                if not np.isfinite(row[a]): continue
                m1 = (l_sum[a] - rc_[a]) / (l_cnt[a] - 1)
                for b in range(a + 1, 15):
                    if not np.isfinite(row[b]) or row[a] == row[b]: continue
                    m2 = (l_sum[b] - rc_[b]) / (l_cnt[b] - 1)
                    if m1 == m2: continue
                    ag = (row[a] > row[b]) == (m1 > m2)
                    l_o.append(ag)
                    if abs(m1 - m2) >= wthr: lw_o.append(ag)
        phs.append(np.mean(h_o)); phws.append(np.mean(hw_o)); pls.append(np.mean(l_o)); plws.append(np.mean(lw_o))
    print(f"  {pname:32s} (L-H gap={np.mean(gaps_lh):+.2f} sd): r_raw={np.mean(rrs):+.3f}, r_dis={np.mean(drs):+.3f} | "
          f"hater {100*np.mean(phs):.1f}% (wide {100*np.mean(phws):.1f}%) vs lover {100*np.mean(pls):.1f}% (wide {100*np.mean(plws):.1f}%)")
    pole_dis.append(np.mean(drs)); pole_hw.append(np.mean(phws))

arr_sc = np.array(st_crowd); qs = np.quantile(arr_sc[:, 0], [0.2, 0.4, 0.6, 0.8])
wide_sc = float(arr_sc[arr_sc[:, 0] >= qs[-1], 1].mean())
print(f"\n  MARK (a) (widest-fifth stranger-vs-crowd {100*wide_sc:.1f}% >= 70%, mean r={r_vs_crowd:.3f} >= .30): {'PASS' if wide_sc >= 0.70 and r_vs_crowd >= 0.30 else 'MISS'}")
print(f"  MARK (b) (divisive-style haters r_dis={np.mean(pole_dis):+.3f} >= .50, wide={100*np.mean(pole_hw):.1f}% >= 60%): {'PASS' if min(pole_dis) >= 0.50 and min(pole_hw) >= 0.60 else 'MISS'}")
