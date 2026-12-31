"""Entry 116: Individual Taste, Genre-Haters Judging Within-Genre Pairs, and Musical Training Invariance.
Tests T5 directly on individual listener ratings across five datasets (local + STEAM):
  1) Voices (Bruder et al. 2024: 22 trained singers x 5 styles, rated TWICE)
  2) Chords (80 sequences x 4 styles: Klassik, Jazz, Avantgarde, Random, rated TWICE)
  3) NHS Field Songs (5,524 listeners x 118 songs across 4 functions & 8 regions, with musicskill & familiarity)
  4) Feast 17 Released Genres (701 listeners x 17 genres, exposure, never-heard clips, musician ID)
  5) ManyMusic (10 genres) & Emotify (4 genres: rock, classical, pop, electronic) [when run on STEAM]

Zero-circularity Genre-Hater / Style-Disliker protocol:
  Split items inside each style/genre randomly into Half A and Half B (repeated 20 times).
  Use Half A ONLY to classify listeners into Lovers (top third of style mean, relative to own overall mean) vs Haters (bottom third).
  On held-out Half B, measure:
    - Noise-removed correlation r(haters, lovers) on item order
    - Pairwise choice agreement: when ONE hater compares two Half-B items they rated differently, how often do they pick the Lovers' winner? (overall, and on widest-gap fifth vs Lover-vs-Lover & Self-agreement!)
  Also decompose individual residual taste (repeatable hidden cliques / SVD beyond shared ranking + genre offset) and test musicians vs non-musicians.

Fixed marks before running:
  (a) Across multi-item styles/genres, haters agree with lovers' held-out Half-B order positively in every dataset and at noise-removed r >= .60 on average.
  (b) On held-out Half-B pairs in the widest fifth of lover consensus, a single hater picks the lovers' winner >= 65% of the time (chance 50%).
  (c) Trained musicians and non-musicians correlate >= .85 on song rankings (NHS field songs & Feast released genres).
"""
import os, csv, json, collections, itertools
import numpy as np

g = np.random.default_rng(0)
rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan
pc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan
num = lambda v: float(v) if v not in ("", "NA", "NaN", "None") else np.nan

def noise_removed_r(M1, M2):
    """Disattenuated correlation between group 1 (N1 x K) and group 2 (N2 x K) mean vectors over K items,
    using unbiased split-variance estimator for each group's true stimulus variance.
    Entries may be NaN for missing ratings.
    """
    def stats(M):
        ok = np.isfinite(M)
        n = ok.sum(0).astype(float)
        M0 = np.where(ok, M, 0.0)
        s = M0.sum(0)
        q = (M0 ** 2).sum(0)
        m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        # Unbiased mean square of true stimulus effects: (s^2 - q) / (n*(n-1)) - mean^2?
        # Easier: center each group's item means first? No, standard unbiased variance of true means:
        # Var(mean_k) = Var(true_k) + sigma_err_k^2 / n_k, where s_k^2 / n_k is the sample variance within item k!
        valid = n >= 2
        m_v = m[valid]
        within_var = np.where(valid, (q - s ** 2 / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan)
        return m, within_var / np.maximum(n, 1), valid

    m1, err1, v1 = stats(M1)
    m2, err2, v2 = stats(M2)
    k = v1 & v2
    if k.sum() < 4:
        return np.nan, np.nan
    x, y = m1[k], m2[k]
    raw_r = pc(x, y)
    cov_xy = np.cov(x, y, ddof=1)[0, 1]
    var_x = max(np.var(x, ddof=1) - np.mean(err1[k]), 1e-6)
    var_y = max(np.var(y, ddof=1) - np.mean(err2[k]), 1e-6)
    dis_r = cov_xy / np.sqrt(var_x * var_y)
    return float(raw_r), float(np.clip(dis_r, -1.5, 1.5))

def eval_hater_lover(rows, styles_to_test, label, min_items_per_style=6, reps=20):
    """rows: list of (person, item, style, rating[, time])"""
    has_time = len(rows[0]) == 5
    # Build person -> overall mean (for centering), and per-style matrices
    by_p = collections.defaultdict(list)
    by_item_style = {}
    for r in rows:
        by_p[r[0]].append(r[3])
        by_item_style[r[1]] = r[2]
    p_mean = {p: float(np.nanmean(v)) for p, v in by_p.items() if np.isfinite(v).sum() >= 5}
    p_std = {p: float(np.nanstd(v)) for p, v in by_p.items() if np.isfinite(v).sum() >= 5}
    valid_p = {p for p, s in p_std.items() if np.isfinite(s) and s > 0}

    # Build person x item rating dict (time 0 and optional time 1)
    R0 = collections.defaultdict(dict)
    R1 = collections.defaultdict(dict)
    for r in rows:
        p, it, st, val = r[0], r[1], r[2], r[3]
        if p not in valid_p or not np.isfinite(val): continue
        if has_time and r[4] == 1:
            R1[p][it] = val
        else:
            R0[p][it] = val

    print(f"\n=== {label} ===")
    all_dis, all_raw, all_pair_h, all_pair_hw, all_pair_l, all_pair_lw, all_self_w = [], [], [], [], [], [], []
    for st in styles_to_test:
        items = sorted({it for it, s in by_item_style.items() if s == st})
        if len(items) < min_items_per_style:
            continue
        # People who rated enough items in this style
        ppl = sorted([p for p in R0 if sum(it in R0[p] for it in items) >= min(6, len(items) // 2)])
        if len(ppl) < 12:
            continue
        M = np.full((len(ppl), len(items)), np.nan)
        M1 = np.full((len(ppl), len(items)), np.nan) if has_time else None
        p_ov = np.array([p_mean[p] for p in ppl])
        for i, p in enumerate(ppl):
            for j, it in enumerate(items):
                if it in R0[p]: M[i, j] = R0[p][it]
                if has_time and it in R1[p]: M1[i, j] = R1[p][it]

        st_raw, st_dis = [], []
        st_ph, st_phw, st_pl, st_plw, st_sw = [], [], [], [], []
        mean_gap_lh = []
        for rep in range(reps):
            perm = g.permutation(len(items))
            A, B = perm[:len(items) // 2], perm[len(items) // 2:]
            # Relative preference for this style on Half A ONLY (style mean minus person's overall mean)
            # If only one style in dataset, use raw Half A mean
            pref_A = np.nanmean(M[:, A], 1) - (p_ov if len(styles_to_test) > 1 else 0.0)
            ok_A = np.isfinite(pref_A) & (np.isfinite(M[:, B]).sum(1) >= 2)
            idx_ok = np.where(ok_A)[0]
            if len(idx_ok) < 12: continue
            q33, q67 = np.quantile(pref_A[idx_ok], [1 / 3, 2 / 3])
            haters = idx_ok[pref_A[idx_ok] <= q33]
            lovers = idx_ok[pref_A[idx_ok] >= q67]
            if len(haters) < 4 or len(lovers) < 4: continue
            mean_gap_lh.append(np.nanmean(M[lovers][:, B]) - np.nanmean(M[haters][:, B]))

            # Center each person's ratings on Half B to remove mean offset, keep within-style ranking
            MB_h = M[haters][:, B] - np.nanmean(M[haters][:, B], 1, keepdims=True)
            MB_l = M[lovers][:, B] - np.nanmean(M[lovers][:, B], 1, keepdims=True)
            rr, dr = noise_removed_r(MB_h, MB_l)
            if np.isfinite(rr): st_raw.append(rr)
            if np.isfinite(dr): st_dis.append(dr)

            # Pairwise test on Half B: Lovers' mean defines reference order (leave-one-out for lovers!)
            lov_sum = np.nansum(MB_l, 0)
            lov_cnt = np.isfinite(MB_l).sum(0)
            lov_mean = np.where(lov_cnt >= 3, lov_sum / np.maximum(lov_cnt, 1), np.nan)
            # Collect all pairs (j1, j2) with valid lover means
            valid_b = [j for j in range(len(B)) if np.isfinite(lov_mean[j])]
            if len(valid_b) < 2: continue
            gaps_all = [abs(lov_mean[j1] - lov_mean[j2]) for u, j1 in enumerate(valid_b) for j2 in valid_b[u + 1:]]
            wide_thr = np.quantile(gaps_all, 0.80)

            # Haters judging Half-B pairs
            h_ok, hw_ok = [], []
            for row in M[haters][:, B]:
                for u, j1 in enumerate(valid_b):
                    if not np.isfinite(row[j1]): continue
                    for j2 in valid_b[u + 1:]:
                        if not np.isfinite(row[j2]) or row[j1] == row[j2]: continue
                        if lov_mean[j1] == lov_mean[j2]: continue
                        agree = (row[j1] > row[j2]) == (lov_mean[j1] > lov_mean[j2])
                        h_ok.append(agree)
                        if abs(lov_mean[j1] - lov_mean[j2]) >= wide_thr:
                            hw_ok.append(agree)
            # Lovers judging Half-B pairs (leave-self-out lover mean!)
            l_ok, lw_ok = [], []
            for li, idx_p in enumerate(lovers):
                row = M[idx_p, B]
                row_c = MB_l[li]
                for u, j1 in enumerate(valid_b):
                    if not np.isfinite(row[j1]) or lov_cnt[j1] < 4: continue
                    m1 = (lov_sum[j1] - row_c[j1]) / (lov_cnt[j1] - 1)
                    for j2 in valid_b[u + 1:]:
                        if not np.isfinite(row[j2]) or row[j1] == row[j2] or lov_cnt[j2] < 4: continue
                        m2 = (lov_sum[j2] - row_c[j2]) / (lov_cnt[j2] - 1)
                        if m1 == m2: continue
                        agree = (row[j1] > row[j2]) == (m1 > m2)
                        l_ok.append(agree)
                        if abs(m1 - m2) >= wide_thr:
                            lw_ok.append(agree)
            if h_ok: st_ph.append(np.mean(h_ok))
            if hw_ok: st_phw.append(np.mean(hw_ok))
            if l_ok: st_pl.append(np.mean(l_ok))
            if lw_ok: st_plw.append(np.mean(lw_ok))

            # Self-agreement ceiling on widest pairs (if rated twice)
            if has_time:
                sw = []
                for idx_p in idx_ok:
                    r0, r1 = M[idx_p, B], M1[idx_p, B]
                    for u, j1 in enumerate(valid_b):
                        if not (np.isfinite(r0[j1]) and np.isfinite(r1[j1])): continue
                        for j2 in valid_b[u + 1:]:
                            if not (np.isfinite(r0[j2]) and np.isfinite(r1[j2])): continue
                            if r0[j1] == r0[j2] or r1[j1] == r1[j2]: continue
                            if abs(lov_mean[j1] - lov_mean[j2]) >= wide_thr:
                                sw.append((r0[j1] > r0[j2]) == (r1[j1] > r1[j2]))
                if sw: st_sw.append(np.mean(sw))

        if not st_raw: continue
        rm, dm = np.mean(st_raw), np.mean(st_dis)
        ph, phw = np.mean(st_ph), np.mean(st_phw)
        pl, plw = np.mean(st_pl), np.mean(st_plw)
        self_s = f" | self(wide) {np.mean(st_sw):.1%}" if st_sw else ""
        print(f"  {st:14s} (n={len(ppl):4d}, k={len(items):3d}, L-H gap={np.mean(mean_gap_lh):+.2f}): "
              f"r_raw={rm:+.2f}, r_dis={dm:+.2f} | hater agrees {ph:.1%} (wide {phw:.1%}) vs lover {pl:.1%} (wide {plw:.1%}){self_s}")
        all_raw.append(rm); all_dis.append(dm); all_pair_h.append(ph); all_pair_hw.append(phw)
        all_pair_l.append(pl); all_pair_lw.append(plw)
        if st_sw: all_self_w.append(np.mean(st_sw))
    if all_dis:
        print(f"  >> {label} MEAN: r_raw={np.mean(all_raw):+.2f}, r_dis={np.mean(all_dis):+.2f} | "
              f"hater {np.mean(all_pair_h):.1%} (wide {np.mean(all_pair_hw):.1%}) vs lover {np.mean(all_pair_l):.1%} (wide {np.mean(all_pair_lw):.1%})")
    return all_dis, all_pair_hw

# =====================================================================
# 1. VOICES (Bruder et al. 2024: rated twice, 5 styles)
# =====================================================================
V_rows = [(q["rater"], q["item"], q["style"], num(q["score"]), 0 if q["time"] == "T1" else 1)
          for q in csv.DictReader(open("corpora/tastedata/voices.csv"))]
v_styles = sorted({r[2] for r in V_rows})
d_v, pw_v = eval_hater_lover(V_rows, v_styles, "Voices (22 singers x 5 styles, rated twice)")

# =====================================================================
# 2. CHORDS (80 sequences x 4 styles, rated twice)
# =====================================================================
C_raw = list(csv.DictReader(open("corpora/tastedata/chords_long.csv")))
seen = collections.defaultdict(int)
C_rows = []
for q in sorted(C_raw, key=lambda x: (x["who"], int(x["order"]))):
    k = (q["who"], q["item"])
    C_rows.append((q["who"], q["item"], q["kind"], num(q["r1"]), seen[k]))
    seen[k] += 1
d_c, pw_c = eval_hater_lover(C_rows, ["Klassik", "Jazz", "Avantgarde", "Random"], "Chords (80 sequences x 4 styles, rated twice)")

# =====================================================================
# 3. NHS FIELD SONGS (5,524 listeners x 118 songs, 4 functions + musicskill check)
# =====================================================================
code = {"I dislike it a lot": 1.0, "I dislike it a little": 2.0, "I like it a little": 3.0, "I like it a lot": 4.0}
N_rows = []
by_skill = collections.defaultdict(lambda: collections.defaultdict(list))
by_fam = collections.defaultdict(lambda: collections.defaultdict(list))
by_lang = collections.defaultdict(lambda: collections.defaultdict(list))
for q in csv.DictReader(open("corpora/tastedata/ratings.csv")):
    if q["like"] not in code: continue
    p = q["study"] + "|" + q["cohort"] + "|" + q["indx"]
    v = code[q["like"]]
    s = str(int(q["song"])).zfill(3)
    N_rows.append((p, s, q["songfunction"], v))
    by_skill[q["musicskill"]][s].append(v)
    by_fam[q["musictrad"]][s].append(v)
d_n, pw_n = eval_hater_lover(N_rows, ["danc", "heal", "baby", "love"], "NHS Field Songs (5,524 listeners x 4 song functions)", reps=15)

# Also check by musical skill & familiarity on NHS!
print("\n=== NHS FIELD SONGS: MUSICAL SKILL & FAMILIARITY INVARIANCE ===")
S_nhs = sorted({r[1] for r in N_rows})
sk_names = [k for k in sorted(by_skill) if len(by_skill[k]) == len(S_nhs) and sum(len(v) for v in by_skill[k].values()) > 500]
sk_means = {k: np.array([np.mean(by_skill[k][s]) for s in S_nhs]) for k in sk_names}
print("  Skill groups:", [(k, sum(len(v) for v in by_skill[k].values())) for k in sk_names])
for i, a in enumerate(sk_names):
    for b in sk_names[i + 1:]:
        print(f"    {a[:26]:26s} vs {b[:26]:26s}: r = {rc(sk_means[a], sk_means[b]):+.3f}")

# =====================================================================
# 4. FEAST 17 RELEASED GENRES (exposure + never-heard + musician vs non-musician)
# =====================================================================
feast_path = "corpora/feastdata/raw.csv" if os.path.exists("corpora/feastdata/raw.csv") else "corpora/feast_raw.csv"
print(f"\n=== FEAST 17 RELEASED GENRES ({feast_path}) ===")
FR = [q for q in csv.DictReader(open(feast_path, encoding="utf-8-sig")) if q["clip_response.Enjoyment"] in "12345"]
col_ex = {c[15:].lower(): c for c in FR[0] if c.startswith("genre_exposure")}
al = {"hip-hop": "hiphop", "hip hop": "hiphop", "sixties": "60s", "eighties": "80s", "r&b": "rnb",
      "video game": "vgs", "video games": "vgs", "vg": "vgs", "electro": "electronic"}
# Per-genre fan vs outsider agreement (including hip-hop and country specifically!)
by_g_clips = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [])))
by_mus = collections.defaultdict(lambda: collections.defaultdict(list))
for q in FR:
    gn = q["genre"]
    key = al.get(gn.lower(), gn.lower())
    val = float(q["clip_response.Enjoyment"])
    exv = num(q.get(col_ex.get(key, ""), ""))
    by_mus[q.get("demographics.musicianIdentification", "?")][q["renamed"]].append(val)
    if np.isfinite(exv):
        if exv >= 4: by_g_clips[gn][q["renamed"]][0].append(val)
        elif exv <= 2: by_g_clips[gn][q["renamed"]][1].append(val)

f_raws = []
for gn in sorted(by_g_clips):
    clips = [c for c, (a, b) in by_g_clips[gn].items() if len(a) >= 3 and len(b) >= 3]
    if len(clips) < 6: continue
    m_fan = np.array([np.mean(by_g_clips[gn][c][0]) for c in clips])
    m_out = np.array([np.mean(by_g_clips[gn][c][1]) for c in clips])
    rr = pc(m_fan, m_out)
    f_raws.append(rr)
    if gn.lower() in ("hip-hop", "hip hop", "country", "metal", "classical", "jazz", "electronic", "pop", "rock", "dance"):
        print(f"  {gn:12s} ({len(clips):2d} clips): fan vs low-exposure outsider raw r = {rr:+.2f} (fan mean {m_fan.mean():.2f}, out mean {m_out.mean():.2f})")
print(f"  All {len(f_raws)} genres mean raw r (uncorrected for small-n clip noise): {np.mean(f_raws):+.3f} (pos {sum(x > 0 for x in f_raws)}/{len(f_raws)})")

# Musician vs Non-musician on Feast
m_groups = [k for k in sorted(by_mus) if sum(len(v) for v in by_mus[k].values()) > 800]
print("  Musician ID groups:", [(k, sum(len(v) for v in by_mus[k].values())) for k in m_groups])
if len(m_groups) >= 2:
    # Compare all pairs of musician ID groups (e.g. 1=non-musician, 2=amateur/some, 3=musician)
    for i, ga in enumerate(m_groups):
        for gb in m_groups[i + 1:]:
            c_both = sorted(set(by_mus[ga]) & set(by_mus[gb]))
            c_both = [c for c in c_both if len(by_mus[ga][c]) >= 3 and len(by_mus[gb][c]) >= 3]
            if len(c_both) >= 20:
                r_mus = rc([np.mean(by_mus[ga][c]) for c in c_both], [np.mean(by_mus[gb][c]) for c in c_both])
                print(f"  Feast musicianID '{ga}' vs '{gb}' ({len(c_both)} clips): raw r = {r_mus:+.3f}")

# =====================================================================
# 5. STEAM MULTI-GENRE DATASETS: MANYMUSIC (10 genres) & EMOTIFY (4 genres)
# =====================================================================
d_mm, pw_mm, d_em, pw_em = [], [], [], []
if os.path.exists("corpora/manymusic/ratings.csv"):
    MM_rows = [(q["subjId"], q["trackId"], q["genreLabel"], float(q["liking"]))
               for q in csv.DictReader(open("corpora/manymusic/ratings.csv", encoding="utf-8-sig"))
               if q["source"].startswith("Jamendo") and q["liking"]]
    mm_genres = sorted({r[2] for r in MM_rows})
    d_mm, pw_mm = eval_hater_lover(MM_rows, mm_genres, "ManyMusic by people (10 genres)", min_items_per_style=8, reps=15)

if os.path.exists("corpora/emotify/data.csv"):
    # Check Emotify columns dynamically
    with open("corpora/emotify/data.csv", encoding="utf-8-sig") as f:
        er = list(csv.DictReader(f))
    print("\n  Emotify data.csv cols:", list(er[0].keys())[:15], "rows:", len(er))
    # Emotify has liked/disliked binary columns per trial + genre + track id
    lk_col = next((c for c in er[0] if "liked" in c.lower() and "dis" not in c.lower()), None)
    dl_col = next((c for c in er[0] if "disliked" in c.lower()), None)
    gn_col = next((c for c in er[0] if "genre" in c.lower()), None)
    tr_col = next((c for c in er[0] if "track" in c.lower()), None)
    us_col = next((c for c in er[0] if "user" in c.lower() or "subj" in c.lower() or "id" == c.lower()), None)
    if all((lk_col, dl_col, gn_col, tr_col, us_col)):
        EM_rows = []
        for q in er:
            v = float(q[lk_col]) - float(q[dl_col])
            EM_rows.append((q[us_col], q[tr_col], q[gn_col], v))
        em_genres = sorted({r[2] for r in EM_rows})
        d_em, pw_em = eval_hater_lover(EM_rows, em_genres, "Emotify (4 genres: rock, classical, pop, electronic)", min_items_per_style=10, reps=15)

# =====================================================================
# SUMMARY OF FIXED MARKS
# =====================================================================
all_ds = [x for x in (d_v, d_c, d_n, d_mm, d_em) if x]
all_pw = [x for x in (pw_v, pw_c, pw_n, pw_mm, pw_em) if x]
ds_means = [np.mean(x) for x in all_ds]
pw_means = [np.mean(x) for x in all_pw]
print("\n=== ENTRY 116 MARKS SUMMARY ===")
print(f"  Per-dataset mean r_dis(haters, lovers): {[round(x, 3) for x in ds_means]} | overall mean = {np.mean(ds_means):+.3f}")
print(f"  Per-dataset wide-pair hater agreement:  {[round(100*x, 1) for x in pw_means]} | overall mean = {np.mean(pw_means):.1%}")
print(f"  MARK (a) (all datasets > 0 and overall r_dis >= .60): {'PASS' if all(x > 0 for x in ds_means) and np.mean(ds_means) >= 0.60 else 'MISS'}")
print(f"  MARK (b) (overall wide-pair hater agreement >= 65%):  {'PASS' if np.mean(pw_means) >= 0.65 else 'MISS'}")
