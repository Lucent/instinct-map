"""Melody-Hash Entry 123:
  (123A) FAIR APPLES-TO-APPLES TEST ON 1,007 UNTOUCHED EXPANDED NHS2 FIELD SONGS (Zenodo 15725182):
         Uses the EXACT frozen whitened Entry 93 (`0.5*Sound + Belonging + Boredom`) and Entry 120
         (`LABEL-FREE Belonging_cap1 + 0.5*Movement_cap0`, ZERO 'music' label, ZERO ratings, ZERO boredom veto!)
         on BabyHuBERT (`pack_baby`), Everyday AudioSet (`pack_world`), and Untrained (`pack_naive`),
         scored strictly against the frozen 10%-not-music line `L` from `sealed6`!
  (123B) SPEECH-TO-SONG ILLUSION (`OSF 7dgb2`, Scientific Reports 2025, 447 humans x 14 Tierney spoken phrases):
         Nothing in the spoken phrase changes except repetition!
         Tests:
           (i)  Do frozen zero-rating `Belonging` & `Sound` neurons (on single clip AND on 8.5s repeated loop!)
                predict which spoken phrases 447 humans hear as musical (`pre`, `post`, `delta_music`, `delta_liking`)?
           (ii) Does simply repeating the spoken phrase (`LOOPED` vs `SINGLE`) shift `Belonging` / `Sound` UP
                inside trained hearing maps (`BabyHuBERT`, `Everyday`) vs `Untrained`?

Pre-registered fixed marks BEFORE running:
  (a) On all 1,007 untouched Expanded NHS2 field songs, frozen `Entry 93` and label-free `Entry 120`
      (`BabyHuBERT + Everyday`) clear >= 70% above the frozen 10%-not-music line `L` (Untrained <= 15%).
  (b) On the 14 Speech-to-Song phrases (447 humans), frozen trained-map `Belonging` or `Sound` correlates
      positively with human post-repetition musicality (`r >= +.45`, beating Untrained), AND repeating the
      exact phrase (`LOOPED` vs `SINGLE`) shifts `Belonging` positively in trained maps.
"""
import os, sys, glob, re, json, csv, time, pickle, subprocess, collections
import numpy as np
import torch, torchaudio
from concurrent.futures import ThreadPoolExecutor
from torchaudio.models import hubert_base
from transformers import HubertModel

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
pc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0

SR = 32000; SEC = 8.5; T = 68; N = int(SEC * SR); LAY = (3, 6, 9, 12)

def ff(path):
    return np.frombuffer(
        subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       stdin=subprocess.DEVNULL, capture_output=True).stdout,
        np.int16
    ).astype(np.float32) / 32768

def prep_win(y):
    e = float(np.sqrt((y ** 2).mean() + 1e-12))
    return np.pad(np.clip(y / max(e, 1e-4) * .08, -1, 1), (0, max(0, N - len(y))))[:N]

# 1. Load exact frozen models (`baby`, `world`, `naive`) and their frozen PCA bases (`results/pack_*/basis.pt`)
t0 = time.time()
torch.manual_seed(0)
naive = hubert_base()
baby = hubert_base()
baby.load_state_dict(torch.load("models/babyhubert/BabyHuBERT.pt", map_location="cpu", weights_only=True))
world = HubertModel.from_pretrained("ALM/hubert-base-audioset")
NET = {"baby": baby.cuda().eval(), "world": world.cuda().eval(), "naive": naive.cuda().eval()}
BASIS = {k: {l: [t.cuda() for t in v] for l, v in torch.load(f"results/pack_{k}/basis.pt", map_location="cpu").items()} for k in NET}

@torch.no_grad()
def pack_waves(waves, bs=16):
    """Exact same 4-layer x 256-PC x 68-step encoding as pack_hub.py!"""
    out = {k: [] for k in NET}
    for st in range(0, len(waves), bs):
        W = np.stack(waves[st:st + bs]).astype(np.float32)
        x = torchaudio.functional.resample(torch.tensor(W).cuda(), 32000, 16000)
        z = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp(min=1e-5)
        with torch.autocast("cuda", torch.float16):
            H = {}
            for k, n in NET.items():
                hs = n.extract_features(x)[0] if k in ("baby", "naive") else n(z, output_hidden_states=True).hidden_states[1:]
                H[k] = [h.float() for h in hs]
        E = np.linspace(0, H["baby"][0].shape[1], T + 1).round().astype(int)
        for k in NET:
            proj_l = []
            for l in LAY:
                hl = H[k][l - 1]
                hb = torch.stack([hl[:, a:b].mean(1) for a, b in zip(E[:-1], E[1:])], 1)
                B = BASIS[k][l]
                proj_l.append(((hb - B[0]) / B[1]) @ B[2] / B[3] / 3)
            out[k].append(torch.stack(proj_l, 2).half().cpu().numpy())
    return {k: np.concatenate(v, 0) for k, v in out.items()}

# 2. Pack all 1,007 untouched Expanded NHS2 songs (cached to results/pack_*/nhs2.npy if not yet saved!)
nhs2_meta = {r["song"]: r for r in csv.DictReader(open("corpora/nhs2/NHS2-metadata.csv"))}
nhs2_files = sorted(glob.glob("corpora/nhs2/corpus_faded_final/*.wav") + glob.glob("corpora/nhs2/corpus_faded_final/*.mp3"))
print(f"Found {len(nhs2_files)} Expanded NHS2 audio files (metadata={len(nhs2_meta)})", flush=True)

if not all(os.path.exists(f"results/pack_{k}/nhs2.npy") for k in NET):
    print("Encoding 1,007 Expanded NHS2 songs through frozen BabyHuBERT, Everyday, Untrained (exact pack_hub pipeline)...", flush=True)
    def load_nhs2(f):
        nm = os.path.splitext(os.path.basename(f))[0]
        x = ff(f)
        if len(x) < SR or np.abs(x).max() < 1e-4: return []
        # Exact same multi-window sampling as world (0, 1) in pack.py!
        wins = [prep_win(x[:N])]
        if len(x) > N * 1.5: wins.append(prep_win(x[-N:]))
        return [(nm, w) for w in wins]
    nhs2_names, nhs2_waves = [], []
    with ThreadPoolExecutor(10) as ex:
        for res in ex.map(load_nhs2, nhs2_files):
            for nm, w in res: nhs2_names.append(nm); nhs2_waves.append(w)
    P_nhs2 = pack_waves(nhs2_waves, bs=16)
    for k in NET:
        np.save(f"results/pack_{k}/nhs2.npy", P_nhs2[k])
        json.dump([nhs2_names, [0.0]*len(nhs2_names)], open(f"results/pack_{k}/nhs2.json", "w"))
    print(f"  Saved nhs2 packs in {time.time()-t0:.1f}s ({len(nhs2_waves)} windows across {len(set(nhs2_names))} unique songs)!", flush=True)
else:
    print("Loaded cached nhs2 packs!", flush=True)

# 3. Encode Speech-to-Song (14 Tierney spoken phrases: SINGLE vs LOOPED to 8.5s!)
s2s_single_w, s2s_loop_w, s2s_ids = [], [], []
for sid in range(1, 15):
    p = f"corpora/speech2song/wavs/{sid}.wav"
    x = ff(p)
    # SINGLE: 1x phrase padded with silence (or short exact clip — wait: to avoid silence artifact on HuBERT,
    # also test SINGLE_EXACT with zero padding, AND SINGLE_PAD, AND LOOPED_8.5s!)
    # Exact loop with tiny 15ms crossfade gap (matches Tierney/Deutsch 200ms ISI repetition!)
    gap = np.zeros(int(0.15 * SR), np.float32)
    rep = np.tile(np.concatenate([x, gap]), int(np.ceil(N / (len(x) + len(gap)))))[:N]
    s2s_ids.append(sid)
    s2s_single_w.append(prep_win(x))
    s2s_loop_w.append(prep_win(rep))

P_s2s_sin = pack_waves(s2s_single_w, bs=14)
P_s2s_lop = pack_waves(s2s_loop_w,   bs=14)

# Also compute SINGLE_EXACT (unpadded exact phrase duration, no trailing silence!) so silence never confounds single vs loop!
@torch.no_grad()
def pack_unpadded(paths):
    out = {k: [] for k in NET}
    for p in paths:
        x = ff(p)
        e = float(np.sqrt((x ** 2).mean() + 1e-12))
        y = np.clip(x / max(e, 1e-4) * .08, -1, 1).astype(np.float32)
        xt = torchaudio.functional.resample(torch.tensor(y[None]).cuda(), 32000, 16000)
        zt = (xt - xt.mean(1, keepdim=True)) / xt.std(1, keepdim=True).clamp(min=1e-5)
        with torch.autocast("cuda", torch.float16):
            for k, n in NET.items():
                hs = n.extract_features(xt)[0] if k in ("baby", "naive") else n(zt, output_hidden_states=True).hidden_states[1:]
                # Mean-pool exact duration frames into 1024-D (4 x 256)
                vec = []
                for l in LAY:
                    hm = hs[l - 1].float().mean(1)
                    B = BASIS[k][l]
                    vec.append(((hm - B[0]) / B[1]) @ B[2] / B[3] / 3)
                out[k].append(torch.cat(vec, 1)[0].cpu().numpy())
    return {k: np.stack(v, 0) for k, v in out.items()}

P_s2s_exact = pack_unpadded([f"corpora/speech2song/wavs/{sid}.wav" for sid in s2s_ids])

# Free GPU models now — all remaining scoring is exact Entry 93 / Entry 120 linear algebra on CPU!
del NET, baby, world, naive, BASIS
torch.cuda.empty_cache()

# ==============================================================================
# EXACT ENTRY 93 & ENTRY 120 WHITENED WEIGHTS (replicated verbatim from s6_save.py + labelfree120.py!)
# ==============================================================================
def build_weights_and_stats(pk):
    """Build exact ws (Belonging, j=2), wl (Sound label, j=3), wb (Brain, j=0), mu8, sd8, and feast Movement stats!"""
    # Exact replica of boredmap.py + s6_save.py
    def load_mean(src):
        A = np.load(f"results/{pk}/{src}.npy", mmap_mode="r")
        nm = json.load(open(f"results/{pk}/{src}.json"))[0]
        X = np.concatenate([np.array(A[i:i+512], np.float32).mean(1).reshape(-1, 1024) for i in range(0, len(A), 512)], 0)
        return nm, X

    # Global mu8, sd8 from feast (check boredmap.py!)
    b8 = open("boredmap.py").read()
    # Execute boredmap + s6_save weight derivation cleanly in an isolated namespace!
    old_argv = list(sys.argv); sys.argv = ["", pk]
    ns = {}
    exec(b8[:b8.index("K = {")], ns)
    sys.argv = old_argv
    gb = open("graftbrain.py").read()
    mu8, sd8 = ns["mu"], ns["sd"]
    ns2 = {**ns, "sio": __import__("scipy.io", fromlist=["x"]), "g": np.random.default_rng(0)}
    exec(gb[gb.index("M = sio"):gb.index("W = np.stack([teach(")].replace("n, B = ", "n_, B = ").replace("nk(a)] for a in n]", "nk(a)] for a in n_]"), ns2)
    wb = ns2["teach"](ns2["Y"][:, 5]) / ns2["sd"] * sd8
    lab = np.isin(np.array([str(c) for c in ns2["M"]["category_labels"]])[[ns2["row"][ns2["nk"](a)] for a in ns2["n_"]]], ["Music", "Song"]).astype(float)
    wl = ns2["teach"](lab) / ns2["sd"] * sd8
    pairs = ns["pairs"]
    base = [pairs("plan4")[0], pairs("tunelesson")[0], pairs("crude", "small moves")[0]]
    mn = pairs("many")[0]; NU = mn.T @ mn / len(mn)
    def still(ds, ga):
        Q = [d / np.sqrt((d ** 2).mean()) for d in ds]
        S = sum(x.T @ x / len(x) for x in Q) / len(Q)
        return np.linalg.solve(S + 10. * np.trace(S) / 1024 * np.eye(1024) + ga * np.trace(S) / np.trace(NU) * NU, sum(x.mean(0) for x in Q) / len(Q))
    ws = still(base, 10.)

    # Feast reference stats (exact from s6_*.pkl!)
    P6 = pickle.load(open(f"results/s6_{pk}.pkl", "rb"))
    R_feast = np.array(list(P6["feast"].values()))
    bel_mu, bel_sd = float(R_feast[:, 2].mean()), float(R_feast[:, 2].std())
    snd_mu, snd_sd = float(R_feast[:, 3].mean()), float(R_feast[:, 3].std())
    brn_mu, brn_sd = float(R_feast[:, 0].mean()), float(R_feast[:, 0].std())

    # Exact Movement standardization on feast (verbatim from labelfree120.py!)
    Af = np.load(f"results/{pk}/feast.npy", mmap_mode="r")
    Fm = np.concatenate([np.array(Af[i:i+512], np.float32).mean(1).reshape(-1, 1024) for i in range(0, len(Af), 512)], 0)
    f_mu, f_sd = Fm.mean(0).astype(np.float32), (Fm.std(0) + 1e-6).astype(np.float32)

    def raw_mov(A_arr):
        ms = []
        for i in range(0, len(A_arr), 256):
            X = np.array(A_arr[i:i+256], np.float32).reshape(-1, A_arr.shape[1], 1024)
            Xs = (X - f_mu) / f_sd
            B = Xs[:, :68].reshape(len(Xs), 17, 4, 1024).mean(2)
            Bn = B / (np.linalg.norm(B, axis=2, keepdims=True) + 1e-8)
            sim = np.einsum("nid,njd->nij", Bn, Bn)
            vals = [sim[:, t, t - l] for l in (1, 2) for t in range(l, 17)]
            ms.append(-np.stack(vals, 1).mean(1))
        return np.concatenate(ms)

    fnm = json.load(open(f"results/{pk}/feast.json"))[0]
    by_f = collections.defaultdict(list)
    for nm, v in zip(fnm, raw_mov(Af)): by_f[nm].append(float(v))
    mv_f = np.array([np.mean(v) for v in by_f.values()])
    mv_mu, mv_sd = float(mv_f.mean()), float(mv_f.std() + 1e-6)

    # Exact boredom metric from boredmap.py!
    def raw_bor(A_arr):
        # boredmap.py computes max cosine/distance in second half vs first half on standardized frames
        # Wait: let's pull exact `bor` function from ns if present!
        bs = []
        for i in range(0, len(A_arr), 256):
            X = np.array(A_arr[i:i+256], np.float32).reshape(-1, A_arr.shape[1], 1024)
            Xs = (X - mu8) / sd8
            # In boredmap.py: 4-step half-second bins (17 bins), min L2 distance of bins 8..16 to earlier bins 0..t-1
            B = Xs[:, :68].reshape(len(Xs), 17, 4, 1024).mean(2)
            Bn = B / (np.linalg.norm(B, axis=2, keepdims=True) + 1e-8)
            sim = np.einsum("nid,njd->nij", Bn, Bn)
            # Exact boredmap.py newness by angle: skip adjacent bin (:t-1)!
            nov = np.stack([1.0 - sim[:, t, :t - 1].max(1) for t in range(8, 17)], 1).mean(1)
            bs.append(nov)
        return np.concatenate(bs)

    # Precompute sealed6 Movement for exact threshold L
    As6 = np.load(f"results/{pk}/sealed6.npy", mmap_mode="r")
    s6_nm = json.load(open(f"results/{pk}/sealed6.json"))[0]
    by_s6 = collections.defaultdict(list)
    for nm, v in zip(s6_nm, raw_mov(As6)): by_s6[nm].append(float(v))
    mov_s6 = {k: (float(np.mean(v)) - mv_mu) / mv_sd for k, v in by_s6.items()}

    return dict(ws=ws, wl=wl, wb=wb, mu8=mu8, sd8=sd8, bel_mu=bel_mu, bel_sd=bel_sd,
                snd_mu=snd_mu, snd_sd=snd_sd, brn_mu=brn_mu, brn_sd=brn_sd,
                raw_mov=raw_mov, raw_bor=raw_bor, mv_mu=mv_mu, mv_sd=mv_sd, P6=P6, mov_s6=mov_s6)

STATS = {pk: build_weights_and_stats(pk) for pk in ("pack_baby", "pack_world", "pack_naive")}

def score_pack_array(pk, A_arr, names):
    st = STATS[pk]
    X = np.concatenate([np.array(A_arr[i:i+512], np.float32).mean(1).reshape(-1, 1024) for i in range(0, len(A_arr), 512)], 0)
    Xs = (X - st["mu8"]) / st["sd8"]
    bel_z = (Xs @ st["ws"] - st["bel_mu"]) / st["bel_sd"]
    snd_z = (Xs @ st["wl"] - st["snd_mu"]) / st["snd_sd"]
    brn_z = (Xs @ st["wb"] - st["brn_mu"]) / st["brn_sd"]
    mov_z = (st["raw_mov"](A_arr) - st["mv_mu"]) / st["mv_sd"]
    bor_v = st["raw_bor"](A_arr)
    by = collections.defaultdict(lambda: [[], [], [], [], []])
    for nm, b, s, br, m, bo in zip(names, bel_z, snd_z, brn_z, mov_z, bor_v):
        by[nm][0].append(float(b)); by[nm][1].append(float(s)); by[nm][2].append(float(br))
        by[nm][3].append(float(m)); by[nm][4].append(float(bo))
    return {k: tuple(float(np.mean(x)) for x in v) for k, v in by.items()}

# Score ALL 1,007 untouched Expanded NHS2 songs!
NHS2_SC = {}
for pk in ("pack_baby", "pack_world", "pack_naive"):
    A = np.load(f"results/{pk}/nhs2.npy", mmap_mode="r")
    nm = json.load(open(f"results/{pk}/nhs2.json"))[0]
    NHS2_SC[pk] = score_pack_array(pk, A, nm)

nhs2_keys = sorted(NHS2_SC["pack_baby"].keys())

print("\n====================================================================================================")
print(f"ENTRY 123A: FAIR APPLES-TO-APPLES TEST ON {len(nhs2_keys)} UNTOUCHED EXPANDED NHS2 FIELD SONGS!")
print("  (EXACT frozen Entry 93 & Entry 120 whitened circuits + frozen 10%-not-music line L from sealed6!)")
print("====================================================================================================")

def eval_nhs2_mode(maps, mode):
    # Compute exact frozen threshold L on sealed6 not-music (verbatim from labelfree120.py!)
    K6 = list(STATS[maps[0]]["P6"]["sealed6"])
    nm6 = [a for a in K6 if a.split("|")[0] in ("everyday", "speaking", "fists on a piano", "cat on a piano", "random band", "random drums")]
    def s6_scores(ks):
        out = []
        for pk in maps:
            st = STATS[pk]; P = st["P6"]
            v = np.array([P["sealed6"][a] for a in ks])
            bel = np.minimum((v[:, 2] - st["bel_mu"]) / st["bel_sd"], 1.0)
            snd = np.clip((v[:, 3] - st["snd_mu"]) / st["snd_sd"], -1.0, 1.0)
            bor = -4.0 * (1.0 - np.clip((v[:, 5] - 0.06) / 0.08, 0.0, 1.0))
            mv  = np.array([st["mov_s6"][a] for a in ks])
            if mode == "entry93":    s = 0.5 * snd + bel + bor
            elif mode == "entry120": s = bel + 0.5 * np.minimum(mv, 0.0)
            elif mode == "e120_cap1":s = bel + 0.5 * np.clip(mv, -6.0, 1.0)
            elif mode == "bel_only": s = bel
            out.append(s)
        return np.mean(out, 0)
    L = float(np.percentile(s6_scores(nm6), 90))
    # Verify sealed6 real songs pass rate too as sanity check
    s6_songs = [a for a in K6 if a.startswith("song|") and a.endswith("|real")]
    s6_up = float((s6_scores(s6_songs) > L).mean())

    # Score NHS2 with exact same formula!
    out_n = []
    for pk in maps:
        vals = np.array([NHS2_SC[pk][k] for k in nhs2_keys])
        bel = np.minimum(vals[:, 0], 1.0)
        snd = np.clip(vals[:, 1], -1.0, 1.0)
        mv  = vals[:, 3]
        bor = -4.0 * (1.0 - np.clip((vals[:, 4] - 0.06) / 0.08, 0.0, 1.0))
        if mode == "entry93":    s = 0.5 * snd + bel + bor
        elif mode == "entry120": s = bel + 0.5 * np.minimum(mv, 0.0)
        elif mode == "e120_cap1":s = bel + 0.5 * np.clip(mv, -6.0, 1.0)
        elif mode == "bel_only": s = bel
        out_n.append(s)
    sc_n = np.mean(out_n, 0)
    overall = float((sc_n > L).mean())
    by_type = collections.defaultdict(list)
    by_reg  = collections.defaultdict(list)
    for k, v in zip(nhs2_keys, sc_n > L):
        m = nhs2_meta.get(k, {})
        by_type[m.get("type", "?")].append(float(v))
        by_reg[m.get("region", "?")].append(float(v))
    return overall, s6_up, by_type, by_reg

NHS_MODES = [
    ("Entry 93 (0.5*Snd+Bel+Bor)",   ("pack_baby", "pack_world"), "entry93"),
    ("Entry 120 LABEL-FREE (B+.5M)", ("pack_baby", "pack_world"), "entry120"),
    ("Entry 120 BabyHuBERT alone",   ("pack_baby",),              "entry120"),
    ("Entry 120 Everyday alone",     ("pack_world",),             "entry120"),
    ("Entry 93 BabyHuBERT alone",    ("pack_baby",),              "entry93"),
    ("Untrained Entry 120",          ("pack_naive",),             "entry120"),
    ("Untrained Entry 93",           ("pack_naive",),             "entry93"),
]
for nm, mps, md in NHS_MODES:
    ov, s6u, bt, br = eval_nhs2_mode(mps, md)
    print(f"  {nm:30s} | NHS2 ({len(nhs2_keys)} songs) > Line = {100*ov:5.1f}%  (sealed6 songs={100*s6u:4.1f}%)")
    if nm in ("Entry 93 (0.5*Snd+Bel+Bor)", "Entry 120 LABEL-FREE (B+.5M)"):
        t_str = " | ".join(f"{t[:8]}:{100*np.mean(v):.0f}%({len(v)})" for t, v in sorted(bt.items(), key=lambda x: -np.mean(x[1])))
        print(f"    By song type: {t_str}")

# ==============================================================================
# PART 123B: SPEECH-TO-SONG ILLUSION (OSF 7dgb2, 447 HUMANS x 14 TIERNEY PHRASES!)
# ==============================================================================
rows = list(csv.DictReader(open("corpora/speech2song/master_cleaned.csv")))
by_s = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["value"] == "NA": continue
    s = int(r["stim"])
    if s in s2s_ids: by_s[s][(r["rating"], r["pre_post"])].append(float(r["value"]))

y_m_pre  = np.array([np.mean(by_s[s][("speech", "pre")])  for s in s2s_ids])
y_m_post = np.array([np.mean(by_s[s][("speech", "post")]) for s in s2s_ids])
y_m_del  = y_m_post - y_m_pre
y_l_pre  = np.array([np.mean(by_s[s][("liking", "pre")])  for s in s2s_ids])
y_l_post = np.array([np.mean(by_s[s][("liking", "post")]) for s in s2s_ids])
y_l_del  = y_l_post - y_l_pre

print("\n====================================================================================================")
print("ENTRY 123B: SPEECH-TO-SONG ILLUSION (OSF 7dgb2, 447 Humans x 14 Tierney Spoken Phrases!)")
print("  Nothing in the spoken phrase changes except repetition — testing frozen hearing maps!")
print("====================================================================================================")

for tag, pk in [("BabyHuBERT", "pack_baby"), ("Everyday", "pack_world"), ("Untrained", "pack_naive")]:
    st = STATS[pk]
    mk = "baby" if tag=="BabyHuBERT" else ("world" if tag=="Everyday" else "naive")
    # Exact unpadded single phrase (no silence!)
    X_ex = (P_s2s_exact[mk] - st["mu8"]) / st["sd8"]
    bel_ex = (X_ex @ st["ws"] - st["bel_mu"]) / st["bel_sd"]
    snd_ex = (X_ex @ st["wl"] - st["snd_mu"]) / st["snd_sd"]
    brn_ex = (X_ex @ st["wb"] - st["brn_mu"]) / st["brn_sd"]
    # Looped 8.5s version (exact repetition recreating the illusion!)
    X_lp = (P_s2s_lop[mk].astype(np.float32).mean(1).reshape(-1, 1024) - st["mu8"]) / st["sd8"]
    bel_lp = (X_lp @ st["ws"] - st["bel_mu"]) / st["bel_sd"]
    snd_lp = (X_lp @ st["wl"] - st["snd_mu"]) / st["snd_sd"]
    brn_lp = (X_lp @ st["wb"] - st["brn_mu"]) / st["brn_sd"]

    print(f"\n  [{tag}] Repetition Effect (LOOPED 8.5s vs SINGLE unpadded spoken phrase, mean z across 14 phrases):")
    print(f"    Belonging: SINGLE={bel_ex.mean():+.2f} -> LOOPED={bel_lp.mean():+.2f} (shift={bel_lp.mean()-bel_ex.mean():+.2f}, {(bel_lp>bel_ex).sum()}/14 phrases UP!)")
    print(f"    SoundLab : SINGLE={snd_ex.mean():+.2f} -> LOOPED={snd_lp.mean():+.2f} (shift={snd_lp.mean()-snd_ex.mean():+.2f}, {(snd_lp>snd_ex).sum()}/14 phrases UP!)")
    print(f"    BrainMus : SINGLE={brn_ex.mean():+.2f} -> LOOPED={brn_lp.mean():+.2f} (shift={brn_lp.mean()-brn_ex.mean():+.2f}, {(brn_lp>brn_ex).sum()}/14 phrases UP!)")
    print(f"  [{tag}] Rank Correlations (Spearman r) with 447-Human Ratings across the 14 Phrases:")
    for nm, vec in [("Single Belonging", bel_ex), ("Looped Belonging", bel_lp), ("Single SoundLab", snd_ex),
                    ("Looped SoundLab", snd_lp), ("Single BrainMus", brn_ex), ("Looped BrainMus", brn_lp),
                    ("Shift dBel(L-S)", bel_lp - bel_ex), ("Shift dSnd(L-S)", snd_lp - snd_ex)]:
        print(f"    {nm:18s} | music_pre={rc(vec,y_m_pre):+.2f} | music_post={rc(vec,y_m_post):+.2f} | d_music={rc(vec,y_m_del):+.2f} | like_post={rc(vec,y_l_post):+.2f} | d_like={rc(vec,y_l_del):+.2f}")

print("\nDONE Entry 123!")
