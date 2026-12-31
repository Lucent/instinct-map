"""Melody-Hash Entry 124:
  (124A) LIVE BIDIRECTIONAL CAUSAL STEERING (+3sd vs -3sd) OF MUSICGEN-MEDIUM'S ZERO-RATING BELONGING MLP NEURONS:
         Breaks through Entry 122's ablation redundancy using Entry 8's bidirectional steering protocol!
         Wires top-64 & top-256 ZERO-RATING Belonging MLP neurons strictly on `plan4` train pairs (ZERO ratings,
         ZERO test songs), then injects +3sd vs -3sd live during MusicGen's forward pass and measures selective
         log-likelihood flipping across:
           - Held-out plan4 Real > Broken music pairs (disjoint songs!)
           - Sealed6 Real Songs > Random Chaos (fists/cat/random band/drums)
           - Sealed6 Real Songs > Everyday Sounds
           - Sealed6 Real Songs > Speaking
         Compared strictly against 5x EXACT LAYER + RMS-NORM-MATCHED random steering!

  (124B) CLOSING THE UNTOUCHED 1,007-SONG EXPANDED NHS2 GAP — 100% LABEL-FREE & FULLY LOGGED:
         Evaluates ALL 1,007 untouched Expanded NHS2 field songs (39 world regions, 10 song functions) against the
         EXACT frozen 10%-not-music line L calibrated strictly on `sealed6` (ZERO tuning on NHS2!) using:
           1) BabyHuBERT + Everyday frozen Entry 120 (`Belonging + 0.5*Movement_cap0`)
           2) Adding Entry 99 LABEL-FREE `Pulse` (`even clock vs uneven clock`, ZERO 'music' label!)
           3) Adding `MusicGen-medium` ZERO-RATING Belonging MLP circuit (K=16 & K=64, trained ONLY on `plan4`!)
           4) Full Label-Free Neural Map Union (`BabyHuBERT + Everyday [Belonging+Pulse+Movement] + MusicGen Belonging`)
           5) Untrained `pack_naive` control!

Fixed marks BEFORE running:
  (a) On (124A), live bidirectional steering of MusicGen-medium's zero-rating Belonging MLP neurons selectively flips
      `Real > Broken` and `Song > Everyday / Speaking / Chaos` audio NLL margins significantly above 5x layer+RMS-matched
      random steering (z >= +3.0)!
  (b) On (124B), combining the 100% label-free neural maps (BabyHuBERT + Everyday [Belonging + Pulse + Movement]
      + MusicGen zero-rating Belonging) lifts untouched Expanded NHS2 (1,007 field songs) from 50.7% -> >= 70% above
      the frozen 10%-not-music line L, with Dance climbing sharply, while Untrained stays <= 15%!
"""
import os, sys, gc, glob, json, csv, time, pickle, subprocess, collections
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import MusicgenForConditionalGeneration as MG

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
q = lambda a: a.split("|")

SR = 32000
SEC = 5.0
N = int(SEC * SR)

def norm_wav(x):
    if len(x) < N: x = np.pad(x, (0, N - len(x)))
    else: x = x[:N]
    e = float(np.sqrt((x ** 2).mean() + 1e-12))
    return np.clip(x / max(e, 1e-4) * 0.08, -1.0, 1.0).astype(np.float32)

def ff32(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         stdin=subprocess.DEVNULL, capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    st = max(0, (len(x) - N) // 2)
    return norm_wav(x[st:st + N])

def load_npy_32k(corpus):
    a = np.load(f"corpora/{corpus}/a.npy", mmap_mode="r")
    names = json.load(open(f"corpora/{corpus}/n.json"))
    out = np.stack([norm_wav(np.array(a[i, :N], dtype=np.float32) / 32768.0) for i in range(len(a))], 0)
    return names, out

t0 = time.time()
print("Loading audio (plan4, sealed6, nhs-118, nhs2-1007) + MusicGen-medium...", flush=True)
n_p4, W_p4 = load_npy_32k("plan4")
n_s6, W_s6 = load_npy_32k("sealed6")

J_nhs = json.load(open("corpora/nhs/like.json"))["like"]
S_nhs = sorted(J_nhs)
G_nhs = sorted({k for s in S_nhs for k in J_nhs[s]}, key=lambda k: -sum(J_nhs[s].get(k, [0])[0] for s in S_nhs))
G_nhs = [k for k in G_nhs if np.mean([J_nhs[s].get(k, [0])[0] >= 5 for s in S_nhs]) > 0.8]
col = {k: np.array([J_nhs[s][k][1] if k in J_nhs[s] else np.nan for s in S_nhs]) for k in G_nhs}
Z_nhs = {k: rk(np.where(np.isnan(v), np.nanmean(v), v)) for k, v in col.items()}
y_nhs_like = np.mean([Z_nhs[k] for k in G_nhs], 0)
nhs_files = {f.split("-")[-1][:-4]: f for f in glob.glob("corpora/nhs/*.mp3")}
W_nhs = np.stack([ff32(nhs_files[s]) for s in S_nhs], 0)

nhs2_meta = {r["song"]: r for r in csv.DictReader(open("corpora/nhs2/NHS2-metadata.csv"))}
nhs2_files = sorted(glob.glob("corpora/nhs2/corpus_faded_final/*.wav") + glob.glob("corpora/nhs2/corpus_faded_final/*.mp3"))
def _load_one_nhs2(f):
    nm = os.path.splitext(os.path.basename(f))[0]
    return nm, ff32(f)
with ThreadPoolExecutor(10) as ex:
    nhs2_loaded = list(ex.map(_load_one_nhs2, nhs2_files))
n_nhs2 = [nm for nm, _ in nhs2_loaded]
W_nhs2 = np.stack([w for _, w in nhs2_loaded], 0)
print(f"Loaded all audio in {time.time()-t0:.1f}s (nhs2={len(n_nhs2)} songs)", flush=True)

# Disjoint-song train/test split of plan4 (EXACT Entry 122 split!)
p4_by_key = collections.defaultdict(dict)
for i, nm in enumerate(n_p4):
    parts = nm.split("|")
    if len(parts) >= 3 and parts[-1] in ("0", "1"):
        p4_by_key["|".join(parts[:-1])][parts[-1]] = i
p4_pairs = sorted([(k, v["1"], v["0"]) for k, v in p4_by_key.items() if "1" in v and "0" in v])
songs_p4 = sorted(set("|".join(k.split("|")[:2]) for k, _, _ in p4_pairs))
perm_s = np.random.default_rng(0).permutation(len(songs_p4))
te_songs = set(songs_p4[i] for i in perm_s[:len(songs_p4) // 5])
p4_tr = [(w, l) for k, w, l in p4_pairs if "|".join(k.split("|")[:2]) not in te_songs]
p4_te = [(w, l) for k, w, l in p4_pairs if "|".join(k.split("|")[:2]) in te_songs]

G6 = collections.defaultdict(list)
for i, nm in enumerate(n_s6):
    G6[q(nm)[0] + (": " + q(nm)[2] if q(nm)[0] in ("song", "tune") else "")].append(i)
s6_real = np.array(G6["song: real"], dtype=int)
s6_ev   = np.array(G6["everyday"], dtype=int)
s6_sp   = np.array(G6["speaking"], dtype=int)
s6_ch   = np.array([i for k in ("fists on a piano", "cat on a piano", "random band", "random drums") for i in G6[k]], dtype=int)
s6_nm   = np.array([i for k in ("everyday", "speaking", "fists on a piano", "cat on a piano", "random band", "random drums") for i in G6[k]], dtype=int)

net = MG.from_pretrained("models/musicgen-medium", dtype=torch.float16).cuda().eval()
codec = net.audio_encoder.float()
dec = net.decoder
c_ = net.config.decoder
K_cb, pad_id = c_.num_codebooks, c_.pad_token_id
dec_layers = dec.model.decoder.layers
nl = len(dec_layers); dm = dec_layers[0].fc2.in_features

@torch.no_grad()
def encode_codes(W, bs=24):
    out = []
    for st in range(0, len(W), bs):
        c = codec.encode(torch.tensor(W[st:st + bs, None], device="cuda", dtype=torch.float32)).audio_codes[0]
        out.append(c.cpu())
    return torch.cat(out, 0)

@torch.no_grad()
def extract_mlp_all_layers(codes, bs=12):
    N_it = len(codes)
    M = np.empty((N_it, nl, dm), dtype=np.float16)
    buf = [None] * nl; hooks = []
    for li, lay in enumerate(dec_layers):
        def mk(l_i):
            def fn(m, inp): buf[l_i] = inp[0].float().mean(1).cpu().numpy().astype(np.float16)
            return fn
        hooks.append(lay.fc2.register_forward_pre_hook(mk(li)))
    try:
        for st in range(0, N_it, bs):
            c = codes[st:st + bs].cuda(); B, _, F = c.shape
            x = torch.full((B, K_cb, F + K_cb), pad_id, device="cuda", dtype=torch.long)
            for k in range(K_cb): x[:, k, 1 + k:1 + k + F] = c[:, k, :F + K_cb - 1 - k]
            enc_z = torch.zeros(B, 1, c_.hidden_size, device="cuda", dtype=torch.float16)
            _ = dec(input_ids=x.reshape(B * K_cb, -1)[:, :-1], encoder_hidden_states=enc_z, use_cache=False)
            for li in range(nl): M[st:st + B, li] = buf[li]
    finally:
        for h in hooks: h.remove()
    return M

@torch.no_grad()
def extract_selected_neurons(codes, neuron_list, bs=16):
    """Fast extraction of ONLY the selected MLP neurons on large corpora (like 1,007 NHS2 + 2,652 sealed6)!"""
    N_it = len(codes)
    by_l = collections.defaultdict(list)
    for j, (li, ni) in enumerate(neuron_list): by_l[li].append((j, ni))
    out = np.zeros((N_it, len(neuron_list)), dtype=np.float32)
    buf = {}; hooks = []
    for li, items in by_l.items():
        nis = torch.tensor([x[1] for x in items], dtype=torch.long, device="cuda")
        js  = [x[0] for x in items]
        def mk(l_i, idx_t, j_l):
            def fn(m, inp): buf[l_i] = (j_l, inp[0].float().index_select(-1, idx_t).mean(1).cpu().numpy())
            return fn
        hooks.append(dec_layers[li].fc2.register_forward_pre_hook(mk(li, nis, js)))
    try:
        for st in range(0, N_it, bs):
            c = codes[st:st + bs].cuda(); B, _, F = c.shape
            x = torch.full((B, K_cb, F + K_cb), pad_id, device="cuda", dtype=torch.long)
            for k in range(K_cb): x[:, k, 1 + k:1 + k + F] = c[:, k, :F + K_cb - 1 - k]
            enc_z = torch.zeros(B, 1, c_.hidden_size, device="cuda", dtype=torch.float16)
            _ = dec(input_ids=x.reshape(B * K_cb, -1)[:, :-1], encoder_hidden_states=enc_z, use_cache=False)
            for j_l, vals in buf.values():
                out[st:st + B, j_l] = vals
    finally:
        for h in hooks: h.remove()
    return out

# 1. Wire MusicGen Zero-Rating Belonging MLP neurons strictly on plan4 TRAIN pairs!
t1 = time.time()
tr_sub = p4_tr[:300]
tr_ids = sorted(set([w for w, l in tr_sub] + [l for w, l in tr_sub]))
tr_pos = {orig: pos for pos, orig in enumerate(tr_ids)}
C_tr = encode_codes(W_p4[tr_ids], 24)
M_tr = extract_mlp_all_layers(C_tr, 12)

mu_p4  = M_tr.astype(np.float32).mean(0)
sd_p4  = M_tr.astype(np.float32).std(0) + 1e-4
rms_p4 = np.sqrt(np.mean(M_tr.astype(np.float32) ** 2, 0))

tw = np.array([tr_pos[w] for w, l in tr_sub]); tl = np.array([tr_pos[l] for w, l in tr_sub])
Z_bel = np.zeros((nl, dm), np.float32)
for li in range(nl):
    d = (M_tr[tw, li].astype(np.float32) - M_tr[tl, li].astype(np.float32)) / sd_p4[li]
    Z_bel[li] = d.mean(0) / (d.std(0) + 1e-6)
del M_tr; gc.collect()
print(f"Wired MusicGen Zero-Rating Belonging MLP map (294,912 neurons) in {time.time()-t1:.1f}s!", flush=True)

fl = Z_bel.ravel()
def topk_mg(K):
    idx = np.argsort(np.abs(fl))[-K:][::-1]
    return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

def match_rand_mg(ns, seed):
    rg = np.random.default_rng(seed)
    used = set(ns)
    rn, rs = [], []
    for li, ni in ns:
        r0 = rms_p4[li, ni]
        cand = np.argsort(np.abs(rms_p4[li] - r0))[:60]
        rg.shuffle(cand)
        picked = None
        for c in cand:
            if (li, int(c)) not in used:
                picked = (li, int(c)); used.add(picked); break
        if picked is None: picked = (li, int(cand[0]))
        rn.append(picked); rs.append(float(rg.choice([-1.0, 1.0])))
    return rn, rs

# ==============================================================================
# PART 124A: LIVE BIDIRECTIONAL CAUSAL STEERING (+3sd vs -3sd) IN MUSICGEN-MEDIUM!
# ==============================================================================
print("\n====================================================================================================")
print("ENTRY 124A: LIVE BIDIRECTIONAL CAUSAL STEERING (+3sd vs -3sd) IN MUSICGEN-MEDIUM!")
print("  (Zero-rating Belonging MLP neurons vs 5x EXACT LAYER + RMS-NORM-MATCHED random steering!)")
print("====================================================================================================", flush=True)

te_sub = p4_te[:80]
C_te_real = encode_codes(W_p4[[w for w, l in te_sub]], 24)
C_te_brok = encode_codes(W_p4[[l for w, l in te_sub]], 24)
C_s6_all  = encode_codes(W_s6, 24)
C_s6_song = C_s6_all[s6_real[:40]]
C_s6_ch   = C_s6_all[s6_ch[:40]]
C_s6_ev   = C_s6_all[s6_ev[:40]]
C_s6_sp   = C_s6_all[s6_sp[:40]]

@torch.no_grad()
def eval_mg_steer(ns=None, sg=None, alpha=0.0):
    hooks = []
    if ns is not None and alpha != 0.0:
        by_l = collections.defaultdict(list)
        for (li, ni), s in zip(ns, sg):
            by_l[li].append((ni, float(s * alpha * sd_p4[li, ni])))
        for li, items in by_l.items():
            idx_t = torch.tensor([x[0] for x in items], dtype=torch.long, device="cuda")
            val_t = torch.tensor([x[1] for x in items], dtype=torch.float16, device="cuda")
            def mk(it, vt):
                def fn(m, inp):
                    x = inp[0].clone()
                    x[..., it] = x[..., it] + vt
                    return (x,)
                return fn
            hooks.append(dec_layers[li].fc2.register_forward_pre_hook(mk(idx_t, val_t)))
    def mean_nll(codes, bs=16):
        nlls = []
        for st in range(0, len(codes), bs):
            c = codes[st:st + bs].cuda(); B, _, F = c.shape
            x = torch.full((B, K_cb, F + K_cb), pad_id, device="cuda", dtype=torch.long)
            for k in range(K_cb): x[:, k, 1 + k:1 + k + F] = c[:, k, :F + K_cb - 1 - k]
            enc_z = torch.zeros(B, 1, c_.hidden_size, device="cuda", dtype=torch.float16)
            lg = dec(input_ids=x.reshape(B * K_cb, -1)[:, :-1], encoder_hidden_states=enc_z, use_cache=False).logits.float().reshape(B, K_cb, F + K_cb - 1, -1)
            v0 = -torch.log_softmax(lg[:, 0, 0:F], -1).gather(2, c[:, 0, :, None])[..., 0].mean(1)
            v1 = -torch.log_softmax(lg[:, 1, 1:1 + F], -1).gather(2, c[:, 1, :, None])[..., 0].mean(1)
            nlls.append((0.5 * (v0 + v1)).cpu().numpy())
        return np.concatenate(nlls, 0)
    try:
        out = {
            "p4_r": mean_nll(C_te_real), "p4_b": mean_nll(C_te_brok),
            "song": mean_nll(C_s6_song), "ch":   mean_nll(C_s6_ch),
            "ev":   mean_nll(C_s6_ev),   "sp":   mean_nll(C_s6_sp),
        }
    finally:
        for h in hooks: h.remove()
    return out

def margins(d):
    # Positive = model assigns higher log-likelihood (lower NLL) to real music than non-music / broken!
    return {
        "Real>Brok": float((d["p4_b"] - d["p4_r"]).mean()),
        "Song>Chaos":float(d["ch"].mean() - d["song"].mean()),
        "Song>Ev":   float(d["ev"].mean() - d["song"].mean()),
        "Song>Sp":   float(d["sp"].mean() - d["song"].mean()),
        "RealNLL":   float(d["p4_r"].mean()),
        "BrokNLL":   float(d["p4_b"].mean()),
    }

b0 = margins(eval_mg_steer(None, None, 0.0))
print(f"  INTACT baseline: Real>Brok={b0['Real>Brok']:+.4f} | Song>Chaos={b0['Song>Chaos']:+.4f} | Song>Ev={b0['Song>Ev']:+.4f} | Song>Sp={b0['Song>Sp']:+.4f} | RealNLL={b0['RealNLL']:.4f}", flush=True)

for K in (64, 256):
    ns, sg = topk_mg(K)
    for alpha in (3.0, 5.0):
        mp = margins(eval_mg_steer(ns, sg, +alpha))
        mm = margins(eval_mg_steer(ns, sg, -alpha))
        dm_real = {k: mp[k] - mm[k] for k in ("Real>Brok", "Song>Chaos", "Song>Ev", "Song>Sp")}
        # 5x layer+RMS-matched random steering
        r_dm = {k: [] for k in dm_real}
        for si in range(5):
            rn, rs = match_rand_mg(ns, 7000 + 100 * K + int(alpha * 10) + si)
            rp = margins(eval_mg_steer(rn, rs, +alpha))
            rm = margins(eval_mg_steer(rn, rs, -alpha))
            for k in dm_real: r_dm[k].append(rp[k] - rm[k])
        zs = {k: (dm_real[k] - float(np.mean(r_dm[k]))) / (float(np.std(r_dm[k])) + 1e-5) for k in dm_real}
        print(f"  Steer K={K:3d} (+-{alpha:.0f}sd) | Real>Brok={dm_real['Real>Brok']:+.4f}({zs['Real>Brok']:+5.1f}s) | Song>Ch={dm_real['Song>Chaos']:+.4f}({zs['Song>Chaos']:+5.1f}s) | Song>Ev={dm_real['Song>Ev']:+.4f}({zs['Song>Ev']:+5.1f}s) | Song>Sp={dm_real['Song>Sp']:+.4f}({zs['Song>Sp']:+5.1f}s)", flush=True)
        print(f"    (+{alpha:.0f}sd vs -{alpha:.0f}sd NLL: Real {mp['RealNLL']:.3f} vs {mm['RealNLL']:.3f} | Brok {mp['BrokNLL']:.3f} vs {mm['BrokNLL']:.3f} | Rand Real>Brok={np.mean(r_dm['Real>Brok']):+.4f}+-{np.std(r_dm['Real>Brok']):.4f})", flush=True)

# ==============================================================================
# PART 124B: CLOSING THE 1,007-SONG EXPANDED NHS2 GAP — 100% LABEL-FREE!
# ==============================================================================
print("\n====================================================================================================")
print("ENTRY 124B: CLOSING THE 1,007-SONG UNTOUCHED EXPANDED NHS2 GAP (100% LABEL-FREE, FROZEN sealed6 LINE L!)")
print("====================================================================================================", flush=True)

# Extract MusicGen K=256 (contains top 16 and top 64!) zero-rating Belonging scores for sealed6, nhs-118, AND all 1,007 NHS2!
t2 = time.time()
ns256, sg256 = topk_mg(256)
C_nhs1 = encode_codes(W_nhs, 24)
C_nhs2 = encode_codes(W_nhs2, 24)
F_s6   = extract_selected_neurons(C_s6_all, ns256, 16)
F_nh1  = extract_selected_neurons(C_nhs1,   ns256, 16)
F_nh2  = extract_selected_neurons(C_nhs2,   ns256, 16)
print(f"Extracted MusicGen Zero-Rating Belonging neurons on sealed6(2652), nhs(118), nhs2({len(n_nhs2)}) in {time.time()-t2:.1f}s!", flush=True)

# Free GPU before CPU HubERT/Pulse/NHS2 scoring!
del net, codec, dec, C_tr, C_te_real, C_te_brok, C_s6_all, C_nhs1, C_nhs2
gc.collect(); torch.cuda.empty_cache()

def mg_bel_score(F_arr, K):
    v = np.zeros(len(F_arr), np.float32)
    for j in range(K):
        li, ni = ns256[j]; s = sg256[j]
        v += s * ((F_arr[:, j] - mu_p4[li, ni]) / sd_p4[li, ni])
    return v / np.sqrt(K)

# Standardize MusicGen Belonging strictly on sealed6 not-music? NO — standardize strictly on sealed6 ALL or feast/plan4 (ZERO NHS2!)
# Better: standardize strictly on sealed6 not-music mean & std (so 0 = not-music mean, 1 = 1sd above not-music, ZERO NHS2 touched!)
mg_s6_16  = mg_bel_score(F_s6, 16);  mg_nh1_16  = mg_bel_score(F_nh1, 16);  mg_nh2_16  = mg_bel_score(F_nh2, 16)
mg_s6_64  = mg_bel_score(F_s6, 64);  mg_nh1_64  = mg_bel_score(F_nh1, 64);  mg_nh2_64  = mg_bel_score(F_nh2, 64)

# Map sealed6 item names (averaged over windows just like s6_*.pkl!)
def agg_by_name(names, vals):
    by = collections.defaultdict(list)
    for nm, v in zip(names, vals): by[nm].append(float(v))
    return {k: float(np.mean(v)) for k, v in by.items()}

mg16_s6_d = agg_by_name(n_s6, mg_s6_16)
mg64_s6_d = agg_by_name(n_s6, mg_s6_64)
mg16_nh2_d = {nm: float(v) for nm, v in zip(n_nhs2, mg_nh2_16)}
mg64_nh2_d = {nm: float(v) for nm, v in zip(n_nhs2, mg_nh2_64)}

# Save MusicGen NHS2 scores to disk cleanly!
np.savez("results/musicgen_bel_nhs2.npz", n_nhs2=np.array(n_nhs2), mg16_nh2=mg_nh2_16, mg64_nh2=mg_nh2_64,
         mg16_nh1=mg_nh1_16, mg64_nh1=mg_nh1_64, n_s6=np.array(n_s6), mg16_s6=mg_s6_16, mg64_s6=mg_s6_64)

# Also compute 100% ZERO-LABEL DSP acoustic controls (onset pulse periodicity + harmonic autocorrelation pitch stability)
# strictly on sealed6 + NHS2 waveforms so we see DSP vs Neural Maps!
def dsp_pitch_pulse(W_arr):
    # 1) Pitch/harmonic periodicity: max normalized autocorrelation in human singing/melody lag range (80Hz..600Hz)
    # 2) Onset pulse periodicity: max normalized autocorrelation of 100Hz log-energy onset envelope in 0.25s..1.25s (48..240 BPM)
    pitch_s = np.zeros(len(W_arr), np.float32)
    pulse_s = np.zeros(len(W_arr), np.float32)
    hop = 320  # 10ms -> 100Hz envelope
    f_len = 1024  # 32ms frame for pitch autocorr
    for i, x in enumerate(W_arr):
        # Pitch stability across 20 evenly spaced 32ms frames
        ps = []
        for st in np.linspace(0, len(x) - f_len - 1, 20).astype(int):
            fr = x[st:st + f_len] - x[st:st + f_len].mean()
            e = float(np.dot(fr, fr))
            if e < 1e-6: ps.append(0.0); continue
            ac = np.fft.irfft(np.abs(np.fft.rfft(fr, n=2048)) ** 2)[:f_len] / e
            # lags 53..400 samples at 32kHz -> 80Hz..600Hz
            ps.append(float(ac[53:400].max()))
        pitch_s[i] = float(np.percentile(ps, 75))
        # Onset envelope pulse
        n_fr = len(x) // hop
        env = np.log1p(np.sqrt((x[:n_fr * hop].reshape(n_fr, hop) ** 2).mean(1)) * 50.0)
        ons = np.maximum(0.0, np.diff(env))
        ons = ons - ons.mean()
        eo = float(np.dot(ons, ons))
        if eo < 1e-8: pulse_s[i] = 0.0
        else:
            aco = np.fft.irfft(np.abs(np.fft.rfft(ons, n=1024)) ** 2)[:len(ons)] / eo
            pulse_s[i] = float(aco[25:125].max())
    return pitch_s, pulse_s

dsp_pi_s6,  dsp_pu_s6  = dsp_pitch_pulse(W_s6)
dsp_pi_nh2, dsp_pu_nh2 = dsp_pitch_pulse(W_nhs2)
dsp_pi_s6_d = agg_by_name(n_s6, dsp_pi_s6); dsp_pu_s6_d = agg_by_name(n_s6, dsp_pu_s6)
dsp_pi_nh2_d = {nm: float(v) for nm, v in zip(n_nhs2, dsp_pi_nh2)}
dsp_pu_nh2_d = {nm: float(v) for nm, v in zip(n_nhs2, dsp_pu_nh2)}

# Now load BabyHuBERT, Everyday, Untrained frozen Belonging + Entry 99 LABEL-FREE Pulse + Movement!
def build_hubert_labelfree(pk):
    b8 = open("boredmap.py").read()
    old_argv = list(sys.argv); sys.argv = ["", pk]
    ns = {}
    exec(b8[:b8.index("K = {")], ns)
    sys.argv = old_argv
    mu8, sd8 = ns["mu"], ns["sd"]
    pairs = ns["pairs"]
    base = [pairs("plan4")[0], pairs("tunelesson")[0], pairs("crude", "small moves")[0]]
    pu = pairs("pulse")[0]
    mn = pairs("many")[0]; NU = mn.T @ mn / len(mn)
    def still(ds, ga):
        Q = [d / np.sqrt((d ** 2).mean()) for d in ds]
        S = sum(x.T @ x / len(x) for x in Q) / len(Q)
        return np.linalg.solve(S + 10. * np.trace(S) / 1024 * np.eye(1024) + ga * np.trace(S) / np.trace(NU) * NU, sum(x.mean(0) for x in Q) / len(Q))
    def lesson(ds):
        Q = [d / np.sqrt((d ** 2).mean()) for d in ds]
        S = sum(x.T @ x / len(x) for x in Q) / len(Q)
        return np.linalg.solve(S + 10. * np.trace(S) / 1024 * np.eye(1024), sum(x.mean(0) for x in Q) / len(Q))
    ws   = still(base, 10.)         # Belonging (zero ratings, zero 'music' label!)
    wp   = lesson([pu])             # Entry 99 Pulse (zero ratings, zero 'music' label!)
    wsp  = still(base + [pu], 10.)  # Belonging + Pulse unified whitened!

    # Feast standardization stats
    Af = np.load(f"results/{pk}/feast.npy", mmap_mode="r")
    fnm = json.load(open(f"results/{pk}/feast.json"))[0]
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

    def score_src(src):
        A = np.load(f"results/{pk}/{src}.npy", mmap_mode="r")
        nm = json.load(open(f"results/{pk}/{src}.json"))[0]
        X = np.concatenate([np.array(A[i:i+512], np.float32).mean(1).reshape(-1, 1024) for i in range(0, len(A), 512)], 0)
        Xs = (X - mu8) / sd8
        b  = Xs @ ws; p = Xs @ wp; bp = Xs @ wsp; mv = raw_mov(A)
        by = collections.defaultdict(lambda: [[], [], [], []])
        for k, v0, v1, v2, v3 in zip(nm, b, p, bp, mv):
            by[k][0].append(float(v0)); by[k][1].append(float(v1)); by[k][2].append(float(v2)); by[k][3].append(float(v3))
        return {k: np.array([np.mean(x) for x in v], np.float32) for k, v in by.items()}

    sc_f   = score_src("feast")
    F_mat  = np.stack(list(sc_f.values()), 0)
    mu_4, sd_4 = F_mat.mean(0), F_mat.std(0) + 1e-6
    sc_s6  = {k: (v - mu_4) / sd_4 for k, v in score_src("sealed6").items()}
    sc_nh2 = {k: (v - mu_4) / sd_4 for k, v in score_src("nhs2").items()}
    return sc_s6, sc_nh2

HUB = {pk: build_hubert_labelfree(pk) for pk in ("pack_baby", "pack_world", "pack_naive")}

# Exact sealed6 key lists (matched across HUB and MusicGen!)
K6 = sorted(set(HUB["pack_baby"][0].keys()) & set(mg16_s6_d.keys()))
nm6 = [a for a in K6 if a.split("|")[0] in ("everyday", "speaking", "fists on a piano", "cat on a piano", "random band", "random drums")]
sg6 = [a for a in K6 if a.startswith("song|") and a.endswith("|real")]
lp6 = [a for a in K6 if a.startswith("song|") and a.endswith("|half second looped")]
nhs2_keys = sorted(set(HUB["pack_baby"][1].keys()) & set(mg16_nh2_d.keys()))

# Standardize MusicGen Belonging & DSP strictly on sealed6 not-music (ZERO NHS2 ever touched!)
def z_from_nm(d_s6, d_nh2):
    arr = np.array([d_s6[k] for k in nm6], float)
    m, s = float(arr.mean()), float(arr.std() + 1e-6)
    return {k: (d_s6[k] - m) / s for k in K6}, {k: (d_nh2[k] - m) / s for k in nhs2_keys}

z_mg16_s6, z_mg16_nh2 = z_from_nm(mg16_s6_d, mg16_nh2_d)
z_mg64_s6, z_mg64_nh2 = z_from_nm(mg64_s6_d, mg64_nh2_d)
z_pi_s6,   z_pi_nh2   = z_from_nm(dsp_pi_s6_d, dsp_pi_nh2_d)
z_pu_s6,   z_pu_nh2   = z_from_nm(dsp_pu_s6_d, dsp_pu_nh2_d)

def eval_combo(name, fn_s6, fn_nh2, show_types=False):
    v_nm = np.array([fn_s6(k) for k in nm6])
    L = float(np.percentile(v_nm, 90))
    v_sg = np.array([fn_s6(k) for k in sg6])
    v_lp = np.array([fn_s6(k) for k in lp6])
    v_n2 = np.array([fn_nh2(k) for k in nhs2_keys])
    s6_up = float((v_sg > L).mean())
    lp_up = float((v_lp > L).mean())
    n2_up = float((v_n2 > L).mean())
    print(f"  {name:44s} | NHS2({len(nhs2_keys)})={100*n2_up:5.1f}% | s6_songs={100*s6_up:5.1f}% | s6_loops={100*lp_up:4.1f}%", flush=True)
    if show_types:
        by_t = collections.defaultdict(list)
        by_r = collections.defaultdict(list)
        for k, hit in zip(nhs2_keys, v_n2 > L):
            m = nhs2_meta.get(k, {})
            by_t[m.get("type", "?")].append(float(hit))
            by_r[m.get("region", "?")].append(float(hit))
        ts = " | ".join(f"{t[:7]}:{100*np.mean(v):.0f}%({len(v)})" for t, v in sorted(by_t.items(), key=lambda x: -np.mean(x[1])))
        regs = [100 * np.mean(v) for v in by_r.values() if len(v) >= 5]
        print(f"    By type   : {ts}")
        print(f"    By region : median={np.median(regs):.1f}%, min={np.min(regs):.1f}%, max={np.max(regs):.1f}% across {len(regs)} world regions (>=5 songs)", flush=True)

# Helper getters for Baby+Everyday (mean of both frozen trained maps!)
def hub_get(maps, src_idx, k, col_i):
    return float(np.mean([HUB[pk][src_idx][k][col_i] for pk in maps]))

TR = ("pack_baby", "pack_world")
NV = ("pack_naive",)

# 1. Baseline Entry 120 (Baby+Everyday Belonging + 0.5*Mov_cap0)
eval_combo("1. E120 Baby+World (Bel + .5*Mov_cap0)",
           lambda k: min(hub_get(TR, 0, k, 0), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0),
           lambda k: min(hub_get(TR, 1, k, 0), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0))

# 2. Entry 99 Label-Free Pulse alone & Belonging+Pulse (whitened) + Movement
eval_combo("2. E99 Baby+World Pulse alone",
           lambda k: hub_get(TR, 0, k, 1),
           lambda k: hub_get(TR, 1, k, 1))
eval_combo("3. Baby+World (Bel+Pulse whitened + .5*Mov)",
           lambda k: min(hub_get(TR, 0, k, 2), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0),
           lambda k: min(hub_get(TR, 1, k, 2), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0), show_types=True)
eval_combo("4. Baby+World (Bel_cap1 + .5*Pulse + .5*Mov)",
           lambda k: min(hub_get(TR, 0, k, 0), 1.0) + 0.5 * min(hub_get(TR, 0, k, 1), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0),
           lambda k: min(hub_get(TR, 1, k, 0), 1.0) + 0.5 * min(hub_get(TR, 1, k, 1), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0))

# 3. MusicGen-medium ZERO-RATING Belonging MLP alone (K=16 and K=64!) + with Movement veto
eval_combo("5. MusicGen Zero-Rating Bel MLP K=16 alone",
           lambda k: z_mg16_s6[k],
           lambda k: z_mg16_nh2[k], show_types=True)
eval_combo("6. MusicGen Zero-Rating Bel MLP K=64 alone",
           lambda k: z_mg64_s6[k],
           lambda k: z_mg64_nh2[k], show_types=True)
eval_combo("7. MusicGen K=16 + Baby+World .5*Mov_cap0",
           lambda k: min(z_mg16_s6[k], 2.5) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0),
           lambda k: min(z_mg16_nh2[k], 2.5) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0), show_types=True)

# 4. Full Label-Free Neural Map Union: BabyHuBERT + Everyday (Bel+Pulse+Mov) + MusicGen Belonging!
eval_combo("8. UNION: Baby+World(B+P+M) + MusicGen K=16",
           lambda k: min(hub_get(TR, 0, k, 2), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0) + 0.5 * min(z_mg16_s6[k], 2.5),
           lambda k: min(hub_get(TR, 1, k, 2), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0) + 0.5 * min(z_mg16_nh2[k], 2.5), show_types=True)
eval_combo("9. UNION: Baby+World(B+P+M) + MusicGen K=64",
           lambda k: min(hub_get(TR, 0, k, 2), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0) + 0.5 * min(z_mg64_s6[k], 2.5),
           lambda k: min(hub_get(TR, 1, k, 2), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0) + 0.5 * min(z_mg64_nh2[k], 2.5), show_types=True)

# 5. Pure Zero-Label DSP Control (Pitch Stability + Onset Pulse) & Union with Neural Maps!
eval_combo("10. Pure DSP (Pitch + Pulse, zero neural)",
           lambda k: 0.5 * z_pi_s6[k] + 0.5 * z_pu_s6[k],
           lambda k: 0.5 * z_pi_nh2[k] + 0.5 * z_pu_nh2[k])
eval_combo("11. UNION Neural + DSP (100% label-free)",
           lambda k: min(hub_get(TR, 0, k, 2), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0) + 0.5 * min(z_mg64_s6[k], 2.5) + 0.25 * (z_pi_s6[k] + z_pu_s6[k]),
           lambda k: min(hub_get(TR, 1, k, 2), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0) + 0.5 * min(z_mg64_nh2[k], 2.5) + 0.25 * (z_pi_nh2[k] + z_pu_nh2[k]), show_types=True)

# 6. Untrained Control!
eval_combo("12. UNTRAINED pack_naive (Bel+Pulse+Mov)",
           lambda k: min(hub_get(NV, 0, k, 2), 1.0) + 0.5 * min(hub_get(NV, 0, k, 3), 0.0),
           lambda k: min(hub_get(NV, 1, k, 2), 1.0) + 0.5 * min(hub_get(NV, 1, k, 3), 0.0))

# Diagnostic: What separates NHS2 songs that PASS vs FAIL Entry 120?
v_e120 = np.array([min(hub_get(TR, 1, k, 0), 1.0) + 0.5 * min(hub_get(TR, 1, k, 3), 0.0) for k in nhs2_keys])
L_e120 = float(np.percentile([min(hub_get(TR, 0, k, 0), 1.0) + 0.5 * min(hub_get(TR, 0, k, 3), 0.0) for k in nm6], 90))
pass_m = v_e120 > L_e120
print("\n  [DIAGNOSTIC: Why did half of NHS2 miss Entry 120? Mean z-scores of PASS vs MISS songs:]")
for nm_d, arr_d in [
    ("Baby+World Belonging", np.array([hub_get(TR, 1, k, 0) for k in nhs2_keys])),
    ("Baby+World Pulse",     np.array([hub_get(TR, 1, k, 1) for k in nhs2_keys])),
    ("Baby+World Movement",  np.array([hub_get(TR, 1, k, 3) for k in nhs2_keys])),
    ("MusicGen Bel K=64",    np.array([z_mg64_nh2[k] for k in nhs2_keys])),
    ("DSP Pitch Stability",  np.array([z_pi_nh2[k] for k in nhs2_keys])),
    ("DSP Onset Pulse",      np.array([z_pu_nh2[k] for k in nhs2_keys])),
]:
    print(f"    {nm_d:22s}: PASS(n={pass_m.sum():3d})={arr_d[pass_m].mean():+.2f} | MISS(n={(~pass_m).sum():3d})={arr_d[~pass_m].mean():+.2f}")

print(f"\nDONE Entry 124 in {time.time()-t0:.1f}s!")
