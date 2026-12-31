"""Melody-Hash Entry 121: All-Layer FFN/MLP Neuron Hunt (36,864 post-GELU neurons) + Khosla Privileged Axes
+ 5-Way Musical Half-Formula X-Ray + 1,007 Untouched Expanded NHS2 Cross-Cultural Songs!

Bringing humor-hash's Entry 5-6 breakthrough straight back to melody-hash:
  In Entry 115, BabyHuBERT MISSED Khosla's privileged-axis test on its residual stream (0.628 natural vs 0.784 rotated),
  because residual streams have no elementwise nonlinearity. Stepping into the FFN/MLP post-GELU intermediate neurons
  (`feed_forward.output_dense` input, 12 layers x 3,072 = 36,864 neurons) enters a TRUE privileged basis!

Tests on BabyHuBERT (`baby`), Everyday AudioSet (`world`), and Untrained (`naive`):
  1) KHOSLA PRIVILEGED AXES ON MLP NEURONS: Compare top-64 binary (+/-1) natural MLP neurons vs. random orthogonal rotation
     of the SAME MLP layer (on zero-rating Belonging from `plan4` tested on `sealed6`, and on `NHS` 28-language liking)!
  2) TINY BINARY (+/-1) RAW MLP CIRCUITS (K = 1, 4, 16, 64 bits!):
     Selected strictly by ZERO-RATING `plan4` (real vs broken time/tune/line/one-or-many — ZERO human ratings, ZERO 'music' label!),
     tested on `sealed6` (songs vs everyday, speech, chaos, loops, ordinary singers), `NHS` human liking, `trad` (5 world traditions),
     AND ALL 1,007 untouched Expanded NHS2 cross-cultural songs (`corpora/nhs2/corpus_faded_final` across all regions & functions)!
  3) 5-WAY MUSICAL HALF-FORMULA X-RAY on `sealed6`:
     Compare `song: real` vs `tune: real` (bare structure) vs `song: loop` (pulse-only) vs `speaking` vs `everyday` vs `random band`!

Fixed marks BEFORE running:
  (a) On BabyHuBERT & Everyday MLP neurons, natural basis beats random within-layer orthogonal rotation on top-64 binary (+/-1)
      Belonging / Liking (fixing Entry 115's residual-stream miss!).
  (b) <= 64 raw binary (+/-1) ZERO-RATING Belonging MLP neurons achieve >= 88% songs>everyday, >= 85% songs>chaos,
      and predict 28-language NHS human liking at r >= +.35 (while Untrained stays near chance).
  (c) On the 1,007 untouched Expanded NHS2 songs (Zenodo 15725182, never touched before!), the frozen ZERO-RATING
      Belonging MLP circuit + Movement places >= 75% above the 10%-not-music line across world regions & song types (Untrained <= 15%).
"""
import os, sys, gc, glob, csv, json, time, subprocess, collections
import numpy as np
import torch
import torchaudio
from torchaudio.models import hubert_base
from transformers import HubertModel

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
q = lambda a: a.split("|")

SR_IN = 32000
SR_16 = 16000
SEC = 8.5
N32 = int(SEC * SR_IN)
N16 = int(SEC * SR_16)

def ff16(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR_16), "-f", "s16le", "-"],
                         stdin=subprocess.DEVNULL, capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if len(x) < N16:
        x = np.pad(x, (0, N16 - len(x)))
    else:
        st = max(0, (len(x) - N16) // 2)  # center 8.5s window
        x = x[st:st + N16]
    e = float(np.sqrt((x ** 2).mean() + 1e-12))
    return np.clip(x / max(e, 1e-4) * 0.08, -1.0, 1.0).astype(np.float32)

def load_npy_16k(corpus):
    a = np.load(f"corpora/{corpus}/a.npy", mmap_mode="r")
    names = json.load(open(f"corpora/{corpus}/n.json"))
    # Downsample 32k -> 16k in batches cleanly on GPU!
    out = np.empty((len(a), N16), dtype=np.float32)
    for st in range(0, len(a), 128):
        x = torch.tensor(np.array(a[st:st + 128], dtype=np.float32) / 32768.0, device="cuda")
        if x.shape[1] > N32: x = x[:, :N32]
        elif x.shape[1] < N32: x = torch.nn.functional.pad(x, (0, N32 - x.shape[1]))
        x16 = torchaudio.functional.resample(x, SR_IN, SR_16)[:, :N16]
        # RMS match to 0.08 (identical to pack_hub.py!)
        rms = torch.sqrt((x16 ** 2).mean(1, keepdim=True) + 1e-12).clamp(min=1e-4)
        x16 = (x16 / rms * 0.08).clamp(-1.0, 1.0)
        out[st:st + len(x16)] = x16.cpu().numpy()
    return names, out

print("Loading audio corpora (plan4, sealed6, trad, nhs-118, nhs2-1007)...", flush=True)
t0 = time.time()
n_p4, W_p4 = load_npy_16k("plan4")
n_s6, W_s6 = load_npy_16k("sealed6")
n_tr, W_tr = load_npy_16k("trad")

# NHS 118 field songs + 28-language consensus liking & leftover L (exact Entry 114 definition)
J_nhs = json.load(open("corpora/nhs/like.json"))["like"]
S_nhs = sorted(J_nhs)
G_nhs = sorted({k for s in S_nhs for k in J_nhs[s]}, key=lambda k: -sum(J_nhs[s].get(k, [0])[0] for s in S_nhs))
G_nhs = [k for k in G_nhs if np.mean([J_nhs[s].get(k, [0])[0] >= 5 for s in S_nhs]) > 0.8]
col = {k: np.array([J_nhs[s][k][1] if k in J_nhs[s] else np.nan for s in S_nhs]) for k in G_nhs}
Z_nhs = {k: rk(np.where(np.isnan(v), np.nanmean(v), v)) for k, v in col.items()}
V3 = json.load(open("corpora/nhs/three.json"))
X3 = np.stack([rk([V3[s][j] for s in S_nhs]) for j in (0, 1, 2)], 1)
A3 = np.c_[np.ones(len(S_nhs)), X3]
y_nhs_like = np.mean([Z_nhs[k] for k in G_nhs], 0)
y_nhs_left = y_nhs_like - A3 @ np.linalg.lstsq(A3, y_nhs_like, rcond=None)[0]

nhs_files = {f.split("-")[-1][:-4]: f for f in glob.glob("corpora/nhs/*.mp3")}
W_nhs = np.stack([ff16(nhs_files[s]) for s in S_nhs], 0)

# Expanded NHS2 (1,007 untouched cross-cultural songs!)
nhs2_meta = {}
with open("corpora/nhs2/NHS2-metadata.csv") as f:
    for row in csv.DictReader(f):
        nhs2_meta[row["song"].strip()] = (row["type"].strip(), row["region"].strip())
nhs2_files = sorted([f for f in glob.glob("corpora/nhs2/corpus_faded_final/*") if os.path.isfile(f) and not os.path.basename(f).startswith("._")])
from concurrent.futures import ThreadPoolExecutor
n_nhs2 = [os.path.splitext(os.path.basename(f))[0] for f in nhs2_files]
with ThreadPoolExecutor(10) as ex:
    W_nhs2 = np.stack(list(ex.map(ff16, nhs2_files)), 0)

print(f"Loaded all audio in {time.time()-t0:.1f}s: plan4={len(W_p4)}, sealed6={len(W_s6)}, trad={len(W_tr)}, nhs={len(W_nhs)}, nhs2={len(W_nhs2)}", flush=True)

# Parse plan4 real (>0 -> |1) vs broken (|0) pairs!
p4_by_key = collections.defaultdict(dict)
for i, nm in enumerate(n_p4):
    parts = nm.split("|")
    if len(parts) >= 3 and parts[-1] in ("0", "1"):
        p4_by_key["|".join(parts[:-1])][parts[-1]] = i
p4_pairs = [(v["1"], v["0"]) for v in p4_by_key.values() if "1" in v and "0" in v]
print(f"plan4 exact zero-rating Belonging pairs: {len(p4_pairs)} (e.g. {n_p4[p4_pairs[0][0]]} vs {n_p4[p4_pairs[0][1]]})", flush=True)

# Helper: extract ALL 12 layers' FFN/MLP post-GELU temporal means (N, 12, 3072) AND zero-param Movement (-sim_short_mean)
@torch.no_grad()
def extract_mlp_and_mov(net, kind, W, bs=16):
    N = len(W)
    if kind in ("baby", "naive"):
        enc_layers = net.encoder.transformer.layers
    else:
        enc_layers = net.encoder.layers
    nl = len(enc_layers)
    dm = enc_layers[0].feed_forward.output_dense.in_features
    MLP_mean = np.empty((N, nl, dm), dtype=np.float16)
    MOV = np.empty(N, dtype=np.float32)

    buf = [None] * nl
    hooks = []
    for li, lay in enumerate(enc_layers):
        def mk(l_i):
            def fn(m, inp):
                # inp[0]: (B, T, 3072) post-GELU FFN activations!
                buf[l_i] = inp[0].float().mean(1).cpu().numpy().astype(np.float16)
            return fn
        hooks.append(lay.feed_forward.output_dense.register_forward_pre_hook(mk(li)))

    try:
        for st in range(0, N, bs):
            x = torch.tensor(W[st:st + bs], device="cuda", dtype=torch.float32)
            with torch.autocast("cuda", torch.float16):
                if kind in ("baby", "naive"):
                    hs = net.extract_features(x)[0]
                else:
                    z = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp(min=1e-5)
                    hs = net(z, output_hidden_states=True).hidden_states[1:]
            for li in range(nl):
                MLP_mean[st:st + len(x), li] = buf[li]
            # Zero-param Movement on 4 tapped residual layers (3,6,9,12) binned into 17 x 0.5s bins!
            H4 = torch.cat([hs[l - 1].float() for l in (3, 6, 9, 12)], dim=-1)  # (B, T, 3072)
            Tlen = H4.shape[1]
            e = np.linspace(0, Tlen, 18).round().astype(int)
            B17 = torch.stack([H4[:, a:b].mean(1) for a, b in zip(e[:-1], e[1:])], 1)  # (B, 17, 3072)
            # Standardize across time per clip? No, compute cosine sim on L2-normalized centered bins across clip (zero params!)
            Bn = B17 / (B17.norm(dim=2, keepdim=True) + 1e-8)
            sim = torch.einsum("btd,bsd->bts", Bn, Bn)
            vals = [sim[:, t, t - lag] for lag in (1, 2) for t in range(lag, 17)]
            MOV[st:st + len(x)] = (-torch.stack(vals, 1).mean(1)).cpu().numpy()
    finally:
        for h in hooks: h.remove()
    return MLP_mean, MOV

def load_model(kind):
    if kind == "baby":
        m = hubert_base(); m.load_state_dict(torch.load("models/babyhubert/BabyHuBERT.pt", map_location="cpu", weights_only=True))
    elif kind == "world":
        m = HubertModel.from_pretrained("ALM/hubert-base-audioset")
    else:
        torch.manual_seed(0); m = hubert_base()
    return m.cuda().eval()

# Parse sealed6 groups
G6 = collections.defaultdict(list)
for i, nm in enumerate(n_s6):
    G6[q(nm)[0] + (": " + q(nm)[2] if q(nm)[0] in ("song", "tune") else "")].append(i)
nm_idx = [i for i, nm in enumerate(n_s6) if q(nm)[0] in ("everyday", "speaking", "fists on a piano", "cat on a piano", "random band", "random drums")]
s6_real = np.array(G6["song: real"], dtype=int)
s6_ev   = np.array(G6["everyday"], dtype=int)
s6_sp   = np.array(G6["speaking"], dtype=int)
s6_loop = np.array(G6["song: half second looped"], dtype=int)
s6_ch   = np.array([i for k in ("fists on a piano", "cat on a piano", "random band", "random drums") for i in G6[k]], dtype=int)
s6_tune = np.array(G6["tune: tune"], dtype=int)
s6_ord  = np.array(G6["ordinary QBH"] + G6["ordinary Tararira"], dtype=int)
s6_beij = np.array(G6["Beijing opera"], dtype=int)
s6_carn = np.array(G6["Carnatic"], dtype=int)

# NHS 5-fold CV folds
folds_nhs = np.random.default_rng(0).permutation(len(S_nhs)) % 5

for kind in ("baby", "world", "naive"):
    t1 = time.time()
    print(f"\n==========================================================================================")
    print(f"ENTRY 121 ALL-LAYER FFN/MLP NEURON HUNT: {kind.upper()} (12 layers x 3,072 = 36,864 post-GELU neurons)")
    print(f"==========================================================================================", flush=True)
    net = load_model(kind)
    M_p4, _     = extract_mlp_and_mov(net, kind, W_p4, 16)
    M_s6, mv_s6 = extract_mlp_and_mov(net, kind, W_s6, 16)
    M_tr, mv_tr = extract_mlp_and_mov(net, kind, W_tr, 16)
    M_nh, mv_nh = extract_mlp_and_mov(net, kind, W_nhs, 16)
    M_n2, mv_n2 = extract_mlp_and_mov(net, kind, W_nhs2, 16)
    del net; gc.collect(); torch.cuda.empty_cache()

    nl, dm = M_p4.shape[1], M_p4.shape[2]
    # Standardize strictly on plan4 (all clips) — zero sealed6/nhs/nhs2 leakage!
    mu_p4 = M_p4.astype(np.float32).mean(0)
    sd_p4 = M_p4.astype(np.float32).std(0) + 1e-4

    # 1. ZERO-RATING BELONGING per-neuron paired t-stat on plan4 (real > broken!)
    p4_w = np.array([w for w, l in p4_pairs]); p4_l = np.array([l for w, l in p4_pairs])
    Z_bel = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        d = (M_p4[p4_w, li].astype(np.float32) - M_p4[p4_l, li].astype(np.float32)) / sd_p4[li]
        Z_bel[li] = d.mean(0) / (d.std(0) + 1e-6)

    print(f"  Extracted 36,864 MLP neurons in {time.time()-t1:.1f}s | Peak |t_Bel| by layer: " +
          " ".join(f"L{li+1:02d}:{np.max(np.abs(Z_bel[li])):.2f}" for li in range(0, nl, 2)))

    # 2. TINY BINARY (+/-1) ZERO-RATING BELONGING MLP CIRCUITS (K = 1, 4, 16, 64, 256!)
    def eval_mlp_bel(ns, sg, label):
        def score_arr(M_arr):
            v = np.zeros(len(M_arr), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((M_arr[:, li, ni].astype(np.float32) - mu_p4[li, ni]) / sd_p4[li, ni])
            return v / np.sqrt(len(ns))
        s6 = score_arr(M_s6); tr = score_arr(M_tr); nh = score_arr(M_nh); n2 = score_arr(M_n2)
        # Normalize Belonging + Movement on sealed6 real songs / non-music for threshold line L (90th pct of non-music!)
        L_bel = float(np.percentile(s6[nm_idx], 90))
        # Combine with zero-param Movement_cap0 (exact Entry 120 rule: Bel_cap1 + 0.5*Mov_cap0!)
        b_mu, b_sd = float(s6[s6_real].mean()), float(s6[s6_real].std() + 1e-6)
        m_mu, m_sd = float(mv_s6[s6_real].mean()), float(mv_s6[s6_real].std() + 1e-6)
        comb = lambda b, m: np.minimum((b - b_mu) / b_sd, 1.0) + 0.5 * np.minimum((m - m_mu) / m_sd, 0.0)
        c6, ctr, cnh, cn2 = comb(s6, mv_s6), comb(tr, mv_tr), comb(nh, mv_nh), comb(n2, mv_n2)
        L_c = float(np.percentile(c6[nm_idx], 90))
        print(f"  {label:24s} | s>ev={100*auc(s6[s6_real],s6[s6_ev]):5.1f}% s>sp={100*auc(s6[s6_real],s6[s6_sp]):5.1f}% s>ch={100*auc(s6[s6_real],s6[s6_ch]):5.1f}% s>lp(c)={100*auc(c6[s6_real],c6[s6_loop]):5.1f}% | NHS_like={rc(nh,y_nhs_like):+.3f} (c={rc(cnh,y_nhs_like):+.3f}) | Trad={100*np.mean(ctr>L_c):5.1f}% | NHS2(1007)={100*np.mean(cn2>L_c):5.1f}%")
        return s6, c6, ctr, cnh, cn2, L_c

    fl = Z_bel.ravel()
    print("\n  [ZERO-RATING BINARY (+/-1) BELONGING MLP CIRCUITS (ZERO ratings, ZERO 'music' label!)]")
    for K in (1, 4, 16, 64, 256):
        idx = np.argsort(np.abs(fl))[-K:][::-1]
        ns = [(int(i // dm), int(i % dm)) for i in idx]; sg = [float(np.sign(fl[i])) for i in idx]
        res = eval_mlp_bel(ns, sg, f"Belonging MLP K={K:3d}")
        if K == 64:
            s6_64, c6_64, ctr_64, cnh_64, cn2_64, Lc_64 = res
            top64_ns, top64_sg = ns, sg

    # Random 64 MLP neurons control
    rng = np.random.default_rng(0)
    r_ns = [(int(rng.integers(0, nl)), int(rng.integers(0, dm))) for _ in range(64)]
    r_sg = [float(rng.choice([-1, 1])) for _ in range(64)]
    eval_mlp_bel(r_ns, r_sg, "RANDOM 64 MLP neurons")

    # 3. KHOSLA PRIVILEGED AXES TEST ON MLP POST-GELU NEURONS (Natural vs. Random Within-Layer Orthogonal Rotation!)
    # Pick the single best Belonging layer (highest peak |t_Bel| or highest mean top-64 |t_Bel|)
    best_li = int(np.argmax([np.sort(np.abs(Z_bel[l]))[-64:].mean() for l in range(nl)]))
    X_p4_l = (M_p4[:, best_li].astype(np.float32) - mu_p4[best_li]) / sd_p4[best_li]
    X_s6_l = (M_s6[:, best_li].astype(np.float32) - mu_p4[best_li]) / sd_p4[best_li]
    X_nh_l = (M_nh[:, best_li].astype(np.float32) - mu_p4[best_li]) / sd_p4[best_li]

    def khosla_score(Xp, Xs, Xn):
        d = Xp[p4_w] - Xp[p4_l]
        t = d.mean(0) / (d.std(0) + 1e-6)
        top = np.argsort(np.abs(t))[-64:]
        sg = np.sign(t[top])
        sc_s = Xs[:, top] @ sg
        sc_n = Xn[:, top] @ sg
        kurt = float(np.mean((t / (np.std(t) + 1e-8)) ** 4) - 3.0)
        return auc(sc_s[s6_real], sc_s[s6_ev]), auc(sc_s[s6_real], sc_s[s6_ch]), rc(sc_n, y_nhs_like), kurt

    nat_ev, nat_ch, nat_nh, nat_k = khosla_score(X_p4_l, X_s6_l, X_nh_l)
    # 3 random orthogonal rotations of the EXACT SAME 3,072-D MLP layer!
    rot_res = []
    for seed in (1, 2, 3):
        Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((dm, dm)).astype(np.float32))
        rot_res.append(khosla_score(X_p4_l @ Q, X_s6_l @ Q, X_nh_l @ Q))
    rm = np.mean(rot_res, 0)
    print(f"\n  [KHOSLA PRIVILEGED AXES ON FFN/MLP LAYER L{best_li+1:02d} (3,072 post-GELU neurons, top-64 +/-1)]:")
    print(f"    NATURAL MLP basis : s>ev={100*nat_ev:5.1f}% | s>ch={100*nat_ch:5.1f}% | NHS_like={nat_nh:+.3f} | t-kurtosis={nat_k:+.2f}")
    print(f"    ROTATED MLP basis : s>ev={100*rm[0]:5.1f}% | s>ch={100*rm[1]:5.1f}% | NHS_like={rm[2]:+.3f} | t-kurtosis={rm[3]:+.2f}")

    # 4. 5-WAY MUSICAL HALF-FORMULA X-RAY (sealed6: real song vs bare tune vs loop vs speech vs everyday vs chaos)
    print(f"\n  [5-WAY MUSICAL HALF-FORMULA X-RAY (Belonging 64b vs Movement vs Combined, z vs everyday=0)]")
    ev_b, ev_m, ev_c = float(s6_64[s6_ev].mean()), float(mv_s6[s6_ev].mean()), float(c6_64[s6_ev].mean())
    sd_b, sd_m, sd_c = float(s6_64.std()+1e-6), float(mv_s6.std()+1e-6), float(c6_64.std()+1e-6)
    for gname, gidx in [("Full Song (real)", s6_real), ("Bare Tune (structure)", s6_tune), ("Song Loop (pulse-only)", s6_loop),
                        ("Ordinary Singers", s6_ord), ("Beijing Opera", s6_beij), ("Carnatic", s6_carn),
                        ("Speaking", s6_sp), ("Everyday Sound", s6_ev), ("Random Chaos", s6_ch)]:
        if len(gidx) == 0: continue
        print(f"    {gname:24s} (n={len(gidx):3d}): Bel64={(s6_64[gidx].mean()-ev_b)/sd_b:+5.2f} | Mov={(mv_s6[gidx].mean()-ev_m)/sd_m:+5.2f} | TwoWalls={(c6_64[gidx].mean()-ev_c)/sd_c:+5.2f} | >Line={100*np.mean(c6_64[gidx]>Lc_64):5.1f}%")

    # 5. BREAKDOWN ON ALL 1,007 UNTOUCHED EXPANDED NHS2 SONGS BY SONG FUNCTION!
    if kind in ("baby", "world"):
        print(f"\n  [UNTOUCHED 1,007-SONG EXPANDED NHS2 BREAKDOWN (ZERO tuning, 64-bit Belonging MLP + Movement)]")
        by_type = collections.defaultdict(list)
        by_reg = collections.defaultdict(list)
        for i, sid in enumerate(n_nhs2):
            tp, rg = nhs2_meta.get(sid, ("Unknown", "Unknown"))
            by_type[tp].append(float(cn2_64[i] > Lc_64))
            by_reg[rg].append(float(cn2_64[i] > Lc_64))
        print("    By function: " + " | ".join(f"{k}:{100*np.mean(v):.1f}%({len(v)})" for k, v in sorted(by_type.items())))
        print(f"    Across {len(by_reg)} world regions: min={100*min(np.mean(v) for v in by_reg.values()):.1f}%, median={100*np.median([np.mean(v) for v in by_reg.values()]):.1f}%, overall={100*np.mean(cn2_64>Lc_64):.1f}%")

    # 6. NHS 28-language Liking & Leftover supervised 64-bit MLP CV (strictly 5-fold CV!)
    pred_l, pred_r = np.zeros(len(S_nhs)), np.zeros(len(S_nhs))
    for f in range(5):
        tr_m, te_m = folds_nhs != f, folds_nhs == f
        for y_tgt, pred_arr in [(y_nhs_like, pred_l), (y_nhs_left, pred_r)]:
            yc = (y_tgt[tr_m] - y_tgt[tr_m].mean()) / (y_tgt[tr_m].std() + 1e-8)
            Z_y = np.zeros((nl, dm), np.float32)
            for li in range(nl):
                x = (M_nh[tr_m, li].astype(np.float32) - mu_p4[li]) / sd_p4[li]
                xc = x - x.mean(0)
                Z_y[li] = (xc * yc[:, None]).mean(0) / (xc.std(0) + 1e-8)
            idx = np.argsort(np.abs(Z_y.ravel()))[-64:]
            sc = np.zeros(te_m.sum(), np.float32)
            for i in idx:
                li, ni = int(i // dm), int(i % dm)
                sc += np.sign(Z_y[li, ni]) * ((M_nh[te_m, li, ni].astype(np.float32) - mu_p4[li, ni]) / sd_p4[li, ni])
            pred_arr[te_m] = sc
    print(f"\n  [SUPERVISED 64-BIT BINARY (+/-1) MLP CV ON 118 NHS FIELD SONGS]: Liking r={rc(pred_l, y_nhs_like):+.3f} | .95-Leftover r={rc(pred_r, y_nhs_left):+.3f}")

print("\nDONE Entry 121!")
