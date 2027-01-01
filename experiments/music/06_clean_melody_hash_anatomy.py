"""Experiment M6: Strict Clarity-Matched Clean Melody Hash, MUSIFEAST-17 (356 Real Songs),
Cross-Corpus & Clean Plato's Key Transfer, and Mechanistic Acoustic Anatomy of Top MLP Neurons!

100% real audio waveforms and real human ratings — ZERO synthetic stories, ZERO broken-audio distortion!

Benchmarks:
  1. Clarity-Matched Clean SongEval (n=200: 100 Low-Memorability clean AI songs [Mem=3.58, Cla=4.09]
     vs. 100 High-Memorability hits [Mem=4.71, Cla=4.10] — audio fidelity strictly matched!).
  2. MUSIFEAST-17 (n=356 real songs across 17 genres with human enjoyment_M, clip_familiarity_M,
     arousal_M, valence_M — evaluated on BOTH raw enjoyment AND familiarity-residualized enjoyment!).
  3. Untouched NHS (n=118 unrated global field songs, strictly as neutral key for Audio Plato's Key!).

Tests across 7 frozen audio encoders (Untrained + Speech-Only HuBERT 95M->316M->964M + AudioSet + MERT 95M->330M):
  M6A. Clean Clarity-Matched SongEval Memorability & MUSIFEAST-17 Enjoyment (Full CV + K=16/64 binary MLP + Peak 1N).
  M6B. Cross-Corpus Zero-Shot Transfer (SongEval Clean Memorability <-> MUSIFEAST-17 Enjoyment)
       + Clean-Only Cross-Family Audio Plato's Key (aligned ONLY on 118 unrated NHS songs, vs 50x Wrong-Key & Untrained!).
  M6C. Mechanistic Acoustic/Structural Anatomy of Top Melody-Hash MLP Neurons (MERT-330M & HuBERT-XLarge):
       Compute 10 interpretable waveform features (tonal_clarity, pitch_motion, hook_recurrence_2s/4s,
       beat_pulse, onset_rate, dynamic_arc, spectral_centroid, spectral_flux_sd, vocal_presence) and
       measure: (i) what each top neuron actually responds to, and (ii) residual predictive gain of neural
       Melody Hash ABOVE all 10 DSP features combined!
"""
import csv
import gc
import glob
import json
import os
import subprocess
import time
import numpy as np
import soundfile as sf
import torch
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from transformers import AutoConfig, AutoModel

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))


def load_audio_mono(path, target_sr=16000, dur_s=12.0, center=True):
    try:
        if path.lower().endswith(".wav"):
            x, sr = sf.read(path, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != target_sr:
                n_new = int(round(len(x) * target_sr / sr))
                x = np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x).astype(np.float32)
        else:
            cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1"]
            x = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy()
    except Exception:
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1"]
        x = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy()

    n_tgt = int(target_sr * dur_s)
    if len(x) > n_tgt:
        s = (len(x) - n_tgt) // 2 if center else 0
        x = x[s:s + n_tgt]
    elif len(x) < n_tgt:
        x = np.pad(x, (0, n_tgt - len(x)))
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-8))
    if rms > 1e-5:
        x = x / (rms * 4.0)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def load_musifeast(target_sr=16000, dur_s=12.0):
    base = os.path.expanduser("~/melody-hash/corpora/musifeast/1. MUSIFEAST-17 Stimuli and Information")
    csv_p = os.path.join(base, "MUSIFEAST-17 Normative Data Tables", "MUSIFEAST17_all.csv")
    clip_dir = os.path.join(base, "MUSIFEAST-17 356 Music Clips")
    # Build lookup of clip_name -> audio path
    files = {}
    for p in glob.glob(os.path.join(clip_dir, "**", "*.*"), recursive=True):
        if p.lower().endswith((".mp3", ".wav", ".ogg", ".flac")):
            stem = os.path.splitext(os.path.basename(p))[0]
            files[stem] = p
            files[stem.lower()] = p

    wavs, y_enj, y_fam, y_val, y_aro, genres, names = [], [], [], [], [], [], []
    with open(csv_p, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cn = row["CLIP_NAME"].strip()
            p = files.get(cn) or files.get(cn.lower())
            if not p:
                continue
            try:
                enj = float(row["enjoyment_M"])
                fam = float(row["clip_familiarity_M"])
                val = float(row["valence_M"])
                aro = float(row["arousal_M"])
            except Exception:
                continue
            wavs.append(load_audio_mono(p, target_sr=target_sr, dur_s=dur_s, center=True))
            y_enj.append(enj)
            y_fam.append(fam)
            y_val.append(val)
            y_aro.append(aro)
            genres.append(row["GENRE"].strip())
            names.append(cn)
    y_enj = np.array(y_enj, np.float32)
    y_fam = np.array(y_fam, np.float32)
    # Familiarity-residualized enjoyment (pure musical appeal with zero song-fame familiarity!)
    slope, intercept = np.polyfit(y_fam, y_enj, 1)
    y_enj_resid = (y_enj - (slope * y_fam + intercept)).astype(np.float32)
    return wavs, y_enj, y_enj_resid, y_fam, np.array(y_val, np.float32), np.array(y_aro, np.float32), genres, names


def compute_acoustic_features(wavs, sr=16000):
    """Compute 10 pure interpretable acoustic & structural music features directly from waveforms."""
    feat_names = [
        "tonal_clarity", "pitch_motion_sd", "hook_recur_2s", "hook_recur_4s",
        "beat_pulse", "onset_rate", "dynamic_arc", "spec_centroid",
        "spec_flux_sd", "vocal_band_ratio",
    ]
    n_fft = 1024
    hop = 320  # 50 Hz frame rate (20ms/frame -> 2s = 100 frames, 4s = 200 frames!)
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    # 32 log-spaced frequency bands for hook self-similarity
    edges = np.geomspace(60.0, 7500.0, 33)
    band_masks = [(freqs >= edges[i]) & (freqs < edges[i + 1]) for i in range(32)]

    rows = []
    for x in wavs:
        n_frames = (len(x) - n_fft) // hop + 1
        # Strided framing
        idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = x[idx] * win[None, :]
        spec = np.abs(np.fft.rfft(frames, axis=1)) + 1e-8  # (T, F)
        power = spec ** 2

        # 1. Tonal clarity (spectral flatness inverse / harmonic peakedness in 100-4000 Hz)
        m_ton = (freqs >= 100.0) & (freqs <= 4000.0)
        p_ton = power[:, m_ton]
        gmean = np.exp(np.mean(np.log(p_ton + 1e-12), axis=1))
        amean = np.mean(p_ton, axis=1) + 1e-12
        tonal_clarity = float(np.mean(1.0 - gmean / amean))

        # 2. Pitch/harmonic motion SD (dominant peak frequency variance across active frames)
        m_p = (freqs >= 80.0) & (freqs <= 1200.0)
        p_freqs = freqs[m_p]
        dom_f = p_freqs[np.argmax(spec[:, m_p], axis=1)]
        pitch_motion_sd = float(np.std(np.log2(dom_f + 1e-6)))

        # 3 & 4. Hook recurrence at 2s (100 frames) & 4s (200 frames) lags via 32-band chroma/log-mel cosine!
        bands = np.stack([np.log1p(power[:, bm].mean(axis=1)) for bm in band_masks], axis=1)  # (T, 32)
        bands -= bands.mean(axis=0, keepdims=True)
        bn = bands / (np.linalg.norm(bands, axis=1, keepdims=True) + 1e-8)
        # Max lag-cosine around 2s (1.5-2.5s) and 4s (3.2-4.8s) to accommodate tempo variation!
        r2 = max(float(np.mean(np.sum(bn[:-lag] * bn[lag:], axis=1))) for lag in range(75, 130, 5))
        r4 = max(float(np.mean(np.sum(bn[:-lag] * bn[lag:], axis=1))) for lag in range(160, 245, 8))

        # 5 & 6. Onset flux -> Beat pulse strength & onset rate
        flux = np.maximum(0.0, np.diff(np.log1p(spec), axis=0)).mean(axis=1)  # (T-1,)
        fc = flux - flux.mean()
        ac = np.correlate(fc, fc, mode="full")[len(fc) - 1:]
        ac /= (ac[0] + 1e-8)
        # Beat periods between 0.3s (200 BPM) and 1.0s (60 BPM) -> lags 15..50
        beat_pulse = float(np.max(ac[15:52]))
        thr = flux.mean() + 0.8 * flux.std()
        onset_rate = float(np.mean((flux[1:-1] > thr) & (flux[1:-1] > flux[:-2]) & (flux[1:-1] > flux[2:])) * 50.0)

        # 7. Dynamic arc (loudness SD across 0.5s windows)
        rms_f = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
        dynamic_arc = float(np.std(np.log1p(rms_f * 20.0)))

        # 8 & 9. Spectral centroid & spectral flux SD
        spec_centroid = float(np.mean((spec * freqs[None, :]).sum(axis=1) / spec.sum(axis=1)))
        spec_flux_sd = float(np.std(flux))

        # 10. Vocal formant band ratio (300-3400 Hz)
        vocal_ratio = float(power[:, vocal_mask].sum() / (power.sum() + 1e-8))

        rows.append([
            tonal_clarity, pitch_motion_sd, r2, r4,
            beat_pulse, onset_rate, dynamic_arc, spec_centroid,
            spec_flux_sd, vocal_ratio,
        ])
    return np.array(rows, dtype=np.float32), feat_names


@torch.no_grad()
def extract_audio_encoder(mname, sr, untrained, wavs_16k, batch_size=8, want_mlp=True):
    if sr != 16000:
        wavs = [np.interp(np.linspace(0, len(x) - 1, int(round(len(x) * sr / 16000.0))), np.arange(len(x)), x).astype(np.float32) for x in wavs_16k]
    else:
        wavs = wavs_16k

    if untrained:
        cfg = AutoConfig.from_pretrained(mname, trust_remote_code=True)
        mod = AutoModel.from_config(cfg, trust_remote_code=True).to(dtype=torch.float16, device="cuda")
    else:
        mod = AutoModel.from_pretrained(mname, trust_remote_code=True, dtype=torch.float16).to("cuda")
    mod.eval()

    layers = mod.encoder.layers
    nl = len(layers)
    mid_L = int(round(0.75 * (nl - 1)))
    buf = {}
    hooks = []
    if want_mlp:
        for li in range(nl):
            target = layers[li].feed_forward.output_dense
            def make_h(idx):
                def fn(m, inp, out):
                    buf[idx] = inp[0].float().mean(dim=1).to(torch.float16).cpu().numpy()
                return fn
            hooks.append(target.register_forward_hook(make_h(li)))

    res_embs, mlp_embs = [], []
    try:
        for s in range(0, len(wavs), batch_size):
            b = np.stack(wavs[s:s + batch_size], axis=0)
            b = (b - b.mean(axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-6)
            inp = torch.from_numpy(b).to(device="cuda", dtype=torch.float16)
            out = mod(inp, output_hidden_states=True)
            h_end = out.last_hidden_state.float()
            h_mid = out.hidden_states[mid_L + 1].float() if (hasattr(out, "hidden_states") and out.hidden_states is not None) else h_end
            res_embs.append((0.5 * h_mid.mean(dim=1) + 0.5 * h_end.mean(dim=1)).cpu().numpy())
            if want_mlp:
                mlp_embs.append(np.concatenate([buf[li] for li in range(nl)], axis=1))
                buf.clear()
    finally:
        for h in hooks:
            h.remove()

    del mod
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(res_embs, axis=0), (np.concatenate(mlp_embs, axis=0) if want_mlp else None)


def ridge_cv_pred(X, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = np.zeros(len(y), dtype=np.float32)
    for tr, te in kf.split(X):
        clf = RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0]).fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return pred


def binary_mlp_cv(M, y, ks=(16, 64), n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds = {k: np.zeros(len(y), dtype=np.float32) for k in ks}
    peak_rs = []
    for tr, te in kf.split(M):
        Xtr = M[tr].astype(np.float32)
        ytr = y[tr].astype(np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Ztr = (Xtr - mu) / sd
        yc = ytr - ytr.mean()
        yc /= (np.linalg.norm(yc) + 1e-8)
        r_vec = (Ztr.T @ yc) / np.sqrt(len(tr))
        peak_rs.append(float(np.max(np.abs(r_vec))))
        Xte = (M[te].astype(np.float32) - mu) / sd
        for k in ks:
            top = np.argpartition(np.abs(r_vec), -k)[-k:]
            sgn = np.sign(r_vec[top]).astype(np.float32)
            preds[k][te] = (Xte[:, top] * sgn[None, :]).mean(axis=1)
    out = {"peak_1n_r": round(float(np.mean(peak_rs)), 3)}
    for k in ks:
        out[f"K{k}_r"] = round(spearman(preds[k], y), 3)
    return out, preds


def plato_transfer(X_src_key, X_tgt_key, X_src_tr, y_tr, X_tgt_te, y_te, k_pca=48):
    mu_s, mu_t = X_src_key.mean(0, keepdims=True), X_tgt_key.mean(0, keepdims=True)
    _, _, Vt_s = np.linalg.svd(X_src_key - mu_s, full_matrices=False)
    _, _, Vt_t = np.linalg.svd(X_tgt_key - mu_t, full_matrices=False)
    k = min(k_pca, Vt_s.shape[0], Vt_t.shape[0], len(X_src_key) - 1)
    Ps, Pt = Vt_s[:k], Vt_t[:k]
    Zs = (X_src_key - mu_s) @ Ps.T
    Zt = (X_tgt_key - mu_t) @ Pt.T
    Zs /= (np.linalg.norm(Zs) + 1e-8)
    Zt /= (np.linalg.norm(Zt) + 1e-8)
    R, _ = orthogonal_procrustes(Zs, Zt)
    clf = RidgeCV(alphas=[10.0, 100.0, 500.0, 2000.0]).fit(X_src_tr - mu_s, y_tr)
    w_s = clf.coef_
    w_t = ((w_s @ Ps.T) @ R) @ Pt
    pred_t = (X_tgt_te - mu_t) @ w_t
    r_tr = spearman(pred_t, y_te)
    rng = np.random.default_rng(19)
    wks = []
    for _ in range(50):
        Q, _ = np.linalg.qr(rng.normal(size=(k, k)))
        wks.append(spearman((X_tgt_te - mu_t) @ (((w_s @ Ps.T) @ Q) @ Pt), y_te))
    z_tr = (r_tr - np.mean(wks)) / (np.std(wks) + 1e-6)
    return round(r_tr, 3), round(float(z_tr), 1), round(float(np.mean(wks)), 3)


def main():
    t0 = time.time()
    print("=" * 108)
    print("EXP M6: CLARITY-MATCHED CLEAN MELODY HASH, MUSIFEAST-17 (356 SONGS) & MECHANISTIC NEURON ANATOMY")
    print("=" * 108)

    # 1. Load 200 strictly Clarity-matched Clean SongEval songs
    se_m = json.load(open(os.path.expanduser("~/melody-hash/corpora/songeval/clean_matched200.json")))
    se_wavs = [load_audio_mono(r["path"], target_sr=16000, dur_s=12.0, center=True) for r in se_m]
    y_se_mem = np.array([r["scores"]["Memorability"] for r in se_m], np.float32)
    y_se_cla = np.array([r["scores"]["Clarity"] for r in se_m], np.float32)
    y_se_mus = np.array([r["scores"]["Musicality"] for r in se_m], np.float32)
    is_hi_se = np.array([r["group"] == "high" for r in se_m], dtype=bool)
    # Clarity-residualized Memorability (100% zero clarity confound!)
    sl_c, ic_c = np.polyfit(y_se_cla, y_se_mem, 1)
    y_se_mem_resid = (y_se_mem - (sl_c * y_se_cla + ic_c)).astype(np.float32)
    print(f"Loaded {len(se_wavs)} Clarity-matched clean SongEval songs (LowMem={y_se_mem[~is_hi_se].mean():.2f}, HiMem={y_se_mem[is_hi_se].mean():.2f}; Cla={y_se_cla[~is_hi_se].mean():.2f} vs {y_se_cla[is_hi_se].mean():.2f}).")

    # 2. Load 356 real human-rated MUSIFEAST-17 songs
    mf_wavs, y_mf_enj, y_mf_enj_res, y_mf_fam, y_mf_val, y_mf_aro, mf_genres, mf_names = load_musifeast(16000, 12.0)
    print(f"Loaded {len(mf_wavs)} real MUSIFEAST-17 songs across {len(set(mf_genres))} genres (r(fam,enj)={spearman(y_mf_fam, y_mf_enj):+.3f}).")

    # 3. Load 118 untouched NHS global field songs as unrated neutral alignment key
    nhs_paths = sorted(glob.glob(os.path.expanduser("~/melody-hash/corpora/nhs/*.mp3")))
    nhs_wavs = [load_audio_mono(p, target_sr=16000, dur_s=12.0, center=True) for p in nhs_paths]

    # 4. Compute 10 interpretable DSP/structural waveform features on SongEval & MUSIFEAST!
    print("Computing 10 interpretable acoustic & structural music features...")
    F_se, fnames = compute_acoustic_features(se_wavs, sr=16000)
    F_mf, _ = compute_acoustic_features(mf_wavs, sr=16000)
    dsp_se_pred = ridge_cv_pred(F_se, y_se_mem_resid)
    dsp_mf_pred = ridge_cv_pred(F_mf, y_mf_enj_res)
    dsp_se_r = spearman(dsp_se_pred, y_se_mem_resid)
    dsp_mf_r = spearman(dsp_mf_pred, y_mf_enj_res)
    print(f"  [10-Feature DSP Baseline] SongEval Clean Mem(resid) r={dsp_se_r:+.3f} | MUSIFEAST Enj(fam-resid) r={dsp_mf_r:+.3f}")
    print("  Feature correlations w/ human ratings:")
    feat_human = {}
    for fi, fn in enumerate(fnames):
        rs = spearman(F_se[:, fi], y_se_mem_resid)
        rm = spearman(F_mf[:, fi], y_mf_enj_res)
        feat_human[fn] = {"songeval_mem_resid_r": round(rs, 3), "musifeast_enj_resid_r": round(rm, 3)}
        print(f"    {fn:18s}: SongEval Mem(resid) r={rs:+.3f} | MUSIFEAST Enj(resid) r={rm:+.3f}")

    all_wavs = se_wavs + mf_wavs + nhs_wavs
    n_se, n_mf = len(se_wavs), len(mf_wavs)
    sl_se = slice(0, n_se)
    sl_mf = slice(n_se, n_se + n_mf)
    sl_nh = slice(n_se + n_mf, len(all_wavs))

    encoders = [
        ("naive_hubert", "facebook/hubert-base-ls960", 16000, 0.0, True),
        ("hubert_base", "facebook/hubert-base-ls960", 16000, 95.0, False),
        ("hubert_large", "facebook/hubert-large-ll60k", 16000, 316.0, False),
        ("hubert_xlarge", "facebook/hubert-xlarge-ll60k", 16000, 964.0, False),
        ("hubert_audioset", "ALM/hubert-base-audioset", 16000, 95.0, False),
        ("mert_95m", "m-a-p/MERT-v1-95M", 24000, 95.0, False),
        ("mert_330m", "m-a-p/MERT-v1-330M", 24000, 330.0, False),
    ]

    out = {
        "dsp_baseline": {"songeval_mem_resid_r": round(dsp_se_r, 3), "musifeast_enj_resid_r": round(dsp_mf_r, 3), "per_feature": feat_human},
        "M6A_scale": {},
        "M6B_cross_corpus": {},
        "M6B_platos_key_clean": {},
        "M6C_neuron_anatomy": {},
    }
    saved_R = {}

    print("\n--- M6A: Clean Clarity-Matched SongEval (n=200) & MUSIFEAST-17 (n=356, Raw + Familiarity-Residualized) ---")
    for mkey, mname, sr, pm, unt in encoders:
        tm = time.time()
        bs = 4 if pm >= 300 else 8
        R, M = extract_audio_encoder(mname, sr, unt, all_wavs, batch_size=bs, want_mlp=True)
        R_se, R_mf, R_nh = R[sl_se], R[sl_mf], R[sl_nh]
        M_se, M_mf = M[sl_se], M[sl_mf]
        saved_R[mkey] = (R_nh, R_se, R_mf)

        # SongEval clean clarity-matched & clarity-residualized Memorability
        p_se_raw = ridge_cv_pred(R_se, y_se_mem)
        p_se_res = ridge_cv_pred(R_se, y_se_mem_resid)
        r_se_raw = spearman(p_se_raw, y_se_mem)
        auc_se_hi_lo = auc(p_se_raw[is_hi_se], p_se_raw[~is_hi_se])
        r_se_res = spearman(p_se_res, y_se_mem_resid)
        mlp_se, preds_se_mlp = binary_mlp_cv(M_se, y_se_mem_resid, ks=(16, 64))

        # MUSIFEAST-17 raw enjoyment & familiarity-residualized enjoyment
        p_mf_raw = ridge_cv_pred(R_mf, y_mf_enj)
        p_mf_res = ridge_cv_pred(R_mf, y_mf_enj_res)
        r_mf_raw = spearman(p_mf_raw, y_mf_enj)
        r_mf_res = spearman(p_mf_res, y_mf_enj_res)
        mlp_mf, preds_mf_mlp = binary_mlp_cv(M_mf, y_mf_enj_res, ks=(16, 64))

        # Residual gain ABOVE all 10 DSP features combined!
        comb_se = ridge_cv_pred(np.concatenate([F_se, p_se_res[:, None]], axis=1), y_se_mem_resid)
        # Strict partial correlation of neural prediction with human rating controlling for 10 DSP features
        def partial_r(pred_n, y_true, F_ctrl):
            y_r = y_true - RidgeCV(alphas=[1.0, 10.0, 100.0]).fit(F_ctrl, y_true).predict(F_ctrl)
            p_r = pred_n - RidgeCV(alphas=[1.0, 10.0, 100.0]).fit(F_ctrl, pred_n).predict(F_ctrl)
            return round(spearman(p_r, y_r), 3)

        part_se = partial_r(p_se_res, y_se_mem_resid, F_se)
        part_mf = partial_r(p_mf_res, y_mf_enj_res, F_mf)

        # Cross-corpus zero-shot transfer: train strictly on SongEval Clean -> test on MUSIFEAST (and reverse!)
        c_s2m = RidgeCV(alphas=[10.0, 100.0, 500.0, 2000.0]).fit(R_se, y_se_mem_resid)
        r_s2m = spearman(c_s2m.predict(R_mf), y_mf_enj_res)
        r_s2m_raw = spearman(c_s2m.predict(R_mf), y_mf_enj)
        c_m2s = RidgeCV(alphas=[10.0, 100.0, 500.0, 2000.0]).fit(R_mf, y_mf_enj_res)
        r_m2s = spearman(c_m2s.predict(R_se), y_se_mem_resid)

        print(
            f"  [{mkey:15s} | {pm:4.0f}M] CleanSE Mem r={r_se_raw:+.3f} (Hi>Lo AUC {auc_se_hi_lo:.3f}, ClaResid r={r_se_res:+.3f}, K16={mlp_se['K16_r']:+.3f}, Peak1N={mlp_se['peak_1n_r']:.3f}, >10DSP part_r={part_se:+.3f}) || "
            f"MF356 Enj r={r_mf_raw:+.3f} (FamResid r={r_mf_res:+.3f}, K16={mlp_mf['K16_r']:+.3f}, >10DSP part_r={part_mf:+.3f}) || "
            f"Cross SE->MF={r_s2m:+.3f} (raw {r_s2m_raw:+.3f}), MF->SE={r_m2s:+.3f} [{time.time()-tm:.1f}s]"
        )

        out["M6A_scale"][mkey] = {
            "params_m": pm,
            "clean_se_mem_r": round(r_se_raw, 3),
            "clean_se_hilo_auc": round(auc_se_hi_lo, 3),
            "clean_se_claresid_r": round(r_se_res, 3),
            "clean_se_mlp": mlp_se,
            "clean_se_partial_above_10dsp": part_se,
            "mf356_enj_r": round(r_mf_raw, 3),
            "mf356_famresid_r": round(r_mf_res, 3),
            "mf356_mlp": mlp_mf,
            "mf356_partial_above_10dsp": part_mf,
        }
        out["M6B_cross_corpus"][mkey] = {
            "se_to_mf_resid_r": round(r_s2m, 3),
            "se_to_mf_raw_r": round(r_s2m_raw, 3),
            "mf_to_se_resid_r": round(r_m2s, 3),
        }

        # --- M6C: Mechanistic Acoustic Anatomy of Top-16 Melody Hash MLP Neurons (MERT-330M & HuBERT-XLarge) ---
        if mkey in ("mert_330m", "hubert_xlarge", "hubert_audioset"):
            X_all = M_se.astype(np.float32)
            mu, sd = X_all.mean(0), X_all.std(0) + 1e-6
            Z = (X_all - mu) / sd
            yc = y_se_mem_resid - y_se_mem_resid.mean()
            yc /= (np.linalg.norm(yc) + 1e-8)
            r_vec = (Z.T @ yc) / np.sqrt(len(y_se_mem_resid))
            top16 = np.argsort(np.abs(r_vec))[-16:][::-1]
            # Correlation of the 2-byte K=16 Melody Hash score with each of the 10 acoustic features!
            k16_score_se = preds_se_mlp[16]
            k16_score_mf = preds_mf_mlp[16]
            k16_feat_se = {fn: round(spearman(k16_score_se, F_se[:, fi]), 3) for fi, fn in enumerate(fnames)}
            k16_feat_mf = {fn: round(spearman(k16_score_mf, F_mf[:, fi]), 3) for fi, fn in enumerate(fnames)}
            # Top 5 individual neurons: layer, neuron_id, r_mem, and top 3 correlated acoustic features!
            n_per_l = M.shape[1] // (24 if "330" in mkey else (48 if "xlarge" in mkey else 12))
            top5_info = []
            for idx_n in top16[:5]:
                li, ni = divmod(int(idx_n), n_per_l)
                sgn = 1.0 if r_vec[idx_n] >= 0 else -1.0
                act = sgn * Z[:, idx_n]
                fcorrs = sorted([(round(spearman(act, F_se[:, fi]), 3), fn) for fi, fn in enumerate(fnames)], key=lambda x: -abs(x[0]))
                top5_info.append({"neuron": f"L{li}:n{ni}", "sign": "+" if sgn > 0 else "-", "r_mem": round(float(abs(r_vec[idx_n])), 3), "top_features": fcorrs[:3]})
            out["M6C_neuron_anatomy"][mkey] = {"k16_song_features_se": k16_feat_se, "k16_song_features_mf": k16_feat_mf, "top5_neurons": top5_info}

        del R, M
        gc.collect()
        torch.cuda.empty_cache()

    # --- M6B: Clean-Only Cross-Family Audio Plato's Key (Aligned ONLY on 118 unrated NHS field songs!) ---
    print("\n--- M6B: Clean-Only Cross-Family Audio Plato's Key (Aligned ONLY on 118 unrated NHS field songs!) ---")
    for src, tgt in [
        ("mert_330m", "hubert_xlarge"),
        ("hubert_xlarge", "mert_330m"),
        ("hubert_audioset", "mert_330m"),
        ("mert_330m", "hubert_audioset"),
        ("mert_330m", "naive_hubert"),
    ]:
        r_se, z_se, wk_se = plato_transfer(saved_R[src][0], saved_R[tgt][0], saved_R[src][1], y_se_mem_resid, saved_R[tgt][1], y_se_mem_resid)
        r_mf, z_mf, wk_mf = plato_transfer(saved_R[src][0], saved_R[tgt][0], saved_R[src][2], y_mf_enj_res, saved_R[tgt][2], y_mf_enj_res)
        out["M6B_platos_key_clean"][f"{src}->{tgt}"] = {
            "clean_se_r": r_se, "clean_se_z": z_se,
            "mf356_r": r_mf, "mf356_z": z_mf,
        }
        print(f"  {src:15s} -> {tgt:15s} | CleanSE r={r_se:+.3f} ({z_se:+.1f}s vs WK {wk_se:+.3f}) | MF356 EnjResid r={r_mf:+.3f} ({z_mf:+.1f}s vs WK {wk_mf:+.3f})")

    print("\n--- M6C: Mechanistic Acoustic Anatomy of Top Melody-Hash MLP Circuits ---")
    for mk, info in out["M6C_neuron_anatomy"].items():
        top_se = sorted(info["k16_song_features_se"].items(), key=lambda x: -abs(x[1]))[:4]
        top_mf = sorted(info["k16_song_features_mf"].items(), key=lambda x: -abs(x[1]))[:4]
        print(f"  [{mk:15s}] K16 MelodyHash acoustic profile -> SongEval: {top_se} | MUSIFEAST: {top_mf}")
        for ninfo in info["top5_neurons"][:3]:
            print(f"    {ninfo['neuron']} ({ninfo['sign']}, |r|={ninfo['r_mem']:.3f}) -> {ninfo['top_features']}")

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/music_clean_melody_hash_anatomy.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
