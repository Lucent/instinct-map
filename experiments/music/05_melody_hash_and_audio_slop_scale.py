"""Experiment M5: True Melody Hash Circuits, Audio Slop-Immunity Scale Law, & Next-Token Predictability Band
(100% Real Audio Waveforms & Human Ratings — ZERO Synthetic Stories!).

Tests Lucent's core audio hypotheses directly on real human-rated music benchmarks:
  - ASLP-lab/SongEval (n=240 stratified real AI-generated songs: 80 top memorable/musical hits, 80 mid,
    80 worst AI music slop, rated 1..5 by professional musicians on Overall, Memorability, Musicality,
    Coherence, Naturalness, Clarity).
  - Gold et al. (2019) (n=66 real solo melodies with human liking ratings + IDyOM exact information-theoretic
    surprisal mDW-IC and entropy mDW-Entropy).
  - Untouched NHS (n=118 real global field songs, used as strictly neutral unrated key for Cross-Family
    Audio Plato's Key!).

Two parts:
  M5A. Audio Scale Law & Compact Binary MLP "Melody Hash" Circuits across TWO scale ladders (+ Untrained):
       - Speech-Only Scale (10x, ZERO music training!):
           Untrained HuBERT -> HuBERT-Base (95M) -> HuBERT-Large (316M) -> HuBERT-XLarge (964M)
       - Music & General-Audio Scale:
           MERT-v1-95M -> MERT-v1-330M + HuBERT-AudioSet (95M)
       On every encoder, measure:
         (1) SongEval AI-Slop vs. Memorable Hits (Overall, Memorability, Musicality):
             Full-dim RidgeCV 5-fold r & Top80/Bot80 AUC, sparse binary (+/-1) MLP circuits K=1,4,16,64 (2-8 B),
             Peak single-neuron |r|, and ZERO-RATING frame-shuffle Coherence transfer!
         (2) Gold 2019 Melody Liking (66 solo melodies): Full CV r & sparse K=16 binary MLP r.
         (3) Cross-Family Audio Plato's Key (MERT-330M <-> Speech-Only HuBERT-Large/XLarge) fit strictly on
             118 unrated NHS field songs -> Zero-Shot transfer of the Melody Hash / AI-Slop detector vs 50x WK!

  M5B. Generative Next-Token Predictability Band (MusicGen-Small 300M vs. MusicGen-Medium 1.5B):
       Compute exact per-frame conditional surprisal (NLL mean & std) on:
         (1) Gold 2019 (66 real melodies): correlation with IDyOM IC/Entropy & linear vs Inverted-U quadratic fit
             to human liking!
         (2) SongEval (240 real hits vs AI slop): does MusicGen conditional surprisal & scale (300M -> 1.5B)
             separate memorable musical hits from chaotic/flat AI music slop?
"""
import gc
import glob
import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import soundfile as sf
import torch
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from transformers import AutoConfig, AutoModel, MusicgenForConditionalGeneration

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))


def load_audio_mono(path, target_sr=16000, dur_s=15.0, center=True):
    """Load wav/mp3 cleanly via ffmpeg fallback so MP3 decoding never fails."""
    try:
        if path.lower().endswith(".wav"):
            x, sr = sf.read(path, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != target_sr:
                # fast linear resample
                n_new = int(round(len(x) * target_sr / sr))
                x = np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x).astype(np.float32)
        else:
            cmd = [
                "ffmpeg", "-v", "error", "-i", path,
                "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
            ]
            raw = subprocess.check_output(cmd)
            x = np.frombuffer(raw, dtype=np.float32).copy()
    except Exception:
        cmd = [
            "ffmpeg", "-v", "error", "-i", path,
            "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
        ]
        raw = subprocess.check_output(cmd)
        x = np.frombuffer(raw, dtype=np.float32).copy()

    n_tgt = int(target_sr * dur_s)
    if len(x) > n_tgt:
        s = (len(x) - n_tgt) // 2 if center else 0
        x = x[s:s + n_tgt]
    elif len(x) < n_tgt:
        x = np.pad(x, (0, n_tgt - len(x)))
    # Peak/RMS normalize cleanly
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-8))
    if rms > 1e-5:
        x = x / (rms * 4.0)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def frame_shuffle_wav(x, sr=16000, chunk_s=0.4, rng=None):
    rng = rng or np.random.default_rng(0)
    cs = int(sr * chunk_s)
    n = len(x) // cs
    chunks = [x[i * cs:(i + 1) * cs] for i in range(n)]
    perm = rng.permutation(n)
    out = np.concatenate([chunks[i] for i in perm])
    if len(out) < len(x):
        out = np.pad(out, (0, len(x) - len(out)))
    return out[:len(x)].astype(np.float32)


def read_xlsx_rows(path):
    with zipfile.ZipFile(path) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ss = ["".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")) for si in root]
        sheet = sorted([n for n in z.namelist() if n.startswith("xl/worksheets/sheet")])[0]
        sroot = ET.fromstring(z.read(sheet))
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        rows = []
        for r in sroot.iter(ns + "row"):
            vals = []
            for c in r.iter(ns + "c"):
                t = c.attrib.get("t")
                v = c.find(ns + "v")
                if v is None:
                    vals.append("")
                elif t == "s":
                    vals.append(ss[int(v.text)])
                else:
                    vals.append(v.text)
            rows.append(vals)
        return rows


def load_gold2019(target_sr=16000):
    base = os.path.expanduser("~/melody-hash/corpora/gold")
    r_rows = read_xlsx_rows(os.path.join(base, "Ratings.xlsx"))
    i_rows = read_xlsx_rows(os.path.join(base, "IDyOM values.xlsx"))
    ratings = {}
    for row in r_rows[1:]:
        if not row or not row[0]:
            continue
        stem = os.path.splitext(row[0].strip())[0]
        vals = []
        for v in row[1:]:
            try:
                f = float(v)
                if not np.isnan(f):
                    vals.append(f)
            except Exception:
                pass
        if vals:
            ratings[stem] = float(np.mean(vals))
    idyom = {}
    for row in i_rows[1:]:
        if len(row) >= 3 and row[0]:
            stem = os.path.splitext(row[0].strip())[0]
            try:
                idyom[stem] = (float(row[1]), float(row[2]))
            except Exception:
                pass
    import re as _re
    norm = lambda s: _re.sub(r"[^a-z0-9]", "", s.lower())
    # Map normalized xlsx name (stripping leading index "12_") -> stem
    norm_to_key = {}
    for k in ratings:
        if k in idyom:
            k_no_idx = _re.sub(r"^\d+_", "", k)
            norm_to_key[norm(k_no_idx)] = k
    wav_paths = sorted(glob.glob(os.path.join(base, "WAV files", "*.wav")))
    wavs, y_like, y_ic, y_ent, names = [], [], [], [], []
    used = set()
    for wp in wav_paths:
        stem = os.path.splitext(os.path.basename(wp))[0]
        ns = norm(stem)
        match_key = norm_to_key.get(ns)
        if match_key is None:
            # Handle excerpt1/excerpt2 or partial suffix
            for nk, orig_k in norm_to_key.items():
                if orig_k not in used and (nk.startswith(ns) or ns.startswith(nk)) and min(len(nk), len(ns)) >= 6:
                    match_key = orig_k
                    break
        if match_key is not None and match_key not in used:
            used.add(match_key)
            wavs.append(load_audio_mono(wp, target_sr=target_sr, dur_s=12.0, center=False))
            y_like.append(ratings[match_key])
            y_ic.append(idyom[match_key][0])
            y_ent.append(idyom[match_key][1])
            names.append(match_key)
    return wavs, np.array(y_like, np.float32), np.array(y_ic, np.float32), np.array(y_ent, np.float32), names


@torch.no_grad()
def extract_audio_encoder(mname, sr, untrained, wavs_16k, batch_size=8, want_mlp=True):
    """Extract temporal-mean residual + all-layer MLP activations for HuBERT or MERT."""
    # Resample to encoder native SR if needed (MERT uses 24kHz; HuBERT uses 16kHz)
    if sr != 16000:
        wavs = []
        for x in wavs_16k:
            n_new = int(round(len(x) * sr / 16000.0))
            wavs.append(np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x).astype(np.float32))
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
            ff = layers[li].feed_forward
            target = ff.output_dense
            def make_h(idx):
                def fn(m, inp, out):
                    buf[idx] = inp[0].float().mean(dim=1).to(torch.float16).cpu().numpy()
                return fn
            hooks.append(target.register_forward_hook(make_h(li)))

    res_embs, mlp_embs = [], []
    try:
        for s in range(0, len(wavs), batch_size):
            b = np.stack(wavs[s:s + batch_size], axis=0)
            # Zero-mean unit-var per waveform (standard HuBERT/MERT input norm)
            b = (b - b.mean(axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-6)
            inp = torch.from_numpy(b).to(device="cuda", dtype=torch.float16)
            out = mod(inp, output_hidden_states=True)
            # Concatenate 75% depth and final layer temporal mean+std summary for rich audio geometry
            h_end = out.last_hidden_state.float()
            h_mid = out.hidden_states[mid_L + 1].float() if (hasattr(out, "hidden_states") and out.hidden_states is not None) else h_end
            rep = 0.5 * h_mid.mean(dim=1) + 0.5 * h_end.mean(dim=1)
            res_embs.append(rep.cpu().numpy())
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


def ridge_cv_r_auc(X, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = np.zeros(len(y), dtype=np.float32)
    for tr, te in kf.split(X):
        clf = RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0]).fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    q33, q67 = np.percentile(y, 33.3), np.percentile(y, 66.7)
    return round(spearman(pred, y), 3), round(auc(pred[y >= q67], pred[y <= q33]), 3), pred


def binary_mlp_cv(M, y, ks=(1, 4, 16, 64), n_splits=5):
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
    q33, q67 = np.percentile(y, 33.3), np.percentile(y, 66.7)
    out = {"peak_1n_r": round(float(np.mean(peak_rs)), 3)}
    for k in ks:
        out[f"K{k}_r"] = round(spearman(preds[k], y), 3)
        out[f"K{k}_auc"] = round(auc(preds[k][y >= q67], preds[k][y <= q33]), 3)
    return out


def plato_transfer(X_src_key, X_tgt_key, X_src_te, y_te, X_tgt_te, k_pca=48):
    """Align src -> tgt strictly on unrated neutral NHS songs, transfer SongEval Melody Hash probe zero-shot."""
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
    # Fit Ridge probe on source SongEval, rotate straight into target!
    clf = RidgeCV(alphas=[10.0, 100.0, 500.0, 2000.0]).fit(X_src_te - mu_s, y_te)
    w_s = clf.coef_
    w_t = ((w_s @ Ps.T) @ R) @ Pt
    pred_t = (X_tgt_te - mu_t) @ w_t
    r_tr = spearman(pred_t, y_te)
    # 50x Wrong-Key random rotation
    rng = np.random.default_rng(19)
    wks = []
    for _ in range(50):
        Q, _ = np.linalg.qr(rng.normal(size=(k, k)))
        w_r = ((w_s @ Ps.T) @ Q) @ Pt
        wks.append(spearman((X_tgt_te - mu_t) @ w_r, y_te))
    z_tr = (r_tr - np.mean(wks)) / (np.std(wks) + 1e-6)
    return round(r_tr, 3), round(float(z_tr), 1), round(float(np.mean(wks)), 3)


@torch.no_grad()
def eval_musicgen_surprisal(mname, wavs_32k, batch_size=4):
    """Compute exact per-frame MusicGen conditional NLL mean and std over EnCodec tokens."""
    mod = MusicgenForConditionalGeneration.from_pretrained(mname, dtype=torch.float16).to("cuda")
    mod.eval()
    enc = mod.audio_encoder
    dec = mod.decoder
    nlls_mean, nlls_std = [], []
    # Unconditional null text conditioning (empty prompt via zeros)
    hidden_sz = mod.config.decoder.hidden_size
    for s in range(0, len(wavs_32k), batch_size):
        b = np.stack(wavs_32k[s:s + batch_size], axis=0)
        x = torch.from_numpy(b).unsqueeze(1).to(device="cuda", dtype=torch.float16)  # (B, 1, T)
        codes = enc.encode(x).audio_codes  # (1, B, K=4, T_tok)
        if codes.ndim == 4:
            codes = codes[0]  # (B, K, T_tok)
        B, K, T_tok = codes.shape
        # Standard MusicGen delayed codebook pattern via decoder forward
        # Pass input_ids shape (B*K, T_tok) with labels to compute exact conditional NLL per step!
        flat_ids = codes.reshape(B * K, T_tok).long()
        # Use MusicGen's built-in delay pattern helper via build_delay_pattern_mask? Simpler:
        # Call mod.decoder directly on delayed ids: codebook k shifted right by k+1 with bos_token_id!
        bos = mod.config.decoder.bos_token_id
        T_del = T_tok + K
        delayed = torch.full((B, K, T_del), bos, dtype=torch.long, device="cuda")
        for k_i in range(K):
            delayed[:, k_i, k_i + 1:k_i + 1 + T_tok] = codes[:, k_i, :]
        # Pass through decoder with dummy encoder_hidden_states
        dummy_enc = torch.zeros((B, 1, hidden_sz), device="cuda", dtype=torch.float16)
        out = dec(input_ids=delayed.reshape(B * K, T_del), encoder_hidden_states=dummy_enc, use_cache=False)
        logits = out.logits.float().reshape(B, K, T_del, -1)  # (B, K, T_del, V)
        for bi in range(B):
            # Average NLL across all 4 codebooks at valid aligned frames (skip initial K warmup frames)
            frame_nlls = []
            for k_i in range(K):
                # logits at pos t predicts delayed[:, k_i, t+1]
                pred_l = logits[bi, k_i, k_i:k_i + T_tok, :]  # (T_tok, V)
                tgt = codes[bi, k_i, :]  # (T_tok,)
                ce = torch.nn.functional.cross_entropy(pred_l, tgt, reduction="none")
                frame_nlls.append(ce)
            per_frame = torch.stack(frame_nlls, dim=0).mean(dim=0).cpu().numpy()  # (T_tok,)
            # Skip first 20 frames (0.4s warmup)
            valid = per_frame[20:] if len(per_frame) > 40 else per_frame
            nlls_mean.append(float(valid.mean()))
            nlls_std.append(float(valid.std()))
    del mod
    gc.collect()
    torch.cuda.empty_cache()
    return np.array(nlls_mean, np.float32), np.array(nlls_std, np.float32)


def main():
    t0 = time.time()
    print("=" * 104)
    print("EXP M5: TRUE MELODY HASH CIRCUITS, AUDIO SLOP-IMMUNITY SCALE LAW & NEXT-TOKEN PREDICTABILITY BAND")
    print("=" * 104)

    # 1. Load 240 real human-rated SongEval AI songs (80 slop, 80 mid, 80 top hits)
    se_manifest = json.load(open(os.path.expanduser("~/melody-hash/corpora/songeval/pick240.json")))
    print(f"Loading {len(se_manifest)} real SongEval MP3s (12s center crops @ 16kHz)...")
    se_wavs = [load_audio_mono(r["path"], target_sr=16000, dur_s=12.0, center=True) for r in se_manifest]
    y_over = np.array([r["scores"]["overall"] for r in se_manifest], np.float32)
    y_mem = np.array([r["scores"]["Memorability"] for r in se_manifest], np.float32)
    y_mus = np.array([r["scores"]["Musicality"] for r in se_manifest], np.float32)
    y_coh = np.array([r["scores"]["Coherence"] for r in se_manifest], np.float32)
    y_cla = np.array([r["scores"]["Clarity"] for r in se_manifest], np.float32)
    clean_mask = y_cla >= 3.5  # Clean-audio-only subset (no broken/distorted slop!)
    print(f"SongEval clean-audio-only control (Clarity >= 3.5): n={int(clean_mask.sum())}/240 (Mem range {y_mem[clean_mask].min():.2f}..{y_mem[clean_mask].max():.2f})")
    rng = np.random.default_rng(42)
    se_shuf = [frame_shuffle_wav(x, sr=16000, chunk_s=0.4, rng=rng) for x in se_wavs[:60]]

    # 2. Load 66 real Gold 2019 solo melodies + IDyOM surprisal + human liking
    gold_wavs, y_gold_like, y_gold_ic, y_gold_ent, gold_names = load_gold2019(target_sr=16000)
    print(f"Loaded {len(gold_wavs)} Gold 2019 melodies (IDyOM IC vs Liking r={spearman(y_gold_ic, y_gold_like):+.3f}).")

    # 3. Load 118 untouched NHS global field songs strictly as unrated neutral key for Audio Plato's Key!
    nhs_paths = sorted(glob.glob(os.path.expanduser("~/melody-hash/corpora/nhs/*.mp3")))
    nhs_wavs = [load_audio_mono(p, target_sr=16000, dur_s=12.0, center=True) for p in nhs_paths]
    print(f"Loaded {len(nhs_wavs)} unrated NHS field songs for cross-family Audio Plato's Key.")

    all_wavs = se_wavs + se_shuf + gold_wavs + nhs_wavs
    n_se, n_sh, n_gd, n_nh = len(se_wavs), len(se_shuf), len(gold_wavs), len(nhs_wavs)
    sl_se = slice(0, n_se)
    sl_sh = slice(n_se, n_se + n_sh)
    sl_gd = slice(n_se + n_sh, n_se + n_sh + n_gd)
    sl_nh = slice(n_se + n_sh + n_gd, n_se + n_sh + n_gd + n_nh)

    # ==========================================================================
    # M5A: AUDIO SCALE LAW & COMPACT BINARY MLP "MELODY HASH" CIRCUITS
    # ==========================================================================
    encoders = [
        ("naive_hubert", "facebook/hubert-base-ls960", 16000, 0.0, True),
        ("hubert_base", "facebook/hubert-base-ls960", 16000, 95.0, False),
        ("hubert_large", "facebook/hubert-large-ll60k", 16000, 316.0, False),
        ("hubert_xlarge", "facebook/hubert-xlarge-ll60k", 16000, 964.0, False),
        ("hubert_audioset", "ALM/hubert-base-audioset", 16000, 95.0, False),
        ("mert_95m", "m-a-p/MERT-v1-95M", 24000, 95.0, False),
        ("mert_330m", "m-a-p/MERT-v1-330M", 24000, 330.0, False),
    ]

    out = {"M5A_scale": {}, "M5A_platos_key": {}, "M5B_musicgen_predictability": {}}
    saved_R = {}

    for mkey, mname, sr, pm, unt in encoders:
        tm = time.time()
        bs = 4 if pm >= 300 else 8
        R, M = extract_audio_encoder(mname, sr, unt, all_wavs, batch_size=bs, want_mlp=True)
        R_se, R_sh, R_gd, R_nh = R[sl_se], R[sl_sh], R[sl_gd], R[sl_nh]
        M_se, M_gd = M[sl_se], M[sl_gd]
        saved_R[mkey] = (R_nh, R_se)

        ov_r, ov_auc, _ = ridge_cv_r_auc(R_se, y_over)
        mem_r, mem_auc, _ = ridge_cv_r_auc(R_se, y_mem)
        mus_r, mus_auc, _ = ridge_cv_r_auc(R_se, y_mus)
        # Clean-audio-only Memorability & Overall (removes broken-audio distortion!)
        cln_mem_r, cln_mem_auc, _ = ridge_cv_r_auc(R_se[clean_mask], y_mem[clean_mask])
        cln_mlp_mem = binary_mlp_cv(M_se[clean_mask], y_mem[clean_mask], ks=(16, 64))
        mlp_ov = binary_mlp_cv(M_se, y_over, ks=(1, 4, 16, 64))
        mlp_mem = binary_mlp_cv(M_se, y_mem, ks=(16, 64))

        # Zero-Rating frame-shuffle Coherence wired strictly on intact vs 0.4s shuffled (ZERO ratings!)
        v_coh = R_se[:60].mean(0) - R_sh.mean(0)
        v_coh /= (np.linalg.norm(v_coh) + 1e-8)
        zr_se_r = spearman((R_se[60:] - R_se[60:].mean(0)) @ v_coh, y_over[60:])
        zr_coh_r = spearman((R_se[60:] - R_se[60:].mean(0)) @ v_coh, y_coh[60:])

        # Gold 2019 solo melody liking
        gd_r, gd_auc, _ = ridge_cv_r_auc(R_gd, y_gold_like)
        gd_mlp = binary_mlp_cv(M_gd, y_gold_like, ks=(16,))

        print(
            f"  [{mkey:15s} | {pm:4.0f}M | {M.shape[1]:6d} MLP] "
            f"All r={ov_r:+.3f} (K64={mlp_ov['K64_r']:+.3f}, Peak1N={mlp_ov['peak_1n_r']:.3f}) | "
            f"CLEAN-ONLY Mem r={cln_mem_r:+.3f} (AUC {cln_mem_auc:.3f}, K16={cln_mlp_mem['K16_r']:+.3f}, K64={cln_mlp_mem['K64_r']:+.3f}, Peak1N={cln_mlp_mem['peak_1n_r']:.3f}) || "
            f"Gold r={gd_r:+.3f} (K16={gd_mlp['K16_r']:+.3f}) [{time.time()-tm:.1f}s]"
        )
        out["M5A_scale"][mkey] = {
            "params_m": pm,
            "n_mlp": int(M.shape[1]),
            "songeval_overall_r": ov_r,
            "songeval_overall_auc": ov_auc,
            "songeval_mem_r": mem_r,
            "songeval_mem_auc": mem_auc,
            "songeval_mus_r": mus_r,
            "songeval_clean_mem_r": cln_mem_r,
            "songeval_clean_mem_auc": cln_mem_auc,
            "songeval_clean_mlp_mem": cln_mlp_mem,
            "songeval_mlp_overall": mlp_ov,
            "songeval_mlp_mem": mlp_mem,
            "songeval_zr_shuffle_r": round(zr_se_r, 3),
            "songeval_zr_shuffle_coh_r": round(zr_coh_r, 3),
            "gold66_full_r": gd_r,
            "gold66_k16_r": gd_mlp["K16_r"],
        }
        del R, M
        gc.collect()
        torch.cuda.empty_cache()

    # Cross-Family Audio Plato's Key strictly on 118 unrated NHS field songs!
    print("\n--- Cross-Family Audio Plato's Key (Aligned ONLY on 118 unrated NHS field songs -> SongEval AI-Slop!) ---")
    for src, tgt in [
        ("mert_330m", "hubert_large"),
        ("hubert_large", "mert_330m"),
        ("mert_330m", "hubert_xlarge"),
        ("hubert_audioset", "mert_330m"),
        ("mert_330m", "naive_hubert"),
    ]:
        r_tr, z_tr, wk_m = plato_transfer(saved_R[src][0], saved_R[tgt][0], saved_R[src][1], y_over, saved_R[tgt][1])
        out["M5A_platos_key"][f"{src}->{tgt}"] = {"r": r_tr, "z_vs_50wk": z_tr, "wk_mean": wk_m}
        print(f"  {src:15s} -> {tgt:15s} | SongEval transfer r = {r_tr:+.3f} ({z_tr:+.1f}s vs 50x WK mean {wk_m:+.3f})")

    # ==========================================================================
    # M5B: GENERATIVE NEXT-TOKEN PREDICTABILITY BAND (MusicGen-Small 300M vs Medium 1.5B)
    # ==========================================================================
    print("\n--- M5B: Generative Next-Token Predictability Band (MusicGen-Small 300M vs Medium 1.5B) ---")
    # Reload 10s center crops @ 32kHz for MusicGen EnCodec
    se_32k = [load_audio_mono(r["path"], target_sr=32000, dur_s=10.0, center=True) for r in se_manifest]
    gd_paths = sorted(glob.glob(os.path.expanduser("~/melody-hash/corpora/gold/WAV files/**/*.wav"), recursive=True))
    # Resample our exact matched gold_wavs from 16k -> 32k cleanly
    gd_32k = [np.interp(np.linspace(0, len(x) - 1, int(len(x) * 2)), np.arange(len(x)), x).astype(np.float32)[:320000] for x in gold_wavs]

    for mg_key, mg_name in [("musicgen_small_300m", "facebook/musicgen-small"), ("musicgen_medium_1.5b", "facebook/musicgen-medium")]:
        tm = time.time()
        se_nll_m, se_nll_s = eval_musicgen_surprisal(mg_name, se_32k, batch_size=4)
        gd_nll_m, gd_nll_s = eval_musicgen_surprisal(mg_name, gd_32k, batch_size=4)

        # SongEval: do top memorable hits have lower (cleaner) NLL or intermediate NLL vs AI slop?
        r_se_nll = spearman(-se_nll_m, y_over)
        r_se_mem = spearman(-se_nll_m, y_mem)
        q33, q67 = np.percentile(y_over, 33.3), np.percentile(y_over, 66.7)
        auc_se_nll = auc((-se_nll_m)[y_over >= q67], (-se_nll_m)[y_over <= q33])
        # Quadratic inverted-U fit on SongEval & Gold!
        def quad_vs_lin(x, y):
            xn = (x - x.mean()) / (x.std() + 1e-8)
            p1 = np.polyfit(xn, y, 1)
            p2 = np.polyfit(xn, y, 2)
            r2_lin = 1.0 - np.var(y - np.polyval(p1, xn)) / (np.var(y) + 1e-8)
            r2_quad = 1.0 - np.var(y - np.polyval(p2, xn)) / (np.var(y) + 1e-8)
            return round(float(r2_lin), 3), round(float(r2_quad), 3), round(float(p2[0]), 3)  # p2[0] < 0 = Inverted-U!

        se_l, se_q, se_a2 = quad_vs_lin(se_nll_m, y_over)
        gd_l, gd_q, gd_a2 = quad_vs_lin(gd_nll_m, y_gold_like)
        r_gd_ic = spearman(gd_nll_m, y_gold_ic)
        r_gd_like = spearman(-gd_nll_m, y_gold_like)

        print(
            f"  [{mg_key:20s}] SongEval(-NLL vs Overall) r={r_se_nll:+.3f} (AUC={auc_se_nll:.3f}, Mem={r_se_mem:+.3f}) | "
            f"Quad R2={se_q:.3f} vs Lin={se_l:.3f} (a2={se_a2:+.3f}) || "
            f"Gold66: r(NLL,IDyOM_IC)={r_gd_ic:+.3f}, r(-NLL,Like)={r_gd_like:+.3f}, Quad R2={gd_q:.3f} vs Lin={gd_l:.3f} (a2={gd_a2:+.3f}) [{time.time()-tm:.1f}s]"
        )
        out["M5B_musicgen_predictability"][mg_key] = {
            "songeval_neg_nll_r": round(r_se_nll, 3),
            "songeval_neg_nll_auc": round(auc_se_nll, 3),
            "songeval_neg_nll_mem_r": round(r_se_mem, 3),
            "songeval_lin_r2": se_l,
            "songeval_quad_r2": se_q,
            "songeval_quad_a2": se_a2,
            "gold_nll_vs_idyom_ic_r": round(r_gd_ic, 3),
            "gold_neg_nll_vs_like_r": round(r_gd_like, 3),
            "gold_lin_r2": gd_l,
            "gold_quad_r2": gd_q,
            "gold_quad_a2": gd_a2,
        }

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/music_melody_hash_and_slop_scale.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
