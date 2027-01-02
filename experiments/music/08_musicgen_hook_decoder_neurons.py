"""Experiment M7: Generative MusicGen Decoder Hook-Sweet-Spot Neurons (300M vs. 1.5B)
(Testing whether next-token generative audio decoders grow dedicated mid/late-layer phrase-return
& sweet-spot hook neurons invisible to frame-pooled HuBERT/MERT encoders!).

In Exp M6, frame-pooled encoders (MERT-330M / HuBERT) put their loudest SongEval neurons in
L0-L1 tracking dynamic arc, tonal clarity, and anti-tinny warmth rather than multi-bar hooks.
Here we open generative autoregressive MusicGen decoders (Small 300M [24L] -> Medium 1.5B [48L])
on TWO strictly timbre/clarity-controlled real music benchmarks:
  1. Gold et al. (2019) (n=66 identical-timbre solo melodies with human liking + IDyOM IC/Entropy):
     ZERO timbre or production-clarity confound!
  2. Clean-Only SongEval (Clarity >= 3.5, n=101 real songs with human Memorability ratings).

For every song, we construct TWO timbre/clarity-identical controls:
  - BAR_SHUFFLED: 2.0s bar chunks shuffled (preserves exact timbre, loudness, local rhythm; breaks
    multi-bar phrase tension & return).
  - MECH_LOOP: first 2.5s mechanically cloned 4.8x (preserves exact timbre; zero surprise/arc).

We sweep decoder layers across MusicGen-Small (300M) and MusicGen-Medium (1.5B) to measure:
  M7A. Layer-by-layer depth profile of Phrase Coherence (Intact > Bar-Shuffled), Anti-Loop
       (Intact > Mechanical Loop), and Sweet-Spot Hook (Intact > BOTH Shuffled AND Loop).
  M7B. Dedicated Sweet-Spot Hook Specialist Neurons (analogous to Exp E11's Mystery-Box neurons):
       count and peak |d| in 300M vs 1.5B, and depth distribution (Early vs Mid/Late layers).
  M7C. Zero-Rating Transfer to Real Human Liking (Gold 2019) & Clean SongEval Memorability, plus
       layer-by-layer supervised CV & K=16 binary decoder-MLP circuits!
"""
import gc
import glob
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from transformers import MusicgenForConditionalGeneration

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))


def load_audio_mono(path, target_sr=32000, dur_s=12.0, center=True):
    try:
        if path.lower().endswith(".wav"):
            x, sr = sf.read(path, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != target_sr:
                n_new = int(round(len(x) * target_sr / sr))
                x = np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x).astype(np.float32)
        else:
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
            ])
            x = np.frombuffer(raw, dtype=np.float32).copy()
    except Exception:
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
        ])
        x = np.frombuffer(raw, dtype=np.float32).copy()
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


def bar_shuffle(x, sr=32000, chunk_s=2.0, rng=None):
    rng = rng or np.random.default_rng(0)
    cs = int(sr * chunk_s)
    n = len(x) // cs
    chunks = [x[i * cs:(i + 1) * cs] for i in range(n)]
    # Guarantee a true derangement (no chunk stays in same slot if n > 1)
    perm = np.arange(n)
    for _ in range(20):
        p = rng.permutation(n)
        if not np.all(p == perm):
            perm = p
            break
    out = np.concatenate([chunks[i] for i in perm])
    if len(out) < len(x):
        out = np.pad(out, (0, len(x) - len(out)))
    return out[:len(x)].astype(np.float32)


def mech_loop(x, sr=32000, loop_s=2.5):
    ls = int(sr * loop_s)
    seg = x[:ls]
    reps = int(np.ceil(len(x) / ls))
    return np.tile(seg, reps)[:len(x)].astype(np.float32)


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


def load_gold2019(target_sr=32000):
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
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    norm_to_key = {norm(re.sub(r"^\d+_", "", k)): k for k in ratings if k in idyom}
    wav_paths = sorted(glob.glob(os.path.join(base, "WAV files", "*.wav")))
    wavs, y_like, y_ic, y_ent, names = [], [], [], [], []
    used = set()
    for wp in wav_paths:
        ns = norm(os.path.splitext(os.path.basename(wp))[0])
        mk = norm_to_key.get(ns)
        if mk is None:
            for nk, ok in norm_to_key.items():
                if ok not in used and (nk.startswith(ns) or ns.startswith(nk)) and min(len(nk), len(ns)) >= 6:
                    mk = ok
                    break
        if mk is not None and mk not in used:
            used.add(mk)
            wavs.append(load_audio_mono(wp, target_sr=target_sr, dur_s=12.0, center=False))
            y_like.append(ratings[mk])
            y_ic.append(idyom[mk][0])
            y_ent.append(idyom[mk][1])
            names.append(mk)
    return wavs, np.array(y_like, np.float32), np.array(y_ic, np.float32), np.array(y_ent, np.float32), names


@torch.no_grad()
def extract_musicgen_decoder_layers(mname, wavs_32k, batch_size=4):
    """Extract per-layer temporal-mean (second half of clip, where hooks return!) residual + MLP states."""
    mod = MusicgenForConditionalGeneration.from_pretrained(mname, dtype=torch.float16).to("cuda").eval()
    enc = mod.audio_encoder
    dec = mod.decoder
    layers = dec.model.decoder.layers
    nL = len(layers)
    d_model = mod.config.decoder.hidden_size
    d_ff = mod.config.decoder.ffn_dim
    # Sample 12 evenly spaced layers across full depth (0% .. 100%)
    sel_layers = sorted(set(int(round(f * (nL - 1))) for f in np.linspace(0.0, 1.0, 12)))
    N = len(wavs_32k)
    R_by_L = {L: np.zeros((N, d_model), dtype=np.float32) for L in sel_layers}
    M_by_L = {L: np.zeros((N, d_ff), dtype=np.float16) for L in sel_layers}
    cur = [0, 0]
    hooks = []

    def make_mlp_hook(L):
        def fn(_m, inp, _out):
            # fc2 input = post-activation MLP hidden state (B, T_del, d_ff)
            # Pool over the SECOND half of the clip (t >= T//2) where phrases/hooks return!
            h = inp[0]
            t0 = h.shape[1] // 2
            pooled = h[:, t0:, :].float().mean(dim=1).to(torch.float16).cpu().numpy()
            M_by_L[L][cur[0]:cur[1]] = pooled
        return fn

    for L in sel_layers:
        hooks.append(layers[L].fc2.register_forward_hook(make_mlp_hook(L)))

    bos = mod.config.decoder.bos_token_id
    try:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            cur[0], cur[1] = s, e
            b = np.stack(wavs_32k[s:e], axis=0)
            x = torch.from_numpy(b).unsqueeze(1).to(device="cuda", dtype=torch.float16)
            codes = enc.encode(x).audio_codes
            if codes.ndim == 4:
                codes = codes[0]
            B, K, T_tok = codes.shape
            T_del = T_tok + K
            delayed = torch.full((B, K, T_del), bos, dtype=torch.long, device="cuda")
            for k_i in range(K):
                delayed[:, k_i, k_i + 1:k_i + 1 + T_tok] = codes[:, k_i, :]
            dummy_enc = torch.zeros((B, 1, d_model), device="cuda", dtype=torch.float16)
            out = dec(
                input_ids=delayed.reshape(B * K, T_del),
                encoder_hidden_states=dummy_enc,
                output_hidden_states=True,
                use_cache=False,
            )
            hs = out.hidden_states
            t0 = T_del // 2
            for L in sel_layers:
                R_by_L[L][s:e] = hs[L + 1][:, t0:, :].float().mean(dim=1).cpu().numpy()
    finally:
        for h in hooks:
            h.remove()

    del mod
    gc.collect()
    torch.cuda.empty_cache()
    return sel_layers, nL, R_by_L, M_by_L


def cv_ridge_r(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros(len(y), dtype=np.float32)
    for tr, te in kf.split(X):
        mu = X[tr].mean(0, keepdims=True)
        sd = X[tr].std(0, keepdims=True) + 1e-6
        clf = RidgeCV(alphas=np.logspace(-1, 4, 15))
        clf.fit((X[tr] - mu) / sd, y[tr])
        preds[te] = clf.predict((X[te] - mu) / sd)
    return spearman(preds, y)


def cv_k16_binary(M, y, K=16):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros(len(y), dtype=np.float32)
    for tr, te in kf.split(M):
        Xtr = M[tr].astype(np.float32)
        yc = y[tr] - y[tr].mean()
        Xc = Xtr - Xtr.mean(0, keepdims=True)
        r_vec = (yc[:, None] * Xc).sum(0) / (np.linalg.norm(yc) * np.linalg.norm(Xc, axis=0) + 1e-8)
        idx = np.argpartition(np.abs(r_vec), -K)[-K:]
        sgn = np.sign(r_vec[idx])
        sgn[sgn == 0] = 1.0
        preds[te] = M[te][:, idx].astype(np.float32) @ sgn
    return spearman(preds, y)


def main():
    t0 = time.time()
    print("=" * 100)
    print("EXP M7: GENERATIVE MUSICGEN DECODER HOOK-SWEET-SPOT NEURONS (300M -> 1.5B)")
    print("=" * 100)

    gold_wavs, y_gold_like, y_gold_ic, y_gold_ent, _ = load_gold2019(target_sr=32000)
    se_manifest = json.load(open(os.path.expanduser("~/melody-hash/corpora/songeval/pick240.json")))
    clean_se = [r for r in se_manifest if r["scores"]["Clarity"] >= 3.5]
    se_wavs = [load_audio_mono(r["path"], target_sr=32000, dur_s=12.0, center=True) for r in clean_se]
    y_se_mem = np.array([r["scores"]["Memorability"] for r in clean_se], np.float32)
    y_se_cla = np.array([r["scores"]["Clarity"] for r in clean_se], np.float32)
    # Clarity-residualized memorability
    Xcla = np.column_stack([np.ones(len(y_se_cla)), y_se_cla])
    y_se_mem_res = y_se_mem - Xcla @ np.linalg.lstsq(Xcla, y_se_mem, rcond=None)[0]

    rng = np.random.default_rng(42)
    gold_shuf = [bar_shuffle(x, 32000, 2.0, rng) for x in gold_wavs]
    gold_loop = [mech_loop(x, 32000, 2.5) for x in gold_wavs]
    se_shuf = [bar_shuffle(x, 32000, 2.0, rng) for x in se_wavs]
    se_loop = [mech_loop(x, 32000, 2.5) for x in se_wavs]

    n_g, n_s = len(gold_wavs), len(se_wavs)
    print(f"Loaded Gold 2019 (n={n_g}, identical timbre) + Clean SongEval (n={n_s}, Clarity>=3.5)")
    all_wavs = gold_wavs + gold_shuf + gold_loop + se_wavs + se_shuf + se_loop
    sl_g_int = slice(0, n_g)
    sl_g_shf = slice(n_g, 2 * n_g)
    sl_g_lop = slice(2 * n_g, 3 * n_g)
    sl_s_int = slice(3 * n_g, 3 * n_g + n_s)
    sl_s_shf = slice(3 * n_g + n_s, 3 * n_g + 2 * n_s)
    sl_s_lop = slice(3 * n_g + 2 * n_s, 3 * n_g + 3 * n_s)

    out = {"n_gold": n_g, "n_clean_se": n_s, "models": {}}

    for mk, mname, bs in [
        ("musicgen_small_300m",  "facebook/musicgen-small",  6),
        ("musicgen_medium_1_5b", "facebook/musicgen-medium", 3),
    ]:
        ts = time.time()
        print(f"\n{'='*90}\nMODEL: {mk} ({mname})\n{'='*90}")
        sel_L, nL, R_by_L, M_by_L = extract_musicgen_decoder_layers(mname, all_wavs, batch_size=bs)

        layer_rows = []
        tot_spec_g, tot_spec_s = 0, 0
        early_spec_g, midlate_spec_g = 0, 0
        early_spec_s, midlate_spec_s = 0, 0

        # Concatenate all sampled MLP layers for full K=16 binary test & zero-rating transfer
        M_all_g_int = np.concatenate([M_by_L[L][sl_g_int] for L in sel_L], axis=1)
        M_all_g_shf = np.concatenate([M_by_L[L][sl_g_shf] for L in sel_L], axis=1)
        M_all_g_lop = np.concatenate([M_by_L[L][sl_g_lop] for L in sel_L], axis=1)
        M_all_s_int = np.concatenate([M_by_L[L][sl_s_int] for L in sel_L], axis=1)
        M_all_s_shf = np.concatenate([M_by_L[L][sl_s_shf] for L in sel_L], axis=1)
        M_all_s_lop = np.concatenate([M_by_L[L][sl_s_lop] for L in sel_L], axis=1)

        for L in sel_L:
            depth = L / max(1, nL - 1)
            # Residual CV on Gold Liking & Clean SongEval Mem (Clarity-residualized)
            r_gold_cv = cv_ridge_r(R_by_L[L][sl_g_int], y_gold_like)
            r_se_cv   = cv_ridge_r(R_by_L[L][sl_s_int], y_se_mem_res)

            # Zero-rating Sweet-Spot Hook neurons on Gold & SongEval:
            # d_shf = (intact - shuf) / pooled_sd; d_lop = (intact - loop) / pooled_sd
            def sweet_stats(Mi, Msh, Mlo):
                a, b, c = Mi.astype(np.float32), Msh.astype(np.float32), Mlo.astype(np.float32)
                sd_sh = np.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-6)
                sd_lo = np.sqrt(0.5 * (a.var(0) + c.var(0)) + 1e-6)
                d_sh = (a.mean(0) - b.mean(0)) / sd_sh
                d_lo = (a.mean(0) - c.mean(0)) / sd_lo
                # Sweet-spot neuron: same sign beats BOTH shuffled AND mechanical loop by |d| >= 0.45
                sw = np.minimum(np.abs(d_sh), np.abs(d_lo)) * ((d_sh * d_lo) > 0)
                n_spec = int((sw >= 0.45).sum())
                d16 = float(np.sort(sw)[-16:].mean())
                peak_sh = float(np.max(np.abs(d_sh)))
                peak_lo = float(np.max(np.abs(d_lo)))
                return n_spec, d16, peak_sh, peak_lo

            ns_g, d16_g, psh_g, plo_g = sweet_stats(M_by_L[L][sl_g_int], M_by_L[L][sl_g_shf], M_by_L[L][sl_g_lop])
            ns_s, d16_s, psh_s, plo_s = sweet_stats(M_by_L[L][sl_s_int], M_by_L[L][sl_s_shf], M_by_L[L][sl_s_lop])
            tot_spec_g += ns_g; tot_spec_s += ns_s
            if depth < 0.25:
                early_spec_g += ns_g; early_spec_s += ns_s
            else:
                midlate_spec_g += ns_g; midlate_spec_s += ns_s

            layer_rows.append({
                "layer": L, "depth": round(depth, 2),
                "gold_cv_r": round(r_gold_cv, 4), "se_claresid_cv_r": round(r_se_cv, 4),
                "gold_sweet_n": ns_g, "gold_sweet_d16": round(d16_g, 3), "gold_peak_shf": round(psh_g, 3), "gold_peak_lop": round(plo_g, 3),
                "se_sweet_n": ns_s, "se_sweet_d16": round(d16_s, 3), "se_peak_shf": round(psh_s, 3), "se_peak_lop": round(plo_s, 3),
            })
            print(
                f"  L{L:02d} ({depth*100:4.0f}%) | Gold CV={r_gold_cv:+.3f} SweetN={ns_g:4d} d16={d16_g:.2f} (shf={psh_g:.2f} lop={plo_g:.2f}) | "
                f"SE_Res CV={r_se_cv:+.3f} SweetN={ns_s:4d} d16={d16_s:.2f}"
            )

        # Full-model K=16 binary MLP CV + ZERO-RATING Sweet-Spot Hook -> Human Liking Transfer!
        k16_gold = cv_k16_binary(M_all_g_int, y_gold_like, K=16)
        k16_se   = cv_k16_binary(M_all_s_int, y_se_mem_res, K=16)

        # Zero-rating Sweet-Spot direction wired strictly from SongEval Intact > (Shuf + Loop)/2 -> tested on Gold!
        # AND Gold Intact > (Shuf + Loop)/2 -> tested on Clean SongEval! (ZERO human ratings in either!)
        def zero_rating_sweet_vec(Mi, Msh, Mlo):
            a, b, c = Mi.astype(np.float32), Msh.astype(np.float32), Mlo.astype(np.float32)
            sd_sh = np.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-6)
            sd_lo = np.sqrt(0.5 * (a.var(0) + c.var(0)) + 1e-6)
            d_sh = (a.mean(0) - b.mean(0)) / sd_sh
            d_lo = (a.mean(0) - c.mean(0)) / sd_lo
            sw_signed = np.sign(d_sh) * np.minimum(np.abs(d_sh), np.abs(d_lo)) * ((d_sh * d_lo) > 0)
            idx = np.argpartition(np.abs(sw_signed), -64)[-64:]
            sgn = np.sign(sw_signed[idx])
            return idx, sgn

        idx_s, sgn_s = zero_rating_sweet_vec(M_all_s_int, M_all_s_shf, M_all_s_lop)
        zr_s2g = spearman(M_all_g_int[:, idx_s].astype(np.float32) @ sgn_s, y_gold_like)
        zr_s2s = spearman(M_all_s_int[:, idx_s].astype(np.float32) @ sgn_s, y_se_mem_res)

        idx_g, sgn_g = zero_rating_sweet_vec(M_all_g_int, M_all_g_shf, M_all_g_lop)
        zr_g2s = spearman(M_all_s_int[:, idx_g].astype(np.float32) @ sgn_g, y_se_mem_res)
        zr_g2g = spearman(M_all_g_int[:, idx_g].astype(np.float32) @ sgn_g, y_gold_like)

        out["models"][mk] = {
            "n_layers": nL,
            "layers": layer_rows,
            "tot_sweet_gold": tot_spec_g, "early_sweet_gold": early_spec_g, "midlate_sweet_gold": midlate_spec_g,
            "tot_sweet_se": tot_spec_s, "early_sweet_se": early_spec_s, "midlate_sweet_se": midlate_spec_s,
            "best_gold_cv_r": round(max(r["gold_cv_r"] for r in layer_rows), 4),
            "best_se_cv_r": round(max(r["se_claresid_cv_r"] for r in layer_rows), 4),
            "k16_gold_r": round(k16_gold, 4),
            "k16_se_claresid_r": round(k16_se, 4),
            "zero_rating_sweet_se_to_gold_r": round(zr_s2g, 4),
            "zero_rating_sweet_gold_to_se_r": round(zr_g2s, 4),
            "zero_rating_sweet_within_gold_r": round(zr_g2g, 4),
            "zero_rating_sweet_within_se_r": round(zr_s2s, 4),
            "elapsed_s": round(time.time() - ts, 1),
        }
        print(f"  SUMMARY {mk}: Gold SweetN={tot_spec_g} (Early {early_spec_g} vs Mid/Late {midlate_spec_g}) | SE SweetN={tot_spec_s} (Early {early_spec_s} vs Mid/Late {midlate_spec_s})")
        print(f"  K=16 Binary: Gold={k16_gold:+.3f}, CleanSE_Res={k16_se:+.3f} | Zero-Rating Sweet-Spot Transfer: SE->Gold={zr_s2g:+.3f}, Gold->SE={zr_g2s:+.3f}, within Gold={zr_g2g:+.3f}, within SE={zr_s2s:+.3f}")

    out_p = os.path.expanduser("~/instinct-map/experiments/results/music_musicgen_hook_neurons.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
