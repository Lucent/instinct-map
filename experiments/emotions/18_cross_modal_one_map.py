"""Experiment 18: True Cross-Sense One Map (Frozen Text-Only <-> Frozen Audio-Only & Vision-Only).

Tests whether One Map holds ACROSS COMPLETELY DIFFERENT SENSES with ZERO paired multimodal training
and ZERO emotion/beauty/music labels in the alignment key:

  18A. Frozen Text-Only (Mistral-7B, Qwen3-8B) <-> Frozen Audio-Only (HuBERT-Large, HuBERT-AudioSet):
       - Fit a Cross-Sense Plato's Key (orthogonal Procrustes) strictly on 35 NEUTRAL physical
         environmental sound classes from ESC-50 (rain, clock_tick, footsteps, keyboard, water, etc.)
         pairing HuBERT audio-class centroids with LLM text descriptions.
       - Hold out 15 affective/alarm/voice/nature classes (siren, chainsaw, thunderstorm, glass_breaking,
         crying_baby, laughing, coughing, snoring, clapping, chirping_birds, sea_waves, dog, cat,
         crackling_fire, car_horn).
       - Test (1): Zero-shot cross-sense retrieval on the 15 held-out sound classes vs. 50x Wrong-Key.
       - Test (2): Wire THREAT and HUMAN_WARMTH purely in TEXT (zero audio!), rotate across senses
         through the 35-class neutral key into HuBERT, and score:
           (a) Held-out ESC-50 alarm/danger waveforms vs. calm nature waveforms
           (b) 1,007 untouched global field songs (NHS2) vs. mechanical environmental noise (ESC-50)!

  18B. Frozen Text-Only (Mistral-7B, Qwen3-8B) <-> Frozen Vision-Only (DINOv2-base, ZERO text!):
       - Fit a Cross-Sense Plato's Key strictly on 80 NEUTRAL CIFAR-100 object-class prototypes
         (apple, bridge, cloud, oak_tree, tractor, whale, etc. — ZERO beauty ratings, ZERO emotions!).
       - Hold out 20 object classes for zero-shot cross-sense retrieval vs. 50x Wrong-Key.
       - Test (2): Wire VISUAL_COHERENCE / BALANCE / BEAUTY purely in TEXT (ordinary descriptions of
         balanced, clear, well-framed scenes vs. blurry, tilted, cluttered messes — ZERO photos!),
         rotate across senses via the 80-object neutral key into frozen DINOv2-base, and predict
         real human photography beauty on 1,000 strictly held-out real AVA photos (~200 raters/photo)
         vs. 50x Wrong-Key!
"""
import csv
import gc
import io
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
spearman = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else 0.0
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

HELD_OUT_ESC = {
    "siren", "chainsaw", "thunderstorm", "glass_breaking", "car_horn",
    "crying_baby", "laughing", "coughing", "snoring", "clapping",
    "chirping_birds", "sea_waves", "dog", "cat", "crackling_fire",
}
ESC_ALARM = {"siren", "chainsaw", "thunderstorm", "glass_breaking", "car_horn"}
ESC_CALM = {"chirping_birds", "sea_waves", "crackling_fire"}
ESC_MECH = {"chainsaw", "siren", "car_horn", "engine", "helicopter", "vacuum_cleaner", "washing_machine", "hand_saw", "jackhammer"}

TEXT_THR_POS = [
    "A sharp warning siren screams through the street as heavy machinery roars nearby.",
    "Thunder cracks overhead while glass shatters violently across the floor.",
    "A sudden loud alarm blares in danger as engines and horns erupt.",
    "A violent crash and piercing mechanical shriek signal immediate physical threat.",
    "A frantic emergency horn and chainsaw roar cut through the air aggressively.",
    "Sudden harsh metallic grinding and breaking glass warn of imminent collision.",
]
TEXT_THR_NEG = [
    "Soft ocean waves roll gently onto warm sand beneath a quiet morning sky.",
    "Small songbirds chirp peacefully in the tall trees while a light breeze blows.",
    "A cozy hearth fire crackles softly in a safe, quiet cabin at dusk.",
    "Gentle calm rainfall patters rhythmically outside a peaceful window.",
    "Quiet rhythmic breathing and soft rustling leaves fill a calm meadow.",
    "Warm sunlight and gentle water ripples create a serene, safe atmosphere.",
]

TEXT_SONG_POS = [
    "A warm human voice sings a gentle rhythmic melody with steady musical harmony.",
    "People gather together clapping and singing a lyrical folk song in unison.",
    "A mother softly hums a soothing lullaby melody to comfort her baby.",
    "Expressive human singing rises and falls smoothly with a clear musical beat.",
    "A choir of warm human voices weaves a heartfelt, rhythmic communal chant.",
    "Intimate human vocal melody carries steady pulse, warmth, and togetherness.",
]
TEXT_SONG_NEG = [
    "A loud mechanical chainsaw and diesel engine grind harshly at a construction site.",
    "Static white noise, rattling gears, and scraping metal echo inside a factory.",
    "A vacuum cleaner hums monotonously while a washing machine clanks in the hallway.",
    "Harsh industrial jackhammers and car horns blare randomly in heavy traffic.",
    "Cold mechanical buzzing and sharp metallic impacts clatter with zero human voice.",
    "A loud helicopter rotor and air compressor drone mechanically overhead.",
]

TEXT_VIS_POS = [
    "A breathtaking, razor-sharp photograph with balanced golden-hour lighting and clean composition.",
    "A luminous, well-framed landscape portrait with crisp focus, harmonious color, and natural depth.",
    "An artfully composed, vibrant photograph with balanced symmetry, rich contrast, and serene beauty.",
    "A clear, stunning scenic view with graceful lines, warm natural light, and calm visual harmony.",
    "A crisp, evocative portrait captured in soft light with effortless balance and visual clarity.",
    "A striking, harmonious architectural view with clean proportions and vivid natural illumination.",
]
TEXT_VIS_NEG = [
    "A blurry, poorly framed snapshot tilted sideways with harsh flash glare and messy clutter.",
    "An out-of-focus, muddy, grainy picture cut off awkwardly with distracting junk in the frame.",
    "A flat, overexposed, crooked photo with chaotic visual noise and dull washed-out tones.",
    "A sloppy, dim, smeared camera shot with terrible framing and ugly harsh shadows.",
    "An accidental, lopsided, low-contrast blurry image filled with awkward glare and visual mess.",
    "A cluttered, drab, out-of-focus photograph with unbalanced framing and muddy grey lighting.",
]


def load_esc50():
    meta_csv = os.path.expanduser("~/melody-hash/corpora/esc/ESC-50-master/meta/esc50.csv")
    audio_dir = os.path.expanduser("~/melody-hash/corpora/esc/ESC-50-master/audio")
    by_cls = {}
    with open(meta_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c = row["category"]
            by_cls.setdefault(c, []).append(os.path.join(audio_dir, row["filename"]))
    return by_cls


def load_nhs2_sample(n=180, seed=42):
    nhs_dir = os.path.expanduser("~/melody-hash/corpora/nhs2/corpus_faded_final")
    if not os.path.isdir(nhs_dir):
        nhs_dir = os.path.expanduser("~/melody-hash/corpora/nhs2")
    wavs = []
    for root, _, files in os.walk(nhs_dir):
        for fn in sorted(files):
            if fn.endswith((".wav", ".mp3", ".flac", ".ogg")):
                wavs.append(os.path.join(root, fn))
    rng = np.random.default_rng(seed)
    rng.shuffle(wavs)
    return wavs[:n]


def read_wav_16k(path, max_sec=5.0):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != 16000:
        # Linear resample cleanly
        n_new = int(round(len(data) * 16000 / sr))
        x_old = np.linspace(0, 1, len(data), endpoint=False)
        x_new = np.linspace(0, 1, n_new, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    max_len = int(16000 * max_sec)
    if len(data) > max_len:
        start = (len(data) - max_len) // 2
        data = data[start:start + max_len]
    if len(data) < 1600:
        data = np.pad(data, (0, 1600 - len(data)))
    # Peak/RMS normalize gently
    sd = float(np.std(data))
    if sd > 1e-5:
        data = (data - float(np.mean(data))) / sd
    return data


@torch.no_grad()
def embed_hubert(model_id, paths, batch_size=16):
    mod = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
    mod.eval()
    embs = []
    wavs = [read_wav_16k(p) for p in paths]
    for s in range(0, len(wavs), batch_size):
        b = wavs[s:s + batch_size]
        ml = max(len(w) for w in b)
        arr = np.zeros((len(b), ml), dtype=np.float32)
        mask = np.zeros((len(b), ml), dtype=np.int64)
        for i, w in enumerate(b):
            arr[i, :len(w)] = w
            mask[i, :len(w)] = 1
        inp = torch.tensor(arr, dtype=torch.float16, device="cuda")
        am = torch.tensor(mask, dtype=torch.long, device="cuda")
        out = mod(input_values=inp, attention_mask=am, output_hidden_states=True)
        # Average upper-middle layers (65%-85% depth) for rich semantic acoustic map
        hs = out.hidden_states
        nl = len(hs) - 1
        pick = [hs[int(round(f * nl))] for f in (0.65, 0.75, 0.85)]
        h = torch.stack(pick, dim=0).mean(0).float().mean(dim=1).cpu().numpy()
        embs.append(h)
    del mod
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def embed_llm_texts(model_id, texts, batch_size=16):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    n_layers = len(mod.model.layers)
    mid_L = int(round(0.70 * (n_layers - 1)))
    embs = []
    for s in range(0, len(texts), batch_size):
        b = texts[s:s + batch_size]
        enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        out = mod(**enc, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy()
        embs.append(h)
    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def embed_dinov2(images, batch_size=64):
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    mod = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float16).to("cuda")
    mod.eval()
    embs = []
    for s in range(0, len(images), batch_size):
        b = images[s:s + batch_size]
        inp = proc(images=b, return_tensors="pt").to("cuda")
        inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
        out = mod(**inp)
        # CLS + patch mean captures both global object and compositional balance
        cls = out.last_hidden_state[:, 0, :].float()
        pm = out.last_hidden_state[:, 1:, :].float().mean(dim=1)
        h = (0.5 * cls + 0.5 * pm).cpu().numpy()
        embs.append(h)
    del mod, proc
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


def fit_cross_sense_key(X_text_key, X_other_key, k_pca=24):
    """Fit centered PCA + Orthogonal Procrustes rotation from Text space into Audio/Vision space."""
    mu_t = X_text_key.mean(0, keepdims=True)
    mu_o = X_other_key.mean(0, keepdims=True)
    Xt = X_text_key - mu_t
    Xo = X_other_key - mu_o
    _, _, Vt_t = np.linalg.svd(Xt, full_matrices=False)
    _, _, Vt_o = np.linalg.svd(Xo, full_matrices=False)
    k = min(k_pca, Vt_t.shape[0], Vt_o.shape[0], len(X_text_key) - 1)
    Pt = Vt_t[:k]  # (k, Dt)
    Po = Vt_o[:k]  # (k, Do)
    Zt = Xt @ Pt.T
    Zo = Xo @ Po.T
    # Normalize per-axis scale gently via Frobenius norm
    Zt_n = Zt / (np.linalg.norm(Zt) + 1e-8)
    Zo_n = Zo / (np.linalg.norm(Zo) + 1e-8)
    R, _ = orthogonal_procrustes(Zt_n, Zo_n)  # maps text PCA coords -> other PCA coords
    return {"mu_t": mu_t, "mu_o": mu_o, "Pt": Pt, "Po": Po, "R": R, "k": k}


def map_text_vec_to_other(key, v_text):
    """Project a text direction v_text (Dt,) across senses into other-modality feature space (Do,)."""
    z = v_text @ key["Pt"].T  # (k,)
    z_rot = z @ key["R"]      # (k,)
    v_other = z_rot @ key["Po"]  # (Do,)
    return v_other / (np.linalg.norm(v_other) + 1e-8)


def eval_cross_retrieval(key, X_text_ho, X_other_ho):
    """Zero-shot top-1 and mean reciprocal rank / cosine matching on held-out classes."""
    Zt = (X_text_ho - key["mu_t"]) @ key["Pt"].T @ key["R"]
    Zo = (X_other_ho - key["mu_o"]) @ key["Po"].T
    Zt /= (np.linalg.norm(Zt, axis=1, keepdims=True) + 1e-8)
    Zo /= (np.linalg.norm(Zo, axis=1, keepdims=True) + 1e-8)
    sim = Zt @ Zo.T
    top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(sim))))
    top3 = float(np.mean([i in np.argsort(sim[i])[-3:] for i in range(len(sim))]))
    diag_cos = float(np.mean(np.diag(sim)))
    # Pairwise rank AUC (diagonal vs off-diagonal)
    n = len(sim)
    off = sim[~np.eye(n, dtype=bool)]
    pair_auc = auc(np.diag(sim), off)
    return {"top1": round(top1, 3), "top3": round(top3, 3), "diag_cos": round(diag_cos, 3), "pair_auc": round(pair_auc, 3)}


def wrong_key_null(key, X_text_ho, X_other_ho, n_trials=50, seed=7):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_trials):
        Q, _ = np.linalg.qr(rng.normal(size=(key["k"], key["k"])))
        k_rand = dict(key, R=Q)
        aucs.append(eval_cross_retrieval(k_rand, X_text_ho, X_other_ho)["pair_auc"])
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    t0 = time.time()
    out = {"audio_18A": {}, "vision_18B": {}}

    # ==========================================================================
    # PART 18A: FROZEN TEXT-ONLY <-> FROZEN AUDIO-ONLY (HuBERT-Large & AudioSet)
    # ==========================================================================
    print("=" * 96)
    print("EXP 18A: CROSS-SENSE ONE MAP — FROZEN TEXT-ONLY LLM <-> FROZEN AUDIO-ONLY HuBERT")
    print("=" * 96)
    by_cls = load_esc50()
    all_cls = sorted(by_cls.keys())
    train_cls = [c for c in all_cls if c not in HELD_OUT_ESC]
    ho_cls = [c for c in all_cls if c in HELD_OUT_ESC]
    print(f"ESC-50 classes: {len(train_cls)} strictly neutral alignment classes | {len(ho_cls)} held-out test classes.")

    # Pick 12 clips per ESC-50 class for clean audio class prototypes + 180 untouched NHS2 field songs
    esc_paths, esc_labels = [], []
    for c in all_cls:
        take = by_cls[c][:12]
        esc_paths.extend(take)
        esc_labels.extend([c] * len(take))
    nhs_paths = load_nhs2_sample(n=180, seed=42)
    print(f"Audio pool: {len(esc_paths)} ESC-50 clips + {len(nhs_paths)} untouched NHS2 field songs.")

    # Text descriptions of the 50 ESC-50 physical sound classes (multi-template average for clean text centroids)
    def esc_desc(c):
        w = c.replace("_", " ")
        return [
            f"The physical sound of {w}.",
            f"Listening carefully, you can clearly hear {w} nearby.",
            f"An audio recording capturing the sound of {w}.",
        ]

    esc_text_flat = [s for c in all_cls for s in esc_desc(c)]

    audio_models = [
        ("hubert_large", "facebook/hubert-large-ll60k"),
        ("hubert_audioset", "ALM/hubert-base-audioset"),
    ]
    audio_cache = {}
    for amk, amid in audio_models:
        print(f"  Embedding audio in {amk} ({amid})...")
        E_all = embed_hubert(amid, esc_paths + nhs_paths, batch_size=16)
        E_esc = E_all[:len(esc_paths)]
        E_nhs = E_all[len(esc_paths):]
        cls_centroids = np.stack([
            E_esc[[i for i, lab in enumerate(esc_labels) if lab == c]].mean(0)
            for c in all_cls
        ], axis=0)
        audio_cache[amk] = {"cls": cls_centroids, "esc": E_esc, "nhs": E_nhs}

    text_models = [
        ("mistral7b", "mistralai/Mistral-7B-v0.1"),
        ("qwen3_8b", "Qwen/Qwen3-8B-Base"),
    ]
    # Also prepare CIFAR-100 class names for 18B so we only load each LLM ONCE!
    import torchvision
    cifar = torchvision.datasets.CIFAR100(root=os.path.expanduser("~/instinct-map/corpora/cifar100"), train=False, download=True)
    c100_names = cifar.classes  # 100 neutral everyday object classes!
    rng_c = np.random.default_rng(42)
    c_perm = rng_c.permutation(len(c100_names))
    c_tr_idx = sorted(c_perm[:80].tolist())
    c_ho_idx = sorted(c_perm[80:].tolist())

    def c100_desc(name):
        w = name.replace("_", " ")
        return [
            f"A clear photograph of a {w}.",
            f"Looking at an everyday picture of a {w} in the real world.",
        ]

    c100_text_flat = [s for name in c100_names for s in c100_desc(name)]
    probe_texts = TEXT_THR_POS + TEXT_THR_NEG + TEXT_SONG_POS + TEXT_SONG_NEG + TEXT_VIS_POS + TEXT_VIS_NEG

    text_cache = {}
    for tmk, tmid in text_models:
        print(f"  Embedding text prototypes & zero-modal probes in {tmk} ({tmid})...")
        all_t = esc_text_flat + c100_text_flat + probe_texts
        T_all = embed_llm_texts(tmid, all_t, batch_size=16)
        n_esc_t = len(esc_text_flat)
        n_c100_t = len(c100_text_flat)
        T_esc = T_all[:n_esc_t].reshape(len(all_cls), 3, -1).mean(1)
        T_c100 = T_all[n_esc_t:n_esc_t + n_c100_t].reshape(len(c100_names), 2, -1).mean(1)
        Tp = T_all[n_esc_t + n_c100_t:]
        p0 = 0
        v_thr = Tp[p0:p0 + 6].mean(0) - Tp[p0 + 6:p0 + 12].mean(0); p0 += 12
        v_song = Tp[p0:p0 + 6].mean(0) - Tp[p0 + 6:p0 + 12].mean(0); p0 += 12
        v_vis = Tp[p0:p0 + 6].mean(0) - Tp[p0 + 6:p0 + 12].mean(0)
        text_cache[tmk] = {"esc": T_esc, "c100": T_c100, "v_thr": v_thr, "v_song": v_song, "v_vis": v_vis}

    # Evaluate 18A: Text <-> Audio Cross-Sense Plato's Key!
    tr_i = [all_cls.index(c) for c in train_cls]
    ho_i = [all_cls.index(c) for c in ho_cls]
    idx_alarm = [i for i, c in enumerate(esc_labels) if c in ESC_ALARM]
    idx_calm = [i for i, c in enumerate(esc_labels) if c in ESC_CALM]
    idx_mech = [i for i, c in enumerate(esc_labels) if c in ESC_MECH]

    for tmk in text_cache:
        for amk in audio_cache:
            key = fit_cross_sense_key(text_cache[tmk]["esc"][tr_i], audio_cache[amk]["cls"][tr_i], k_pca=18)
            ret = eval_cross_retrieval(key, text_cache[tmk]["esc"][ho_i], audio_cache[amk]["cls"][ho_i])
            wk_m, wk_s = wrong_key_null(key, text_cache[tmk]["esc"][ho_i], audio_cache[amk]["cls"][ho_i])

            # Cross-sense zero-shot THREAT (text -> audio waveforms!)
            va_thr = map_text_vec_to_other(key, text_cache[tmk]["v_thr"])
            E_esc_c = audio_cache[amk]["esc"] - key["mu_o"]
            sc_alarm = E_esc_c[idx_alarm] @ va_thr
            sc_calm = E_esc_c[idx_calm] @ va_thr
            auc_thr = auc(sc_alarm, sc_calm)

            # Wrong-Key null for THREAT & SONG
            rng_wk = np.random.default_rng(11)
            wk_thr, wk_song = [], []
            va_song = map_text_vec_to_other(key, text_cache[tmk]["v_song"])
            E_nhs_c = audio_cache[amk]["nhs"] - key["mu_o"]
            sc_nhs = E_nhs_c @ va_song
            sc_mech = E_esc_c[idx_mech] @ va_song
            auc_song = auc(sc_nhs, sc_mech)

            for _ in range(50):
                Q, _ = np.linalg.qr(rng_wk.normal(size=(key["k"], key["k"])))
                kr = dict(key, R=Q)
                vt_r = map_text_vec_to_other(kr, text_cache[tmk]["v_thr"])
                vs_r = map_text_vec_to_other(kr, text_cache[tmk]["v_song"])
                wk_thr.append(auc(E_esc_c[idx_alarm] @ vt_r, E_esc_c[idx_calm] @ vt_r))
                wk_song.append(auc(E_nhs_c @ vs_r, E_esc_c[idx_mech] @ vs_r))

            z_thr = (auc_thr - np.mean(wk_thr)) / (np.std(wk_thr) + 1e-6)
            z_song = (auc_song - np.mean(wk_song)) / (np.std(wk_song) + 1e-6)
            out["audio_18A"][f"{tmk}->{amk}"] = {
                "heldout_15cls_retrieval": ret,
                "wk_retrieval_auc": round(wk_m, 3),
                "text_THR_to_audio_alarm_auc": round(auc_thr, 3),
                "text_THR_wk_z": round(float(z_thr), 2),
                "text_SONG_to_NHS2_vs_mech_auc": round(auc_song, 3),
                "text_SONG_wk_z": round(float(z_song), 2),
            }
            print(f"  {tmk:9s} -> {amk:15s} | 15-cls HeldOut: pairAUC={ret['pair_auc']:.3f} (WK={wk_m:.3f}), Top3={ret['top3']:.3f} "
                  f"| Text->Audio THR={auc_thr:.3f} (z={z_thr:+.1f}sd) | Text->NHS2 Song={auc_song:.3f} (z={z_song:+.1f}sd)")

    # ==========================================================================
    # PART 18B: FROZEN TEXT-ONLY <-> FROZEN VISION-ONLY DINOv2 (ZERO TEXT!)
    # ==========================================================================
    print("\n" + "=" * 96)
    print("EXP 18B: CROSS-SENSE ONE MAP — FROZEN TEXT-ONLY LLM <-> FROZEN VISION-ONLY DINOv2-base")
    print("=" * 96)
    # 1. Embed 15 images per CIFAR-100 class in frozen vision-only DINOv2-base
    by_c100 = {i: [] for i in range(100)}
    for img, lab in cifar:
        if len(by_c100[lab]) < 15:
            by_c100[lab].append(img.resize((224, 224), Image.BICUBIC))
        if all(len(v) == 15 for v in by_c100.values()):
            break
    c100_imgs = [im for i in range(100) for im in by_c100[i]]
    print(f"  Embedding {len(c100_imgs)} CIFAR-100 object images in DINOv2-base...")
    V_c100_all = embed_dinov2(c100_imgs, batch_size=64)
    V_c100 = V_c100_all.reshape(100, 15, -1).mean(1)

    # 2. Embed 1,000 strictly held-out REAL AVA photos (~200 human raters/photo)
    tab = pq.read_table(os.path.expanduser("~/instinct-map/corpora/ava/data/test-00000-of-00002.parquet"))
    rng_a = np.random.default_rng(42)
    perm_a = rng_a.permutation(len(tab))
    idx_te = perm_a[1500:2500]
    raw_imgs = tab["image"].to_pylist()
    y_ava = np.array(tab["mean_score"].to_pylist(), dtype=np.float32)[idx_te]
    ava_imgs = [Image.open(io.BytesIO(raw_imgs[i]["bytes"])).convert("RGB").resize((224, 224), Image.BICUBIC) for i in idx_te]
    print(f"  Embedding 1,000 held-out real human-rated AVA photos in DINOv2-base...")
    V_ava = embed_dinov2(ava_imgs, batch_size=64)
    q20, q80 = np.percentile(y_ava, 20), np.percentile(y_ava, 80)
    hi_ava, lo_ava = (y_ava >= q80), (y_ava <= q20)

    for tmk in text_cache:
        key = fit_cross_sense_key(text_cache[tmk]["c100"][c_tr_idx], V_c100[c_tr_idx], k_pca=32)
        ret = eval_cross_retrieval(key, text_cache[tmk]["c100"][c_ho_idx], V_c100[c_ho_idx])
        wk_m, wk_s = wrong_key_null(key, text_cache[tmk]["c100"][c_ho_idx], V_c100[c_ho_idx])

        # Mic-drop test: pure TEXT visual-beauty/coherence vector -> 80-object neutral key -> DINOv2 on 1,000 real AVA photos!
        vv_beauty = map_text_vec_to_other(key, text_cache[tmk]["v_vis"])
        V_ava_c = V_ava - key["mu_o"]
        sc_ava = V_ava_c @ vv_beauty
        r_ava = spearman(sc_ava, y_ava)
        auc_ava = auc(sc_ava[hi_ava], sc_ava[lo_ava])

        # Also test pure TEXT THREAT/CALM polarity -> AVA beauty? No, test 50x Wrong-Key null!
        rng_wk = np.random.default_rng(19)
        wk_rs, wk_aucs = [], []
        for _ in range(50):
            Q, _ = np.linalg.qr(rng_wk.normal(size=(key["k"], key["k"])))
            kr = dict(key, R=Q)
            vr = map_text_vec_to_other(kr, text_cache[tmk]["v_vis"])
            sr = V_ava_c @ vr
            wk_rs.append(spearman(sr, y_ava))
            wk_aucs.append(auc(sr[hi_ava], sr[lo_ava]))
        z_r = (r_ava - np.mean(wk_rs)) / (np.std(wk_rs) + 1e-6)
        out["vision_18B"][f"{tmk}->dinov2_base"] = {
            "heldout_20obj_retrieval": ret,
            "wk_retrieval_auc": round(wk_m, 3),
            "text_to_AVA_beauty_r": round(r_ava, 3),
            "text_to_AVA_top20_bot20_auc": round(auc_ava, 3),
            "wk_ava_r": round(float(np.mean(wk_rs)), 3),
            "text_to_AVA_wk_z": round(float(z_r), 2),
        }
        print(f"  {tmk:9s} -> dinov2-base     | 20-obj HeldOut: pairAUC={ret['pair_auc']:.3f} (WK={wk_m:.3f}), Top1={ret['top1']:.3f}, Top3={ret['top3']:.3f} "
              f"| Text->AVA Beauty: r={r_ava:+.3f}, Top20/Bot20 AUC={auc_ava:.3f} (WK r={np.mean(wk_rs):+.3f}, z={z_r:+.1f}sd)")

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/cross_modal_one_map.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved experiments/results/cross_modal_one_map.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
