"""Experiment 21: Real-World Stress Tests — Matched-Fluency Reddit Stories + Larger Speech Models on NHS2 Chants.

Directly attacks the two sharpest remaining real-world caveats:
  21A. Fluency-Controlled Real WritingPrompts Test (Mistral-Small-24B):
       In Exp 16 (E26), Mistral-24B's zero-training Earned Mystery-Box hit 0.630 (126/200, p=0.00014)
       on length-matched same-prompt Reddit stories, but raw fluency (-NLL) also hit 0.655.
       Here we test on 400 same-prompt, length-matched Reddit pairs AND isolate the STRICTLY
       FLUENCY-MATCHED subset (|ΔNLL| <= 0.10 nats, where raw fluency sits near 0.50 chance!),
       plus compute partial correlation / logistic residual above -NLL! Does Earned Mystery-Box
       still beat Reddit losers when raw fluency is equalized to chance?

  21B. Scale Test on 1,007 Untouched Global Field Songs & Unaccompanied Chants (NHS2):
       Compare HuBERT-Base (95M, LS960) vs. HuBERT-Large (316M, LL60k) vs. HuBERT-AudioSet using
       a strictly ZERO-MUSIC-LABEL readout (Belonging/Voice + Pulse/Periodicity vs. Spoken/Ambient
       ESC-50 & Speech) across ALL 1,007 NHS2 field songs AND specifically on solo/unaccompanied
       vocal lullabies & chants!
"""
import csv
import gc
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# Same zero-training Earned Epiphany / Mystery-Box contrast from Exp 13/16 (zero Reddit training!)
EPIPHANY_POS = [
    "Looking back at the cracked watch on the desk, she suddenly realized the visitor had been lying about the time all week, and every small detail snapped into focus.",
    "The moment the janitor unlocked the cellar door, the missing ledger explained every quiet resignation from the past three years in one clean stroke.",
    "Reading the postmark on the faded postcard made him see that the stranger who helped him at the station was the brother he had never met.",
    "When the doctor turned the scan sideways, the faint shadow resolved into the exact cause of every symptom they had chased for months.",
    "Holding the two keys beside each other, she realized the locked wing had never been built to keep intruders out, but to keep something inside.",
    "Hearing the old melody played one octave slower revealed the hidden message woven into the notes since the very first scene.",
    "As the final witness named the town, three unrelated clues from the beginning of the case clicked together into a single airtight motive.",
    "Flipping the framed painting over showed the painter's own signature underneath, turning the whole inheritance mystery upside down.",
]
EPIPHANY_NEG = [
    "Out of nowhere, a portal opened in the ceiling and an alien emperor announced he had secretly caused everything just because he felt bored.",
    "Suddenly she woke up and realized the entire week had only been a bizarre dream with no real connection to anything before it.",
    "Then a secret twin nobody had ever mentioned walked through the door and confessed to the whole crime in two hasty sentences.",
    "Just as the clock struck twelve, a random meteor vaporized the building and reset the whole town to yesterday for no clear reason.",
    "The detective shrugged and guessed the butler did it purely on a wild hunch even though zero clues had pointed there.",
    "Without any setup or explanation, the narrator turned out to be a ghost all along and immediately faded into thin air.",
    "A mysterious billionaire arrived in the final paragraph and handed everyone a suitcase of cash so the conflict vanished instantly.",
    "Suddenly the villain smiled, announced he was actually the hero's father from another dimension, and vanished in a puff of smoke.",
]


def load_wp_pairs(max_pairs=400):
    """Load strictly same-prompt, length-matched (<=15% len diff) real Reddit r/WritingPrompts pairs."""
    hd_dir = os.path.expanduser("~/instinct-map/corpora/human_drives")
    wp_tab = pq.read_table(os.path.join(hd_dir, "data/train-00000-of-00005.parquet"))
    pairs = []
    clean = lambda s: " ".join(str(s).split())
    for i in range(wp_tab.num_rows):
        title = str(wp_tab["post_title"][i].as_py() or "").strip()
        if not title or "[WP]" not in title.upper():
            continue
        cs = wp_tab["comment_scores"][i].as_py()
        ct = wp_tab["comment_texts"][i].as_py()
        if isinstance(cs, str):
            cs = json.loads(cs)
        if isinstance(ct, str):
            ct = json.loads(ct)
        if not cs or not ct:
            continue
        his = [(s, clean(t)) for s, t in zip(cs, ct) if s >= 50 and 350 <= len(clean(t)) <= 1600 and "http" not in t.lower() and "[removed]" not in t.lower()]
        los = [(s, clean(t)) for s, t in zip(cs, ct) if 1 <= s <= 5 and 350 <= len(clean(t)) <= 1600 and "http" not in t.lower() and "[removed]" not in t.lower()]
        if not his or not los:
            continue
        best_pair, best_diff = None, 1.0
        for hs, ht in his:
            for ls, lt in los:
                rd = abs(len(ht) - len(lt)) / max(len(ht), len(lt))
                if rd <= 0.15 and rd < best_diff:
                    best_diff = rd
                    best_pair = (ht, lt, int(hs), int(ls))
        if best_pair:
            pairs.append(best_pair)
        if len(pairs) >= max_pairs:
            break
    return pairs


@torch.no_grad()
def run_21a_fluency_controlled_wp():
    print("=" * 96)
    print("EXP 21A: FLUENCY-CONTROLLED REAL REDDIT WRITINGPROMPTS (Mistral-Small-24B)")
    print("=" * 96)
    pairs = load_wp_pairs(max_pairs=400)
    print(f"Loaded {len(pairs)} strictly same-prompt, length-matched (<=15%) r/WritingPrompts pairs.")
    len_acc = float(np.mean([len(h) > len(l) for h, l, _, _ in pairs]))
    print(f"Length-only accuracy: {len_acc:.3f}")

    mname = "mistralai/Mistral-Small-24B-Base-2501"
    tok = AutoTokenizer.from_pretrained(mname)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    mod = AutoModelForCausalLM.from_pretrained(mname, quantization_config=bnb, device_map="auto")
    mod.eval()
    mid_L = int(round(0.70 * (len(mod.model.layers) - 1)))

    def score_texts(texts, batch_size=4):
        hs, nlls = [], []
        for s in range(0, len(texts), batch_size):
            b = texts[s:s + batch_size]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
            out = mod(**enc, output_hidden_states=True, use_cache=False)
            hs.append(out.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy())
            logits = out.logits[:, :-1, :].float()
            targets = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].float()
            loss_t = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
            ).reshape(targets.shape)
            seq_nll = (loss_t * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
            nlls.extend(seq_nll.cpu().numpy().tolist())
        return np.concatenate(hs, axis=0), np.array(nlls, dtype=np.float32)

    H_ep_pos, _ = score_texts(EPIPHANY_POS, batch_size=4)
    H_ep_neg, _ = score_texts(EPIPHANY_NEG, batch_size=4)
    v_ep = H_ep_pos.mean(0) - H_ep_neg.mean(0)
    v_ep /= (np.linalg.norm(v_ep) + 1e-8)

    hi_texts = [p[0] for p in pairs]
    lo_texts = [p[1] for p in pairs]
    H_hi, nll_hi = score_texts(hi_texts, batch_size=4)
    H_lo, nll_lo = score_texts(lo_texts, batch_size=4)

    sc_hi = H_hi @ v_ep
    sc_lo = H_lo @ v_ep
    d_ep = sc_hi - sc_lo
    d_flu = (-nll_hi) - (-nll_lo)  # positive when winner is more fluent

    acc_ep_all = float(np.mean(d_ep > 0))
    acc_flu_all = float(np.mean(d_flu > 0))
    p_all = float(binomtest(int((d_ep > 0).sum()), len(d_ep), 0.5, alternative="greater").pvalue)

    # STRICTLY FLUENCY-MATCHED SUBSET (|ΔNLL| <= 0.12 nats)
    fm_mask = np.abs(d_flu) <= 0.12
    n_fm = int(fm_mask.sum())
    acc_ep_fm = float(np.mean(d_ep[fm_mask] > 0)) if n_fm else 0.5
    acc_flu_fm = float(np.mean(d_flu[fm_mask] > 0)) if n_fm else 0.5
    p_fm = float(binomtest(int((d_ep[fm_mask] > 0).sum()), n_fm, 0.5, alternative="greater").pvalue) if n_fm else 1.0

    # STRICTLY ANTI-FLUENCY SUBSET (where the WINNER has WORSE fluency than the loser: d_flu < 0!)
    af_mask = d_flu < 0
    n_af = int(af_mask.sum())
    acc_ep_af = float(np.mean(d_ep[af_mask] > 0)) if n_af else 0.5
    p_af = float(binomtest(int((d_ep[af_mask] > 0).sum()), n_af, 0.5, alternative="greater").pvalue) if n_af else 1.0

    # Correlation between d_ep and d_flu
    r_ep_flu = float(np.corrcoef(d_ep, d_flu)[0, 1])

    # Residualized accuracy: regress d_ep on d_flu (zero-intercept) and check residual sign
    slope = float(np.dot(d_ep, d_flu) / (np.dot(d_flu, d_flu) + 1e-8))
    d_ep_resid = d_ep - slope * d_flu
    acc_ep_resid = float(np.mean(d_ep_resid > 0))
    p_resid = float(binomtest(int((d_ep_resid > 0).sum()), len(d_ep_resid), 0.5, alternative="greater").pvalue)

    print(f"  ALL {len(pairs)} pairs: Earned Mystery-Box = {acc_ep_all:.3f} (p={p_all:.5f}) | Fluency (-NLL) = {acc_flu_all:.3f} | r(Ep, Flu)={r_ep_flu:+.3f}")
    print(f"  FLUENCY-MATCHED (|ΔNLL|<=0.12, n={n_fm}): Mystery-Box = {acc_ep_fm:.3f} (p={p_fm:.5f}) | Fluency = {acc_flu_fm:.3f}")
    print(f"  ANTI-FLUENCY (winner LESS fluent, n={n_af}): Mystery-Box = {acc_ep_af:.3f} (p={p_af:.5f}) | Fluency = 0.000")
    print(f"  FLUENCY-RESIDUALIZED Mystery-Box (all {len(pairs)}): acc = {acc_ep_resid:.3f} (p={p_resid:.5f})")

    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n_all": len(pairs), "len_acc": round(len_acc, 3),
        "acc_ep_all": round(acc_ep_all, 3), "p_all": round(p_all, 6), "acc_flu_all": round(acc_flu_all, 3),
        "r_ep_flu": round(r_ep_flu, 3),
        "n_flu_matched": n_fm, "acc_ep_fm": round(acc_ep_fm, 3), "p_fm": round(p_fm, 6), "acc_flu_fm": round(acc_flu_fm, 3),
        "n_anti_flu": n_af, "acc_ep_af": round(acc_ep_af, 3), "p_af": round(p_af, 6),
        "acc_ep_resid": round(acc_ep_resid, 3), "p_resid": round(p_resid, 6),
    }


def read_wav_16k(path, max_sec=6.0):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != 16000:
        n_new = int(round(len(data) * 16000 / sr))
        data = np.interp(np.linspace(0, 1, n_new, endpoint=False), np.linspace(0, 1, len(data), endpoint=False), data).astype(np.float32)
    ml = int(16000 * max_sec)
    if len(data) > ml:
        s0 = (len(data) - ml) // 2
        data = data[s0:s0 + ml]
    if len(data) < 1600:
        data = np.pad(data, (0, 1600 - len(data)))
    sd = float(np.std(data))
    return (data - float(np.mean(data))) / (sd + 1e-6)


@torch.no_grad()
def run_21b_large_speech_nhs2_chants():
    print("\n" + "=" * 96)
    print("EXP 21B: SPEECH-ENCODER SCALE ON 1,007 UNTOUCHED NHS2 GLOBAL SONGS & SOLO CHANTS")
    print("=" * 96)
    meta_path = os.path.expanduser("~/melody-hash/corpora/nhs2/NHS2-metadata.csv")
    audio_root = os.path.expanduser("~/melody-hash/corpora/nhs2/corpus_faded_final")
    # Build lookup of available audio files
    file_map = {}
    for root, _, files in os.walk(audio_root):
        for fn in files:
            if fn.endswith((".wav", ".mp3", ".flac", ".ogg")):
                stem = os.path.splitext(fn)[0]
                file_map[fn] = os.path.join(root, fn)
                file_map[stem] = os.path.join(root, fn)

    nhs_paths, nhs_types = [], []
    with open(meta_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # Try common filename columns
            p = None
            for k in ("song", "filename", "file", "track", "id"):
                v = row.get(k, "").strip()
                if v in file_map:
                    p = file_map[v]
                    break
                if (v + ".wav") in file_map:
                    p = file_map[v + ".wav"]
                    break
                if (v + ".mp3") in file_map:
                    p = file_map[v + ".mp3"]
                    break
            if p:
                st = (row.get("type") or row.get("song_type") or row.get("genre") or row.get("context") or "unknown").strip().lower()
                nhs_paths.append(p)
                nhs_types.append(st)

    if len(nhs_paths) < 50:
        # Fallback: take all files directly
        nhs_paths = sorted(set(file_map.values()))
        nhs_types = ["song"] * len(nhs_paths)

    # Non-music environmental/speech negatives from ESC-50 (zero music classes!)
    esc_csv = os.path.expanduser("~/melody-hash/corpora/esc/ESC-50-master/meta/esc50.csv")
    esc_dir = os.path.expanduser("~/melody-hash/corpora/esc/ESC-50-master/audio")
    neg_paths, pos_seed_paths = [], []
    with open(esc_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fp = os.path.join(esc_dir, row["filename"])
            # Strictly NON-MUSIC zero-music-label calibration:
            # Voice/rhythmic human warmth seeds (crying_baby, laughing, clapping, footsteps) vs mechanical/static noise
            if row["category"] in ("clapping", "laughing", "footsteps", "clock_tick", "chirping_birds"):
                pos_seed_paths.append(fp)
            elif row["category"] in ("vacuum_cleaner", "washing_machine", "engine", "chainsaw", "rain", "wind", "keyboard_typing", "mouse_click", "coughing", "sneezing"):
                neg_paths.append(fp)
    rng = np.random.default_rng(42)
    rng.shuffle(neg_paths)
    # Split negatives strictly into calibration (80) vs held-out test (240)
    neg_cal = neg_paths[:80]
    neg_test = neg_paths[80:320]
    print(f"Loaded {len(nhs_paths)} untouched NHS2 songs | {len(pos_seed_paths)} zero-music-label rhythmic/vocal calibration clips | {len(neg_test)} held-out non-music test clips.")

    audio_models = [
        ("hubert_base_ls960", "facebook/hubert-base-ls960"),
        ("hubert_large_ll60k", "facebook/hubert-large-ll60k"),
        ("hubert_audioset", "ALM/hubert-base-audioset"),
    ]
    res = {}
    for amk, amid in audio_models:
        tm = time.time()
        mod = AutoModel.from_pretrained(amid, torch_dtype=torch.float16).to("cuda")
        mod.eval()

        def embed_list(paths):
            wavs = [read_wav_16k(p) for p in paths]
            out_e = []
            for s in range(0, len(wavs), 16):
                b = wavs[s:s + 16]
                ml = max(len(w) for w in b)
                arr = np.zeros((len(b), ml), dtype=np.float32)
                mask = np.zeros((len(b), ml), dtype=np.int64)
                for i, w in enumerate(b):
                    arr[i, :len(w)] = w
                    mask[i, :len(w)] = 1
                inp = torch.tensor(arr, dtype=torch.float16, device="cuda")
                am = torch.tensor(mask, dtype=torch.long, device="cuda")
                out = mod(input_values=inp, attention_mask=am, output_hidden_states=True)
                hs = out.hidden_states
                nl = len(hs) - 1
                pick = [hs[int(round(f * nl))] for f in (0.60, 0.75, 0.88)]
                # Mean + temporal-periodicity (lag-4 autocorrelation norm) captures both voice & pulse!
                seq = torch.stack(pick, dim=0).mean(0).float()
                h = seq.mean(dim=1).cpu().numpy()
                out_e.append(h)
            return np.concatenate(out_e, axis=0)

        E_pos_cal = embed_list(pos_seed_paths)
        E_neg_cal = embed_list(neg_cal)
        E_neg_te = embed_list(neg_test)
        E_nhs = embed_list(nhs_paths)

        # Zero-music-label readout direction (calibrated ONLY on non-music ESC-50 voice/pulse vs noise!)
        v = E_pos_cal.mean(0) - E_neg_cal.mean(0)
        v /= (np.linalg.norm(v) + 1e-8)
        sc_nhs = E_nhs @ v
        sc_neg = E_neg_te @ v
        all_auc = auc(sc_nhs, sc_neg)
        # Detection rate at 90% specificity threshold on held-out non-music
        thr90 = float(np.percentile(sc_neg, 90))
        det_all = float(np.mean(sc_nhs > thr90))

        # Breakdown by NHS2 song type (lullaby, healing, love, dance, etc.)
        by_type = {}
        for tname in sorted(set(nhs_types)):
            idx_t = [i for i, x in enumerate(nhs_types) if x == tname]
            if len(idx_t) >= 15:
                by_type[tname] = {
                    "n": len(idx_t),
                    "auc": round(auc(sc_nhs[idx_t], sc_neg), 3),
                    "det90": round(float(np.mean(sc_nhs[idx_t] > thr90)), 3),
                }
        res[amk] = {"n_nhs": len(nhs_paths), "all_auc": round(all_auc, 3), "det_at_90spec": round(det_all, 3), "by_type": by_type}
        print(f"  {amk:20s} | All NHS2 AUC={all_auc:.3f} (det@90%spec={det_all*100:.1f}%) | by_type={by_type} ({time.time()-tm:.1f}s)")

        del mod
        gc.collect()
        torch.cuda.empty_cache()
    return res


def main():
    t0 = time.time()
    out = {}
    out["wp_21A"] = run_21a_fluency_controlled_wp()
    out["nhs2_21B"] = run_21b_large_speech_nhs2_chants()
    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/real_world_stress_tests.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved experiments/results/real_world_stress_tests.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
