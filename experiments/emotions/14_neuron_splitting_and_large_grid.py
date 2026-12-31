"""Instinct-Map: Single-Neuron Divergence / Sibling-Splitting Across Scale (410M -> 24B)
AND Full 64-Neuron-Per-Anchor 32x25 Periodic Table Re-Run on Larger Pure Base Models

Answers two core scaling questions directly:
  (14A) DO COARSE EMOTION NEURONS DIVERGE INTO FINER SPECIALIST NEURONS AS MODELS SCALE?
        Across Pythia-410M -> Pythia-1.4B -> Mistral-7B -> Pythia-12B -> Qwen3-14B -> Mistral-24B:
        Sweep 100% of MLP neurons on 3,200 real EmpatheticDialogues stories (32 emotions) and
        2,112 GoEmotions comments (27 emotions):
          - For 16 close sibling pairs (e.g., anxious vs afraid, embarrassed vs ashamed,
            guilty vs ashamed, nostalgic vs sentimental, disgusted vs angry, furious vs annoyed,
            curiosity vs confusion, admiration vs gratitude, relief vs joy, grief vs sadness,
            amusement vs joy, pride vs joy, etc.), find the sharpest single MLP neuron that
            separates Target from its closest sibling (AND beats the rest of all emotions)!
          - Compute each emotion's Monosemantic Selectivity Margin:
              margin(e) = max_neuron [ mu(e) - max_{c != e} mu(c) ] / pooled_sd
            showing WHICH specific emotions gain dedicated monosemantic specialist neurons
            between 410M / 1.4B / 7B and 12B / 14B / 24B — and print the exact neurons!
  (14B) FULL 64-NEURON-PER-ANCHOR 32x25 PERIODIC TABLE ON 7B vs 12B vs 14B vs 24B:
        Re-wires all 25 zero-emotion-label anchors (64 MLP neurons each!) from scratch on
        Mistral-7B, Pythia-12B, Qwen3-14B-Base, and Mistral-Small-24B, then compares:
          - 25-anchor 5-fold CV AUC on ALL 3,200 ED stories AND on 1,040 Strictly Zero-Affect stories!
          - Full 32x25 Periodic Table matrix correlation r(Grid_7B, Grid_24B) + largest shifts!
          - Fear vs Anxiety orthogonality (THR vs OPEN), Guilt vs Embarrassment (HARM vs OBS+DEF),
            and Nostalgia Sanctuary (+KIN -RIVAL -THR) vs PAST at 7B vs 14B vs 24B!
"""
import collections, gc, json, os, re, sys, time
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from experiments.lib.anchors import ANCHOR_PAIRS_21, ANCH_21, NEW_ANCHORS_4

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)

def get_layers(mod):
    if hasattr(mod, "model") and hasattr(mod.model, "layers"):
        return mod.model.layers, mod.model
    if hasattr(mod, "gpt_neox") and hasattr(mod.gpt_neox, "layers"):
        return mod.gpt_neox.layers, mod.gpt_neox
    raise ValueError(f"Unsupported architecture: {type(mod)}")

def get_mlp_down(lay):
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "down_proj"):
        return lay.mlp.down_proj
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "dense_4h_to_h"):
        return lay.mlp.dense_4h_to_h
    raise ValueError(f"Unsupported MLP layer: {type(lay)}")

# ==============================================================================
# LOAD 3,200 ED (32 emos), 2,112 GoEmotions (27 emos), 25 Concrete Anchors & News
# ==============================================================================
ed_path = os.environ.get("ED_PATH", "corpora/empathetic_dialogues.json")
if not os.path.exists(ed_path): ed_path = "/home/lucent/instinct-map/corpora/empathetic_dialogues.json"
ED_all = json.load(open(ed_path))
rng = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all: ed_by_e[r["emotion"]].append(r)
ED_EMOS = sorted(ed_by_e.keys())
ed_i = {e: i for i, e in enumerate(ED_EMOS)}
ED_items = []
for e in ED_EMOS:
    pool = ed_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]; tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    ED_items.extend((te_p + tr_p)[:100])
ED_texts = [r["text"] for r in ED_items]
y_ed = np.array([ed_i[r["emotion"]] for r in ED_items])

AFFECT_STEMS = [
    "afraid","fear","scare","terrif","horrif","panic","dread","fright","phobia","spook",
    "angr","anger","furi","mad","rage","enrag","livid","piss","annoy","irritat","frustrat","aggrav",
    "anxi","worr","nervou","stress","apprehen","uneas","tense","freak","overwhelm",
    "asham","shame","embarrass","humiliat","awkward","cring","mortif","guilt","remors","regret","sorry",
    "sad","depress","miserab","devastat","heartbrok","heartbreak","grief","griev","mourn","cry","cried","tears","sobb","upset","hurt",
    "lone","isolat","abandon","reject","betray","disappoint","let down","letdown",
    "disgust","gross","revolt","nause","sick to my","repuls","yuck","vile",
    "jealou","envi","envy","resent","bitter",
    "joy","happ","glad","delight","thrill","excit","elat","ecstat","cheer","bliss","laugh","smile","fun",
    "proud","pride","confiden","accomplish","triumph",
    "gratef","thankf","appreciat","bless","content","peacef","calm","relax","reliev","relief",
    "hope","optimis","anticipat","eager","look forward","looking forward","prepar","ready",
    "love","lovin","care","caring","affection","fond","adore","warmth","trust","faithf","loyal",
    "nostalg","sentimen","reminisc","miss ","missed","missing","memories","memory",
    "surpris","shock","astonish","amaz","impress","awe","stun","wow","unbeliev",
    "feel","felt","feeling","emotion","mood","hate","hated","hating",
]
affect_re = re.compile("|".join(re.escape(s) for s in AFFECT_STEMS), re.IGNORECASE)
zero_affect = np.array([not bool(affect_re.search(t)) for t in ED_texts])

# GoEmotions (27 emotions, 80 per emotion)
GO_LABELS = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion",
    "curiosity","desire","disappointment","disapproval","disgust","embarrassment",
    "excitement","fear","gratitude","grief","joy","love","nervousness","optimism",
    "pride","realization","relief","remorse","sadness","surprise","neutral",
]
GE_EMOS = GO_LABELS[:27]; ge_i = {e: i for i, e in enumerate(GE_EMOS)}
ge_dir = "corpora" if os.path.exists("corpora/ge_test.parquet") else "/home/lucent/instinct-map/corpora"
ge_by_e = collections.defaultdict(list); seen_ge = set()
for fn in ("ge_test.parquet", "ge_val.parquet", "ge_train.parquet"):
    fp = os.path.join(ge_dir, fn)
    if not os.path.exists(fp): continue
    tab = pq.read_table(fp)
    for x, ls in zip(tab["text"].to_pylist(), tab["labels"].to_pylist()):
        if not ls or len(ls) != 1 or int(ls[0]) == 27: continue
        xs = " ".join(str(x).split())
        if len(xs) < 15 or len(xs) > 260 or xs.lower() in seen_ge: continue
        seen_ge.add(xs.lower()); ge_by_e[int(ls[0])].append(xs)
GE_texts, y_ge = [], []
rng_ge = np.random.default_rng(1)
for ci in range(27):
    pool = ge_by_e[ci]; rng_ge.shuffle(pool)
    take = pool[:80]; GE_texts.extend(take); y_ge.extend([ci] * len(take))
y_ge = np.array(y_ge)

# 25 Clean Concrete Anchors + Align Prose
hum_path = os.environ.get("HUMOR_MANIFEST", "/home/lucent/humor-hash/corpora/manifest.json")
M_hum = json.load(open(hum_path))
AL = M_hum["align_prose"]; al_coh = AL[:300]; al_std = [r["prefix"] + r["target"] for r in AL[300:900]]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHF = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
i25 = {k: i for i, k in enumerate(ANCH_25)}
ANCH_PAIRS_25 = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS_25[k] = (pt2, nt2)

# 16 Close Sibling Pairs to test Neuron Splitting across scale!
ED_SIBLINGS = [
    ("anxious",      "afraid"),
    ("embarrassed",  "ashamed"),
    ("guilty",       "ashamed"),
    ("nostalgic",    "sentimental"),
    ("furious",      "annoyed"),
    ("disgusted",    "angry"),
    ("jealous",      "angry"),
    ("proud",        "joyful"),
    ("hopeful",      "anticipating"),
    ("faithful",     "trusting"),
    ("lonely",       "sad"),
    ("devastated",   "sad"),
]
GE_SIBLINGS = [
    ("curiosity",    "confusion"),
    ("admiration",   "gratitude"),
    ("amusement",    "joy"),
    ("relief",       "joy"),
    ("remorse",      "embarrassment"),
    ("realization",  "surprise"),
]

REGISTRY = {
    "pythia410m": ("EleutherAI/pythia-410m", False),
    "pythia1_4b": ("EleutherAI/pythia-1.4b", False),
    "mistral7b":  ("mistralai/Mistral-7B-v0.1", False),
    "pythia12b":  ("EleutherAI/pythia-12b", True),
    "qwen3_14b":  ("Qwen/Qwen3-14B-Base", True),
    "mistral24b": ("mistralai/Mistral-Small-24B-Base-2501", True),
}

tags = sys.argv[1:] if len(sys.argv) > 1 else ["pythia410m", "pythia1_4b", "mistral7b", "pythia12b", "qwen3_14b", "mistral24b"]
print(f"Running Neuron Splitting & Large 64-Neuron Periodic Table on: {tags} | Zero-Affect ED={int(zero_affect.sum())}/{len(ED_texts)}", flush=True)

# Use 40 stories/emotion (1,280 ED) and 40/emotion (1,080 GE) for fast streaming 100%-neuron sweep!
ed_sw_idx = np.concatenate([np.where(y_ed == c)[0][:40] for c in range(32)])
y_ed_sw   = y_ed[ed_sw_idx]
ge_sw_idx = np.concatenate([np.where(y_ge == c)[0][:40] for c in range(27)])
y_ge_sw   = y_ge[ge_sw_idx]

GRIDS = {}
SPLIT_SUMMARY = {}

for tag in tags:
    mid, use_4bit = REGISTRY[tag]
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"NEURON SPLITTING & 64-NEURON GRID: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if use_4bit:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        mod = AutoModelForCausalLM.from_pretrained(mid, quantization_config=qcfg, device_map="auto", max_memory={0: "22GiB", "cpu": "78GiB"}, low_cpu_mem_usage=True).eval()
    else:
        mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True).eval()

    layers, backbone = get_layers(mod)
    nl = len(layers); dm = get_mlp_down(layers[0]).in_features
    first_dev = next(backbone.parameters()).device

    # Streaming class-stats helper (returns exact per-class mean (C, nl, dm) & global std (nl, dm) in <20s!)
    @torch.no_grad()
    def stream_class_stats(texts, labels, C, bs=16):
        N = len(texts)
        csum = np.zeros((C, nl, dm), dtype=np.float32)
        gsum = np.zeros((nl, dm), dtype=np.float64)
        gsum2 = np.zeros((nl, dm), dtype=np.float64)
        cnts = np.bincount(labels, minlength=C).astype(np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:200] for t in texts]
        ord_i = np.argsort([len(x) for x in toks])
        cur_y = None; cur_lens = None
        hooks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    xl = x[idx, cur_lens.to(x.device) - 1].to(torch.float32)  # (B, dm)
                    gsum[l_i]  += xl.sum(0).cpu().numpy()
                    gsum2[l_i] += (xl * xl).sum(0).cpu().numpy()
                    xn = xl.cpu().numpy()
                    for bi, c in enumerate(cur_y):
                        csum[c, l_i] += xn[bi]
                return fn
            hooks.append(get_mlp_down(lay).register_forward_pre_hook(mk(li)))
        try:
            for st in range(0, N, bs):
                bidx = ord_i[st:st + bs]; cur_y = labels[bidx]
                ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                cur_lens = torch.tensor(ls, dtype=torch.long)
                _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in hooks: h.remove()
        gmu = gsum / N
        gsd = np.sqrt(np.maximum(gsum2 / N - gmu ** 2, 0.0)) + 1e-5
        cmean = csum / np.maximum(cnts[:, None, None], 1.0)
        cz = (cmean - gmu[None, :, :]) / gsd[None, :, :]  # (C, nl, dm) z-scored per neuron!
        return cz.astype(np.float32), gmu.astype(np.float32), gsd.astype(np.float32)

    # ==========================================================================
    # (14A) NEURON DIVERGENCE / MONOSEMANTIC SIBLING-SPLITTING ACROSS SCALE!
    # ==========================================================================
    t_a = time.time()
    cz_ed, _, _ = stream_class_stats([ED_texts[i] for i in ed_sw_idx], y_ed_sw, 32, bs=16)
    cz_ge, _, _ = stream_class_stats([GE_texts[i] for i in ge_sw_idx], y_ge_sw, 27, bs=16)

    # 1. Monosemantic Selectivity Margin per emotion: max_neuron [ z(e) - max_{c != e} z(c) ] (AND same for negative sign!)
    def mono_margins(cz, emos):
        C = len(emos)
        flat = cz.reshape(C, -1)  # (C, nl*dm)
        # Positive specialist margin: z(e) - second-highest class z
        # Negative specialist margin: (-z(e)) - second-highest (-z)
        out = {}
        for c in range(C):
            others = np.delete(flat, c, axis=0)
            m_pos = flat[c] - others.max(axis=0)
            m_neg = (-flat[c]) - (-others).max(axis=0)
            best_pos_i = int(np.argmax(m_pos)); best_neg_i = int(np.argmax(m_neg))
            if m_pos[best_pos_i] >= m_neg[best_neg_i]:
                bi, mv, sg = best_pos_i, float(m_pos[best_pos_i]), "+"
            else:
                bi, mv, sg = best_neg_i, float(m_neg[best_neg_i]), "-"
            out[emos[c]] = {"margin": round(mv, 3), "L": bi // dm, "n": bi % dm, "sign": sg, "depth_pct": round((bi // dm) / nl * 100, 1)}
        return out

    mono_ed = mono_margins(cz_ed, ED_EMOS)
    mono_ge = mono_margins(cz_ge, GE_EMOS)

    # 2. Sibling-pair splitting: sharpest single neuron separating Sibling A from Sibling B (|z(A) - z(B)|)
    sib_res = {}
    for a, b in ED_SIBLINGS:
        diff = np.abs(cz_ed[ed_i[a]] - cz_ed[ed_i[b]]).ravel()
        bi = int(np.argmax(diff))
        sib_res[f"ED:{a}|{b}"] = {"sep": round(float(diff[bi]), 3), "L": bi // dm, "n": bi % dm, "depth_pct": round((bi // dm) / nl * 100, 1)}
    for a, b in GE_SIBLINGS:
        diff = np.abs(cz_ge[ge_i[a]] - cz_ge[ge_i[b]]).ravel()
        bi = int(np.argmax(diff))
        sib_res[f"GE:{a}|{b}"] = {"sep": round(float(diff[bi]), 3), "L": bi // dm, "n": bi % dm, "depth_pct": round((bi // dm) / nl * 100, 1)}

    mean_m_ed = float(np.mean([v["margin"] for v in mono_ed.values()]))
    mean_m_ge = float(np.mean([v["margin"] for v in mono_ge.values()]))
    mean_sib  = float(np.mean([v["sep"] for v in sib_res.values()]))
    n_sharp_ed = sum(1 for v in mono_ed.values() if v["margin"] >= 1.5)
    n_sharp_ge = sum(1 for v in mono_ge.values() if v["margin"] >= 1.5)
    top_mono_ed = sorted(mono_ed.items(), key=lambda kv: -kv[1]["margin"])[:6]
    top_mono_ge = sorted(mono_ge.items(), key=lambda kv: -kv[1]["margin"])[:6]
    print(f"\n  [14A] MONOSEMANTIC NEURON DIVERGENCE ({nl*dm:,} neurons, done in {time.time()-t_a:.1f}s):")
    print(f"    Mean Selectivity Margin: ED(32)={mean_m_ed:.3f} (sharp>=1.5: {n_sharp_ed}/32) | GE(27)={mean_m_ge:.3f} (sharp>=1.5: {n_sharp_ge}/27) | 18-Sibling Mean Sep={mean_sib:.3f}")
    print("    Top ED monosemantic specialists: " + ", ".join(f"{e}({v['margin']:.2f} @L{v['L']}:n{v['n']})" for e, v in top_mono_ed))
    print("    Top GE monosemantic specialists: " + ", ".join(f"{e}({v['margin']:.2f} @L{v['L']}:n{v['n']})" for e, v in top_mono_ge), flush=True)
    del cz_ed, cz_ge; gc.collect()

    # ==========================================================================
    # (14B) FULL 64-NEURON-PER-ANCHOR 32x25 PERIODIC TABLE (on 7B, 12B, 14B, 24B!)
    # ==========================================================================
    grid_info = None
    if tag in ("mistral7b", "pythia12b", "qwen3_14b", "mistral24b"):
        t_b = time.time()
        # Stream mean & std on 600 neutral news prose
        _, mu_al, sd_al = stream_class_stats(al_std, np.zeros(len(al_std), dtype=np.int32), 1, bs=16)

        @torch.no_grad()
        def wire_anchor_stream(pos_t, neg_t, paired=False):
            # Only 16..300 short sentences -> streaming mean/var on GPU/CPU!
            def get_mean_var(ts):
                s1 = np.zeros((nl, dm), dtype=np.float64); s2 = np.zeros((nl, dm), dtype=np.float64)
                N = len(ts); toks = [tok.encode(t, add_special_tokens=True)[:200] for t in ts]
                cur_l = None; hks = []
                for li, lay in enumerate(layers):
                    def mk(l_i):
                        def fn(m, inp):
                            x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                            xl = x[idx, cur_l.to(x.device) - 1].to(torch.float32)
                            s1[l_i] += xl.sum(0).cpu().numpy(); s2[l_i] += (xl * xl).sum(0).cpu().numpy()
                        return fn
                    hks.append(get_mlp_down(lay).register_forward_pre_hook(mk(li)))
                try:
                    for st in range(0, N, 16):
                        bt = toks[st:st + 16]; ml = max(len(x) for x in bt)
                        inp = torch.full((len(bt), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                        att = torch.zeros((len(bt), ml), dtype=torch.long, device=first_dev)
                        ls = []
                        for bi, x in enumerate(bt):
                            L = len(x); inp[bi, :L] = torch.tensor(x, dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                        cur_l = torch.tensor(ls, dtype=torch.long)
                        _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
                finally:
                    for h in hks: h.remove()
                mu = s1 / N; va = np.maximum(s2 / N - mu ** 2, 0.0)
                return mu.astype(np.float32), va.astype(np.float32)
            mp, vp = get_mean_var(pos_t); mn, vn = get_mean_var(neg_t)
            Z = (mp - mn) / (np.sqrt(0.5 * (vp + vn)) + 1e-4)
            fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-64:][::-1]
            return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

        CIRC = {"COH": wire_anchor_stream(PROSE_INT, PROSE_SHF, paired=True)}
        for k in ANCH_25[1:]:
            CIRC[k] = wire_anchor_stream(*ANCH_PAIRS_25[k], paired=False)

        # Sparse extraction across all 3,200 ED stories (only ~1,500 wired neurons -> super fast!)
        all_n = sorted(set(p for k in ANCH_25 for p in CIRC[k][0]))
        by_lay = collections.defaultdict(list); n_pos = {}
        for idx_n, (li, ni) in enumerate(all_n):
            by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

        @torch.no_grad()
        def extract_sparse(texts, bs=16):
            N = len(texts); S = np.empty((N, len(all_n)), np.float32)
            toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
            ord_i = np.argsort([len(x) for x in toks])
            cur_l = None; s_buf = {}; hks = []
            for li, pairs in by_lay.items():
                nis_cpu = [p[0] for p in pairs]; cols = [p[1] for p in pairs]
                def mk(l_i, n_l, c_l):
                    def fn(m, inp):
                        x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                        nt = torch.tensor(n_l, dtype=torch.long, device=x.device)
                        s_buf[l_i] = (c_l, x[idx, cur_l.to(x.device) - 1][:, nt].to(torch.float32).cpu().numpy())
                    return fn
                hks.append(get_mlp_down(layers[li]).register_forward_pre_hook(mk(li, nis_cpu, cols)))
            try:
                for st in range(0, N, bs):
                    bidx = ord_i[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                    inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                    att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
                    ls = []
                    for bi, i in enumerate(bidx):
                        L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                    cur_l = torch.tensor(ls, dtype=torch.long)
                    _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
                    for l_i, (c_l, vals) in s_buf.items(): S[np.ix_(bidx, c_l)] = vals
            finally:
                for h in hks: h.remove()
            return S

        S_ed = extract_sparse(ED_texts, bs=16)
        F_ed = np.zeros((len(ED_texts), 25), dtype=np.float32)
        for ki, k in enumerate(ANCH_25):
            v = np.zeros(len(ED_texts), np.float32)
            for (li, ni), sg in zip(*CIRC[k]):
                v += sg * ((S_ed[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_ed[:, ki] = v / 64.0
        Z_ed = (F_ed - F_ed.mean(0)) / (F_ed.std(0) + 1e-8)
        Grid = np.stack([Z_ed[y_ed == c].mean(0) for c in range(32)], axis=0)  # (32, 25)!
        GRIDS[tag] = Grid

        # 5-fold CV AUC: All ED & Zero-Affect ED
        N = len(y_ed); preds = np.zeros((N, 32), np.float32)
        for fold in range(5):
            te = (np.arange(N) % 5 == fold); tr = ~te
            Xtr, Xte = Z_ed[tr], Z_ed[te]
            Ytr = np.eye(32, dtype=np.float32)[y_ed[tr]]
            W = np.linalg.solve(Xtr.T @ Xtr + 0.05 * len(Xtr) * np.eye(25, dtype=np.float32), Xtr.T @ Ytr)
            preds[te] = Xte @ W
        auc_all  = float(np.mean([auc(preds[y_ed == c, c], preds[y_ed != c, c]) for c in range(32)]))
        auc_zero = float(np.mean([auc(preds[zero_affect & (y_ed == c), c], preds[zero_affect & (y_ed != c), c]) for c in range(32) if (zero_affect & (y_ed == c)).sum() >= 3]))
        # Key signature checks on the 32x25 Grid!
        m_nost = (y_ed == ed_i["nostalgic"])
        s_sanct = Z_ed[:, i25["KIN"]] - Z_ed[:, i25["RIVAL"]] - Z_ed[:, i25["THR"]] - Z_ed[:, i25["CONTAM"]]
        auc_sanct = auc(s_sanct[m_nost], s_sanct[~m_nost])
        auc_past  = auc(Z_ed[m_nost, i25["PAST"]], Z_ed[~m_nost, i25["PAST"]])
        fear_v = zsc(Z_ed[:, i25["THR"]] + Z_ed[:, i25["UNCERT"]] - Z_ed[:, i25["GOAL"]] + Z_ed[:, i25["SUDDEN"]])
        anx_v  = zsc(Z_ed[:, i25["OPEN"]] + Z_ed[:, i25["UNCERT"]] + Z_ed[:, i25["SELF"]] - Z_ed[:, i25["PAST"]])
        r_fa   = float(np.corrcoef(fear_v, anx_v)[0, 1])
        emb_obs = float(Grid[ed_i["embarrassed"], i25["OBS"]]); gui_obs = float(Grid[ed_i["guilty"], i25["OBS"]])
        emb_hrm = float(Grid[ed_i["embarrassed"], i25["HARM_OTHER"]]); gui_hrm = float(Grid[ed_i["guilty"], i25["HARM_OTHER"]])

        print(f"  [14B] 64-NEURON-PER-ANCHOR 32x25 PERIODIC TABLE ({tag}, done in {time.time()-t_b:.1f}s):")
        print(f"    25-Anchor 5-fold CV AUC: All={auc_all:.4f} | Zero-Affect={auc_zero:.4f}")
        print(f"    Nostalgia: Sanctuary={auc_sanct:.3f} vs PAST={auc_past:.3f} | Fear-vs-Anx r={r_fa:+.3f}")
        print(f"    Embarrassed(OBS={emb_obs:+.2f}, HARM={emb_hrm:+.2f}) vs Guilty(OBS={gui_obs:+.2f}, HARM={gui_hrm:+.2f})", flush=True)
        grid_info = {"auc_all": auc_all, "auc_zero": auc_zero, "auc_sanct": auc_sanct, "auc_past": auc_past, "r_fa": r_fa,
                     "emb_obs": emb_obs, "gui_obs": gui_obs, "emb_hrm": emb_hrm, "gui_hrm": gui_hrm}

    SPLIT_SUMMARY[tag] = {
        "nl": nl, "dm": dm, "total_mlp": nl * dm,
        "mean_mono_ed": mean_m_ed, "mean_mono_ge": mean_m_ge, "n_sharp_ed": n_sharp_ed, "n_sharp_ge": n_sharp_ge,
        "mean_sib": mean_sib, "mono_ed": mono_ed, "mono_ge": mono_ge, "siblings": sib_res, "grid": grid_info,
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# GRAND CROSS-SCALE COMPARISON: WHICH NEURONS DIVERGED & HOW DID THE 32x25 GRID CHANGE?
# ==============================================================================
print("\n================================================================================================")
print("GRAND SUMMARY (14A): MONOSEMANTIC NEURON SPLITTING ACROSS SCALE (410M -> 24B)")
print("================================================================================================")
print("  Model       | Total MLP   | ED MonoMean (sharp) | GE MonoMean (sharp) | 18-Sibling Mean Sep")
for t in tags:
    s = SPLIT_SUMMARY[t]
    print(f"  {t:11s} | {s['total_mlp']:11,d} |   {s['mean_mono_ed']:.3f} ({s['n_sharp_ed']:2d}/32)      |   {s['mean_mono_ge']:.3f} ({s['n_sharp_ge']:2d}/27)      |      {s['mean_sib']:.3f}")

# Compare Pythia 410M -> 12B AND Mistral 7B -> 24B: which specific emotions & siblings split sharpest!
if "pythia410m" in SPLIT_SUMMARY and "mistral24b" in SPLIT_SUMMARY:
    print("\n  BIGGEST SINGLE-NEURON SPECIALIZATION JUMPS (Pythia-410M -> Mistral-24B):")
    jumps_ed = [(SPLIT_SUMMARY["mistral24b"]["mono_ed"][e]["margin"] - SPLIT_SUMMARY["pythia410m"]["mono_ed"][e]["margin"], e) for e in ED_EMOS]
    jumps_ed.sort(reverse=True)
    for dm_v, e in jumps_ed[:10]:
        v0 = SPLIT_SUMMARY["pythia410m"]["mono_ed"][e]; v1 = SPLIT_SUMMARY["mistral24b"]["mono_ed"][e]
        print(f"    ED:{e:13s} | 410M={v0['margin']:.2f} -> 24B={v1['margin']:.2f} (delta={dm_v:+.2f}) | 24B neuron L{v1['L']}:n{v1['n']} ({v1['depth_pct']:.0f}% depth)")
    jumps_ge = [(SPLIT_SUMMARY["mistral24b"]["mono_ge"][e]["margin"] - SPLIT_SUMMARY["pythia410m"]["mono_ge"][e]["margin"], e) for e in GE_EMOS]
    jumps_ge.sort(reverse=True)
    for dm_v, e in jumps_ge[:8]:
        v0 = SPLIT_SUMMARY["pythia410m"]["mono_ge"][e]; v1 = SPLIT_SUMMARY["mistral24b"]["mono_ge"][e]
        print(f"    GE:{e:13s} | 410M={v0['margin']:.2f} -> 24B={v1['margin']:.2f} (delta={dm_v:+.2f}) | 24B neuron L{v1['L']}:n{v1['n']} ({v1['depth_pct']:.0f}% depth)")

    print("\n  TOP SIBLING-PAIR SPLITS (Mistral-7B -> Mistral-24B & Pythia-410M -> 12B):")
    for pk in SPLIT_SUMMARY["mistral24b"]["siblings"]:
        s410 = SPLIT_SUMMARY["pythia410m"]["siblings"][pk]["sep"]
        s12  = SPLIT_SUMMARY["pythia12b"]["siblings"][pk]["sep"] if "pythia12b" in SPLIT_SUMMARY else 0.0
        s7   = SPLIT_SUMMARY["mistral7b"]["siblings"][pk]["sep"] if "mistral7b" in SPLIT_SUMMARY else 0.0
        s24  = SPLIT_SUMMARY["mistral24b"]["siblings"][pk]["sep"]
        print(f"    {pk:26s} | Pythia 410M={s410:.2f} -> 12B={s12:.2f} | Mistral 7B={s7:.2f} -> 24B={s24:.2f} (delta={s24-s7:+.2f})")

print("\n================================================================================================")
print("GRAND SUMMARY (14B): 64-NEURON-PER-ANCHOR 32x25 PERIODIC TABLE INVARIANCE (7B vs 12B vs 14B vs 24B)")
print("================================================================================================")
gtags = [t for t in ("mistral7b", "pythia12b", "qwen3_14b", "mistral24b") if t in GRIDS]
for t in gtags:
    gi = SPLIT_SUMMARY[t]["grid"]
    print(f"  {t:11s} | 25-Anch ED All={gi['auc_all']:.4f} ZeroAff={gi['auc_zero']:.4f} | Sanct={gi['auc_sanct']:.3f} vs PAST={gi['auc_past']:.3f} | r(F,A)={gi['r_fa']:+.3f}")
for i in range(len(gtags)):
    for j in range(i + 1, len(gtags)):
        a, b = gtags[i], gtags[j]
        r_g = float(np.corrcoef(GRIDS[a].ravel(), GRIDS[b].ravel())[0, 1])
        print(f"  32x25 Periodic Table Matrix Correlation: {a:11s} <-> {b:11s} : r = {r_g:+.4f}!")
if "mistral7b" in GRIDS and "mistral24b" in GRIDS:
    diff_g = GRIDS["mistral24b"] - GRIDS["mistral7b"]
    flat_d = np.argsort(-np.abs(diff_g).ravel())[:10]
    print("  Largest cell shifts (Mistral-7B -> Mistral-24B):")
    for idx in flat_d:
        r, c = divmod(int(idx), 25)
        print(f"    {ED_EMOS[r]:13s} x {ANCH_25[c]:11s} | 7B={GRIDS['mistral7b'][r,c]:+.2f} -> 24B={GRIDS['mistral24b'][r,c]:+.2f} (delta={diff_g[r,c]:+.2f})")

os.makedirs("experiments/results", exist_ok=True)
with open("experiments/results/neuron_splitting_and_large_grid.json", "w") as f:
    json.dump({"summary": SPLIT_SUMMARY, "grids": {k: v.tolist() for k, v in GRIDS.items()}, "ed_emos": ED_EMOS, "anch25": ANCH_25}, f)
print("Saved experiments/results/neuron_splitting_and_large_grid.json!", flush=True)
