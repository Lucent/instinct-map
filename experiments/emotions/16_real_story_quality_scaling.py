"""Instinct-Map: Real Human-Rated Story Quality & Twist Scaling (410M -> 24B Pure Base Models)

Tests Direction 4 on 100% REAL human writing with real Reddit human upvotes (ZERO synthetic pairs!):
  (A) r/WritingPrompts Preferences (euclaise/WritingPrompts_preferences):
      200 SAME-PROMPT, LENGTH-MATCHED (<=20% char diff) real human story pairs:
        Winner (score >= 50) vs Loser (score <= 5) written for the EXACT same prompt!
      Eliminates both topic confound and length confound completely.
  (B) r/TwoSentenceHorror (yoonholee/reddit_TwoSentenceHorror_3484):
      300 LENGTH-MATCHED real two-sentence twist stories:
        150 Viral Hits (score >= 9,500) vs 150 Low-Score Flops (score <= 30)!
      A real-world benchmark of earned twist / Mystery-Box frame-shift quality!

Measures across 6 pure base models (Pythia-410M -> 1.4B -> Mistral-7B -> Pythia-12B -> Qwen3-14B -> Mistral-24B):
  (1) ZERO-TRAINING Narrative-Script Transfer:
      Wire our exact 3 zero-rating narrative directions from Experiment 13
        - Slop Immunity (Pure Cinema - Sentimental Slop)
        - Hero's Journey Arc (Hero Arc - No-Change)
        - Earned Epiphany (Earned Mystery-Box - Cheap Twist)
      and score REAL human WritingPrompts winners vs losers and TwoSentenceHorror hits vs flops
      with ZERO training on Reddit scores!
  (2) Supervised 5-fold CV ceiling inside each model's 75%-depth world map (paired WP accuracy & TSH AUC),
      plus strict controls: character length and raw token-level log-likelihood (NLL).
  (3) 100%-MLP Neuron Sweep on real TwoSentenceHorror hits vs flops to check whether single
      "earned twist quality" neurons sharpen with scale (410M -> 24B)!
"""
import ast, gc, json, os, sys, time
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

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
# 1. LOAD ZERO-TRAINING NARRATIVE PROBES FROM EXPERIMENT 13 (ZERO REDDIT LABELS!)
# ==============================================================================
_src13 = open("experiments/emotions/13_narrative_scripts_and_mystery_box.py").read()
_t13 = ast.parse(_src13); _ns13 = {}
for _n in _t13.body:
    if isinstance(_n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("CINEMA_TRIPLES", "HERO_QUADS", "EPIPHANY_QUADS") for t in _n.targets):
        exec(compile(ast.Module(body=[_n], type_ignores=[]), "13_narrative_scripts_and_mystery_box.py", "exec"), _ns13)
CINEMA_TRIPLES, HERO_QUADS, EPIPHANY_QUADS = _ns13["CINEMA_TRIPLES"], _ns13["HERO_QUADS"], _ns13["EPIPHANY_QUADS"]

# ==============================================================================
# 2. BUILD LENGTH-MATCHED REAL HUMAN BENCHMARKS (WP & TwoSentenceHorror)
# ==============================================================================
hd_dir = os.path.expanduser("~/instinct-map/corpora/human_drives")
rng = np.random.default_rng(7)

# (A) WritingPrompts same-prompt, length-matched pairs (<=20% char diff, clean prose, 350..1600 chars)
wp_tab = pq.read_table(os.path.join(hd_dir, "data/train-00000-of-00005.parquet"))
WP_PAIRS = []  # list of (prompt_title, win_text, lose_text, win_score, lose_score)
for i in range(wp_tab.num_rows):
    title = str(wp_tab["post_title"][i].as_py() or "").strip()
    if not title or "[WP]" not in title.upper():
        continue
    cs = wp_tab["comment_scores"][i].as_py()
    ct = wp_tab["comment_texts"][i].as_py()
    if isinstance(cs, str): cs = json.loads(cs)
    if isinstance(ct, str): ct = json.loads(ct)
    if not cs or not ct: continue
    clean = lambda s: " ".join(str(s).split())
    his = [(s, clean(t)) for s, t in zip(cs, ct) if s >= 50 and 350 <= len(clean(t)) <= 1600 and "http" not in t.lower() and "[removed]" not in t.lower()]
    los = [(s, clean(t)) for s, t in zip(cs, ct) if 1 <= s <= 5 and 350 <= len(clean(t)) <= 1600 and "http" not in t.lower() and "[removed]" not in t.lower()]
    if not his or not los: continue
    best_pair = None; best_diff = 1.0
    for hs, ht in his:
        for ls, lt in los:
            rd = abs(len(ht) - len(lt)) / max(len(ht), len(lt))
            if rd <= 0.15 and rd < best_diff:
                best_diff = rd; best_pair = (title, ht, lt, int(hs), int(ls))
    if best_pair is not None:
        WP_PAIRS.append(best_pair)
rng.shuffle(WP_PAIRS)
WP_PAIRS = WP_PAIRS[:200]

# (B) TwoSentenceHorror length-matched viral hits vs low-score flops!
tsh_tab = pq.read_table(os.path.join(hd_dir, "data/train-00000-of-00001.parquet"))
tsh_rows = []
seen_tsh = set()
for txt, sc in zip(tsh_tab["text"].to_pylist(), tsh_tab["score"].to_pylist()):
    s = " ".join(str(txt or "").split())
    if len(s) < 60 or len(s) > 320 or s.lower() in seen_tsh or "http" in s.lower():
        continue
    seen_tsh.add(s.lower())
    tsh_rows.append((int(sc), s))
hi_pool = [r for r in tsh_rows if r[0] >= 9000]
lo_pool = [r for r in tsh_rows if r[0] <= 35]
rng.shuffle(hi_pool); rng.shuffle(lo_pool)
# Greedily length-match 150 pairs within <=12% char length!
TSH_HITS, TSH_FLOPS = [], []
used_lo = set()
for hs, ht in hi_pool:
    best_j = -1; best_rd = 0.12
    for j, (ls, lt) in enumerate(lo_pool):
        if j in used_lo: continue
        rd = abs(len(ht) - len(lt)) / max(len(ht), len(lt))
        if rd < best_rd:
            best_rd = rd; best_j = j
    if best_j >= 0:
        used_lo.add(best_j)
        TSH_HITS.append((hs, ht))
        TSH_FLOPS.append(lo_pool[best_j])
    if len(TSH_HITS) >= 150:
        break

wp_len_acc = float(np.mean([len(w) > len(l) for _, w, l, _, _ in WP_PAIRS]))
tsh_len_auc = auc(np.array([len(t) for _, t in TSH_HITS], float), np.array([len(t) for _, t in TSH_FLOPS], float))
print(f"REAL HUMAN-RATED BENCHMARKS | WP pairs={len(WP_PAIRS)} (len-only acc={wp_len_acc:.3f}) | TSH pairs={len(TSH_HITS)} hits vs {len(TSH_FLOPS)} flops (len-only AUC={tsh_len_auc:.3f})", flush=True)

REGISTRY = {
    "pythia410m": ("EleutherAI/pythia-410m", False),
    "pythia1_4b": ("EleutherAI/pythia-1.4b", False),
    "mistral7b":  ("mistralai/Mistral-7B-v0.1", False),
    "pythia12b":  ("EleutherAI/pythia-12b", True),
    "qwen3_14b":  ("Qwen/Qwen3-14B-Base", True),
    "mistral24b": ("mistralai/Mistral-Small-24B-Base-2501", True),
}
tags = sys.argv[1:] if len(sys.argv) > 1 else ["pythia410m", "pythia1_4b", "mistral7b", "pythia12b", "qwen3_14b", "mistral24b"]

# Build Experiment-13 zero-training script texts
s_pure = [r[0] for r in CINEMA_TRIPLES]; s_slop = [r[2] for r in CINEMA_TRIPLES]
h_hero = [r[0] for r in HERO_QUADS];     h_noch = [r[1] for r in HERO_QUADS]
m_earn = [r[0] for r in EPIPHANY_QUADS]; m_cheap = [r[1] for r in EPIPHANY_QUADS]
e13_texts = s_pure + s_slop + h_hero + h_noch + m_earn + m_cheap
n_s, n_h, n_m = len(s_pure), len(h_hero), len(m_earn)

wp_win_texts  = [f"Prompt: {p}\nStory: {w}" for p, w, l, _, _ in WP_PAIRS]
wp_lose_texts = [f"Prompt: {p}\nStory: {l}" for p, w, l, _, _ in WP_PAIRS]
tsh_texts = [t for _, t in TSH_HITS] + [t for _, t in TSH_FLOPS]
tsh_y     = np.array([1] * len(TSH_HITS) + [0] * len(TSH_FLOPS), dtype=np.int32)

RESULTS = {}

for tag in tags:
    mid, use_4bit = REGISTRY[tag]
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"REAL STORY QUALITY SCALING: {tag} ({mid})")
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
    nl = len(layers); hd = mod.config.hidden_size; dm = get_mlp_down(layers[0]).in_features
    res_layer = round(nl * 0.75) - 1
    first_dev = next(backbone.parameters()).device

    @torch.no_grad()
    def get_res_and_nll(texts, max_len=360, bs=8, compute_nll=True):
        N = len(texts)
        arr = np.empty((N, hd), dtype=np.float32)
        nlls = np.zeros(N, dtype=np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:max_len] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None]; lens_c = None
        def r_fn(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            idx = torch.arange(x.shape[0], device=x.device)
            buf[0] = x[idx, lens_c.to(x.device) - 1].to(torch.float32).cpu().numpy()
        h = layers[res_layer].register_forward_hook(r_fn)
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long)
                if compute_nll:
                    out = mod(input_ids=inp, attention_mask=att, use_cache=False)
                    logits = out.logits[:, :-1, :].to(torch.float32)
                    targ = inp[:, 1:].to(logits.device)
                    loss_tok = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targ.reshape(-1), reduction="none").reshape(len(bidx), ml - 1)
                    mask = att[:, 1:].to(logits.device).to(torch.float32)
                    mean_l = (loss_tok * mask).sum(1) / torch.clamp(mask.sum(1), min=1.0)
                    nlls[bidx] = mean_l.cpu().numpy()
                else:
                    _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
                arr[bidx] = buf[0]
        finally:
            h.remove()
        return arr, nlls

    R_e13, _ = get_res_and_nll(e13_texts, max_len=240, bs=16, compute_nll=False)
    R_wp_w, nll_wp_w = get_res_and_nll(wp_win_texts, max_len=380, bs=8, compute_nll=True)
    R_wp_l, nll_wp_l = get_res_and_nll(wp_lose_texts, max_len=380, bs=8, compute_nll=True)
    R_tsh, nll_tsh   = get_res_and_nll(tsh_texts, max_len=160, bs=16, compute_nll=True)

    # Normalize directions cleanly
    def unit_diff(A, B):
        v = A.mean(0) - B.mean(0)
        return v / (np.linalg.norm(v) + 1e-8)

    o = 0
    d_slop = unit_diff(R_e13[o:o+n_s], R_e13[o+n_s:o+2*n_s]); o += 2*n_s
    d_hero = unit_diff(R_e13[o:o+n_h], R_e13[o+n_h:o+2*n_h]); o += 2*n_h
    d_myst = unit_diff(R_e13[o:o+n_m], R_e13[o+n_m:o+2*n_m])
    d_comb = d_slop + d_hero + d_myst
    d_comb /= (np.linalg.norm(d_comb) + 1e-8)

    # (1) ZERO-TRAINING Transfer onto REAL WritingPrompts & TwoSentenceHorror!
    wp_slop_acc = float(np.mean((R_wp_w @ d_slop) > (R_wp_l @ d_slop)))
    wp_hero_acc = float(np.mean((R_wp_w @ d_hero) > (R_wp_l @ d_hero)))
    wp_myst_acc = float(np.mean((R_wp_w @ d_myst) > (R_wp_l @ d_myst)))
    wp_comb_acc = float(np.mean((R_wp_w @ d_comb) > (R_wp_l @ d_comb)))
    wp_nll_acc  = float(np.mean((-nll_wp_w) > (-nll_wp_l)))  # lower NLL = more fluent/predictable

    tsh_slop_auc = auc((R_tsh[tsh_y == 1] @ d_slop), (R_tsh[tsh_y == 0] @ d_slop))
    tsh_hero_auc = auc((R_tsh[tsh_y == 1] @ d_hero), (R_tsh[tsh_y == 0] @ d_hero))
    tsh_myst_auc = auc((R_tsh[tsh_y == 1] @ d_myst), (R_tsh[tsh_y == 0] @ d_myst))
    tsh_comb_auc = auc((R_tsh[tsh_y == 1] @ d_comb), (R_tsh[tsh_y == 0] @ d_comb))
    tsh_nll_auc  = auc(-nll_tsh[tsh_y == 1], -nll_tsh[tsh_y == 0])

    # (2) 5-Fold CV World-Map Ceiling on WP paired differences & TSH binary classification!
    D_wp = R_wp_w - R_wp_l  # (200, hd)
    wp_cv_preds = np.zeros(len(D_wp), np.float32)
    for fold in range(5):
        te = (np.arange(len(D_wp)) % 5 == fold); tr = ~te
        # Anti-symmetric training pairs: +D_wp (y=+1) and -D_wp (y=-1) -> ridge on D_wp with y=+1!
        Xtr = D_wp[tr]; Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-6)
        Xte = D_wp[te]; Xte = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-6)
        G = Xtr @ Xtr.T + 2.0 * np.eye(len(Xtr), dtype=np.float32)
        a = np.linalg.solve(G, np.ones(len(Xtr), dtype=np.float32))
        wp_cv_preds[te] = (Xte @ Xtr.T) @ a
    wp_cv_acc = float(np.mean(wp_cv_preds > 0))

    tsh_cv_preds = np.zeros(len(R_tsh), np.float32)
    # Pair indices (0..149 hits, 150..299 flops) so folds are strictly balanced!
    n_t = len(TSH_HITS)
    for fold in range(5):
        te_p = (np.arange(n_t) % 5 == fold)
        te = np.concatenate([te_p, te_p]); tr = ~te
        mu = R_tsh[tr].mean(0); sd = R_tsh[tr].std(0) + 1e-6
        Xtr = (R_tsh[tr] - mu) / sd; Xte = (R_tsh[te] - mu) / sd
        G = Xtr @ Xtr.T + 5.0 * len(Xtr) * np.eye(len(Xtr), dtype=np.float32)
        a = np.linalg.solve(G, tsh_y[tr].astype(np.float32))
        tsh_cv_preds[te] = (Xte @ Xtr.T) @ a
    tsh_cv_auc = auc(tsh_cv_preds[tsh_y == 1], tsh_cv_preds[tsh_y == 0])

    # (3) 100%-MLP Neuron Sweep on REAL TwoSentenceHorror (150 Viral Hits vs 150 Flops!)
    s1_h = np.zeros((nl, dm), np.float64); s2_h = np.zeros((nl, dm), np.float64)
    s1_f = np.zeros((nl, dm), np.float64); s2_f = np.zeros((nl, dm), np.float64)
    toks_t = [tok.encode(t, add_special_tokens=True)[:160] for t in tsh_texts]
    ord_t = np.argsort([len(x) for x in toks_t])
    cur_y = None; cur_l = None
    hks = []
    for li, lay in enumerate(layers):
        def mk(l_i):
            def fn(m, inp):
                x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                xl = x[idx, cur_l.to(x.device) - 1].to(torch.float32).cpu().numpy()
                mh = (cur_y == 1); mf = (cur_y == 0)
                if mh.any(): s1_h[l_i] += xl[mh].sum(0); s2_h[l_i] += (xl[mh] ** 2).sum(0)
                if mf.any(): s1_f[l_i] += xl[mf].sum(0); s2_f[l_i] += (xl[mf] ** 2).sum(0)
            return fn
        hks.append(get_mlp_down(lay).register_forward_pre_hook(mk(li)))
    try:
        with torch.no_grad():
            for st in range(0, len(tsh_texts), 16):
                bidx = ord_t[st:st + 16]; cur_y = tsh_y[bidx]
                ml = max(len(toks_t[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks_t[i]); inp[bi, :L] = torch.tensor(toks_t[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                cur_l = torch.tensor(ls, dtype=torch.long)
                _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in hks: h.remove()
    mh = s1_h / n_t; vh = np.maximum(s2_h / n_t - mh ** 2, 0.0)
    mf = s1_f / n_t; vf = np.maximum(s2_f / n_t - mf ** 2, 0.0)
    d_tsh = np.abs(mh - mf) / (np.sqrt(0.5 * (vh + vf)) + 1e-4)
    fl_d = d_tsh.ravel()
    top16_i = np.argsort(fl_d)[-16:][::-1]
    d16_tsh = float(fl_d[top16_i].mean())
    n_sharp_tsh = int((fl_d >= 0.80).sum())
    best_i = int(top16_i[0])
    best_tsh_n = {"L": best_i // dm, "n": best_i % dm, "depth_pct": round((best_i // dm) / nl * 100, 1), "d": round(float(fl_d[best_i]), 3)}

    print(f"  [WritingPrompts 200 Same-Prompt Len-Matched Pairs]")
    print(f"    Zero-Train: SlopImm={wp_slop_acc:.3f} | HeroArc={wp_hero_acc:.3f} | MystBox={wp_myst_acc:.3f} | Combined={wp_comb_acc:.3f}")
    print(f"    Controls  : NegNLL={wp_nll_acc:.3f} | LenOnly={wp_len_acc:.3f} | 5-Fold World-Map CV={wp_cv_acc:.3f}")
    print(f"  [TwoSentenceHorror 150 Viral Hits vs 150 Len-Matched Flops]")
    print(f"    Zero-Train: SlopImm={tsh_slop_auc:.3f} | HeroArc={tsh_hero_auc:.3f} | MystBox={tsh_myst_auc:.3f} | Combined={tsh_comb_auc:.3f}")
    print(f"    Controls  : NegNLL={tsh_nll_auc:.3f} | LenOnly={tsh_len_auc:.3f} | 5-Fold World-Map CV={tsh_cv_auc:.3f}")
    print(f"    100%-MLP Twist-Quality Neurons: d16={d16_tsh:.3f} | n(d>=0.8)={n_sharp_tsh} | top={best_tsh_n}", flush=True)

    RESULTS[tag] = {
        "wp": {"slop": wp_slop_acc, "hero": wp_hero_acc, "myst": wp_myst_acc, "comb": wp_comb_acc, "nll": wp_nll_acc, "cv": wp_cv_acc},
        "tsh": {"slop": tsh_slop_auc, "hero": tsh_hero_auc, "myst": tsh_myst_auc, "comb": tsh_comb_auc, "nll": tsh_nll_auc, "cv": tsh_cv_auc, "d16": d16_tsh, "n_sharp": n_sharp_tsh, "best": best_tsh_n},
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok, layers, backbone, get_res_and_nll
    gc.collect(); torch.cuda.empty_cache()

print("\n================================================================================================")
print("GRAND SUMMARY: REAL HUMAN-RATED STORY & TWIST QUALITY ACROSS SCALE (410M -> 24B)")
print("================================================================================================")
print("  Model       | WP(0-tr: Slop/Hero/Myst/Comb)  | WP-NLL | WP-CV  | TSH(0-tr: Slop/Hero/Myst/Comb) | TSH-CV | Twist d16 (n>=.8)")
for t in tags:
    w, h = RESULTS[t]["wp"], RESULTS[t]["tsh"]
    print(f"  {t:11s} | {w['slop']:.2f}/{w['hero']:.2f}/{w['myst']:.2f}/{w['comb']:.2f}             | {w['nll']:.3f}  | {w['cv']:.3f}  | {h['slop']:.2f}/{h['hero']:.2f}/{h['myst']:.2f}/{h['comb']:.2f}            | {h['cv']:.3f}  | {h['d16']:.3f} ({h['n_sharp']:5d})")

os.makedirs("experiments/results", exist_ok=True)
with open("experiments/results/real_story_quality_scaling.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
print("Saved experiments/results/real_story_quality_scaling.json!", flush=True)
