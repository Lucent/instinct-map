"""Instinct-Map Entry 2:
  (2A) Refining the Conserved Periodic Table (15 -> 21 zero-emotion-label 64-bit anchors = 168 bytes)
       by adding the exact 6 concrete biological axes Entry 1 revealed were missing:
       CARE, TRUST, RIVAL, SUDDEN, UNCERT, EFFORT — ZERO emotion words!
  (2B) Hierarchical Layer-3 Meta-Emotions built STRICTLY on top of Layer-2 emotion circuits
       (including humor-hash's Layer-2 HUMOR circuit & ANXIETY circuit!), tested on:
       - Real EmpatheticDialogues (3,200 stories x 32 emotions)
       - Real GoEmotions (1,397 Reddit comments x 28 emotions)
       - Real dair-ai/emotion (2,000 unseen human tweets x 6 core emotions!)
       - 8 Unseen Layer-3 Meta-Emotions (Schadenfreude, Cringe, Moral Outrage, Bittersweet,
         Relief, Nostalgia, Loopback Anxiety, Dark Humor — 80 concrete scenarios!)

Pre-registered fixed marks BEFORE running:
  (a) Expanding 15 -> 21 conserved concrete anchors (168 bytes, zero emotion labels) lifts 32-emotion
      Basis Sufficiency to >= 80% of the full 4,096-D ceiling in BOTH Mistral-7B-v0.1 and OLMo-2-7B,
      closing the gap on Entry 1's weakest 6 emotions (jealous, caring, surprised, trusting, anxious, proud).
  (b) Pure zero-training Layer-3 (+/-1 unions strictly over Layer-2 emotion outputs) beat chance cleanly
      on real EmpatheticDialogues & GoEmotions meta-emotions (mean 1-vs-rest AUC >= 0.72) AND classify
      the 8 unseen Layer-3 meta-emotions at mean 1-vs-rest AUC >= 0.80 (top-1 >= 50%, chance 12.5%)
      in BOTH unrelated base models, collapsing to chance on `naive`.
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# Import ONLY the pure data dict? Better: load ANCHOR_PAIRS safely by reading entry1_periodic_table?
# Rule: never import runnable scripts! So let's keep a clean standalone module anchors_lib.py or inline the 6 new anchors
# and load the first 15 cleanly via ast/exec? No — cleaner to create anchors_lib.py with ALL 21 concrete anchors so
# Entry 2 AND Entry 3 both import anchors_lib.py with zero side effects!
from anchors_lib import ANCHOR_PAIRS_21, ANCH_15, ANCH_21, LAYER3_SCENARIOS

# Load REAL human corpora
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
GE_all = json.load(open("corpora/go_emotions.json"))
E6_all = json.load(open("corpora/emotion6.json"))

rng = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all: ed_by_e[r["emotion"]].append(r)
ED_EMOS = sorted(ed_by_e.keys())
ED_items = []
for e in ED_EMOS:
    pool = ed_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    ED_items.extend((te_p + tr_p)[:100])
y_ed = np.array([ED_EMOS.index(r["emotion"]) for r in ED_items])

ge_by_e = collections.defaultdict(list)
for r in GE_all: ge_by_e[r["emotion"]].append(r)
GE_EMOS = sorted(ge_by_e.keys())
GE_items = []
for e in GE_EMOS:
    pool = ge_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    GE_items.extend((te_p + tr_p)[:50])
y_ge = np.array([GE_EMOS.index(r["emotion"]) for r in GE_items])

E6_EMOS = sorted(set(r["emotion"] for r in E6_all))
E6_items = E6_all
y_e6 = np.array([E6_EMOS.index(r["emotion"]) for r in E6_items])

L3_EMOS = sorted(LAYER3_SCENARIOS.keys())
L3_texts = [t for e in L3_EMOS for t in LAYER3_SCENARIOS[e]]
y_l3 = np.array([L3_EMOS.index(e) for e in L3_EMOS for _ in LAYER3_SCENARIOS[e]])

AL = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

print(f"Loaded Corpora: ED={len(ED_items)} (32), GE={len(GE_items)} (28), E6={len(E6_items)} (6), L3_meta={len(L3_texts)} ({len(L3_EMOS)})", flush=True)

MODELS = [
    ("mistral7b_v01", "mistralai/Mistral-7B-v0.1"),
    ("olmo2_base",    "allenai/OLMo-2-1124-7B"),
    ("naive",         "NAIVE:Qwen/Qwen3-8B-Base"),
]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]

# Layer-2 Primary Emotion Circuits (10 pure +/-1 boolean unions over Layer-1 anchors, ZERO emotion training!)
LAYER2_FORMULAS = {
    "L2_FEAR":     [(+1,"THR"), (+1,"UNCERT"), (-1,"GOAL"), (+1,"SUDDEN")],
    "L2_ANGER":    [(+1,"AGENT"), (-1,"FAIR"), (-1,"GOAL"), (+1,"THR")],
    "L2_DISGUST":  [(+1,"CONTAM"), (-1,"FAIR"), (+1,"DEF")],
    "L2_SADNESS":  [(-1,"GOAL"), (-1,"OPEN"), (+1,"PAST"), (-1,"EFFORT")],
    "L2_JOY":      [(+1,"GOAL"), (-1,"THR"), (-1,"CONTAM"), (+1,"FAIR")],
    "L2_SHAME":    [(+1,"DEF"), (+1,"OBS"), (+1,"SELF"), (+1,"SELF_CAUSE")],
    "L2_WARMTH":   [(+1,"KIN"), (+1,"CARE"), (+1,"TRUST")],
    "L2_SURPRISE": [(+1,"SUDDEN"), (+1,"BRK")],
    "L2_HUMOR":    [(+1,"COH"), (+1,"BRK"), (+1,"DEF"), (-1,"THR")],
    "L2_ANXIETY":  [(+1,"OPEN"), (+1,"UNCERT"), (+1,"SELF"), (-1,"PAST")],
}
L2_NAMES = list(LAYER2_FORMULAS.keys())

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"INSTINCT-MAP ENTRY 2: 21 CONSERVED ANCHORS (168 B) + LAYER-3 META-EMOTIONS ON {tag}")
    print(f"================================================================================================", flush=True)
    if mid.startswith("NAIVE:"):
        base_id = mid.split(":", 1)[1]
        tok = AutoTokenizer.from_pretrained(base_id)
        cfg = AutoConfig.from_pretrained(base_id)
        torch.manual_seed(0)
        mod = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).cuda().eval()
    else:
        tok = AutoTokenizer.from_pretrained(mid)
        mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features
    res_layer = round(nl * 0.75) - 1

    @torch.no_grad()
    def get_mlp(texts, bs=32):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None] * nl; lens_c = None; hooks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    buf[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(mk(li)))
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long, device="cuda")
                _ = mod(input_ids=inp, attention_mask=att, use_cache=False)
                for li in range(nl): arr[bidx, li] = buf[li]
        finally:
            for h in hooks: h.remove()
        return arr

    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 32)
    mu_al = A_std.astype(np.float32).mean(0); sd_al = A_std.astype(np.float32).std(0) + 1e-4

    def wire_anchor(pos_t, neg_t, paired=False):
        Ap, An = get_mlp(pos_t, 32), get_mlp(neg_t, 32)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            if paired:
                d = p - n; Z[li] = (d.mean(0) / (d.std(0) + 1e-6)).cpu().numpy()
            else:
                Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-64:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx], float(np.max(np.abs(fl)))

    CIRC = {"COH": wire_anchor(PROSE_INTACT, PROSE_SHUF, paired=True)}
    for k, (pt, nt) in ANCHOR_PAIRS_21.items():
        CIRC[k] = wire_anchor(pt, nt, paired=False)
    print(f"  Wired 21 conserved 64-bit anchors (168 B!) in {time.time()-t0:.1f}s: " +
          " ".join(f"{k}:{CIRC[k][2]:.1f}" for k in ANCH_21[15:]), flush=True)

    rng_c = np.random.default_rng(7)
    RAND_CIRC = [([(int(rng_c.integers(0, nl)), int(rng_c.integers(0, dm))) for _ in range(64)],
                  [float(rng_c.choice([-1, 1])) for _ in range(64)]) for _ in range(21)]

    all_neurons = sorted(set(p for k in ANCH_21 for p in CIRC[k][0]) | set(p for rc_i in RAND_CIRC for p in rc_i[0]))
    by_lay = collections.defaultdict(list); n_pos = {}
    for idx_n, (li, ni) in enumerate(all_neurons):
        by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

    @torch.no_grad()
    def extract_sparse_and_res(texts, bs=32, need_res=False):
        N = len(texts)
        S_arr = np.empty((N, len(all_neurons)), dtype=np.float32)
        R_arr = np.empty((N, mod.config.hidden_size), dtype=np.float16) if need_res else None
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        lens_c = None; hooks = []; s_buf = {}; r_buf = [None]
        for li, pairs in by_lay.items():
            nis = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cuda")
            cols = [p[1] for p in pairs]
            def mk(l_i, n_t, c_l):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    s_buf[l_i] = (c_l, x[idx, lens_c - 1][:, n_t].float().cpu().numpy())
                return fn
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(li, nis, cols)))
        if need_res:
            def r_fn(m, inp, out):
                x = out[0] if isinstance(out, tuple) else out
                idx = torch.arange(x.shape[0], device=x.device)
                r_buf[0] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
            hooks.append(layers[res_layer].register_forward_hook(r_fn))
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long, device="cuda")
                _ = mod(input_ids=inp, attention_mask=att, use_cache=False)
                for c_l, vals in s_buf.values(): S_arr[np.ix_(bidx, c_l)] = vals
                if need_res: R_arr[bidx] = r_buf[0]
        finally:
            for h in hooks: h.remove()
        return (S_arr, R_arr) if need_res else S_arr

    t1 = time.time()
    S_ed, R_ed = extract_sparse_and_res([r["text"] for r in ED_items], 32, need_res=True)
    S_ge, R_ge = extract_sparse_and_res([r["text"] for r in GE_items], 32, need_res=True)
    S_e6       = extract_sparse_and_res([r["text"] for r in E6_items], 32, need_res=False)
    S_l3       = extract_sparse_and_res(L3_texts, 32, need_res=False)
    print(f"  Extracted ED(3200)+GE(1397)+E6(2000)+L3(80) in {time.time()-t1:.1f}s!", flush=True)

    def eval_21(S_arr):
        F_bio = np.zeros((len(S_arr), 21), np.float32)
        for j, k in enumerate(ANCH_21):
            ns, sg, _ = CIRC[k]
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_bio[:, j] = zsc(v)
        F_rnd = np.zeros((len(S_arr), 21), np.float32)
        for j, (ns, sg) in enumerate(RAND_CIRC):
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_rnd[:, j] = zsc(v)
        return F_bio, F_rnd

    F_ed, Fr_ed = eval_21(S_ed)
    F_ge, Fr_ge = eval_21(S_ge)
    F_e6, Fr_e6 = eval_21(S_e6)
    F_l3, _     = eval_21(S_l3)
    np.savez(f"results/anchors21_{tag}.npz", F_ed=F_ed, y_ed=y_ed, F_ge=F_ge, y_ge=y_ge, F_e6=F_e6, y_e6=y_e6,
             F_l3=F_l3, y_l3=y_l3, ANCH=ANCH_21, ED_EMOS=ED_EMOS, GE_EMOS=GE_EMOS, E6_EMOS=E6_EMOS, L3_EMOS=L3_EMOS)

    # Compute Layer-2 Primary Emotion Vector (10 scalars — ZERO emotion labels used!)
    idx21 = {k: j for j, k in enumerate(ANCH_21)}
    def compute_L2(F):
        L2 = np.zeros((len(F), len(L2_NAMES)), np.float32)
        for j, nm in enumerate(L2_NAMES):
            v = np.zeros(len(F), np.float32)
            for s, k in LAYER2_FORMULAS[nm]: v += s * F[:, idx21[k]]
            L2[:, j] = zsc(v)
        return L2

    L2_ed = compute_L2(F_ed); L2_ge = compute_L2(F_ge); L2_e6 = compute_L2(F_e6); L2_l3 = compute_L2(F_l3)
    l2i = {k: j for j, k in enumerate(L2_NAMES)}
    def score_L2(L2_mat, terms):
        v = np.zeros(len(L2_mat), np.float32)
        for s, k in terms: v += s * L2_mat[:, l2i[k]]
        return v

    # ==========================================================================
    # PART 2A: 15 vs 21 CONSERVED ANCHORS BASIS SUFFICIENCY (ED 32 + GE 28!)
    # ==========================================================================
    def eval_mc_cv(X, y, n_cls, seed=0, lam=0.05):
        folds = np.random.default_rng(seed).permutation(len(X)) % 5
        preds = np.zeros((len(X), n_cls), np.float32)
        for f in range(5):
            tr, te = folds != f, folds == f
            Xtr, Xte = X[tr], X[te]
            mu = Xtr.mean(0); Xtrc, Xtec = Xtr - mu, Xte - mu
            Y_oh = np.eye(n_cls, dtype=np.float32)[y[tr]]
            if Xtrc.shape[1] <= 64:
                C = Xtrc.T @ Xtrc + lam * len(Xtrc) * np.eye(Xtrc.shape[1])
                W = np.linalg.solve(C, Xtrc.T @ (Y_oh - Y_oh.mean(0)))
                preds[te] = Xtec @ W
            else:
                K = Xtrc @ Xtrc.T; a = lam * np.trace(K) / len(K)
                A = np.linalg.solve(K + a * np.eye(len(K)), Y_oh - Y_oh.mean(0))
                preds[te] = (Xtec @ Xtrc.T) @ A
        aucs_c = [auc(preds[y == ci, ci], preds[y != ci, ci]) for ci in range(n_cls)]
        top1 = float(np.mean(np.argmax(preds, 1) == y))
        top5 = float(np.mean([y[i] in np.argsort(preds[i])[-5:] for i in range(len(y))]))
        return float(np.mean(aucs_c)), top1, top5, aucs_c

    a15, t1_15, t5_15, p15 = eval_mc_cv(F_ed[:, :15], y_ed, len(ED_EMOS), lam=0.05)
    a21, t1_21, t5_21, p21 = eval_mc_cv(F_ed,         y_ed, len(ED_EMOS), lam=0.05)
    al2, t1_l2, t5_l2, _   = eval_mc_cv(L2_ed,        y_ed, len(ED_EMOS), lam=0.05)
    ar2, t1_r2, t5_r2, _   = eval_mc_cv(Fr_ed,        y_ed, len(ED_EMOS), lam=0.05)
    af,  t1_f,  t5_f,  pf  = eval_mc_cv(R_ed.astype(np.float32), y_ed, len(ED_EMOS), lam=2.0)

    print(f"\n  [2A] BASIS SUFFICIENCY UPGRADE (EmpatheticDialogues, ALL 32 Real Emotions, 5-fold CV):")
    print(f"    15 Original Anchors (120 B)  : AUC={a15:.3f} | Top-1={100*t1_15:4.1f}% | Top-5={100*t5_15:4.1f}%  ({100*(a15-0.5)/(af-0.5):.1f}% of 4096-D)")
    print(f"    21 Conserved Anchors (168 B) : AUC={a21:.3f} | Top-1={100*t1_21:4.1f}% | Top-5={100*t5_21:4.1f}%  ({100*(a21-0.5)/(af-0.5):.1f}% of 4096-D!)")
    print(f"    10 Zero-Train Layer-2 (10 D) : AUC={al2:.3f} | Top-1={100*t1_l2:4.1f}% | Top-5={100*t5_l2:4.1f}%  ({100*(al2-0.5)/(af-0.5):.1f}% of 4096-D!)")
    print(f"    21 RANDOM 64-bit MLP (168 B) : AUC={ar2:.3f} | Top-1={100*t1_r2:4.1f}% | Top-5={100*t5_r2:4.1f}%")
    print(f"    Full 4,096-D Residual Probe  : AUC={af:.3f} | Top-1={100*t1_f:4.1f}% | Top-5={100*t5_f:4.1f}%")

    # Show exact gains on Entry 1's 6 weakest emotions!
    ed_i = {e: i for i, e in enumerate(ED_EMOS)}
    weak6 = ["jealous", "caring", "surprised", "trusting", "apprehensive", "anxious", "proud", "guilty"]
    print("    Gains on Entry 1's weakest emotions (15 -> 21 anchors / 4096-D):")
    print("      " + " | ".join(f"{e}:{p15[ed_i[e]]:.2f}->{p21[ed_i[e]]:.2f}({pf[ed_i[e]]:.2f})" for e in weak6[:4]))
    print("      " + " | ".join(f"{e}:{p15[ed_i[e]]:.2f}->{p21[ed_i[e]]:.2f}({pf[ed_i[e]]:.2f})" for e in weak6[4:]))

    # Also GoEmotions (28 Reddit emotions) Basis Sufficiency!
    ga21, gt1_21, gt5_21, _ = eval_mc_cv(F_ge,  y_ge, len(GE_EMOS), lam=0.05)
    gal2, gt1_l2, gt5_l2, _ = eval_mc_cv(L2_ge, y_ge, len(GE_EMOS), lam=0.05)
    gar2, gt1_r2, gt5_r2, _ = eval_mc_cv(Fr_ge, y_ge, len(GE_EMOS), lam=0.05)
    gaf,  gt1_f,  gt5_f,  _ = eval_mc_cv(R_ge.astype(np.float32), y_ge, len(GE_EMOS), lam=2.0)
    print(f"  [2A-GE] GoEmotions (28 Real Reddit Emotions, 5-fold CV):")
    print(f"    21 Conserved Anchors (168 B) : AUC={ga21:.3f} | Top-1={100*gt1_21:4.1f}% | Top-5={100*gt5_21:4.1f}%  ({100*(ga21-0.5)/(gaf-0.5):.1f}% of 4096-D!)")
    print(f"    10 Zero-Train Layer-2 (10 D) : AUC={gal2:.3f} | Top-1={100*gt1_l2:4.1f}% | Top-5={100*gt5_l2:4.1f}%  ({100*(gal2-0.5)/(gaf-0.5):.1f}% of 4096-D!)")
    print(f"    21 RANDOM 64-bit MLP (168 B) : AUC={gar2:.3f} | Top-1={100*gt1_r2:4.1f}% | Top-5={100*gt5_r2:4.1f}%")
    print(f"    Full 4,096-D Residual Probe  : AUC={gaf:.3f} | Top-1={100*gt1_f:4.1f}% | Top-5={100*gt5_f:4.1f}%")

    # Print empirical means of the 6 NEW anchors across key emotions
    if tag != "naive":
        print(f"\n  [2A-NEW] Empirical means of the 6 NEW Concrete Anchors across key ED emotions ({tag}):")
        key_e = ["caring", "trusting", "faithful", "jealous", "surprised", "anxious", "apprehensive", "proud", "confident", "prepared", "grateful", "embarrassed", "ashamed", "guilty", "lonely"]
        print("    " + f"{'Emotion':14s}|" + "".join(f"{k:>7s}" for k in ANCH_21[15:]))
        for e in key_e:
            m = y_ed == ed_i[e]
            print("    " + f"{e:14s}|" + "".join(f"{F_ed[m, 15+j].mean():+7.2f}" for j in range(6)))

    # ==========================================================================
    # PART 2A-MP: UPDATED SURGICAL MINIMAL PAIRS (ZERO EMOTION TRAINING!)
    # ==========================================================================
    def sc21(F, terms):
        v = np.zeros(len(F), np.float32)
        for s, k in terms: v += s * F[:, idx21[k]]
        return v
    MP2 = [
        ("ED: embarrassed > guilty",  F_ed, y_ed, ed_i["embarrassed"], ed_i["guilty"],       [(+1,"OBS"), (+1,"DEF")]),
        ("ED: ashamed > guilty",      F_ed, y_ed, ed_i["ashamed"],     ed_i["guilty"],       [(+1,"DEF"), (+1,"SELF_CAUSE"), (-1,"AGENT")]),
        ("ED: jealous > grateful",    F_ed, y_ed, ed_i["jealous"],     ed_i["grateful"],     [(+1,"RIVAL"), (-1,"FAIR"), (-1,"GOAL")]),
        ("ED: caring > furious",      F_ed, y_ed, ed_i["caring"],      ed_i["furious"],      [(+1,"CARE"), (+1,"FAIR"), (-1,"THR")]),
        ("ED: trusting > anxious",    F_ed, y_ed, ed_i["trusting"],    ed_i["anxious"],      [(+1,"TRUST"), (-1,"UNCERT"), (-1,"OPEN")]),
        ("ED: surprised > anticipat", F_ed, y_ed, ed_i["surprised"],   ed_i["anticipating"], [(+1,"SUDDEN"), (+1,"BRK"), (+1,"PAST")]),
        ("ED: confident > impressed", F_ed, y_ed, ed_i["confident"],   ed_i["impressed"],    [(+1,"SELF"), (+1,"SELF_CAUSE"), (+1,"EFFORT")]),
        ("ED: proud > grateful",      F_ed, y_ed, ed_i["proud"],       ed_i["grateful"],     [(+1,"EFFORT"), (-1,"CARE")]),
    ]
    print(f"\n  [2A-MP] NEW SURGICAL MINIMAL PAIRS (ZERO emotion training!):")
    mp2_v = []
    for nm, Fm, ym, pc, nc, terms in MP2:
        av = auc(sc21(Fm, terms)[ym == pc], sc21(Fm, terms)[ym == nc])
        mp2_v.append(av)
        print(f"    {nm:26s} | AUC = {av:.3f}")
    print(f"    -> MEAN NEW MINIMAL-PAIR AUC: {np.mean(mp2_v):.3f}")

    # ==========================================================================
    # PART 2B: ZERO-TRAINING HIERARCHICAL LAYER-3 META-EMOTIONS ON REAL CORPORA!
    # Built STRICTLY as +/-1 unions over the 10 Layer-2 emotion circuits (ZERO raw anchors!)
    # ==========================================================================
    L3_RULES_ED = {
        "nostalgic":    [(+1,"L2_WARMTH"), (+1,"L2_SADNESS"), (+1,"L2_JOY"), (-1,"L2_ANXIETY")],
        "sentimental":  [(+1,"L2_WARMTH"), (+1,"L2_SADNESS"), (-1,"L2_ANGER")],
        "devastated":   [(+1,"L2_SADNESS"), (+1,"L2_FEAR"), (+1,"L2_WARMTH")],
        "furious":      [(+1,"L2_ANGER"), (+1,"L2_DISGUST")],
        "embarrassed":  [(+1,"L2_SHAME"), (+1,"L2_HUMOR")],
        "grateful":     [(+1,"L2_JOY"), (+1,"L2_WARMTH"), (-1,"L2_ANGER")],
        "apprehensive": [(+1,"L2_ANXIETY"), (+1,"L2_FEAR"), (-1,"L2_SURPRISE")],
        "lonely":       [(+1,"L2_SADNESS"), (+1,"L2_ANXIETY"), (-1,"L2_SHAME")],
        "disappointed": [(+1,"L2_SADNESS"), (+1,"L2_ANGER"), (-1,"L2_FEAR")],
        "confident":    [(+1,"L2_JOY"), (-1,"L2_ANXIETY"), (-1,"L2_SHAME")],
        "caring":       [(+1,"L2_WARMTH"), (+1,"L2_JOY"), (-1,"L2_ANGER")],
        "surprised":    [(+1,"L2_SURPRISE"), (-1,"L2_ANXIETY")],
    }
    print(f"\n  [2B-ED] STRICTLY LAYER-3 META-EMOTIONS (1-vs-31 AUC, ZERO training, ONLY Layer-2 outputs!):")
    ed_l3_aucs = []
    parts = []
    for emo, terms in L3_RULES_ED.items():
        sc = score_L2(L2_ed, terms)
        av = auc(sc[y_ed == ed_i[emo]], sc[y_ed != ed_i[emo]])
        ed_l3_aucs.append(av); parts.append(f"{emo[:9]}:{av:.2f}")
    print("    " + " | ".join(parts[:6]))
    print("    " + " | ".join(parts[6:]))
    print(f"    -> MEAN LAYER-3 REAL-STORY AUC (ED 12 meta-emotions): {np.mean(ed_l3_aucs):.3f}")

    ge_i = {e: i for i, e in enumerate(GE_EMOS)}
    L3_RULES_GE = {
        "relief":      [(+1,"L2_JOY"), (-1,"L2_ANXIETY"), (-1,"L2_FEAR")],
        "remorse":     [(+1,"L2_SADNESS"), (+1,"L2_SHAME"), (-1,"L2_JOY")],
        "grief":       [(+1,"L2_SADNESS"), (+1,"L2_WARMTH"), (-1,"L2_JOY")],
        "amusement":   [(+1,"L2_HUMOR"), (+1,"L2_JOY"), (-1,"L2_FEAR")],
        "realization": [(+1,"L2_SURPRISE"), (-1,"L2_FEAR"), (-1,"L2_DISGUST")],
        "admiration":  [(+1,"L2_JOY"), (+1,"L2_WARMTH"), (-1,"L2_SHAME")],
        "nervousness": [(+1,"L2_ANXIETY"), (+1,"L2_FEAR")],
        "gratitude":   [(+1,"L2_JOY"), (+1,"L2_WARMTH"), (-1,"L2_ANGER")],
    }
    print(f"\n  [2B-GE] STRICTLY LAYER-3 META-EMOTIONS ON REAL REDDIT COMMENTS (GoEmotions 1-vs-27 AUC!):")
    ge_l3_aucs = []; gparts = []
    for emo, terms in L3_RULES_GE.items():
        sc = score_L2(L2_ge, terms)
        av = auc(sc[y_ge == ge_i[emo]], sc[y_ge != ge_i[emo]])
        ge_l3_aucs.append(av); gparts.append(f"{emo[:9]}:{av:.2f}")
    print("    " + " | ".join(gparts[:4]))
    print("    " + " | ".join(gparts[4:]))
    print(f"    -> MEAN LAYER-3 REDDIT AUC (GE 8 meta-emotions): {np.mean(ge_l3_aucs):.3f}")

    # Cross-corpus ZERO-SHOT test on dair-ai/emotion (2,000 completely unseen tweets, 6 core emotions!)
    e6_i = {e: i for i, e in enumerate(E6_EMOS)}
    E6_RULES = {
        "anger":    [(+1,"L2_ANGER"), (+1,"L2_DISGUST"), (-1,"L2_JOY")],
        "fear":     [(+1,"L2_FEAR"), (+1,"L2_ANXIETY"), (-1,"L2_JOY")],
        "joy":      [(+1,"L2_JOY"), (-1,"L2_SADNESS"), (-1,"L2_FEAR")],
        "love":     [(+1,"L2_WARMTH"), (+1,"L2_JOY"), (-1,"L2_ANGER")],
        "sadness":  [(+1,"L2_SADNESS"), (-1,"L2_JOY"), (-1,"L2_SURPRISE")],
        "surprise": [(+1,"L2_SURPRISE"), (-1,"L2_ANXIETY")],
    }
    e6_aucs = []; e6p = []
    e6_mat = np.zeros((len(E6_items), len(E6_EMOS)), np.float32)
    for ci, emo in enumerate(E6_EMOS):
        sc = zsc(score_L2(L2_e6, E6_RULES[emo]))
        e6_mat[:, ci] = sc
        av = auc(sc[y_e6 == ci], sc[y_e6 != ci])
        e6_aucs.append(av); e6p.append(f"{emo}:{av:.2f}")
    e6_top1 = float(np.mean(np.argmax(e6_mat, 1) == y_e6))
    print(f"\n  [2B-E6] ZERO-TRAINING TRANSFER TO UNSEEN dair-ai/emotion (2,000 Tweets, 6 emotions):")
    print("    " + " | ".join(e6p))
    print(f"    -> MEAN 1-vs-5 AUC = {np.mean(e6_aucs):.3f} | ZERO-TRAINING 6-way Top-1 = {100*e6_top1:.1f}% (chance 16.7%!)")

    # ==========================================================================
    # PART 2C: 8 UNSEEN COMPLEX LAYER-3 META-EMOTIONS (BUILT PURELY FROM LAYER-2 OUTPUTS!)
    # ==========================================================================
    L3_META_RULES = {
        "BITTERSWEET":       [(+1,"L2_WARMTH"), (+1,"L2_SADNESS"), (+1,"L2_JOY"), (-1,"L2_ANGER")],
        "CRINGE":            [(+1,"L2_SHAME"), (+1,"L2_DISGUST"), (-1,"L2_WARMTH")],
        "DARK_HUMOR":        [(+1,"L2_HUMOR"), (+1,"L2_FEAR"), (-1,"L2_WARMTH")],
        "LOOPBACK_ANXIETY":  [(+1,"L2_ANXIETY"), (+1,"L2_FEAR"), (+1,"L2_SHAME"), (-1,"L2_JOY")],
        "MORAL_OUTRAGE":     [(+1,"L2_ANGER"), (+1,"L2_DISGUST"), (-1,"L2_HUMOR")],
        "NOSTALGIA":         [(+1,"L2_WARMTH"), (+1,"L2_SADNESS"), (-1,"L2_ANXIETY"), (-1,"L2_FEAR")],
        "RELIEF":            [(+1,"L2_JOY"), (-1,"L2_ANXIETY"), (-1,"L2_FEAR"), (-1,"L2_ANGER")],
        "SCHADENFREUDE":     [(+1,"L2_HUMOR"), (+1,"L2_ANGER"), (-1,"L2_WARMTH")],
    }
    l3_scores = np.zeros((len(L3_texts), len(L3_EMOS)), np.float32)
    l3_aucs = []; l3p = []
    for ci, emo in enumerate(L3_EMOS):
        sc = zsc(score_L2(L2_l3, L3_META_RULES[emo]))
        l3_scores[:, ci] = sc
        av = auc(sc[y_l3 == ci], sc[y_l3 != ci])
        l3_aucs.append(av); l3p.append(f"{emo[:10]}:{av:.2f}")
    l3_top1 = float(np.mean(np.argmax(l3_scores, 1) == y_l3))
    print(f"\n  [2C] 8 UNSEEN COMPLEX LAYER-3 META-EMOTIONS (BUILT PURELY ON LAYER-2 OUTPUTS, ZERO TRAINING!):")
    print("    " + " | ".join(l3p[:4]))
    print("    " + " | ".join(l3p[4:]))
    print(f"    -> MEAN 1-vs-7 AUC = {np.mean(l3_aucs):.3f} | 8-WAY TOP-1 = {100*l3_top1:.1f}% (chance 12.5%!)")

    del mod, A_std, S_ed, R_ed, S_ge, R_ge, S_e6, S_l3
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 2!")
