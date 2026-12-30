"""Instinct-Map Entry 3:
  (3A) PLATO'S KEY ACROSS 4 UNRELATED BASE FAMILIES (`Mistral-7B-v0.1` <-> `OLMo-2-7B` <-> `Qwen3-8B-Base` <-> `Pythia-6.9B`, + `naive`):
       Cut Plato's Key strictly on 1,800 neutral unedited news headlines (ZERO emotion stories!).
       Test zero-shot cross-family transfer of:
         (i)  All 21 conserved zero-emotion-label biological anchor vectors (cosine & zero-shot minimal pairs!)
         (ii) The entire 32-emotion Periodic Table (1-hop & 2-hop transitivity A -> B -> C vs wrong-key & naive!).
  (3B) DEVELOPMENTAL BIRTH ORDER OF ALL 21 BIOLOGICAL ANCHORS & 32 HUMAN EMOTIONS INSIDE ONE GROWING MIND:
       `EleutherAI/pythia-1.4b` across 5 checkpoints (`step0` [0B] -> `step1000` [2B] -> `step8000` [17B] -> `step32000` [67B] -> `step143000` [300B] tokens),
       wiring all 21 conserved 64-bit binary (+/-1) post-GELU MLP anchors at every age to reveal which biological anchors,
       primary emotions, and Layer-3 meta-emotions are born in the toddler map (2B tokens) vs mature adult map (67B-300B tokens)!

Pre-registered fixed marks BEFORE running:
  (a) Neutral-news Plato's Key transfers all 21 biological anchors and the 32-emotion Periodic Table across all 12
      ordered unrelated trained family pairs at >= 75% of native above-chance AUC (2-hop transitivity >= 90% of 1-hop),
      with wrong-key and `naive` near chance.
  (b) Inside growing `Pythia-1.4B`, `step0` (0B) sits at chance; primitive survival/valence/status anchors & emotions
      (threat/fear, goal/joy-sadness, contamination/disgust, status-drop) reach >= 50% of adult strength by 2B-17B tokens,
      while complex social-contract & Layer-3 meta-emotions keep climbing steeply through 67B -> 300B tokens.
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from anchors_lib import ANCHOR_PAIRS_21, ANCH_21, LAYER3_SCENARIOS

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# Shared datasets
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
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
ED_texts = [r["text"] for r in ED_items]
y_ed = np.array([ED_EMOS.index(r["emotion"]) for r in ED_items])
ed_i = {e: i for i, e in enumerate(ED_EMOS)}

L3_EMOS = sorted(LAYER3_SCENARIOS.keys())
L3_texts = [t for e in L3_EMOS for t in LAYER3_SCENARIOS[e]]
y_l3 = np.array([L3_EMOS.index(e) for e in L3_EMOS for _ in LAYER3_SCENARIOS[e]])

M_hum = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))
AL = M_hum["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

# 1,800 neutral unedited news headlines strictly for cutting Plato's Key (ZERO emotion stories!)
seen_pl = set(); NEUTRAL_NEWS = []
for r in AL:
    s = (r["prefix"] + r["target"]).strip()
    if s.lower() not in seen_pl: seen_pl.add(s.lower()); NEUTRAL_NEWS.append(s)
for r in M_hum["humicro1"]:
    s = r.get("plain", "").strip()
    if s and s.lower() not in seen_pl: seen_pl.add(s.lower()); NEUTRAL_NEWS.append(s)
    if len(NEUTRAL_NEWS) >= 1800: break

# Flatten all 20 non-COH anchor texts cleanly for batch extraction
ANCH_POS_SLICE, ANCH_NEG_SLICE = {}, {}
ANCH_ALL_TEXTS = []
for k in ANCH_21[1:]:
    pt, nt = ANCHOR_PAIRS_21[k]
    ANCH_POS_SLICE[k] = (len(ANCH_ALL_TEXTS), len(ANCH_ALL_TEXTS) + len(pt)); ANCH_ALL_TEXTS.extend(pt)
    ANCH_NEG_SLICE[k] = (len(ANCH_ALL_TEXTS), len(ANCH_ALL_TEXTS) + len(nt)); ANCH_ALL_TEXTS.extend(nt)

def get_layers_and_mlp(mod):
    if hasattr(mod, "model") and hasattr(mod.model, "layers"):
        lays = mod.model.layers
        return lays, [l.mlp.down_proj for l in lays], lays[0].mlp.down_proj.in_features
    elif hasattr(mod, "gpt_neox") and hasattr(mod.gpt_neox, "layers"):
        lays = mod.gpt_neox.layers
        return lays, [l.mlp.dense_4h_to_h for l in lays], lays[0].mlp.dense_4h_to_h.in_features
    raise ValueError(f"Unknown model arch: {type(mod)}")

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
l2i = {k: j for j, k in enumerate(L2_NAMES)}
idx21 = {k: j for j, k in enumerate(ANCH_21)}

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

# ==============================================================================
# MODE 1: EXTRACT 75%-DEPTH RESIDUAL STREAM FOR PLATO'S KEY ACROSS 4 BASE FAMILIES + NAIVE
# ==============================================================================
PLATO_MODELS = {
    "mistral7b_v01": "mistralai/Mistral-7B-v0.1",
    "olmo2_base":    "allenai/OLMo-2-1124-7B",
    "qwen3_base":    "Qwen/Qwen3-8B-Base",
    "pythia69b":     "EleutherAI/pythia-6.9b",
    "naive":         "NAIVE:Qwen/Qwen3-8B-Base",
}

def extract_plato_model(tag):
    out_p = f"results/plato75_{tag}.npz"
    if os.path.exists(out_p):
        print(f"  [plato] cached {out_p}", flush=True)
        return
    mid = PLATO_MODELS[tag]
    t0 = time.time()
    print(f"  [plato] Extracting 75% residual stream for {tag} ({mid})...", flush=True)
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
    lays, _, _ = get_layers_and_mlp(mod)
    res_l = round(len(lays) * 0.75) - 1

    @torch.no_grad()
    def get_res(texts, bs=32):
        N = len(texts); D = mod.config.hidden_size
        arr = np.empty((N, D), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None]; lens_c = None
        def r_fn(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            idx = torch.arange(x.shape[0], device=x.device)
            buf[0] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
        h = lays[res_l].register_forward_hook(r_fn)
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
                arr[bidx] = buf[0]
        finally:
            h.remove()
        return arr

    R_news = get_res(NEUTRAL_NEWS, 32)
    R_ed   = get_res(ED_texts, 32)
    R_anc  = get_res(ANCH_ALL_TEXTS, 32)
    R_ci   = get_res(PROSE_INTACT, 32)
    R_cs   = get_res(PROSE_SHUF, 32)
    np.savez(out_p, R_news=R_news, R_ed=R_ed, R_anc=R_anc, R_ci=R_ci, R_cs=R_cs)
    print(f"    Saved {out_p} in {time.time()-t0:.1f}s (dim={R_news.shape[1]}, L={res_l}/{len(lays)})", flush=True)
    del mod, R_news, R_ed, R_anc, R_ci, R_cs
    gc.collect(); torch.cuda.empty_cache()

def run_plato_analysis():
    print("\n================================================================================================")
    print("INSTINCT-MAP ENTRY 3A: PLATO'S KEY ACROSS 4 UNRELATED BASE FAMILIES + NAIVE (1,800 NEUTRAL NEWS)")
    print("================================================================================================", flush=True)
    tags = ["mistral7b_v01", "olmo2_base", "qwen3_base", "pythia69b", "naive"]
    D = {t: np.load(f"results/plato75_{t}.npz") for t in tags}

    # Standardize & project each model into top-K PCA of neutral news (zero emotion stories!)
    K_PC = 256
    Z = {}
    for t in tags:
        Xn = D[t]["R_news"].astype(np.float32)
        mu = Xn.mean(0); Xnc = Xn - mu
        # Normalize global scale so all families share unit RMS
        sc = np.sqrt(np.mean(np.sum(Xnc ** 2, axis=1))) + 1e-8
        Xnc /= sc
        U, S, Vt = np.linalg.svd(Xnc, full_matrices=False)
        V = Vt[:K_PC].T  # (D, K_PC)
        proj = lambda X: ((X.astype(np.float32) - mu) / sc) @ V
        Pn = proj(Xn); Ped = proj(D[t]["R_ed"]); Panc = proj(D[t]["R_anc"])
        Pci = proj(D[t]["R_ci"]); Pcs = proj(D[t]["R_cs"])
        # Compute 21 biological anchor unit vectors in PCA space (ZERO emotion labels!)
        W_anc = np.zeros((21, K_PC), np.float32)
        d0 = (Pci - Pcs).mean(0); W_anc[0] = d0 / (np.linalg.norm(d0) + 1e-8)
        for j, k in enumerate(ANCH_21[1:], 1):
            a0, a1 = ANCH_POS_SLICE[k]; b0, b1 = ANCH_NEG_SLICE[k]
            dk = Panc[a0:a1].mean(0) - Panc[b0:b1].mean(0)
            W_anc[j] = dk / (np.linalg.norm(dk) + 1e-8)
        Z[t] = dict(Pn=Pn, Ped=Ped, W_anc=W_anc)

    def plato_rot(tA, tB):
        # Orthogonal Procrustes A -> B strictly on 1,800 neutral news headlines!
        M = Z[tA]["Pn"].T @ Z[tB]["Pn"]
        U, _, Vt = np.linalg.svd(M)
        return U @ Vt  # (K_PC, K_PC): x_A @ R ~ x_B

    # Hold out 40% of ED stories for strictly out-of-sample 32-emotion Periodic Table transfer!
    perm_ed = np.random.default_rng(42).permutation(len(ED_items))
    tr_m = np.zeros(len(ED_items), bool); tr_m[perm_ed[:1920]] = True; te_m = ~tr_m

    # Native 32-emotion classifiers (fit on tr_m in each model)
    W32 = {}; nat_auc = {}; nat_top5 = {}
    Y_tr = np.eye(len(ED_EMOS), dtype=np.float32)[y_ed[tr_m]]
    Y_tr -= Y_tr.mean(0)
    for t in tags:
        Xtr = Z[t]["Ped"][tr_m]; Xte = Z[t]["Ped"][te_m]
        mu_e = Xtr.mean(0)
        C = (Xtr - mu_e).T @ (Xtr - mu_e) + 0.05 * len(Xtr) * np.eye(K_PC)
        W = np.linalg.solve(C, (Xtr - mu_e).T @ Y_tr)
        W32[t] = (W, mu_e)
        pr = (Xte - mu_e) @ W
        nat_auc[t] = float(np.mean([auc(pr[y_ed[te_m] == c, c], pr[y_ed[te_m] != c, c]) for c in range(len(ED_EMOS))]))
        nat_top5[t] = float(np.mean([y_ed[te_m][i] in np.argsort(pr[i])[-5:] for i in range(len(pr))]))

    # Minimal pairs evaluated purely via rotated 21 zero-emotion-label anchors!
    MP_TEST = [
        (ed_i["grateful"],    ed_i["angry"],       [(+1,"GOAL"), (+1,"FAIR"), (-1,"THR")]),
        (ed_i["proud"],       ed_i["ashamed"],     [(-1,"DEF"), (+1,"GOAL"), (-1,"SELF_CAUSE")]),
        (ed_i["nostalgic"],   ed_i["anxious"],     [(+1,"PAST"), (+1,"KIN"), (-1,"OPEN"), (-1,"THR")]),
        (ed_i["impressed"],   ed_i["terrified"],   [(-1,"THR"), (+1,"GOAL"), (+1,"SCALE")]),
        (ed_i["embarrassed"], ed_i["guilty"],      [(+1,"OBS"), (+1,"DEF")]),
        (ed_i["angry"],       ed_i["sad"],         [(+1,"AGENT"), (-1,"FAIR"), (-1,"KIN")]),
        (ed_i["jealous"],     ed_i["grateful"],    [(+1,"RIVAL"), (-1,"FAIR"), (-1,"GOAL")]),
        (ed_i["trusting"],    ed_i["anxious"],     [(+1,"TRUST"), (-1,"UNCERT"), (-1,"OPEN")]),
    ]
    def eval_mp_from_W(X_ed_B, W_anc_in_B):
        F = np.column_stack([zsc(X_ed_B @ W_anc_in_B[j]) for j in range(21)])
        res = []
        for pc, nc, terms in MP_TEST:
            sc = sum(s * F[:, idx21[k]] for s, k in terms)
            res.append(auc(sc[y_ed == pc], sc[y_ed == nc]))
        return float(np.mean(res))

    nat_mp = {t: eval_mp_from_W(Z[t]["Ped"], Z[t]["W_anc"]) for t in tags}

    print("\n  NATIVE PERFORMANCE (256-D Neutral-News PCA Subspace, 40% Held-Out EmpatheticDialogues):")
    for t in tags:
        print(f"    {t:14s} | 32-Emo AUC={nat_auc[t]:.3f} (Top-5={100*nat_top5[t]:4.1f}%) | Zero-Train 8-MP AUC={nat_mp[t]:.3f}")

    # 1-HOP CROSS-FAMILY PLATO'S KEY TRANSFER
    trained = ["mistral7b_v01", "olmo2_base", "qwen3_base", "pythia69b"]
    print("\n  1-HOP PLATO'S KEY TRANSFER (Cut ONLY on 1,800 Neutral News Headlines!):")
    print("    Src -> Dst                 | KeyCos | AncCos | 0-Train MP (ret%) | 32-Emo AUC (ret%) | Top-5")
    print("    ----------------------------------------------------------------------------------------------")
    rets_32, rets_mp, ancs_c, kcos_l = [], [], [], []
    one_hop_auc = {}
    for tA in trained:
        for tB in trained:
            if tA == tB: continue
            R = plato_rot(tA, tB)
            # KeyCos on held-out ED stories
            X_A_in_B = Z[tA]["Ped"][te_m] @ R
            X_B_te   = Z[tB]["Ped"][te_m]
            kcos = float(np.mean(np.sum(X_A_in_B * X_B_te, 1) / (np.linalg.norm(X_A_in_B, axis=1) * np.linalg.norm(X_B_te, axis=1) + 1e-8)))
            # Anchor transport: rotate A's 21 biological anchors into B!
            W_anc_A_in_B = Z[tA]["W_anc"] @ R
            acos = float(np.mean([np.dot(W_anc_A_in_B[j], Z[tB]["W_anc"][j]) for j in range(21)]))
            mp_ab = eval_mp_from_W(Z[tB]["Ped"], W_anc_A_in_B)
            ret_mp = (mp_ab - 0.5) / max(nat_mp[tB] - 0.5, 1e-6)
            # 32-Emotion Periodic Table transport: fit on A, rotate into B, test on B's held-out stories!
            WA, muA = W32[tA]
            pr = (X_B_te - (muA @ R)) @ (R.T @ WA)
            a32 = float(np.mean([auc(pr[y_ed[te_m] == c, c], pr[y_ed[te_m] != c, c]) for c in range(len(ED_EMOS))]))
            t5  = float(np.mean([y_ed[te_m][i] in np.argsort(pr[i])[-5:] for i in range(len(pr))]))
            ret32 = (a32 - 0.5) / max(nat_auc[tB] - 0.5, 1e-6)
            rets_32.append(ret32); rets_mp.append(ret_mp); ancs_c.append(acos); kcos_l.append(kcos)
            one_hop_auc[(tA, tB)] = a32
            print(f"    {tA:13s}->{tB:13s}| {kcos:+.3f} | {acos:+.3f} | {mp_ab:.3f} ({100*ret_mp:5.1f}%) | {a32:.3f} ({100*ret32:5.1f}%) | {100*t5:4.1f}%")
    print(f"    -> MEAN ACROSS ALL 12 UNRELATED TRAINED PAIRS: KeyCos={np.mean(kcos_l):+.3f} | AncCos={np.mean(ancs_c):+.3f} | 0-Train MP Ret={100*np.mean(rets_mp):.1f}% | 32-Emo AUC Ret={100*np.mean(rets_32):.1f}%")

    # Controls: Wrong-Key (random orthogonal rotation) + Untrained Naive!
    rng_w = np.random.default_rng(99)
    Q_rand, _ = np.linalg.qr(rng_w.standard_normal((K_PC, K_PC)).astype(np.float32))
    WA, muA = W32["mistral7b_v01"]
    pr_wk = (Z["olmo2_base"]["Ped"][te_m] - (muA @ Q_rand)) @ (Q_rand.T @ WA)
    a_wk = float(np.mean([auc(pr_wk[y_ed[te_m] == c, c], pr_wk[y_ed[te_m] != c, c]) for c in range(len(ED_EMOS))]))
    mp_wk = eval_mp_from_W(Z["olmo2_base"]["Ped"], Z["mistral7b_v01"]["W_anc"] @ Q_rand)

    R_nv = plato_rot("mistral7b_v01", "naive")
    pr_nv = (Z["naive"]["Ped"][te_m] - (muA @ R_nv)) @ (R_nv.T @ WA)
    a_nv = float(np.mean([auc(pr_nv[y_ed[te_m] == c, c], pr_nv[y_ed[te_m] != c, c]) for c in range(len(ED_EMOS))]))
    mp_nv = eval_mp_from_W(Z["naive"]["Ped"], Z["mistral7b_v01"]["W_anc"] @ R_nv)
    print(f"    CONTROL Wrong-Key (Mistral->OLMo): 32-Emo AUC={a_wk:.3f} | 0-Train MP={mp_wk:.3f}")
    print(f"    CONTROL Trained->Naive           : 32-Emo AUC={a_nv:.3f} | 0-Train MP={mp_nv:.3f}")

    # 2-HOP TRANSITIVITY (All 24 ordered triangles A -> B -> C across 4 unrelated families!)
    t2_ratios = []
    for tA in trained:
        for tB in trained:
            for tC in trained:
                if len({tA, tB, tC}) < 3: continue
                R_2 = plato_rot(tA, tB) @ plato_rot(tB, tC)
                WA, muA = W32[tA]
                pr = (Z[tC]["Ped"][te_m] - (muA @ R_2)) @ (R_2.T @ WA)
                a2 = float(np.mean([auc(pr[y_ed[te_m] == c, c], pr[y_ed[te_m] != c, c]) for c in range(len(ED_EMOS))]))
                t2_ratios.append((a2 - 0.5) / max(one_hop_auc[(tA, tC)] - 0.5, 1e-6))
    print(f"    -> 2-HOP TRANSITIVITY (All 24 triangles A->B->C across 4 families): {100*np.mean(t2_ratios):.1f}% of 1-hop above-chance AUC!")

# ==============================================================================
# MODE 2: PYTHIA-1.4B DEVELOPMENTAL BIRTH ORDER (0B -> 2B -> 17B -> 67B -> 300B!)
# ==============================================================================
PYTHIA_STEPS = [
    ("step0",      "0B"),
    ("step1000",   "2B"),
    ("step8000",   "17B"),
    ("step32000",  "67B"),
    ("step143000", "300B"),
]

def run_pythia_birth_order():
    print("\n================================================================================================")
    print("INSTINCT-MAP ENTRY 3B: DEVELOPMENTAL BIRTH ORDER OF ALL 21 ANCHORS & 32 EMOTIONS (Pythia-1.4B!)")
    print("================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-1.4b")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    folds_ed = np.random.default_rng(0).permutation(len(ED_items)) % 5
    def eval_32_cv(X, lam=0.05):
        preds = np.zeros((len(X), len(ED_EMOS)), np.float32)
        for f in range(5):
            tr, te = folds_ed != f, folds_ed == f
            mu = X[tr].mean(0); Xtrc = X[tr] - mu; Xtec = X[te] - mu
            Y_oh = np.eye(len(ED_EMOS), dtype=np.float32)[y_ed[tr]]
            C = Xtrc.T @ Xtrc + lam * len(Xtrc) * np.eye(Xtrc.shape[1])
            W = np.linalg.solve(C, Xtrc.T @ (Y_oh - Y_oh.mean(0)))
            preds[te] = Xtec @ W
        per_c = [auc(preds[y_ed == c, c], preds[y_ed != c, c]) for c in range(len(ED_EMOS))]
        top1 = float(np.mean(np.argmax(preds, 1) == y_ed))
        top5 = float(np.mean([y_ed[i] in np.argsort(preds[i])[-5:] for i in range(len(y_ed))]))
        return float(np.mean(per_c)), top1, top5, per_c

    MP_DEV = [
        ("grateful>angry",     ed_i["grateful"],    ed_i["angry"],       [(+1,"GOAL"), (+1,"FAIR"), (-1,"THR")]),
        ("proud>ashamed",      ed_i["proud"],       ed_i["ashamed"],     [(-1,"DEF"), (+1,"GOAL"), (-1,"SELF_CAUSE")]),
        ("nostalgic>anxious",  ed_i["nostalgic"],   ed_i["anxious"],     [(+1,"PAST"), (+1,"KIN"), (-1,"OPEN"), (-1,"THR")]),
        ("impressed>terrified",ed_i["impressed"],   ed_i["terrified"],   [(-1,"THR"), (+1,"GOAL"), (+1,"SCALE")]),
        ("embarrassed>guilty", ed_i["embarrassed"], ed_i["guilty"],      [(+1,"OBS"), (+1,"DEF")]),
        ("angry>sad",          ed_i["angry"],       ed_i["sad"],         [(+1,"AGENT"), (-1,"FAIR"), (-1,"KIN")]),
        ("jealous>grateful",   ed_i["jealous"],     ed_i["grateful"],    [(+1,"RIVAL"), (-1,"FAIR"), (-1,"GOAL")]),
        ("trusting>anxious",   ed_i["trusting"],    ed_i["anxious"],     [(+1,"TRUST"), (-1,"UNCERT"), (-1,"OPEN")]),
    ]

    hist_z = {}       # step -> (21,) anchor peak |z|
    hist_emo = {}     # step -> (32,) per-emotion 1-vs-31 AUC
    hist_mp = {}      # step -> dict of MP AUCs
    hist_l3 = {}      # step -> (8,) per-L3-meta AUC

    for rev, age in PYTHIA_STEPS:
        t0 = time.time()
        mod = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-1.4b", revision=rev, dtype=torch.bfloat16, device_map="cuda").eval()
        lays, mlp_mods, dm = get_layers_and_mlp(mod)
        nl = len(lays)

        @torch.no_grad()
        def get_mlp(texts, bs=64):
            N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
            toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
            order = np.argsort([len(x) for x in toks])
            buf = [None] * nl; lens_c = None; hooks = []
            for li, mm in enumerate(mlp_mods):
                def mk(l_i):
                    def fn(m, inp):
                        x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                        buf[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                    return fn
                hooks.append(mm.register_forward_pre_hook(mk(li)))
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

        A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 64)
        mu_al = A_std.astype(np.float32).mean(0); sd_al = A_std.astype(np.float32).std(0) + 1e-4

        def wire_anchor(Ap, An, paired=False):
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

        CIRC = {"COH": wire_anchor(get_mlp(PROSE_INTACT, 64), get_mlp(PROSE_SHUF, 64), paired=True)}
        A_anc = get_mlp(ANCH_ALL_TEXTS, 64)
        for k in ANCH_21[1:]:
            a0, a1 = ANCH_POS_SLICE[k]; b0, b1 = ANCH_NEG_SLICE[k]
            CIRC[k] = wire_anchor(A_anc[a0:a1], A_anc[b0:b1], paired=False)

        all_n = sorted(set(p for k in ANCH_21 for p in CIRC[k][0]))
        by_lay = collections.defaultdict(list); n_pos = {}
        for idx_n, (li, ni) in enumerate(all_n):
            by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

        @torch.no_grad()
        def extract_sparse(texts, bs=64):
            N = len(texts); S_arr = np.empty((N, len(all_n)), dtype=np.float32)
            toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
            order = np.argsort([len(x) for x in toks])
            lens_c = None; hooks = []; s_buf = {}
            for li, pairs in by_lay.items():
                nis = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cuda")
                cols = [p[1] for p in pairs]
                def mk(l_i, n_t, c_l):
                    def fn(m, inp):
                        x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                        s_buf[l_i] = (c_l, x[idx, lens_c - 1][:, n_t].float().cpu().numpy())
                    return fn
                hooks.append(mlp_mods[li].register_forward_pre_hook(mk(li, nis, cols)))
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
            finally:
                for h in hooks: h.remove()
            return S_arr

        def eval_21(S_arr):
            F = np.zeros((len(S_arr), 21), np.float32)
            for j, k in enumerate(ANCH_21):
                ns, sg, _ = CIRC[k]
                v = np.zeros(len(S_arr), np.float32)
                for (li, ni), s in zip(ns, sg): v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
                F[:, j] = zsc(v)
            return F

        F_ed = eval_21(extract_sparse(ED_texts, 64))
        F_l3 = eval_21(extract_sparse(L3_texts, 64))

        # Layer-2 & Layer-3 zero-training meta-emotions
        L2_l3 = np.column_stack([zsc(sum(s * F_l3[:, idx21[k]] for s, k in LAYER2_FORMULAS[nm])) for nm in L2_NAMES])
        l3_scores = np.column_stack([zsc(sum(s * L2_l3[:, l2i[k]] for s, k in L3_META_RULES[e])) for e in L3_EMOS])
        l3_aucs = [auc(l3_scores[y_l3 == ci, ci], l3_scores[y_l3 != ci, ci]) for ci in range(len(L3_EMOS))]
        l3_t1 = float(np.mean(np.argmax(l3_scores, 1) == y_l3))

        mp_d = {}
        for nm, pc, nc, terms in MP_DEV:
            sc = sum(s * F_ed[:, idx21[k]] for s, k in terms)
            mp_d[nm] = auc(sc[y_ed == pc], sc[y_ed == nc])

        a32, t1, t5, per_e = eval_32_cv(F_ed, lam=0.05)
        hist_z[age] = np.array([CIRC[k][2] for k in ANCH_21])
        hist_emo[age] = np.array(per_e)
        hist_mp[age] = mp_d
        hist_l3[age] = np.array(l3_aucs)

        print(f"  Pythia-1.4B {rev:10s} ({age:>4s} tok, {time.time()-t0:4.1f}s) | 32-Emo AUC={a32:.3f} (T1={100*t1:4.1f}%, T5={100*t5:4.1f}%) | 0-Train MP={np.mean(list(mp_d.values())):.3f} | L3-Meta AUC={np.mean(l3_aucs):.3f} (T1={100*l3_t1:4.1f}%)", flush=True)
        del mod, A_std, A_anc
        gc.collect(); torch.cuda.empty_cache()

    # Print Developmental Birth Order Tables!
    ages = [a for _, a in PYTHIA_STEPS]
    print("\n  [3B-1] DEVELOPMENTAL BIRTH ORDER OF THE 21 BIOLOGICAL ANCHORS (Peak |z| from 0B -> 300B, sorted by % adult at 2B!):")
    anc_rows = []
    for j, k in enumerate(ANCH_21):
        v0, v2, v17, v67, v300 = [hist_z[a][j] for a in ages]
        p2 = (v2 - v0) / max(v300 - v0, 0.5)
        anc_rows.append((p2, k, v0, v2, v17, v67, v300))
    anc_rows.sort(reverse=True)
    print(f"    {'Anchor':12s} | {'0B':>5s} {'2B':>5s} {'17B':>5s} {'67B':>5s} {'300B':>5s} | %adult@2B")
    for p2, k, v0, v2, v17, v67, v300 in anc_rows:
        print(f"    {k:12s} | {v0:5.1f} {v2:5.1f} {v17:5.1f} {v67:5.1f} {v300:5.1f} | {100*p2:5.1f}%")

    print("\n  [3B-2] DEVELOPMENTAL BIRTH ORDER OF ALL 32 REAL HUMAN EMOTIONS (1-vs-31 AUC from 0B -> 300B, sorted by % adult at 2B!):")
    emo_rows = []
    for ei, e in enumerate(ED_EMOS):
        v0, v2, v17, v67, v300 = [hist_emo[a][ei] for a in ages]
        p2  = (v2  - 0.5) / max(v300 - 0.5, 0.05)
        p17 = (v17 - 0.5) / max(v300 - 0.5, 0.05)
        emo_rows.append((p2, p17, e, v0, v2, v17, v67, v300))
    emo_rows.sort(reverse=True)
    print(f"    {'Emotion':14s} | {'0B':>5s} {'2B':>5s} {'17B':>5s} {'67B':>5s} {'300B':>5s} | @2B    @17B")
    for p2, p17, e, v0, v2, v17, v67, v300 in emo_rows:
        print(f"    {e:14s} | {v0:5.2f} {v2:5.2f} {v17:5.2f} {v67:5.2f} {v300:5.2f} | {100*p2:5.1f}% {100*p17:5.1f}%")

    print("\n  [3B-3] DEVELOPMENTAL BIRTH ORDER OF THE 8 COMPLEX LAYER-3 META-EMOTIONS (Zero-Training AUC, 0B -> 300B):")
    for ci, e in enumerate(L3_EMOS):
        vals = [hist_l3[a][ci] for a in ages]
        print(f"    {e:18s} | " + " -> ".join(f"{v:.2f}" for v in vals))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode.startswith("extract:"):
        extract_plato_model(mode.split(":", 1)[1])
    elif mode == "plato_analyze":
        run_plato_analysis()
    elif mode == "pythia":
        run_pythia_birth_order()
    else:
        for t in PLATO_MODELS: extract_plato_model(t)
        run_plato_analysis()
        run_pythia_birth_order()
    print("\nDONE Entry 3!")
