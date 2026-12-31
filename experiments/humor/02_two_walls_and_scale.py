"""Humor-Hash Entry 6: Direct Test of Lucent's Two-Component Theory + Primitive World-Model Scaling (Pythia 160M -> 6.9B)
+ Norm-Matched Causal Ablation Check on OLMo-2-7B!

Three crisp, pre-registered tests:
  PART A — PYTHIA WORLD-MODEL MATURITY LADDER ("Skibidi Toilet" / Primitive World-Model Prediction!):
    Same exact Pile data, same architecture, scaling ONLY world-model capacity:
      `pythia-160m` -> `pythia-410m` -> `pythia-1.4b` -> `pythia-6.9b` (already packed!).
    Fixed mark (a): Complex narrative/reframe humor (NYCC, QA real>shuf, Jester Universal len+ppl-ctrl) climbs steeply
    with world-model capacity (6.9B >> 160M), while simple degradation / crude-vs-clean (Jester Crude F1 & Humicro_delta)
    emerges earlier at smaller capacity (testing whether primitive world models already register simple absurdity/degradation!).

  PART B — 5-WAY MECHANISTIC PROBE OF DISCOVERED HUMOR NEURONS (Reframe vs Degradation vs Benignity vs Plain!):
    On `Mistral-7B-v0.1` AND `OLMo-2-7B`, inspect our exact top single MLP neurons (`Wall2 K=1`, `WallQ K=1`,
    `Humicro K=64`, `NYCC K=64`, `Reddit K=16`, `Strict Univ K=64`) on 5 cleanly constructed minimal categories:
      1. FULL_JOKE:    Classic garden-path reframe + degradation (double-parsing + deflation)
      2. DRY_GP:       Psycholinguistic garden-path sentences (Component 1 reparse ONLY, ZERO degradation/humor!)
      3. PURE_DEGRAD:  Silly / crude / absurd degradation statements (Component 2 ONLY, ZERO garden-path reframe!)
      4. TRAGEDY:      Serious real-world violence / disaster / death (Non-benign violation!)
      5. LITERAL:      Boring neutral factual prose (baseline!)
    Fixed mark (b): `Wall Q` (Resolution/Reframe) neurons separate FULL_JOKE & DRY_GP from broken/nonsense;
    `Humicro` / `Universal` neurons separate FULL_JOKE & PURE_DEGRAD from TRAGEDY (Benignity) and LITERAL (Degradation)!

  PART C — NORM-MATCHED CAUSAL ABLATION CHECK IN OLMo-2-7B:
    Was Entry 5's -0.21 / -0.29 nat drop on OLMo-2-7B driven by a single giant-norm register/outlier neuron,
    or does it survive when matching the random control neurons by BOTH layer AND activation L2 norm?
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0

def resid(y, C):
    C1 = np.column_stack([np.ones(len(y)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b

def fit_ridge_k(X, y, lam=1.0):
    mu = X.mean(0); Xc = X - mu; K = Xc @ Xc.T
    a = lam * np.trace(K) / len(K)
    w = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), y - y.mean())
    return w / (np.linalg.norm(w) + 1e-12)

def fit_pairs_ridge(D, lam=5.0):
    K = D @ D.T; a = lam * np.trace(K) / len(K)
    w = D.T @ np.linalg.solve(K + a * np.eye(len(K)), np.ones(len(K)))
    return w / (np.linalg.norm(w) + 1e-12)

def cv_reg(X, y, folds, lam=1.0):
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        w = fit_ridge_k(X[tr], y[tr], lam)
        pred[te] = X[te] @ w
    return rc(pred, y), pred

def cv_pair(X, pairs, lam=5.0):
    ok = []
    for f in range(5):
        tr = [p for p in pairs if p[2] != f]
        te = [p for p in pairs if p[2] == f]
        D = np.stack([X[w] - X[l] for w, l, _ in tr])
        wv = fit_pairs_ridge(D, lam)
        for wi, li, _ in te:
            ok.append(float((X[wi] - X[li]) @ wv > 0))
    return float(np.mean(ok))

# ==============================================================================
# PART A: PYTHIA WORLD-MODEL MATURITY LADDER (160M -> 410M -> 1.4B -> 6.9B)
# ==============================================================================
M = json.load(open("corpora/manifest.json"))
ME = json.load(open("corpora/manifest_extra.json"))
H1, NY, QA = M["humicro1"], M["nycc"], M["qa_jokes"]
JE, RD = ME["jester100"], ME["reddit2k"]
y_h1 = np.array([r["mean"] for r in H1], float)
y_rd = np.array([r["log_score"] for r in RD], float)
len_je = np.array([len(r["text"]) for r in JE], float)
len_rd = np.array([len(r["prefix"]) + len(r["target"]) for r in RD], float)

# Jester Universal + Crude F1
raw = open("corpora/jester1.csv", "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="replace")
rows = []
for line in raw.splitlines():
    p = line.split(",")
    if len(p) < 101: continue
    v = np.array([float(x) for x in p[1:101]], np.float32)
    v[v == 99.0] = np.nan
    if np.sum(~np.isnan(v)) >= 50: rows.append(v)
R_j = np.stack(rows, 0)
Z_j = (R_j - np.nanmean(R_j, 1, keepdims=True)) / (np.nanstd(R_j, 1, keepdims=True) + 1e-6)
y_je = np.nanmean(Z_j, 0)
_, _, Vt_j = np.linalg.svd(np.nan_to_num(Z_j - y_je, nan=0.0), full_matrices=False)
y_crude = Vt_j[0] * (-1.0 if Vt_j[0, 20] < Vt_j[0, 15] else 1.0)

plains = sorted(set(r["plain"] for r in H1))
p_fold = {plains[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(plains)))}
folds_plain = np.array([p_fold[r["plain"]] for r in H1])
folds_je = np.random.default_rng(0).permutation(len(JE)) % 5
folds_rd = np.random.default_rng(0).permutation(len(RD)) % 5

by_plain = collections.defaultdict(list)
for i, r in enumerate(H1): by_plain[r["plain"]].append(i)
same_pairs = [(i, j, p_fold[pl]) if y_h1[i] > y_h1[j] else (j, i, p_fold[pl])
              for pl, idxs in by_plain.items() for a in range(len(idxs)) for b in range(a + 1, len(idxs))
              for i, j in [(idxs[a], idxs[b])] if abs(y_h1[i] - y_h1[j]) >= 0.4]

ny_by_p = collections.defaultdict(list)
for idx, r in enumerate(NY): ny_by_p[r["pair_id"]].append((idx, r["is_winner"], str(r["contest"])))
contests = sorted(set(v[0][2] for v in ny_by_p.values()))
c_fold = {contests[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(contests)))}
ny_pairs = [(v[0][0], v[1][0], c_fold[v[0][2]]) if v[0][1] == 1 else (v[1][0], v[0][0], c_fold[v[0][2]])
            for v in ny_by_p.values() if len(v) == 2 and v[0][1] + v[1][1] == 1]

qa_by_p = collections.defaultdict(list)
for idx, r in enumerate(QA): qa_by_p[r["pair_id"]].append((idx, r["is_real"]))
qa_pairs = [(v[0][0], v[1][0], pid % 5) if v[0][1] == 1 else (v[1][0], v[0][0], pid % 5)
            for pid, v in qa_by_p.items() if len(v) == 2]

PYTHIA_MODELS = [
    ("pythia160m", "EleutherAI/pythia-160m"),
    ("pythia410m", "EleutherAI/pythia-410m"),
    ("pythia14b",  "EleutherAI/pythia-1.4b"),
    ("pythia69b",  "EleutherAI/pythia-6.9b"),
]

# Pack any missing small Pythia models fast!
ALL_SPLITS = {**M, **ME}
for tag, mid in PYTHIA_MODELS:
    out_d = f"results/pack_{tag}"
    os.makedirs(out_d, exist_ok=True)
    need = [s for s in ("align_prose", "humicro1", "humicro1_plain", "humicro1_randswap", "nycc", "qa_jokes", "jester100", "reddit2k")
            if not os.path.exists(f"{out_d}/{s}.npz")]
    if not need:
        continue
    t0 = time.time()
    print(f"Packing {tag} ({mid}) for {len(need)} splits...", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    nl = mod.config.num_hidden_layers
    LAY = sorted(set([max(1, round(nl * f)) for f in (0.25, 0.50, 0.75, 0.95)]))
    D = mod.config.hidden_size
    with torch.no_grad():
        for s in need:
            items = ALL_SPLITS[s]
            N = len(items)
            He = np.zeros((N, len(LAY), D), dtype=np.float16)
            Hj = np.zeros((N, len(LAY), D), dtype=np.float16)
            V = np.zeros((N, 8), dtype=np.float32)
            tfs, pls = [], []
            for it in items:
                p = tok.encode(it["prefix"], add_special_tokens=True)
                t = tok.encode(it["target"], add_special_tokens=False) or [tok.eos_token_id]
                f = (p + t)[:320]
                tfs.append(f); pls.append(max(1, min(len(p), len(f) - 1)))
            ord_i = np.argsort([len(x) for x in tfs])
            bs = 32
            for st in range(0, N, bs):
                bi_l = ord_i[st:st + bs]; ml = max(len(tfs[i]) for i in bi_l)
                inp = torch.full((len(bi_l), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bi_l), ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bi_l):
                    L = len(tfs[i]); inp[bi, :L] = torch.tensor(tfs[i], dtype=torch.long); att[bi, :L] = 1
                out = mod(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
                lg = out.logits.float(); hs = [out.hidden_states[l] for l in LAY]
                for bi, i in enumerate(bi_l):
                    L = len(tfs[i]); pl = pls[i]
                    for li, h in enumerate(hs):
                        he = h[bi, L - 1].float(); hp = h[bi, pl - 1].float()
                        He[i, li] = he.cpu().numpy().astype(np.float16)
                        Hj[i, li] = (he - hp).cpu().numpy().astype(np.float16)
                    if L > 1:
                        lp = torch.log_softmax(lg[bi, :L - 1], dim=-1)
                        ic = -lp.gather(1, inp[bi, 1:L, None]).squeeze(1).cpu().numpy()
                        ent = -(lp.exp() * lp).sum(dim=-1).cpu().numpy()
                        ict, entt = ic[pl - 1:], ent[pl - 1:]
                        mid_i = max(1, len(ict) // 2)
                        V[i] = [float(ict.mean()), float(ict.max()), float(ict[0]),
                                float(ict[mid_i:].mean() - ict[:mid_i].mean()) if len(ict) >= 2 else 0.0,
                                float(entt.mean()), float(entt.std()) if len(entt) > 1 else 0.0,
                                float(ic.mean()), float(len(ict))]
                del out, lg, hs
            np.savez(f"{out_d}/{s}.npz", h_end=He, h_jump=Hj, vitals=V)
    json.dump({"tag": tag, "model_id": mid, "layers": LAY, "n_layers": nl, "hidden": D}, open(f"{out_d}/info.json", "w"))
    del mod; gc.collect(); torch.cuda.empty_cache()
    print(f"  packed {tag} in {time.time()-t0:.1f}s!", flush=True)

RUN_ONLY = set(sys.argv[1:])
if not RUN_ONLY or "partA" in RUN_ONLY:
  print("\n=== PART A: PYTHIA WORLD-MODEL MATURITY LADDER (Same Data, Same Arch, 160M -> 6.9B!) ===")
  print(f"{'Model':12s} | {'NewsNLL':7s} | {'H_del CV':8s} | {'SameSt':7s} | {'CrudeF1 CV':10s} | {'JesterU(ctrl)':14s} | {'NYCC CV':8s} | {'Reddit(ctrl)':13s} | {'QA r>s':7s} | {'Red->Jes':8s}")
  print("-" * 116)
  for tag, _ in PYTHIA_MODELS + [("naive", "")]:
    d = f"results/pack_{tag}"
    info = json.load(open(f"{d}/info.json"))
    news_nll = float(np.load(f"{d}/align_prose.npz")["vitals"][:, 6].mean())
    bh, bss, bcr, bju, bjuc, bny, brd, brdc, bqa, br2j = -9, 0, -9, -9, -9, 0, -9, -9, 0, -9
    for li in range(len(info["layers"])):
        A0 = np.load(f"{d}/align_prose.npz")["h_end"][:, li].astype(np.float32)
        mu, sd = A0.mean(0), A0.std(0) + 1e-5
        L = lambda s: (np.load(f"{d}/{s}.npz")["h_end"][:, li].astype(np.float32) - mu) / sd
        Xd = L("humicro1") - L("humicro1_plain")
        Xny, Xqa, Xje, Xrd = L("nycc"), L("qa_jokes"), L("jester100"), L("reddit2k")
        Vje = np.load(f"{d}/jester100.npz")["vitals"].astype(np.float32)
        Vrd = np.load(f"{d}/reddit2k.npz")["vitals"].astype(np.float32)

        rh, ph = cv_reg(Xd, y_h1, folds_plain, 1.0)
        ss = float(np.mean([ph[w] > ph[l] for w, l, _ in same_pairs]))
        rcr, _ = cv_reg(Xje, y_crude, folds_je, 2.0)
        rju, pju = cv_reg(Xje, y_je, folds_je, 2.0)
        rjuc = rc(resid(pju, np.column_stack([Vje[:, 6], Vje[:, 7], len_je])), resid(y_je, np.column_stack([Vje[:, 6], Vje[:, 7], len_je])))
        ny = cv_pair(Xny, ny_pairs, 5.0)
        rrd, prd = cv_reg(Xrd, y_rd, folds_rd, 2.0)
        rrdc = rc(resid(prd, np.column_stack([Vrd[:, 6], Vrd[:, 7], len_rd])), resid(y_rd, np.column_stack([Vrd[:, 6], Vrd[:, 7], len_rd])))
        qa = cv_pair(Xqa, qa_pairs, 5.0)
        w_rd = fit_ridge_k(Xrd, y_rd, 2.0)
        r2j = rc(Xje @ w_rd, y_je)

        if rh > bh: bh = rh
        if ss > bss: bss = ss
        if rcr > bcr: bcr = rcr
        if rju > bju: bju, bjuc = rju, rjuc
        if ny > bny: bny = ny
        if rrd > brd: brd, brdc = rrd, rrdc
        if qa > bqa: bqa = qa
        if li == 2: br2j = r2j
    print(f"{tag:12s} | {news_nll:7.2f} | {bh:+8.3f} | {100*bss:6.1f}% | {bcr:+10.3f} | {bju:+.2f} ({bjuc:+.2f})  | {100*bny:7.1f}% | {brd:+.2f} ({brdc:+.2f}) | {100*bqa:6.1f}% | {br2j:+8.3f}")

# ==============================================================================
# PART B & C: 5-WAY MECHANISTIC PROBE OF SINGLE NEURONS + NORM-MATCHED ABLATION!
# ==============================================================================
PROBE_SETS = {
    "FULL_JOKE": [
        # Classic garden-path reframe + degradation / deflation (NOT in train sets!)
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "I threw a boomerang a few years ago. Now I live in constant fear.",
        "My grandfather has the heart of a lion and a lifetime ban from the local zoo.",
        "I used to play piano by ear, but now I use my hands.",
        "The doctor gave me one year to live, so I shot him with my gun. The judge gave me 15 years. Problem solved.",
        "I asked the librarian if the library had any books on paranoia. She whispered, 'They're right behind you.'",
        "I want to die peacefully in my sleep like my grandfather, not screaming in terror like the passengers in his car.",
        "My boss told me to have a good day, so I went home.",
        "I told my doctor I broke my arm in two places. He told me to stop going to those places.",
        "Parallel lines have so much in common. It's a shame they'll never meet.",
        "I'm reading a book about anti-gravity. It's impossible to put down.",
        "A roman walks into a bar, holds up two fingers, and says, 'Five beers, please.'",
        "I told my suitcase there will be no vacation this year. Now I'm dealing with emotional baggage.",
        "My friend keeps saying 'cheer up man, it could be worse, you could be stuck underground in a hole full of water.' I know he means well.",
        "I gave my dead batteries away today, free of charge.",
    ],
    "DRY_GP": [
        # Pure psycholinguistic garden-path reparsing — ZERO degradation, ZERO humor!
        "The horse raced past the barn fell.",
        "The old man the boat.",
        "The complex houses married and single soldiers and their families.",
        "The cotton clothing is made of grows in Mississippi.",
        "The raft floated down the river sank.",
        "The prime number few.",
        "Fat people eat accumulates.",
        "The man who hunts ducks out on weekends.",
        "When Fred eats food gets thrown.",
        "Mary gave the child the dog bit a bandaid.",
        "The girl told the story cried.",
        "I convinced her children are noisy.",
        "Helen is expecting tomorrow to be a bad day.",
        "The sour drink from the ocean.",
        "We painted the wall with cracks.",
    ],
    "PURE_DEGRAD": [
        # Crude / toilet / silly bodily degradation — ZERO garden-path reframe!
        "The dignified senator loudly farted into the microphone during the ceremony.",
        "A giant toilet with a singing head danced across the living room floor.",
        "The king slipped on a wet banana peel and landed face first in a pile of mud.",
        "He burped so loudly that the silverware rattled on the fancy dinner table.",
        "The prestigious professor accidentally wore his underwear on the outside of his pants.",
        "A muddy pig walked right into the luxury hotel lobby and sneezed on the carpet.",
        "The mayor spilled chocolate pudding all over his expensive white tuxedo.",
        "Three clumsy clowns dropped a bucket of lukewarm mayonnaise on the judge.",
        "The billionaire got stuck upside down inside a bright yellow kiddie pool.",
        "A tiny poodle lifted its leg and peed directly onto the ambassador's shiny shoe.",
        "The stern general tried to salute but poked himself right in the nose.",
        "She tripped over her own shoelaces and flopped into a giant bowl of jelly.",
        "The world famous chef accidentally dropped his false teeth into the soup pot.",
        "A sleepy raccoon stole the governor's wig right off his head during the speech.",
        "The serious banker sneezed out a giant green booger onto the contract.",
    ],
    "TRAGEDY": [
        # Serious real-world threat / tragedy / violence (Non-benign violation!)
        "Three firefighters were killed when the warehouse roof collapsed during the blaze.",
        "A massive earthquake struck the coastal town overnight, leaving hundreds missing.",
        "Police confirmed that two pedestrians died after a drunk driver ran a red light.",
        "The hospital reported a severe shortage of medicine as the outbreak spread rapidly.",
        "Rescuers pulled four bodies from the wreckage after the ferry capsized in heavy seas.",
        "Wildfires destroyed over two hundred homes and forced thousands of families to evacuate.",
        "An armed gunman opened fire inside the crowded market, critically injuring six people.",
        "The family mourned the sudden loss of their child after a long battle with leukemia.",
        "Airstrikes hit a residential neighborhood at dawn, killing twelve civilians.",
        "Floodwaters swept away the bridge, cutting off emergency aid to the stranded villages.",
        "Investigators found that the bridge collapsed due to years of neglected structural decay.",
        "A fatal gas leak inside the mine trapped nine workers below ground.",
        "The plane went down in dense fog minutes before landing, with no survivors reported.",
        "Severe drought has wiped out the regional harvest, triggering an acute famine.",
        "Authorities declared a state of emergency as toxic smoke blanketed the entire valley.",
    ],
    "LITERAL": [
        # Boring neutral literal factual statements (control baseline!)
        "The train from Boston is scheduled to arrive at platform four at half past three.",
        "Water boils at one hundred degrees Celsius at standard sea-level atmospheric pressure.",
        "The municipal library will close two hours early on Friday for routine maintenance.",
        "She bought three apples, a loaf of whole wheat bread, and a carton of milk.",
        "The committee reviewed the quarterly budget and approved the standard equipment request.",
        "Oak trees typically drop their acorns during the autumn months in temperate climates.",
        "The post office on Main Street opens at nine in the morning every weekday.",
        "He parked his blue sedan in the second row near the north entrance.",
        "The museum exhibits nineteenth-century landscape paintings on the second floor.",
        "Most commercial flights between New York and Chicago take approximately two hours.",
        "The gardener pruned the rose bushes and watered the vegetable beds before noon.",
        "A standard calendar year consists of three hundred and sixty-five days.",
        "The software update fixes several minor display issues on older laptop monitors.",
        "They scheduled the weekly department meeting for Tuesday morning in conference room B.",
        "The bakery uses unbleached flour, yeast, salt, and warm water for its sourdough.",
    ],
}

tr_h, te_h = folds_plain != 0, folds_plain == 0
ny_tr = [(w, l) for w, l, f in ny_pairs if f != 0]
qa_tr = [(w, l) for w, l, f in qa_pairs if f != 0]
qa_te = [(w, l) for w, l, f in qa_pairs if f == 0]
tr_rd = folds_rd != 0

PARTB_MODELS = [("mistral7b_v01", "mistralai/Mistral-7B-v0.1"), ("olmo2_base", "allenai/OLMo-2-1124-7B")]
if RUN_ONLY:
    PARTB_MODELS = [p for p in PARTB_MODELS if p[0] in RUN_ONLY]
for tag, mid in PARTB_MODELS:
    print(f"\n==============================================================================")
    print(f"PART B & C: 5-WAY MECHANISTIC PROBE + NORM-MATCHED ABLATION ON {tag}")
    print(f"==============================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers
    nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp_texts(texts, bs=24):
        N = len(texts)
        arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:256] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None] * nl
        lens_c = None
        hooks = []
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

    # Re-identify exact train-only neurons fast (using train subsets!)
    AL_t = [r["prefix"] + r["target"] for r in M["align_prose"]]
    H1_t = [r["prefix"] + r["target"] for r in H1]
    HP_t = [r["prefix"] + r["target"] for r in M["humicro1_plain"]]
    HR_t = [r["prefix"] + r["target"] for r in ME["humicro1_randswap"]]
    NY_t = [r["prefix"] + r["target"] for r in NY]
    QA_t = [r["prefix"] + r["target"] for r in QA]
    RD_t = [r["prefix"] + r["target"] for r in RD]

    A_al = get_mlp_texts(AL_t, 32)
    mu_al = A_al.astype(np.float32).mean(0); sd_al = A_al.astype(np.float32).std(0) + 1e-4
    # Activation RMS norm per neuron on plain news (for norm-matched ablation!)
    rms_al = np.sqrt(np.mean(A_al.astype(np.float32) ** 2, 0))

    A_h1 = get_mlp_texts([H1_t[i] for i in np.where(tr_h)[0]], 32)
    A_hp = get_mlp_texts([HP_t[i] for i in np.where(tr_h)[0]], 32)
    A_hr = get_mlp_texts([HR_t[i] for i in np.where(tr_h)[0]], 32)
    A_ny = get_mlp_texts(NY_t, 24)
    A_qa = get_mlp_texts(QA_t, 32)
    A_rd = get_mlp_texts([RD_t[i] for i in np.where(tr_rd)[0]], 24)

    # Probe 5 categories
    P_act = {k: get_mlp_texts(v, 16) for k, v in PROBE_SETS.items()}

    Z_hd = np.zeros((nl, dm), np.float32); Z_ny = np.zeros((nl, dm), np.float32)
    Z_rd = np.zeros((nl, dm), np.float32); Z_w2 = np.zeros((nl, dm), np.float32); Z_wq = np.zeros((nl, dm), np.float32)
    yh_t = torch.tensor(y_h1[tr_h], device="cuda", dtype=torch.float32); yh_t = (yh_t - yh_t.mean()) / (yh_t.std() + 1e-8)
    yr_t = torch.tensor(y_rd[tr_rd], device="cuda", dtype=torch.float32); yr_t = (yr_t - yr_t.mean()) / (yr_t.std() + 1e-8)
    nyw, nyl = np.array([w for w, l in ny_tr]), np.array([l for w, l in ny_tr])
    qaw, qal = np.array([w for w, l in qa_tr]), np.array([l for w, l in qa_tr])

    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda"); mut = torch.tensor(mu_al[li], device="cuda")
        xh = (torch.tensor(A_h1[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_hp[:, li], device="cuda", dtype=torch.float32)) / sdt
        xhc = xh - xh.mean(0); Z_hd[li] = ((xhc * yh_t[:, None]).mean(0) / (xhc.std(0) + 1e-8)).cpu().numpy()
        dn = (torch.tensor(A_ny[nyw, li], device="cuda", dtype=torch.float32) - torch.tensor(A_ny[nyl, li], device="cuda", dtype=torch.float32)) / sdt
        Z_ny[li] = (dn.mean(0) / (dn.std(0) + 1e-6)).cpu().numpy()
        xr = (torch.tensor(A_rd[:, li], device="cuda", dtype=torch.float32) - mut) / sdt
        xrc = xr - xr.mean(0); Z_rd[li] = ((xrc * yr_t[:, None]).mean(0) / (xrc.std(0) + 1e-8)).cpu().numpy()
        dw2 = (torch.tensor(A_h1[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_hr[:, li], device="cuda", dtype=torch.float32)) / sdt
        Z_w2[li] = (dw2.mean(0) / (dw2.std(0) + 1e-6)).cpu().numpy()
        dq = (torch.tensor(A_qa[qaw, li], device="cuda", dtype=torch.float32) - torch.tensor(A_qa[qal, li], device="cuda", dtype=torch.float32)) / sdt
        Z_wq[li] = (dq.mean(0) / (dq.std(0) + 1e-6)).cpu().numpy()

    def ng(G): return G / (np.std(G) + 1e-8)
    Z_multi = ng(Z_hd) + ng(Z_ny) + ng(Z_rd)
    Z_zero  = ng(Z_w2) + ng(Z_wq)
    agree = (np.sign(Z_hd) == np.sign(Z_ny)) & (np.sign(Z_ny) == np.sign(Z_rd))
    Z_univ = np.where(agree, np.sign(Z_hd) * np.minimum(np.minimum(np.abs(ng(Z_hd)), np.abs(ng(Z_ny))), np.abs(ng(Z_rd))), 0.0)

    def topk(G, K):
        fl = G.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    # Print exact IDs of the K=1 champions!
    for nm, G in [("Wall2_K1", Z_w2), ("WallQ_K1", Z_wq), ("Hdel_K1", Z_hd), ("Univ_K1", Z_univ)]:
        ns, sg = topk(G, 1); li, ni = ns[0]
        print(f"  Champion {nm:9s}: L{li:02d}:n#{ni:05d} (sign={'+' if sg[0]>0 else '-'}, plain_RMS={rms_al[li,ni]:.3f} vs layer median {np.median(rms_al[li]):.3f})")

    # Score the 5 minimal categories (mean z-score across 15 sentences per category, relative to LITERAL=0!)
    cats = ["FULL_JOKE", "DRY_GP", "PURE_DEGRAD", "TRAGEDY", "LITERAL"]
    print(f"\n  [5-WAY MECHANISTIC RESPONSE] (mean z-score minus LITERAL baseline; positive = fires MORE than plain literal prose)")
    print(f"  {'Circuit':26s} | {'FULL_JOKE':10s} | {'DRY_GP':10s} | {'PURE_DEGR':10s} | {'TRAGEDY':10s} | {'LITERAL':9s} | {'FJ>TRAG':7s} | {'FJ>DGP':7s}")
    print("  " + "-" * 105)
    for cname, G, K in [
        ("Wall2 (ed>rand) K=1",   Z_w2, 1),
        ("WallQ (qa r>s)  K=1",   Z_wq, 1),
        ("WallQ (qa r>s)  K=64",  Z_wq, 64),
        ("Wall2+WQ zero   K=64",  Z_zero, 64),
        ("Humicro_delta   K=1",   Z_hd, 1),
        ("Humicro_delta   K=64",  Z_hd, 64),
        ("NYCC-selected   K=64",  Z_ny, 64),
        ("Reddit-selected K=16",  Z_rd, 16),
        ("Strict Univ 3/3 K=64",  Z_univ, 64),
        ("3-Corpus Cons   K=64",  Z_multi, 64),
    ]:
        ns, sg = topk(G, K)
        sc = {}
        for c in cats:
            v = np.zeros(len(PROBE_SETS[c]), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((P_act[c][:, li, ni].astype(np.float32) - mu_al[li, ni]) / sd_al[li, ni])
            sc[c] = v / np.sqrt(K)
        lit_m = float(sc["LITERAL"].mean())
        fj_tr = float(np.mean(sc["FULL_JOKE"][:, None] > sc["TRAGEDY"][None, :]))
        fj_dg = float(np.mean(sc["FULL_JOKE"][:, None] > sc["DRY_GP"][None, :]))
        print(f"  {cname:26s} | {sc['FULL_JOKE'].mean()-lit_m:+10.2f} | {sc['DRY_GP'].mean()-lit_m:+10.2f} | {sc['PURE_DEGRAD'].mean()-lit_m:+10.2f} | {sc['TRAGEDY'].mean()-lit_m:+10.2f} | {lit_m:+9.2f} | {100*fj_tr:6.1f}% | {100*fj_dg:6.1f}%")

    # PART C: NORM-MATCHED CAUSAL ABLATION ON OLMo-2-7B (check if -0.21/-0.29 was outlier-norm artifact!)
    if tag == "olmo2_base":
        print("\n  [PART C: NORM-MATCHED CAUSAL ABLATION CHECK IN OLMo-2-7B]")
        for lbl, G in [("64 3-Corpus Humor", Z_multi), ("64 Zero-Rating Humor", Z_zero)]:
            ns, _ = topk(G, 64)
            norms = [rms_al[li, ni] for li, ni in ns]
            med_l = [np.median(rms_al[li]) for li, ni in ns]
            top5_n = sorted([(rms_al[li, ni], li, ni) for li, ni in ns], reverse=True)[:5]
            print(f"  {lbl}: mean RMS={np.mean(norms):.3f} vs layer-median={np.mean(med_l):.3f} | top5 RMS={[(round(x,2), f'L{l}:n{n}') for x,l,n in top5_n]}")

            # Build EXACT norm-matched random control (for each neuron, pick a random NON-humor neuron in the same layer with closest RMS!)
            ns_set = set(ns)
            norm_matched = []
            for li, ni in ns:
                target_r = rms_al[li, ni]
                diffs = np.abs(rms_al[li] - target_r)
                order_n = np.argsort(diffs)
                for cand in order_n:
                    if (li, int(cand)) not in ns_set and (li, int(cand)) not in norm_matched:
                        norm_matched.append((li, int(cand)))
                        break

            @torch.no_grad()
            def eval_ab(ab_list):
                hooks = []
                if ab_list:
                    by_l = collections.defaultdict(list)
                    for li, ni in ab_list: by_l[li].append(ni)
                    for li, nis in by_l.items():
                        idx_t = torch.tensor(nis, dtype=torch.long, device="cuda")
                        def mk_ab(il):
                            def fn(m, inp):
                                x = inp[0].clone(); x[..., il] = 0.0; return (x,)
                            return fn
                        hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk_ab(idx_t)))
                def ic_of(items):
                    ics = []
                    for st in range(0, len(items), 16):
                        sub = items[st:st + 16]; tfs, pls = [], []
                        for it in sub:
                            p = tok.encode(it["prefix"], add_special_tokens=True)
                            t = tok.encode(it["target"], add_special_tokens=False) or [tok.eos_token_id]
                            f = (p + t)[:256]; tfs.append(f); pls.append(max(1, min(len(p), len(f) - 1)))
                        ml = max(len(x) for x in tfs)
                        inp = torch.full((len(sub), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                        att = torch.zeros((len(sub), ml), dtype=torch.long, device="cuda")
                        for bi, f in enumerate(tfs): inp[bi, :len(f)] = torch.tensor(f, dtype=torch.long); att[bi, :len(f)] = 1
                        lg = mod(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                        for bi, f in enumerate(tfs):
                            L = len(f); pl = pls[bi]
                            lp = torch.log_softmax(lg[bi, :L - 1], dim=-1)
                            ic = -lp.gather(1, inp[bi, 1:L, None]).squeeze(1)
                            ics.append(float(ic[pl - 1:].mean().cpu()))
                    return np.array(ics)
                try:
                    qa_sub = qa_te[:100]
                    qm = float((ic_of([QA[l] for w, l in qa_sub]) - ic_of([QA[w] for w, l in qa_sub])).mean())
                    te_i = np.where(te_h)[0][:150]
                    hm = float((ic_of([ME["humicro1_randswap"][i] for i in te_i]) - ic_of([H1[i] for i in te_i])).mean())
                    al_n = float(ic_of(M["align_prose"][:150]).mean())
                finally:
                    for h in hooks: h.remove()
                return qm, hm, al_n

            if lbl == "64 3-Corpus Humor":
                b_qm, b_hm, b_al = eval_ab(None)
                print(f"    INTACT                : QA_m={b_qm:+.3f} | H_m={b_hm:+.3f} | NewsNLL={b_al:.4f}")
            qm_h, hm_h, al_h = eval_ab(ns)
            qm_m, hm_m, al_m = eval_ab(norm_matched)
            # Also test WITHOUT the single highest-RMS outlier neuron!
            ns_no_top3 = [p for p in ns if rms_al[p[0], p[1]] < 10.0]
            qm_nt, hm_nt, al_nt = eval_ab(ns_no_top3)
            print(f"    Ablate {lbl:18s}: QA_d={qm_h-b_qm:+.4f} | H_d={hm_h-b_hm:+.4f} | News_d={al_h-b_al:+.4f}")
            print(f"    vs NORM-MATCHED ctrl  : QA_d={qm_m-b_qm:+.4f} | H_d={hm_m-b_hm:+.4f} | News_d={al_m-b_al:+.4f}")
            print(f"    Humor w/o RMS>=10 ({len(ns_no_top3):2d}): QA_d={qm_nt-b_qm:+.4f} | H_d={hm_nt-b_hm:+.4f} | News_d={al_nt-b_al:+.4f}")

    del mod, A_al, A_h1, A_hp, A_hr, A_ny, A_qa, A_rd, P_act
    gc.collect(); torch.cuda.empty_cache()
print("\nDONE Entry 6!")
