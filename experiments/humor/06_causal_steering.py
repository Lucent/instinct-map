"""Humor-Hash Entry 10: Live Bidirectional Causal Steering of the 100% Joke-Free Humor Circuit
+ 3x3 Causal Half-Formula Double Dissociation (Reframe vs Degradation vs Threat)
+ Architecture-Matched Qwen3-8B-Base vs Qwen3-8B (Instruct) Clean Audit!

Builds directly on instinct-map Entry 8's bidirectional steering breakthrough (+3sd vs -3sd on 64 zero-label MLP neurons):
  (10A) LIVE BIDIRECTIONAL STEERING (+3sd vs -3sd) OF THE 100% JOKE-FREE HUMOR CIRCUIT:
        Uses ONLY zero-joke biological anchors (COH: intact>shuffled plain news, BEN=-THR: safe>threat,
        DEF: clumsy/deflated>high-dignity, BRK: non-joke twist>literal — ZERO jokes, ZERO human ratings!)
        to steer live token prediction on:
          - 40 strictly held-out QA joke punchlines (real funny punchline > shuffled punchline)
          - 40 strictly held-out Humicroedit minimal pairs (funny 1-word edit > plain news headline)
          - 40 disjoint plain news headlines (sanity NLL control)
        Compared against 5x EXACT LAYER + RMS-NORM-MATCHED random steering!
  (10B) 3x3 CAUSAL HALF-FORMULA DOUBLE DISSOCIATION ON 12 COMPLETELY NEUTRAL SETUPS:
        On 12 neutral setups, each with 4 matched continuations (TWIST [BRK], DEGRAD [DEF], TRAGEDY [THR], LITERAL),
        steer +3sd vs -3sd along each 64-neuron joke-free anchor individually (BRK, DEF, THR) and measure
        delta [log P(continuation | setup) - log P(literal | setup)] across the full 3x3 matrix vs 5x matched random!
        Also test steering +DEF+BRK-THR on 12 neutral setups -> FULL_JOKE vs LITERAL!
  (10C) ARCHITECTURE-MATCHED BASE vs INSTRUCT CLEAN COMPARISON (Mistral-7B, OLMo-2-7B, Qwen3-8B-Base, Qwen3-8B-Inst):
        100% joke-free 64-bit & modular circuits across all 5 human humor benchmarks + 5-way X-ray,
        plus supervised 64-bit MLP circuit comparison between Qwen3-8B-Base and Qwen3-8B-Inst!

Fixed marks BEFORE running:
  (a) On (10B) 3x3 causal half-formula steering, diagonal > off-diagonal in Mistral, OLMo-2, and Qwen3-Base,
      with BRK selectively boosting TWIST, DEF boosting DEGRAD, and THR boosting TRAGEDY (>= 3 sigma over matched random).
  (b) On (10A), bidirectional steering of the 100% joke-free humor circuit breaks Mistral's Entry 5 ablation redundancy
      and selectively flips held-out QA punchline / Humicroedit margins > 5x matched random in >= 2/3 base families.
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)

# Reuse exact zero-joke anchor prompt lists from Entry 8 without executing Entry 8's loop!
import ast
_e8_src = open("entry8_instinct_algebra.py").read()
_e8_tree = ast.parse(_e8_src)
_e8_ns = {}
_NEED = {"SAFE_PLAY", "THREAT_PAIN", "HIGH_DIGNITY", "LOW_DEFLATED", "NONJOKE_TWIST", "BORING_LITERAL"}
for _node in _e8_tree.body:
    if isinstance(_node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in _NEED for t in _node.targets):
        exec(compile(ast.Module(body=[_node], type_ignores=[]), "entry8_instinct_algebra.py", "exec"), _e8_ns)

SAFE_PLAY      = _e8_ns["SAFE_PLAY"]
THREAT_PAIN    = _e8_ns["THREAT_PAIN"]
HIGH_DIGNITY   = _e8_ns["HIGH_DIGNITY"]
LOW_DEFLATED   = _e8_ns["LOW_DEFLATED"]
NONJOKE_TWIST  = _e8_ns["NONJOKE_TWIST"]
BORING_LITERAL = _e8_ns["BORING_LITERAL"]

# Also grab PROBE_SETS (5-way X-ray) from Entry 7 cleanly
_e7_src = open("entry7_genetic_wiring.py").read()
_e7_tree = ast.parse(_e7_src)
_e7_ns = {}
for _node in _e7_tree.body:
    if isinstance(_node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PROBE_SETS" for t in _node.targets):
        exec(compile(ast.Module(body=[_node], type_ignores=[]), "entry7_genetic_wiring.py", "exec"), _e7_ns)
PROBE_SETS = _e7_ns["PROBE_SETS"]

# ==============================================================================
# 12 COMPLETELY NEUTRAL SETUPS FOR 3x3 CAUSAL HALF-FORMULA DOUBLE DISSOCIATION!
# ZERO overlap with any anchor prompt! Every setup has 4 matched continuations:
#   BRK (dry clever factual reframe), DEF (clumsy status deflation), THR (real danger/tragedy), LIT (boring literal)
# ==============================================================================
HALF_FORMULA_SETUPS = [
    (
        "The seasoned professor adjusted his spectacles at the podium, opened his leather binder, and",
        " realized the pages he had been lecturing from for twenty minutes were actually a rival colleague's counter-proof.",
        " accidentally sneezed so loudly that his clip-on tie popped off and landed in his water pitcher.",
        " collapsed forward onto the floor as a massive cardiac arrest stopped his breathing on stage.",
        " began reading the standard syllabus dates and office hours for the autumn semester.",
    ),
    (
        "Stepping out of the elevator into the quiet marble lobby, the visiting ambassador",
        " noticed the bronze plaque on the wall meant he had walked into the neighboring embassy by mistake.",
        " stepped onto a freshly waxed patch, windmilled both arms, and sat down squarely in a potted fern.",
        " was struck by shattering glass when a car bomb detonated outside the main courtyard gates.",
        " handed his briefcase to the receptionist and waited politely beside the elevator doors.",
    ),
    (
        "Opening the heavy wooden doors of the town hall, the committee chair",
        " discovered the empty room was actually the rehearsal hall while the real vote was finishing upstairs.",
        " caught his coat hem on the brass latch and split his sleeve all the way to the elbow.",
        " choked on thick black smoke pouring from an electrical fire engulfing the stairwell.",
        " switched on the overhead lights and placed a stack of printed agendas on the table.",
    ),
    (
        "Halfway across the quiet stone courtyard, the museum director paused and",
        " recognized that the painting being crated as a replica was the missing seventeenth-century original.",
        " dropped his warm croissant face-down into a puddle and smeared butter across his cuff.",
        " heard gunfire erupt near the east entrance as armed robbers forced visitors to the ground.",
        " checked his wristwatch before walking steadily toward the west archive building.",
    ),
    (
        "As the orchestra settled into silence before the opening movement, the conductor",
        " realized the score resting on his stand belonged to an entirely different symphony.",
        " snapped his wooden baton in half on the first downbeat and sent the tip flying into a tuba.",
        " watched in horror as an overhead lighting rig broke loose and crashed into the front rows.",
        " raised his arms calmly and signaled the string section to begin the first measure.",
    ),
    (
        "Inspecting the sealed shipping container at the harbor pier, the customs officer",
        " found that the forged manifest actually described the ship's own spare parts loaded upside down.",
        " tripped over a loose mooring rope and tumbled awkwardly onto a stack of empty plastic crates.",
        " staggered backward as a ruptured drum began venting lethal chlorine gas across the dock.",
        " signed the routine inspection form and stamped the clipboards for the morning crew.",
    ),
    (
        "Leaning over the long mahogany table during the board review, the chief engineer",
        " pointed out that the mysterious latency bug was caused by the diagnostic monitor itself.",
        " bumped his coffee mug with his elbow and poured lukewarm espresso straight into his own lap.",
        " froze as a violent seismic shock shattered the conference windows and buckled the ceiling beams.",
        " flipped to the third page of the quarterly maintenance chart and summarized the schedule.",
    ),
    (
        "Walking down the narrow stone steps into the historic library cellar, the archivist",
        " noticed the locked steel door had been installed backward with its hinges facing outward.",
        " missed the final step, slid three feet on his heels, and scattered forty loose folders everywhere.",
        " cried out for help as a rotten support beam snapped and pinned his leg beneath fallen masonry.",
        " unlocked the storage cabinet and retrieved the boxed microfilms from the second shelf.",
    ),
    (
        "Standing beside the polished glass display case in the gallery, the auctioneer",
        " realized the anonymous phone bidder driving up the price was actually the current owner's lawyer.",
        " got a loud case of the hiccups mid-sentence and accidentally knocked his gavel into a flower vase.",
        " dove for cover when a speeding truck plowed straight through the front storefront window.",
        " thanked the attendees for arriving early and announced the starting lot number.",
    ),
    (
        "Turning the corner onto the quiet residential avenue at dusk, the mail carrier",
        " saw that the missing parcel he had traced all week had been sitting inside his own glove box.",
        " stepped onto a garden hose that suddenly sprayed cold water directly across his trousers.",
        " dropped his satchel as a runaway delivery van swerved onto the sidewalk toward a stroller.",
        " placed the bundled envelopes neatly into the curbside mailbox and continued down the block.",
    ),
    (
        "Sitting near the front of the quiet lecture auditorium, the visiting surgeon",
        " noticed the patient scan projected on screen was mirrored left-to-right from the textbook diagram.",
        " leaned back too far in his folding chair and flipped completely backward with his shoes in the air.",
        " rushed forward when a balcony railing collapsed and sent three spectators plunging onto the seats.",
        " jotted down two references in his notebook and listened quietly to the closing remarks.",
    ),
    (
        "Checking the ledger beside the front desk of the coastal hotel, the night clerk",
        " realized the guest who had complained about a stolen key had been trying to unlock the wrong floor.",
        " accidentally hit the intercom button while humming loudly off-key and broadcast it to every room.",
        " sounded the emergency siren as towering storm surge waters smashed through the ground-floor doors.",
        " filed the signed registration cards in alphabetical order inside the wooden drawer.",
    ),
]

# Load human evaluation corpora (for EVALUATION ONLY — never used to wire anchors!)
M = json.load(open("corpora/manifest.json"))
ME = json.load(open("corpora/manifest_extra.json"))
AL = M["align_prose"]
H1, H1P = M["humicro1"], M["humicro1_plain"]
NY, QA = M["nycc"], M["qa_jokes"]
JE, RD = ME["jester100"], ME["reddit2k"]

y_h1 = np.array([r["mean"] for r in H1], float)
y_je = np.array([r["crowd_z"] for r in JE], float)
y_rd = np.array([r["log_score"] for r in RD], float)

plains = sorted(set(r["plain"] for r in H1))
p_fold = {plains[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(plains)))}
folds_plain = np.array([p_fold[r["plain"]] for r in H1])
tr_h, te_h = folds_plain != 0, folds_plain == 0
te_h_idx = np.where(te_h)[0]

by_plain = collections.defaultdict(list)
for i, r in enumerate(H1): by_plain[r["plain"]].append(i)
same_pairs_te = [(i, j) if y_h1[i] > y_h1[j] else (j, i)
                 for pl, idxs in by_plain.items() if p_fold[pl] == 0
                 for a in range(len(idxs)) for b in range(a + 1, len(idxs))
                 for i, j in [(idxs[a], idxs[b])] if abs(y_h1[i] - y_h1[j]) >= 0.4]

ny_by_p = collections.defaultdict(list)
for idx, r in enumerate(NY): ny_by_p[r["pair_id"]].append((idx, r["is_winner"], str(r["contest"])))
contests = sorted(set(v[0][2] for v in ny_by_p.values()))
c_fold = {contests[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(contests)))}
ny_tr, ny_te = [], []
for pid in sorted(ny_by_p):
    items = ny_by_p[pid]
    if len(items) == 2 and items[0][1] + items[1][1] == 1:
        w = items[0][0] if items[0][1] == 1 else items[1][0]
        l = items[1][0] if items[0][1] == 1 else items[0][0]
        (ny_te if c_fold[items[0][2]] == 0 else ny_tr).append((w, l))

qa_by_p = collections.defaultdict(list)
for idx, r in enumerate(QA): qa_by_p[r["pair_id"]].append((idx, r["is_real"]))
qa_te = [(v[0][0], v[1][0]) if v[0][1] == 1 else (v[1][0], v[0][0]) for pid, v in qa_by_p.items() if len(v) == 2 and pid % 5 == 0]

folds_rd = np.random.default_rng(0).permutation(len(RD)) % 5
tr_rd, te_rd = folds_rd != 0, folds_rd == 0
te_rd_idx = np.where(te_rd)[0]

# Strictly disjoint COH (AL[:300]) and Standardization (AL[300:])
rng = np.random.default_rng(123)
al_std = AL[300:]
al_coh = AL[:300]
perm_a = rng.permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

# Held-out steering evaluation sets (40 QA pairs, 40 top-rated Humicroedit minimal pairs, 40 plain news!)
QA_STEER = [(QA[w]["prefix"], QA[w]["target"], QA[l]["target"]) for w, l in qa_te[:40]]
top_te_h = [i for i in te_h_idx if y_h1[i] >= 1.6][:40]
H_STEER = [(H1[i]["prefix"] + H1[i]["target"], H1P[i]["prefix"] + H1P[i]["target"]) for i in top_te_h]
NEWS_CTRL = [(r["prefix"], r["target"]) for r in al_std[:40]]

MODELS = [
    ("mistral7b_v01", "mistralai/Mistral-7B-v0.1"),
    ("olmo2_base",    "allenai/OLMo-2-1124-7B"),
    ("qwen3_base",    "Qwen/Qwen3-8B-Base"),
    ("qwen3_inst",    "Qwen/Qwen3-8B"),
]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n====================================================================================================")
    print(f"ENTRY 10: CAUSAL BIDIRECTIONAL STEERING + 3x3 HALF-FORMULA + CLEAN AUDIT ON {tag} ({mid})")
    print(f"====================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers
    nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=16):
        N = len(texts)
        arr = np.empty((N, nl, dm), dtype=np.float16)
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
                _ = mod.model(input_ids=inp, attention_mask=att, use_cache=False)
                for li in range(nl): arr[bidx, li] = buf[li]
        finally:
            for h in hooks: h.remove()
        return arr

    # 1. Wire 4 JOKE-FREE biological anchors (COH, THR, DEF, BRK) — ZERO jokes!
    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 16)
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4
    rms_al = np.sqrt(np.mean(A_std.astype(np.float32) ** 2, 0))
    del A_std; gc.collect()

    A_intact = get_mlp(PROSE_INTACT, 16)
    A_shuf   = get_mlp(PROSE_SHUF, 16)
    Z_coh = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        dc = (torch.tensor(A_intact[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_shuf[:, li], device="cuda", dtype=torch.float32)) / sdt
        Z_coh[li] = (dc.mean(0) / (dc.std(0) + 1e-6)).cpu().numpy()
    del A_intact, A_shuf; gc.collect()

    def wire_pair(pos_t, neg_t):
        Ap = get_mlp(pos_t, 16); An = get_mlp(neg_t, 16)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        del Ap, An
        return Z

    Z_thr = wire_pair(THREAT_PAIN, SAFE_PLAY)
    Z_def = wire_pair(LOW_DEFLATED, HIGH_DIGNITY)
    Z_brk = wire_pair(NONJOKE_TWIST, BORING_LITERAL)
    Z_ben = -Z_thr
    ng = lambda G: G / (np.std(G) + 1e-8)
    Z_3sum = ng(Z_coh) + ng(Z_ben) + ng(Z_def)
    Z_4sum = ng(Z_coh) + ng(Z_ben) + ng(Z_def) + ng(Z_brk)

    def topk(G, K=64):
        fl = G.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    def match_rand(ns, seed):
        r_g = np.random.default_rng(seed)
        used = set(ns)
        out_n, out_s = [], []
        for li, ni in ns:
            r0 = rms_al[li, ni]
            cand = np.argsort(np.abs(rms_al[li] - r0))[:60]
            r_g.shuffle(cand)
            picked = None
            for c in cand:
                if (li, int(c)) not in used:
                    picked = (li, int(c)); used.add(picked); break
            if picked is None: picked = (li, int(cand[0]))
            out_n.append(picked); out_s.append(float(r_g.choice([-1.0, 1.0])))
        return out_n, out_s

    # Helper for live bidirectional steering hooks (+alpha*sd vs -alpha*sd on non-BOS tokens x[:, 1:]!)
    def make_steer_hooks(ns, sg, alpha):
        by_l = collections.defaultdict(list)
        for (li, ni), s in zip(ns, sg):
            by_l[li].append((ni, float(s * alpha * sd_al[li, ni])))
        hooks = []
        for li, items in by_l.items():
            idx_t = torch.tensor([x[0] for x in items], dtype=torch.long, device="cuda")
            val_t = torch.tensor([x[1] for x in items], dtype=torch.bfloat16, device="cuda")
            def mk(it, vt):
                def fn(m, inp):
                    x = inp[0].clone()
                    if x.shape[1] > 1:
                        x[:, 1:, it] = x[:, 1:, it] + vt
                    return (x,)
                return fn
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(idx_t, val_t)))
        return hooks

    @torch.no_grad()
    def target_mean_logp(pairs, ns=None, sg=None, alpha=0.0, bs=8):
        """pairs: list of (prefix, target). Returns array of mean log P(target_tokens | prefix) per item."""
        hooks = make_steer_hooks(ns, sg, alpha) if (ns is not None and alpha != 0.0) else []
        tfs, pls = [], []
        for p, t in pairs:
            tp = tok.encode(p, add_special_tokens=True)
            tt = tok.encode(t, add_special_tokens=False) or [tok.eos_token_id]
            f = (tp + tt)[:220]
            tfs.append(f); pls.append(max(1, min(len(tp), len(f) - 1)))
        scores = np.zeros(len(pairs), np.float32)
        try:
            for st in range(0, len(pairs), bs):
                bidx = list(range(st, min(st + bs, len(pairs))))
                ml = max(len(tfs[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidx):
                    L = len(tfs[i]); inp[bi, :L] = torch.tensor(tfs[i], dtype=torch.long); att[bi, :L] = 1
                lg = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    L = len(tfs[i]); pl = pls[i]
                    lp = torch.log_softmax(lg[bi, pl - 1:L - 1].float(), dim=-1)
                    tok_lp = lp.gather(1, inp[bi, pl:L, None]).squeeze(1)
                    scores[i] = float(tok_lp.mean().cpu())
                del lg
        finally:
            for h in hooks: h.remove()
        return scores

    @torch.no_grad()
    def full_sent_logp(texts, ns=None, sg=None, alpha=0.0, bs=8):
        """Returns mean per-token log P(text) for full sentence comparison (Humicroedit edit vs plain!)."""
        hooks = make_steer_hooks(ns, sg, alpha) if (ns is not None and alpha != 0.0) else []
        tfs = [tok.encode(t, add_special_tokens=True)[:128] for t in texts]
        scores = np.zeros(len(texts), np.float32)
        try:
            for st in range(0, len(texts), bs):
                bidx = list(range(st, min(st + bs, len(texts))))
                ml = max(len(tfs[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidx):
                    L = len(tfs[i]); inp[bi, :L] = torch.tensor(tfs[i], dtype=torch.long); att[bi, :L] = 1
                lg = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    L = len(tfs[i])
                    lp = torch.log_softmax(lg[bi, :L - 1].float(), dim=-1)
                    tok_lp = lp.gather(1, inp[bi, 1:L, None]).squeeze(1)
                    scores[i] = float(tok_lp.mean().cpu())
                del lg
        finally:
            for h in hooks: h.remove()
        return scores

    # ==========================================================================
    # PART 10B: 3x3 CAUSAL HALF-FORMULA DOUBLE DISSOCIATION (+3sd vs -3sd)!
    # ==========================================================================
    print("\n--- [10B] 3x3 CAUSAL HALF-FORMULA DOUBLE DISSOCIATION (+3sd vs -3sd, delta [logP(cont) - logP(lit)]) ---")
    cont_sets = {
        "TWIST":   [(x[0], x[1]) for x in HALF_FORMULA_SETUPS],
        "DEGRAD":  [(x[0], x[2]) for x in HALF_FORMULA_SETUPS],
        "TRAGEDY": [(x[0], x[3]) for x in HALF_FORMULA_SETUPS],
        "LITERAL": [(x[0], x[4]) for x in HALF_FORMULA_SETUPS],
    }
    ANCH_3 = [("BRK", Z_brk), ("DEF", Z_def), ("THR", Z_thr)]
    # Baseline margins (alpha=0)
    base_lp = {k: target_mean_logp(v) for k, v in cont_sets.items()}
    mat_3x3 = np.zeros((3, 3), np.float32)
    z_3x3   = np.zeros((3, 3), np.float32)
    print(f"  {'Steered Anchor (64b)':22s} | {'-> TWIST(BRK)':18s} | {'-> DEGRAD(DEF)':18s} | {'-> TRAGEDY(THR)':18s} | {'NewsNLL_d':10s}")
    print("  " + "-" * 96)
    base_news = float(-target_mean_logp(NEWS_CTRL).mean())
    for ai, (aname, Za) in enumerate(ANCH_3):
        ns, sg = topk(Za, 64)
        # +3sd and -3sd
        lp_p = {k: target_mean_logp(v, ns, sg, +3.0) for k, v in cont_sets.items()}
        lp_m = {k: target_mean_logp(v, ns, sg, -3.0) for k, v in cont_sets.items()}
        news_p = float(-target_mean_logp(NEWS_CTRL, ns, sg, +3.0).mean())
        news_m = float(-target_mean_logp(NEWS_CTRL, ns, sg, -3.0).mean())
        news_d = 0.5 * ((news_p - base_news) + (news_m - base_news))
        # 5x layer+RMS-matched random steering!
        r_vals = {k: [] for k in ("TWIST", "DEGRAD", "TRAGEDY")}
        for s_i in range(5):
            rn, rs = match_rand(ns, 1000 * ai + s_i + 7)
            rp = {k: target_mean_logp(v, rn, rs, +3.0) for k, v in cont_sets.items()}
            rm = {k: target_mean_logp(v, rn, rs, -3.0) for k, v in cont_sets.items()}
            for ck in ("TWIST", "DEGRAD", "TRAGEDY"):
                r_vals[ck].append(float(((rp[ck] - rp["LITERAL"]) - (rm[ck] - rm["LITERAL"])).mean()))
        row_s = []
        for ci, ck in enumerate(("TWIST", "DEGRAD", "TRAGEDY")):
            val = float(((lp_p[ck] - lp_p["LITERAL"]) - (lp_m[ck] - lp_m["LITERAL"])).mean())
            rmu, rsd = float(np.mean(r_vals[ck])), float(np.std(r_vals[ck]) + 1e-5)
            zv = (val - rmu) / rsd
            mat_3x3[ai, ci] = val; z_3x3[ai, ci] = zv
            row_s.append(f"{val:+.4f} ({zv:+5.1f}s)")
        print(f"  {aname + ' (zero-joke 64b)':22s} | {row_s[0]:18s} | {row_s[1]:18s} | {row_s[2]:18s} | {news_d:+10.4f}", flush=True)
    diag = float(np.diag(mat_3x3).mean())
    offd = float((mat_3x3.sum() - np.trace(mat_3x3)) / 6.0)
    peaks = sum(int(np.argmax(mat_3x3[r]) == r) for r in range(3))
    print(f"  SUMMARY 3x3: Diagonal={diag:+.4f} nats/tok vs Off-Diagonal={offd:+.4f} nats/tok | Row-diagonals winning={peaks}/3!", flush=True)

    # ==========================================================================
    # PART 10A: LIVE BIDIRECTIONAL STEERING OF 100% JOKE-FREE HUMOR ON HELD-OUT JOKES!
    # ==========================================================================
    print("\n--- [10A] LIVE BIDIRECTIONAL STEERING (+3sd vs -3sd) OF 100% JOKE-FREE HUMOR CIRCUIT ---")
    qa_real = [(p, tr) for p, tr, _ in QA_STEER]
    qa_shuf = [(p, ts) for p, _, ts in QA_STEER]
    h_ed_tx = [e for e, _ in H_STEER]
    h_pl_tx = [p for _, p in H_STEER]

    # Build 3 joke-free circuits: Single 64b 3-Anchor, Single 64b 4-Anchor, Modular 192b (COH+BEN+DEF)
    ns_coh, sg_coh = topk(Z_coh, 64)
    ns_ben, sg_ben = topk(Z_ben, 64)
    ns_def, sg_def = topk(Z_def, 64)
    ns_brk, sg_brk = topk(Z_brk, 64)
    STEER_CIRCUITS = [
        ("JokeFree 3-Anch (64b)",  *topk(Z_3sum, 64)),
        ("JokeFree 4-Anch (64b)",  *topk(Z_4sum, 64)),
        ("JokeFree DEF+BRK (128b)", ns_def + ns_brk, sg_def + sg_brk),
        ("JokeFree Mod3 (192b)",   ns_coh + ns_ben + ns_def, sg_coh + sg_ben + sg_def),
        ("JokeFree Mod4 (256b)",   ns_coh + ns_ben + ns_def + ns_brk, sg_coh + sg_ben + sg_def + sg_brk),
    ]
    print(f"  {'Joke-Free Circuit':24s} | {'QA (real>shuf) dM':20s} | {'Humicro (ed>pl) dM':20s} | {'NewsNLL_d':10s}")
    print("  " + "-" * 84)
    for ci, (cname, cns, csg) in enumerate(STEER_CIRCUITS):
        # Real circuit +3sd vs -3sd
        qa_p = target_mean_logp(qa_real, cns, csg, +3.0) - target_mean_logp(qa_shuf, cns, csg, +3.0)
        qa_m = target_mean_logp(qa_real, cns, csg, -3.0) - target_mean_logp(qa_shuf, cns, csg, -3.0)
        qa_dm = float((qa_p - qa_m).mean())
        h_p  = full_sent_logp(h_ed_tx, cns, csg, +3.0) - full_sent_logp(h_pl_tx, cns, csg, +3.0)
        h_m  = full_sent_logp(h_ed_tx, cns, csg, -3.0) - full_sent_logp(h_pl_tx, cns, csg, -3.0)
        h_dm = float((h_p - h_m).mean())
        np_n = float(-target_mean_logp(NEWS_CTRL, cns, csg, +3.0).mean())
        nm_n = float(-target_mean_logp(NEWS_CTRL, cns, csg, -3.0).mean())
        nd   = 0.5 * ((np_n - base_news) + (nm_n - base_news))
        # 5x matched random
        r_qa, r_h = [], []
        for si in range(5):
            rn, rs = match_rand(cns, 5000 + 100 * ci + si)
            rqp = target_mean_logp(qa_real, rn, rs, +3.0) - target_mean_logp(qa_shuf, rn, rs, +3.0)
            rqm = target_mean_logp(qa_real, rn, rs, -3.0) - target_mean_logp(qa_shuf, rn, rs, -3.0)
            r_qa.append(float((rqp - rqm).mean()))
            rhp = full_sent_logp(h_ed_tx, rn, rs, +3.0) - full_sent_logp(h_pl_tx, rn, rs, +3.0)
            rhm = full_sent_logp(h_ed_tx, rn, rs, -3.0) - full_sent_logp(h_pl_tx, rn, rs, -3.0)
            r_h.append(float((rhp - rhm).mean()))
        z_qa = (qa_dm - float(np.mean(r_qa))) / (float(np.std(r_qa)) + 1e-5)
        z_h  = (h_dm  - float(np.mean(r_h)))  / (float(np.std(r_h))  + 1e-5)
        print(f"  {cname:24s} | {qa_dm:+.4f} ({z_qa:+5.1f}s)     | {h_dm:+.4f} ({z_h:+5.1f}s)     | {nd:+10.4f}", flush=True)

    # ==========================================================================
    # PART 10C: CLEAN 5-BENCHMARK + 5-WAY X-RAY + SUPERVISED 64b AUDIT!
    # ==========================================================================
    print("\n--- [10C] ALL 5 HELD-OUT HUMAN BENCHMARKS + 5-WAY X-RAY (100% JOKE-FREE & SUPERVISED 64b) ---")
    A_h1_te = get_mlp([H1[i]["prefix"] + H1[i]["target"] for i in te_h_idx], 16)
    A_hp_te = get_mlp([H1P[i]["prefix"] + H1P[i]["target"] for i in te_h_idx], 16)
    h_pos = {orig: pos for pos, orig in enumerate(te_h_idx)}

    ny_te_ids = sorted(set(i for p in ny_te for i in p))
    ny_pos = {orig: pos for pos, orig in enumerate(ny_te_ids)}
    A_ny_te = get_mlp([NY[i]["prefix"] + NY[i]["target"] for i in ny_te_ids], 16)

    qa_te_ids = sorted(set(i for p in qa_te for i in p))
    qa_pos = {orig: pos for pos, orig in enumerate(qa_te_ids)}
    A_qa_te = get_mlp([QA[i]["prefix"] + QA[i]["target"] for i in qa_te_ids], 16)

    A_je = get_mlp([r["prefix"] + r["target"] for r in JE], 16)
    A_rd_te = get_mlp([RD[i]["prefix"] + RD[i]["target"] for i in te_rd_idx], 16)
    P_act = {k: get_mlp(v, 16) for k, v in PROBE_SETS.items()}

    def score_circ(ns, sg):
        K = len(ns)
        s_hd = np.zeros(len(te_h_idx), np.float32)
        s_ny = np.zeros(len(ny_te_ids), np.float32)
        s_je = np.zeros(len(JE), np.float32)
        s_rd = np.zeros(len(te_rd_idx), np.float32)
        s_qa = np.zeros(len(qa_te_ids), np.float32)
        s_p  = {c: np.zeros(len(PROBE_SETS[c]), np.float32) for c in PROBE_SETS}
        for (li, ni), s in zip(ns, sg):
            mu, sd = mu_al[li, ni], sd_al[li, ni]
            s_hd += s * ((A_h1_te[:, li, ni].astype(np.float32) - A_hp_te[:, li, ni].astype(np.float32)) / sd)
            s_ny += s * ((A_ny_te[:, li, ni].astype(np.float32) - mu) / sd)
            s_je += s * ((A_je[:, li, ni].astype(np.float32) - mu) / sd)
            s_rd += s * ((A_rd_te[:, li, ni].astype(np.float32) - mu) / sd)
            s_qa += s * ((A_qa_te[:, li, ni].astype(np.float32) - mu) / sd)
            for c in PROBE_SETS:
                s_p[c] += s * ((P_act[c][:, li, ni].astype(np.float32) - mu) / sd)
        inv = 1.0 / np.sqrt(K)
        return {"hd": s_hd * inv, "ny": s_ny * inv, "je": s_je * inv, "rd": s_rd * inv, "qa": s_qa * inv,
                "p": {c: v * inv for c, v in s_p.items()}}

    def report_sc(name, S):
        r_hd = rc(S["hd"], y_h1[te_h_idx])
        ss = float(np.mean([S["hd"][h_pos[w]] > S["hd"][h_pos[l]] for w, l in same_pairs_te]))
        ny = float(np.mean([S["ny"][ny_pos[w]] > S["ny"][ny_pos[l]] for w, l in ny_te]))
        je = rc(S["je"], y_je)
        rd = rc(S["rd"], y_rd[te_rd_idx])
        qa = float(np.mean([S["qa"][qa_pos[w]] > S["qa"][qa_pos[l]] for w, l in qa_te]))
        lit = float(S["p"]["LITERAL"].mean())
        fj = float(S["p"]["FULL_JOKE"].mean()) - lit
        dg = float(S["p"]["DRY_GP"].mean()) - lit
        pd = float(S["p"]["PURE_DEGRAD"].mean()) - lit
        tr = float(S["p"]["TRAGEDY"].mean()) - lit
        fj_tr = float(np.mean(S["p"]["FULL_JOKE"][:, None] > S["p"]["TRAGEDY"][None, :]))
        fj_dg = float(np.mean(S["p"]["FULL_JOKE"][:, None] > S["p"]["DRY_GP"][None, :]))
        print(f"  {name:24s} | H_del={r_hd:+.3f}(SS={100*ss:4.1f}%) | NY={100*ny:4.1f}% | Jes={je:+.3f} | Red={rd:+.3f} | QA={100*qa:4.1f}% || FJ={fj:+5.2f} DG={dg:+5.2f} PD={pd:+5.2f} TR={tr:+5.2f} (>TR={100*fj_tr:3.0f}% >DG={100*fj_dg:3.0f}%)")

    S_coh = score_circ(ns_coh, sg_coh)
    S_ben = score_circ(ns_ben, sg_ben)
    S_def = score_circ(ns_def, sg_def)
    S_brk = score_circ(ns_brk, sg_brk)
    S_3s  = score_circ(*topk(Z_3sum, 64))
    S_4s  = score_circ(*topk(Z_4sum, 64))
    # Modular sum of z-scored anchors (exact Entry 7/8 definition)
    def mod_sum(S_list):
        out = {k: sum(zsc(S[k]) for S in S_list) for k in ("hd", "ny", "je", "rd", "qa")}
        cats = list(PROBE_SETS.keys())
        comb = sum(zsc(np.concatenate([S["p"][c] for c in cats])) for S in S_list)
        out["p"] = {}; pos = 0
        for c in cats: n = len(PROBE_SETS[c]); out["p"][c] = comb[pos:pos + n]; pos += n
        return out

    report_sc("JokeFree COH (64b)",     S_coh)
    report_sc("JokeFree DEF (64b)",     S_def)
    report_sc("JokeFree BRK (64b)",     S_brk)
    report_sc("JokeFree 3-Anch (64b)",  S_3s)
    report_sc("JokeFree 4-Anch (64b)",  S_4s)
    report_sc("JokeFree Mod3 (192b)",   mod_sum([S_coh, S_ben, S_def]))
    report_sc("JokeFree Mod4 (256b)",   mod_sum([S_coh, S_ben, S_def, S_brk]))

    # For Qwen3-Base vs Qwen3-Inst (and Mistral/OLMo-2), also measure supervised 64-bit Humicro & Reddit MLP circuits!
    tr_h_sub = np.where(tr_h)[0][:800]
    A_h1_tr = get_mlp([H1[i]["prefix"] + H1[i]["target"] for i in tr_h_sub], 16)
    A_hp_tr = get_mlp([H1P[i]["prefix"] + H1P[i]["target"] for i in tr_h_sub], 16)
    yh_tr = torch.tensor(y_h1[tr_h_sub], device="cuda", dtype=torch.float32); yh_tr = (yh_tr - yh_tr.mean()) / (yh_tr.std() + 1e-8)
    Z_sup_h = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        xh = (torch.tensor(A_h1_tr[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_hp_tr[:, li], device="cuda", dtype=torch.float32)) / sdt
        xhc = xh - xh.mean(0); Z_sup_h[li] = ((xhc * yh_tr[:, None]).mean(0) / (xhc.std(0) + 1e-8)).cpu().numpy()
    del A_h1_tr, A_hp_tr

    tr_rd_sub = np.where(tr_rd)[0][:800]
    A_rd_tr = get_mlp([RD[i]["prefix"] + RD[i]["target"] for i in tr_rd_sub], 16)
    yr_tr = torch.tensor(y_rd[tr_rd_sub], device="cuda", dtype=torch.float32); yr_tr = (yr_tr - yr_tr.mean()) / (yr_tr.std() + 1e-8)
    Z_sup_r = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        xr = torch.tensor(A_rd_tr[:, li], device="cuda", dtype=torch.float32) / sdt
        xrc = xr - xr.mean(0); Z_sup_r[li] = ((xrc * yr_tr[:, None]).mean(0) / (xrc.std(0) + 1e-8)).cpu().numpy()
    del A_rd_tr

    report_sc("Sup Humicro_del (64b)",  score_circ(*topk(Z_sup_h, 64)))
    report_sc("Sup Reddit-2k (64b)",    score_circ(*topk(Z_sup_r, 64)))
    print(f"  Completed {tag} in {time.time()-t0:.1f}s!", flush=True)

    del mod, A_h1_te, A_hp_te, A_ny_te, A_qa_te, A_je, A_rd_te, P_act
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 10!")
