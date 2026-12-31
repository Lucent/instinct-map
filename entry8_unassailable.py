"""Instinct-Map Entry 8: Turning Audit Critiques Into Unassailable Results!
  (8A) FULL 4x4 CAUSAL DOUBLE-DISSOCIATION MATRIX + LIVE BIDIRECTIONAL STEERING (Mistral-7B & OLMo-2-7B):
       - Ablation 4x4: Zero 64 zero-emotion-label MLP neurons of THR, GOAL, CONTAM, OPEN and evaluate on ALL 4
         emotion continuation tasks (Fear, Pride/Goal, Disgust, Anxiety) -> diagonal vs off-diagonal specificity!
       - Live Bidirectional Steering 4x4: On 12 COMPLETELY NEUTRAL prompts ("Walking out of the room, I felt ___"),
         inject +3sd vs -3sd along the 64 zero-emotion-label MLP neurons of each anchor and measure selective
         emotion-prediction flipping across all 4 tasks vs 5x Layer+RMS-matched random steering!
  (8B) REAL-HUMAN MULTI-LABEL GoEmotions COMPOSITION TEST (ZERO synthetic scenes!):
       - Uses all multi-label Reddit comments from corpora/ge_{train,val,test}.parquet!
       - Tests zero-training Layer-2/Layer-3 circuits on real human blended labels:
         anger+disgust (Moral Outrage), joy+sadness / gratitude+sadness (Bittersweet), fear+nervousness,
         amusement+annoyance, embarrassment+remorse, plus full 27-label multi-label macro AUC!
  (8C) STRICT ZERO-AFFECT-WORD EmpatheticDialogues AUDIT:
       - Splits 3,200 real ED stories into Explicit-Affect vs STRICTLY ZERO-AFFECT-WORD (~170-word affective stem filter).
       - Compares 25 clean anchors vs 4,096-D supervised probe vs TF-IDF BoW on pure situation-only stories!
  (8D) STRICTLY DISJOINT PLATO'S KEY (Mistral <-> OLMo-2 <-> Qwen3) + 50x WRONG-KEY NULL + DENSE->SPARSE BRIDGE:
       - Excludes all 300 COH headlines from alignment news (1,500 strictly disjoint neutral headlines!).
       - Evaluates 50 random orthogonal Wrong-Key rotations across all 6 ordered pairs.
       - Bridges dense residual Plato's Key (Model A, Bank A -> Model B via neutral news) directly against
         Model B's independently rediscovered sparse 64-neuron MLP anchor (disjoint Bank B!) on 3,200 real ED stories!
  (8E) CLEAN NEUTRAL PAST (Bank B) vs WARM PAST (Bank A) NOSTALGIA DECOMPOSITION on real ED!
"""
import gc, json, time, collections, re
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from anchors_lib import ANCHOR_PAIRS_21, ANCH_21
from entry5_anchors4 import NEW_ANCHORS_4

# Load BANK_B and CAUSAL_TESTS cleanly without executing entry7 main loop
import ast
_e7_src = open("entry7_reconcile.py").read()
_e7_tree = ast.parse(_e7_src)
_e7_ns = {}
for _node in _e7_tree.body:
    if isinstance(_node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("BANK_B", "CAUSAL_TESTS") for t in _node.targets):
        exec(compile(ast.Module(body=[_node], type_ignores=[]), "entry7_reconcile.py", "exec"), _e7_ns)
BANK_B, CAUSAL_TESTS = _e7_ns["BANK_B"], _e7_ns["CAUSAL_TESTS"]

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ------------------------------------------------------------------------------
# Load ED (3,200), GoEmotions multi-label, and strictly disjoint neutral news
# ------------------------------------------------------------------------------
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

# Strict ~170-stem affective lexicon for (8C)
AFFECT_STEMS = [
    "afraid", "fear", "scare", "terrif", "horrif", "panic", "dread", "fright", "phobia", "spook",
    "angr", "anger", "furi", "mad", "rage", "enrag", "livid", "piss", "annoy", "irritat", "frustrat", "aggrav",
    "anxi", "worr", "nervou", "stress", "apprehen", "uneas", "tense", "freak", "overwhelm",
    "asham", "shame", "embarrass", "humiliat", "awkward", "cring", "mortif", "guilt", "remors", "regret", "sorry",
    "sad", "depress", "miserab", "devastat", "heartbrok", "heartbreak", "grief", "griev", "mourn", "cry", "cried", "tears", "sobb", "upset", "hurt",
    "lone", "isolat", "abandon", "reject", "betray", "disappoint", "let down", "letdown",
    "disgust", "gross", "revolt", "nause", "sick to my", "repuls", "yuck", "vile",
    "jealou", "envi", "envy", "resent", "bitter",
    "joy", "happ", "glad", "delight", "thrill", "excit", "elat", "ecstat", "cheer", "bliss", "laugh", "smile", "fun",
    "proud", "pride", "confiden", "accomplish", "triumph",
    "gratef", "thankf", "appreciat", "bless", "content", "peacef", "calm", "relax", "reliev", "relief",
    "hope", "optimis", "anticipat", "eager", "look forward", "looking forward", "prepar", "ready",
    "love", "lovin", "care", "caring", "affection", "fond", "adore", "warmth", "trust", "faithf", "loyal",
    "nostalg", "sentimen", "reminisc", "miss ", "missed", "missing", "memories", "memory",
    "surpris", "shock", "astonish", "amaz", "impress", "awe", "stun", "wow", "unbeliev",
    "feel", "felt", "feeling", "emotion", "mood", "hate", "hated", "hating",
]
affect_re = re.compile("|".join(re.escape(s) for s in AFFECT_STEMS), re.IGNORECASE)
has_affect = np.array([bool(affect_re.search(t)) for t in ED_texts])
print(f"ED affect audit: {len(ED_texts)} total | {int(has_affect.sum())} explicit-affect | {int((~has_affect).sum())} STRICTLY ZERO-AFFECT-WORD stories!", flush=True)

# Multi-label GoEmotions from raw parquets
GO_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
gi = {e: i for i, e in enumerate(GO_LABELS)}
ge_multi = []
seen_gm = set()
for fn in ("corpora/ge_test.parquet", "corpora/ge_val.parquet", "corpora/ge_train.parquet"):
    tab = pq.read_table(fn)
    for x, ls in zip(tab["text"].to_pylist(), tab["labels"].to_pylist()):
        if not ls or len(ls) < 2: continue
        xs = " ".join(str(x).split())
        if len(xs) < 12 or len(xs) > 300 or xs.lower() in seen_gm: continue
        seen_gm.add(xs.lower())
        ge_multi.append((xs, sorted(set(int(v) for v in ls))))
rng_g = np.random.default_rng(7)
rng_g.shuffle(ge_multi)
# Cap to 3,000 multi-label comments for fast clean evaluation, ensuring all key blended pairs are included!
KEY_BLENDS = [
    ("anger+disgust",     (gi["anger"], gi["disgust"])),
    ("anger+annoyance",   (gi["anger"], gi["annoyance"])),
    ("amuse+annoy",       (gi["amusement"], gi["annoyance"])),
    ("fear+nervousness",  (gi["fear"], gi["nervousness"])),
    ("joy+sadness",       (gi["joy"], gi["sadness"])),
    ("gratitude+sadness", (gi["gratitude"], gi["sadness"])),
    ("embarrass+remorse", (gi["embarrassment"], gi["remorse"])),
    ("disappoint+sad",    (gi["disappointment"], gi["sadness"])),
    ("admiration+grat",   (gi["admiration"], gi["gratitude"])),
]
ge_pick = []
picked_idx = set()
for bname, (a, b) in KEY_BLENDS:
    for idx, (xs, ls) in enumerate(ge_multi):
        if a in ls and b in ls and idx not in picked_idx:
            ge_pick.append((xs, ls)); picked_idx.add(idx)
for idx, item in enumerate(ge_multi):
    if len(ge_pick) >= 2500: break
    if idx not in picked_idx:
        ge_pick.append(item); picked_idx.add(idx)
GM_texts = [x for x, _ in ge_pick]
Y_gm = np.zeros((len(ge_pick), 28), dtype=np.int32)
for r, (_, ls) in enumerate(ge_pick):
    for v in ls: Y_gm[r, v] = 1
print(f"GoEmotions multi-label pool: {len(ge_multi)} total -> {len(ge_pick)} evaluated! Blend counts: " +
      ", ".join(f"{bn}={int(((Y_gm[:,a]==1)&(Y_gm[:,b]==1)).sum())}" for bn, (a, b) in KEY_BLENDS), flush=True)

# Strictly disjoint neutral news for Plato's Key (EXCLUDING all 300 al_coh headlines!)
M_hum = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))
AL = M_hum["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
coh_set = set((r["prefix"] + r["target"]).strip().lower() for r in al_coh)
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

DISJOINT_NEWS = []
seen_dn = set(coh_set)
for r in al_std:
    s = (r["prefix"] + r["target"]).strip()
    if s and s.lower() not in seen_dn: seen_dn.add(s.lower()); DISJOINT_NEWS.append(s)
for r in M_hum["humicro1"]:
    s = r.get("plain", "").strip()
    if s and s.lower() not in seen_dn: seen_dn.add(s.lower()); DISJOINT_NEWS.append(s)
    if len(DISJOINT_NEWS) >= 1500: break
print(f"Disjoint Plato's Key news headlines: {len(DISJOINT_NEWS)} (overlap with COH = 0!)", flush=True)

# Clean Bank A (fixing the 3 lexical overlaps)
ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
ANCH_PAIRS_A = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS_A[k] = (pt2, nt2)
i25 = {k: i for i, k in enumerate(ANCH_25)}

# 12 completely neutral open-ended prompts for Live Bidirectional Steering (8A-2)!
NEUTRAL_STEER_PROMPTS = [
    "Walking out of the room after the meeting, I felt completely",
    "Sitting quietly by the window that evening, I felt",
    "After hearing the news over the phone, my chest filled with",
    "Looking down at what was right in front of me, I felt",
    "Stepping onto the porch as the door clicked shut, I felt",
    "Reading the final line of the letter, I felt",
    "When the elevator doors opened onto the hallway, I felt",
    "Thinking back over how the afternoon turned out, I felt",
    "As I set the keys down on the kitchen counter, I felt",
    "Pausing halfway across the courtyard, I suddenly felt",
    "Opening the folder on my desk that morning, I felt",
    "Watching the train pull away from the platform, I felt",
]
STEER_TARGETS = {
    "THR":    (" terrified", " calm"),
    "GOAL":   (" proud",     " defeated"),
    "CONTAM": (" disgusted", " refreshed"),
    "OPEN":   (" anxious",   " relieved"),
}
CAUSAL_KEYS = ["THR", "GOAL", "CONTAM", "OPEN"]

# Bag-of-words TF-IDF CV baseline on ED (for 8C!)
def bow_cv5(texts, y, mask=None):
    tok = lambda s: re.findall(r"[a-z]{2,}", s.lower())
    df = collections.Counter()
    toks = [tok(s) for s in texts]
    for ts in toks:
        for w in set(ts): df[w] += 1
    vocab = [w for w, c in df.items() if c >= 3]
    vi = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)), np.float32)
    N = len(texts)
    idf = np.array([np.log((N + 1) / (df[w] + 1)) + 1.0 for w in vocab], np.float32)
    for r, ts in enumerate(toks):
        for w in ts:
            if w in vi: X[r, vi[w]] += 1.0
    X *= idf[None, :]
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    C = int(y.max()) + 1
    preds = np.zeros((N, C), np.float32)
    for fold in range(5):
        te = (np.arange(N) % 5 == fold); tr = ~te
        Xtr, Xte = X[tr], X[te]
        Ytr = np.eye(C, dtype=np.float32)[y[tr]]
        # Dual ridge since N < V or solve directly
        G = Xtr @ Xtr.T + 2.0 * np.eye(len(Xtr), dtype=np.float32)
        A = np.linalg.solve(G, Ytr)
        preds[te] = (Xte @ Xtr.T) @ A
    sel = np.ones(N, bool) if mask is None else mask
    aucs = [auc(preds[sel & (y == c), c], preds[sel & (y != c), c]) for c in range(C) if (sel & (y == c)).sum() >= 3]
    return float(np.mean(aucs)), float(np.mean(preds[sel].argmax(1) == y[sel]))

bow_all = bow_cv5(ED_texts, y_ed)
bow_aff = bow_cv5(ED_texts, y_ed, has_affect)
bow_zero = bow_cv5(ED_texts, y_ed, ~has_affect)
print(f"TF-IDF BoW ED 5-fold CV: All={bow_all[0]:.4f} (T1 {bow_all[1]*100:.1f}%) | ExplicitAffect={bow_aff[0]:.4f} (T1 {bow_aff[1]*100:.1f}%) | ZeroAffect={bow_zero[0]:.4f} (T1 {bow_zero[1]*100:.1f}%)", flush=True)

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

# Storage for cross-family Plato's Key & Dense->Sparse Bridge (8D)
PLATO = {}

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 8 UNASSAILABLE CONTROLS: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features
    res_layer = round(nl * 0.75) - 1

    @torch.no_grad()
    def get_mlp(texts, bs=16):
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

    @torch.no_grad()
    def get_res(texts, bs=16):
        N = len(texts); arr = np.empty((N, mod.config.hidden_size), dtype=np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None]; lens_c = None
        def r_fn(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            idx = torch.arange(x.shape[0], device=x.device)
            buf[0] = x[idx, lens_c - 1].to(torch.float32).cpu().numpy()
        h = layers[res_layer].register_forward_hook(r_fn)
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

    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 16)
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4
    rms_al = np.sqrt(np.mean(A_std.astype(np.float32) ** 2, axis=0)) + 1e-5
    del A_std; gc.collect()

    def wire_anchor(pos_t, neg_t, paired=False):
        Ap, An = get_mlp(pos_t, 16), get_mlp(neg_t, 16)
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
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    CIRC_A = {"COH": wire_anchor(PROSE_INTACT, PROSE_SHUF, paired=True)}
    for k in ANCH_25[1:]:
        CIRC_A[k] = wire_anchor(*ANCH_PAIRS_A[k], paired=False)
    CIRC_B = {k: wire_anchor(*BANK_B[k], paired=False) for k in BANK_B}

    # Sparse extraction for ED + GoEmotions multi-label
    all_n = sorted(set(p for k in ANCH_25 for p in CIRC_A[k][0]) | set(p for k in BANK_B for p in CIRC_B[k][0]))
    by_lay = collections.defaultdict(list); n_pos = {}
    for idx_n, (li, ni) in enumerate(all_n):
        by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

    @torch.no_grad()
    def extract_sparse(texts, bs=32):
        N = len(texts); S = np.empty((N, len(all_n)), np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        lens_c = None; s_buf = {}; hooks = []
        for li, pairs in by_lay.items():
            nis = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cuda")
            cols = [p[1] for p in pairs]
            def mk(l_i, n_t, c_l):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    s_buf[l_i] = (c_l, x[idx, lens_c - 1][:, n_t].to(torch.float32).cpu().numpy())
                return fn
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(li, nis, cols)))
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
                for l_i, (c_l, vals) in s_buf.items(): S[np.ix_(bidx, c_l)] = vals
        finally:
            for h in hooks: h.remove()
        return S

    def eval_sparse(S, coords, signs):
        v = np.zeros(len(S), np.float32)
        for (li, ni), s in zip(coords, signs):
            v += s * ((S[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
        return v / len(coords)

    S_ed = extract_sparse(ED_texts, 16)
    F_ed_A = np.column_stack([eval_sparse(S_ed, *CIRC_A[k]) for k in ANCH_25])
    F_ed_B = {k: eval_sparse(S_ed, *CIRC_B[k]) for k in BANK_B}

    # Residual features for Disjoint Plato's Key (8D) + 4,096-D baseline for (8C)
    R_news = get_res(DISJOINT_NEWS, 16)
    R_ed   = get_res(ED_texts, 16)
    R_ancA = {}
    for k in BANK_B:
        rp, rn = get_res(ANCH_PAIRS_A[k][0], 16), get_res(ANCH_PAIRS_A[k][1], 16)
        R_ancA[k] = (rp.mean(0) - rn.mean(0))
    PLATO[tag] = {"R_news": R_news, "R_ed": R_ed, "R_ancA": R_ancA, "F_ed_B": F_ed_B}

    # --- (8C) STRICT ZERO-AFFECT-WORD ED AUDIT ---
    def cv5_subset(X, y):
        N = len(y); C = int(y.max()) + 1
        preds = np.zeros((N, C), np.float32)
        for fold in range(5):
            te = (np.arange(N) % 5 == fold); tr = ~te
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
            Ytr = np.eye(C, dtype=np.float32)[y[tr]]
            reg = 0.05 * len(Xtr) if X.shape[1] < 100 else 5.0 * len(Xtr)
            W = np.linalg.solve(Xtr.T @ Xtr + reg * np.eye(X.shape[1], dtype=np.float32), Xtr.T @ Ytr)
            preds[te] = Xte @ W
        def score_mask(m):
            aucs = [auc(preds[m & (y == c), c], preds[m & (y != c), c]) for c in range(C) if (m & (y == c)).sum() >= 3]
            return float(np.mean(aucs)), float(np.mean(preds[m].argmax(1) == y[m]))
        return score_mask(np.ones(N, bool)), score_mask(has_affect), score_mask(~has_affect)

    a_all, a_aff, a_zero = cv5_subset(F_ed_A, y_ed)
    r_all, r_aff, r_zero = cv5_subset(R_ed, y_ed)
    ret_all  = (a_all[0] - 0.5) / (r_all[0] - 0.5) * 100
    ret_zero = (a_zero[0] - 0.5) / (r_zero[0] - 0.5) * 100
    print(f"\n  [8C] STRICT ZERO-AFFECT-WORD ED AUDIT ({int((~has_affect).sum())} pure-situation stories!):")
    print(f"    25 Clean Anchors : All={a_all[0]:.4f} (T1 {a_all[1]*100:.1f}%) | ExplicitAffect={a_aff[0]:.4f} (T1 {a_aff[1]*100:.1f}%) | ZERO-AFFECT={a_zero[0]:.4f} (T1 {a_zero[1]*100:.1f}%)")
    print(f"    4096-D Full Res  : All={r_all[0]:.4f} (T1 {r_all[1]*100:.1f}%) | ExplicitAffect={r_aff[0]:.4f} (T1 {r_aff[1]*100:.1f}%) | ZERO-AFFECT={r_zero[0]:.4f} (T1 {r_zero[1]*100:.1f}%)")
    print(f"    Above-chance AUC retention of 4096-D: All={ret_all:.1f}% | ZERO-AFFECT={ret_zero:.1f}% (vs BoW ZeroAffect={bow_zero[0]:.4f} / T1 {bow_zero[1]*100:.1f}%!)", flush=True)

    # --- (8E) CLEAN NEUTRAL PAST (Bank B) vs WARM PAST (Bank A) NOSTALGIA DECOMPOSITION ---
    print(f"\n  [8E] CLEAN NEUTRAL PAST (Bank B) vs WARM PAST (Bank A) ON REAL ED NOSTALGIA:")
    m_nost = (y_ed == ed_i["nostalgic"])
    zA = lambda k: zsc(F_ed_A[:, i25[k]])
    zB_past = zsc(F_ed_B["PAST"])
    zB_sw   = zsc(F_ed_B["SMALL_WORLD"])
    s_sanct = zA("KIN") - zA("RIVAL") - zA("THR") - zA("CONTAM")
    print(f"    Bank A PAST alone (warm childhood wording)        : AUC={auc(zA('PAST')[m_nost], zA('PAST')[~m_nost]):.3f}")
    print(f"    Bank B PAST alone (strictly neutral history)      : AUC={auc(zB_past[m_nost], zB_past[~m_nost]):.3f}")
    print(f"    Past-free Sanctuary (+KIN -RIVAL -THR -CONTAM)    : AUC={auc(s_sanct[m_nost], s_sanct[~m_nost]):.3f}")
    s_comb_b = zB_past + zA("KIN") - zA("RIVAL") - zA("THR")
    s_comb_b_sw = s_comb_b + zB_sw
    print(f"    Neutral PAST (Bank B) + Sanctuary (+KIN -RIV -THR): AUC={auc(s_comb_b[m_nost], s_comb_b[~m_nost]):.3f}")
    print(f"    Neutral PAST (Bank B) + Sanctuary + BankB SW      : AUC={auc(s_comb_b_sw[m_nost], s_comb_b_sw[~m_nost]):.3f}", flush=True)

    # Run (8A) Causal 4x4 + Bidirectional Steering AND (8B) Multi-Label GoEmotions on Mistral & OLMo-2!
    if tag in ("mistral", "olmo2"):
        # --- (8B) REAL-HUMAN MULTI-LABEL GoEmotions COMPOSITION ---
        print(f"\n  [8B] REAL-HUMAN MULTI-LABEL GoEmotions COMPOSITION ({len(GM_texts)} real multi-label Reddit comments, ZERO training!):")
        S_gm = extract_sparse(GM_texts, 16)
        F_gm = np.column_stack([zsc(eval_sparse(S_gm, *CIRC_A[k])) for k in ANCH_25])
        def sgm(terms):
            v = np.zeros(len(F_gm))
            for sg, k in terms: v += sg * F_gm[:, i25[k]]
            return zsc(v)
        L2_HUM = sgm([(1,"COH"),(1,"BRK"),(1,"DEF"),(-1,"THR")])
        L2_ANG = sgm([(1,"CONTAM"),(-1,"FAIR"),(1,"AGENT"),(1,"THR")])
        L2_DIS = sgm([(1,"CONTAM"),(-1,"FAIR"),(1,"DEF")])
        L2_FEA = sgm([(1,"THR"),(1,"UNCERT"),(-1,"GOAL"),(1,"SUDDEN")])
        L2_ANX = sgm([(1,"OPEN"),(1,"UNCERT"),(1,"SELF"),(-1,"PAST")])
        L2_JOY = sgm([(1,"GOAL"),(1,"FAIR"),(-1,"THR")])
        L2_SAD = sgm([(-1,"GOAL"),(1,"PAST"),(-1,"AROUSAL")])
        L2_WRM = sgm([(1,"KIN"),(1,"CARE"),(1,"TRUST")])
        L2_EMB = sgm([(1,"DEF"),(1,"OBS"),(1,"SUDDEN"),(-1,"HARM_OTHER")])
        L2_GUI = sgm([(1,"HARM_OTHER"),(1,"AGENT"),(-1,"OBS"),(-1,"FAIR")])

        # Zero-training composite circuits evaluated directly on REAL multi-label human blends!
        blend_tests = [
            ("Moral Outrage (+ANG +DIS -HUM) on anger+disgust",       L2_ANG + L2_DIS - L2_HUM, gi["anger"], gi["disgust"]),
            ("Hostile Comedy (+HUM +ANG -WRM) on amusement+annoyance",L2_HUM + L2_ANG - L2_WRM, gi["amusement"], gi["annoyance"]),
            ("Threat+Loop (+FEA +ANX) on fear+nervousness",           L2_FEA + L2_ANX,          gi["fear"], gi["nervousness"]),
            ("Bittersweet (+JOY +SAD) on joy+sadness",                L2_JOY + L2_SAD,          gi["joy"], gi["sadness"]),
            ("Grateful Grief (+WRM +SAD) on gratitude+sadness",       L2_WRM + L2_SAD,          gi["gratitude"], gi["sadness"]),
            ("Self-Blame (+EMB +GUI) on embarrassment+remorse",       L2_EMB + L2_GUI,          gi["embarrassment"], gi["remorse"]),
            ("Warm Admiration (+JOY +WRM) on admiration+gratitude",   L2_JOY + L2_WRM,          gi["admiration"], gi["gratitude"]),
        ]
        for label, sc, a, b in blend_tests:
            both = (Y_gm[:, a] == 1) & (Y_gm[:, b] == 1)
            only_a = (Y_gm[:, a] == 1) & (Y_gm[:, b] == 0)
            only_b = (Y_gm[:, a] == 0) & (Y_gm[:, b] == 1)
            neither = (Y_gm[:, a] == 0) & (Y_gm[:, b] == 0)
            if both.sum() >= 5:
                v_all = auc(sc[both], sc[~both])
                v_nei = auc(sc[both], sc[neither])
                v_sa  = auc(sc[both], sc[only_a]) if only_a.sum() >= 5 else float("nan")
                v_sb  = auc(sc[both], sc[only_b]) if only_b.sum() >= 5 else float("nan")
                print(f"    {label:56s} (n={int(both.sum()):3d}) | vsRest={v_all:.3f} | vsNeither={v_nei:.3f} | vsAonly={v_sa:.3f} | vsBonly={v_sb:.3f}", flush=True)

        # Also 5-fold supervised 25-anchor multi-label macro AUC across all 27 emotions!
        N_gm = len(GM_texts)
        P_gm = np.zeros((N_gm, 27), np.float32)
        for fold in range(5):
            te = (np.arange(N_gm) % 5 == fold); tr = ~te
            Xtr, Xte = F_gm[tr], F_gm[te]
            W = np.linalg.solve(Xtr.T @ Xtr + 0.05 * len(Xtr) * np.eye(25, dtype=np.float32), Xtr.T @ Y_gm[tr, :27].astype(np.float32))
            P_gm[te] = Xte @ W
        ml_aucs = [auc(P_gm[Y_gm[:, c] == 1, c], P_gm[Y_gm[:, c] == 0, c]) for c in range(27) if Y_gm[:, c].sum() >= 10]
        print(f"    25-Anchor Multi-Label GoEmotions (27 emotions, 5-fold CV) macro AUC = {np.mean(ml_aucs):.4f}", flush=True)

        # --- (8A-1) FULL 4x4 CAUSAL DOUBLE-DISSOCIATION ABLATION MATRIX ---
        print(f"\n  [8A-1] FULL 4x4 CAUSAL DOUBLE-DISSOCIATION ABLATION MATRIX (64 zero-emotion-label MLP neurons):")
        @torch.no_grad()
        def eval_margin_abl(pairs, zero_coords=None):
            hooks = []
            if zero_coords:
                by_l = collections.defaultdict(list)
                for li, ni in zero_coords: by_l[li].append(ni)
                for li, nis in by_l.items():
                    nt = torch.tensor(nis, dtype=torch.long, device="cuda")
                    def mk(n_t):
                        def fn(m, inp):
                            x = inp[0].clone(); x[:, :, n_t] = 0.0; return (x,)
                        return fn
                    hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(nt)))
            ms = []
            try:
                for ctx, pw, nw in pairs:
                    ids = tok.encode(ctx, add_special_tokens=True)
                    pid = tok.encode(pw, add_special_tokens=False)[0]
                    nid = tok.encode(nw, add_special_tokens=False)[0]
                    logits = mod(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float()
                    lsm = torch.log_softmax(logits, dim=-1)
                    ms.append(float((lsm[pid] - lsm[nid]).item()))
            finally:
                for h in hooks: h.remove()
            return float(np.mean(ms))

        base_ms = {tk: eval_margin_abl(CAUSAL_TESTS[tk], None) for tk in CAUSAL_KEYS}
        mat_abl = np.zeros((4, 4))
        print("    Ablate \\ Task |    THR       GOAL     CONTAM     OPEN")
        for r_i, ak in enumerate(CAUSAL_KEYS):
            for c_i, tk in enumerate(CAUSAL_KEYS):
                mat_abl[r_i, c_i] = eval_margin_abl(CAUSAL_TESTS[tk], CIRC_A[ak][0]) - base_ms[tk]
            print(f"    {ak:13s} | " + "  ".join(f"{mat_abl[r_i, c_i]:+8.4f}" for c_i in range(4)), flush=True)
        diag_a = np.mean(np.diag(mat_abl))
        off_a  = np.mean(mat_abl[~np.eye(4, dtype=bool)])
        print(f"    Ablation Specificity: DIAGONAL mean={diag_a:+.4f} vs OFF-DIAGONAL mean={off_a:+.4f} (ratio={diag_a/(off_a-1e-9):.1f}x!)", flush=True)

        # --- (8A-2) LIVE BIDIRECTIONAL STEERING ON 12 COMPLETELY NEUTRAL PROMPTS (4x4!) ---
        print(f"\n  [8A-2] LIVE BIDIRECTIONAL STEERING (+3sd vs -3sd) ON 12 NEUTRAL PROMPTS (4x4 SPECIFICITY + 5x MATCHED RAND):")
        @torch.no_grad()
        def eval_steer_shift(coords, signs, alpha=3.0):
            # Returns dict of (margin(+alpha) - margin(-alpha)) for each of the 4 emotion target pairs
            def run_sign(mult):
                hooks = []
                by_l = collections.defaultdict(list)
                for (li, ni), sg in zip(coords, signs):
                    by_l[li].append((ni, float(mult * alpha * sg * sd_al[li, ni])))
                for li, pairs_l in by_l.items():
                    nt = torch.tensor([p[0] for p in pairs_l], dtype=torch.long, device="cuda")
                    dt = torch.tensor([p[1] for p in pairs_l], dtype=torch.bfloat16, device="cuda")
                    def mk(n_t, d_t):
                        def fn(m, inp):
                            x = inp[0].clone(); x[:, -1, n_t] = x[:, -1, n_t] + d_t; return (x,)
                        return fn
                    hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(nt, dt)))
                res = {tk: [] for tk in CAUSAL_KEYS}
                try:
                    for ctx in NEUTRAL_STEER_PROMPTS:
                        ids = tok.encode(ctx, add_special_tokens=True)
                        logits = mod(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float()
                        lsm = torch.log_softmax(logits, dim=-1)
                        for tk in CAUSAL_KEYS:
                            pw, nw = STEER_TARGETS[tk]
                            pid = tok.encode(pw, add_special_tokens=False)[0]
                            nid = tok.encode(nw, add_special_tokens=False)[0]
                            res[tk].append(float((lsm[pid] - lsm[nid]).item()))
                finally:
                    for h in hooks: h.remove()
                return {tk: float(np.mean(v)) for tk, v in res.items()}
            p_res = run_sign(+1.0)
            n_res = run_sign(-1.0)
            return {tk: p_res[tk] - n_res[tk] for tk in CAUSAL_KEYS}

        # Sample 5 matched random steering controls per anchor
        rng_s = np.random.default_rng(99)
        mat_st = np.zeros((4, 4))
        rand_diag = []
        print("    Steer \\ Target|    THR       GOAL     CONTAM     OPEN     | 5x matched rand (diag)")
        for r_i, ak in enumerate(CAUSAL_KEYS):
            sh = eval_steer_shift(*CIRC_A[ak], alpha=3.0)
            for c_i, tk in enumerate(CAUSAL_KEYS):
                mat_st[r_i, c_i] = sh[tk]
            r_vals = []
            for _ in range(5):
                cm, sm = [], []
                for (li, ni), sg in zip(*CIRC_A[ak]):
                    tr = rms_al[li, ni]
                    cand = np.where(np.abs(rms_al[li] - tr) <= 0.15 * tr)[0]
                    if len(cand) < 5: cand = np.argsort(np.abs(rms_al[li] - tr))[:32]
                    cm.append((li, int(rng_s.choice(cand)))); sm.append(float(rng_s.choice([-1.0, 1.0])))
                r_vals.append(eval_steer_shift(cm, sm, alpha=3.0)[ak])
            rand_diag.append((float(np.mean(r_vals)), float(np.std(r_vals))))
            print(f"    {ak:13s} | " + "  ".join(f"{mat_st[r_i, c_i]:+8.4f}" for c_i in range(4)) +
                  f" | {rand_diag[-1][0]:+.4f}±{rand_diag[-1][1]:.4f}", flush=True)
        print(f"    Steering Specificity: DIAGONAL mean={np.mean(np.diag(mat_st)):+.4f} vs OFF-DIAGONAL mean={np.mean(mat_st[~np.eye(4, dtype=bool)]):+.4f}", flush=True)

    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok, S_ed
    gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# (8D) STRICTLY DISJOINT PLATO'S KEY + 50x WRONG-KEY NULL + DENSE->SPARSE BRIDGE
# ==============================================================================
print("\n================================================================================================")
print("[8D] STRICTLY DISJOINT PLATO'S KEY (0 COH OVERLAP!) + 50x WRONG-KEY NULL + DENSE->SPARSE BRIDGE")
print("================================================================================================", flush=True)
K_PCA = 256
# Build 256-D news PCA subspace per model
SUB = {}
for tag, _ in MODELS:
    Rn = PLATO[tag]["R_news"]
    mu = Rn.mean(0); sd = Rn.std(0) + 1e-6
    X = (Rn - mu) / sd
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = Vt[:K_PCA].T  # (D, 256)
    Zn = X @ P
    Zed = ((PLATO[tag]["R_ed"] - mu) / sd) @ P
    # Train 32-class ridge probe on 60% ED (1920), test on 40% ED (1280)
    tr = (np.arange(len(y_ed)) % 5 != 0) & (np.arange(len(y_ed)) % 5 != 1)
    te = ~tr
    Ytr = np.eye(32, dtype=np.float32)[y_ed[tr]]
    W32 = np.linalg.solve(Zed[tr].T @ Zed[tr] + 0.2 * len(Zed[tr]) * np.eye(K_PCA), Zed[tr].T @ Ytr)
    nat_pred = Zed[te] @ W32
    nat_auc = float(np.mean([auc(nat_pred[y_ed[te] == c, c], nat_pred[y_ed[te] != c, c]) for c in range(32)]))
    # Dense anchor directions from Bank A in 256-D subspace
    U_anc = {}
    for k, v in PLATO[tag]["R_ancA"].items():
        u = (v / sd) @ P
        U_anc[k] = u / (np.linalg.norm(u) + 1e-8)
    SUB[tag] = {"Zn": Zn, "Zed": Zed, "W32": W32, "nat_auc": nat_auc, "U_anc": U_anc, "te": te}
    print(f"  {tag:8s} native 256-D disjoint-news-PCA 32-emo AUC = {nat_auc:.4f}", flush=True)

rng_wk = np.random.default_rng(2026)
rets, wk_all, bridge_rs = [], [], collections.defaultdict(list)
for s_tag, _ in MODELS:
    for t_tag, _ in MODELS:
        if s_tag == t_tag: continue
        # Orthogonal Procrustes strictly on 1,500 disjoint neutral news headlines!
        U, _, Vt = np.linalg.svd(SUB[s_tag]["Zn"].T @ SUB[t_tag]["Zn"], full_matrices=False)
        R = U @ Vt  # maps source -> target
        te = SUB[t_tag]["te"]
        # Transfer 32-emo probe
        pred = (SUB[t_tag]["Zed"][te] @ R.T) @ SUB[s_tag]["W32"]
        tr_auc = float(np.mean([auc(pred[y_ed[te] == c, c], pred[y_ed[te] != c, c]) for c in range(32)]))
        ret = (tr_auc - 0.5) / (SUB[t_tag]["nat_auc"] - 0.5) * 100
        rets.append(ret)
        # 50x random orthogonal Wrong-Key null!
        wks = []
        for _ in range(50):
            Q, _ = np.linalg.qr(rng_wk.standard_normal((K_PCA, K_PCA)))
            wp = (SUB[t_tag]["Zed"][te] @ Q.T) @ SUB[s_tag]["W32"]
            wks.append(float(np.mean([auc(wp[y_ed[te] == c, c], wp[y_ed[te] != c, c]) for c in range(32)])))
        wk_all.extend(wks)
        # DENSE (Model A, Bank A -> Model B via disjoint neutral news) vs SPARSE 64-neuron MLP (Model B, disjoint Bank B!) on ALL 3,200 ED!
        br = {}
        for k in BANK_B:
            u_trans = R.T @ SUB[s_tag]["U_anc"][k]
            s_dense = SUB[t_tag]["Zed"] @ u_trans
            s_sparse = PLATO[t_tag]["F_ed_B"][k]
            c_dense = np.array([s_dense[y_ed == c].mean() for c in range(32)])
            c_sparse = np.array([s_sparse[y_ed == c].mean() for c in range(32)])
            r_it = float(np.corrcoef(s_dense, s_sparse)[0, 1])
            r_ct = float(np.corrcoef(c_dense, c_sparse)[0, 1])
            br[k] = (r_it, r_ct)
            bridge_rs[k].append((r_it, r_ct))
        print(f"  {s_tag:7s} -> {t_tag:7s} | 32-emo AUC={tr_auc:.4f} ({ret:5.1f}% ret) | 50x Wrong-Key={np.mean(wks):.4f}±{np.std(wks):.4f} | "
              f"Dense->Sparse Bridge GOAL={br['GOAL'][0]:+.2f}/{br['GOAL'][1]:+.2f}, CONTAM={br['CONTAM'][0]:+.2f}/{br['CONTAM'][1]:+.2f}, THR={br['THR'][0]:+.2f}/{br['THR'][1]:+.2f}", flush=True)

print(f"\n  OVERALL Disjoint Plato's Key (6 pairs, 0 COH overlap): mean retention = {np.mean(rets):.1f}% | 300x Wrong-Key = {np.mean(wk_all):.4f}±{np.std(wk_all):.4f}")
print("  DENSE (Model A, Bank A -> Neutral News Plato's Key) vs SPARSE 64-NEURON MLP (Model B, Disjoint Bank B) on 3,200 ED:")
for k in BANK_B:
    its = [x[0] for x in bridge_rs[k]]; cts = [x[1] for x in bridge_rs[k]]
    print(f"    {k:12s} | item-level r = {np.mean(its):+.3f} | 32-emotion centroid r = {np.mean(cts):+.3f}", flush=True)

print("\nDONE Entry 8!", flush=True)
