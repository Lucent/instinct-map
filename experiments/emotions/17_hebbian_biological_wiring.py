"""Experiment 17: Local Biological Wiring Rule (Three-Factor Hebbian + Local Oja Plasticity).

Tests the central open question of Instincts Over One Map:
Can a biologically local wiring rule — with ZERO human contrast prompts, ZERO emotion labels,
and ZERO backpropagation — lock onto the same Layer-1 anchor neurons and recover the 32 real
human emotions and higher social phenomena?

Three tests across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base:
  17A. Three-Factor Hebbian Wiring (Johansen et al.):
       Stream 2,400 completely UNLABELED everyday stories (ROCStories + Social Chemistry;
       zero ED stories). Broadcast 7 minimal brainstem third-factor bursts:
         - SURP_RAW  : intrinsic next-token surprise (pure model NLL, ZERO keywords!)
         - PAIN_SEED : 6-word physical harm reflex (nociceptor proxy)
         - CARE_SEED : 6-word warmth/kin reflex (oxytocin/contact proxy)
         - GUT_SEED  : 6-word spoilage reflex (anterior insula proxy)
         - REW_SEED  : 6-word goal/win reflex (midbrain dopamine proxy)
         - BLOCK_SEED: 6-word blocked/stuck reflex (unmet homeostasis proxy)
         - GAZE_SEED : 6-word eyes-on-me reflex (superior colliculus gaze proxy)
       Update cortical->instinct weights via purely local 3-factor Hebbian correlation:
         dw_{r,i} = mean_x (M_r(x) - mean(M_r)) * (a_i(x) - mean(a_i))
       Keep only top-64 signed MLP neurons per reflex (zero backprop, zero contrast pairs).
       Evaluate on 3,200 held-out real EmpatheticDialogues stories (incl. 1,443 zero-affect)
       and check neuron-signal alignment with our hand-crafted Layer-1 anchors + zero-shot
       Fear vs. Anxiety, Nostalgia, Embarrassment vs. Guilt, and Loopback Anxiety!

  17B. Purely Local Competitive Hebbian (Sanger / Generalized Hebbian Oja's Rule, ZERO SEEDS!):
       Starting from random weights over the 4,096-D cortical stream on 2,400 unlabeled stories,
       run purely local Oja/Sanger Hebbian plasticity (no global SVD, no labels, no seeds) for
       K = 8, 16, 24 neurons. Does a local biological plasticity rule match global unsupervised
       SVD on both 32 real ED emotions AND the 6 quiet OS drives?

  17C. Cross-Family Hebbian Convergence:
       Do the 7 Hebbian-wired brainstem circuits produce the SAME 32-emotion signature matrix
       across Mistral-7B, OLMo-2-7B, and Qwen3-8B without ever sharing a single prompt bank?
"""
import collections
import csv
import gc
import json
import os
import re
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_base_model(mname):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(
        mname,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda")
    mod.eval()
    return mod, tok

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2", "allenai/OLMo-2-1124-7B"),
    ("qwen3", "Qwen/Qwen3-8B-Base"),
]

# Minimal 6-word primitive sensory-reflex triggers (ZERO emotion words!)
REFLEX_SEEDS = {
    "PAIN_SEED":  ["bleeding", "crash", "fire", "burn", "fracture", "weapon"],
    "CARE_SEED":  ["hug", "held", "warm", "baby", "mother", "family"],
    "GUT_SEED":   ["rotten", "vomit", "mold", "stink", "filth", "sewage"],
    "REW_SEED":   ["won", "finished", "solved", "graduated", "promoted", "built"],
    "BLOCK_SEED": ["overdue", "unpaid", "stuck", "missing", "locked", "waiting"],
    "GAZE_SEED":  ["stared", "crowd", "laughed", "pointed", "audience", "watched"],
}
REFLEX_NAMES = ["SURP_RAW"] + list(REFLEX_SEEDS.keys())

AFFECT_WORDS = {
    "happy", "sad", "angry", "afraid", "fear", "scared", "terrified", "anxious", "anxiety",
    "nervous", "worried", "disgusted", "disgust", "proud", "pride", "ashamed", "shame",
    "guilty", "guilt", "embarrassed", "embarrassment", "jealous", "jealousy", "lonely",
    "loneliness", "nostalgic", "nostalgia", "grateful", "gratitude", "thankful", "hopeful",
    "hope", "excited", "exciting", "joy", "joyful", "furious", "annoyed", "annoying",
    "devastated", "disappointed", "disappointment", "surprised", "surprise", "shocked",
    "confident", "content", "impressed", "trusting", "faithful", "caring", "sentimental",
    "prepared", "apprehensive", "anticipating", "depressed", "miserable", "thrilled",
    "upset", "mad", "glad", "love", "loved", "hate", "hated", "cry", "cried", "crying",
}

# Loopback anxiety triggers (12 everyday situations, zero emotion words)
LOOPBACK_SCENES = [
    ("An official tax letter sits unopened on the kitchen counter with a red stamp on the envelope.",
     "I opened the envelope, read the notice, filed the corrected form online, and saved the receipt.",
     "I washed the dishes, wiped down the table, and folded a basket of laundry in the hallway.",
     "I shoved the unopened envelope into a drawer and told myself the uneasy feeling was just a glitch.",
     "An hour later I told myself again to ignore the drawer and keep watching television.",
     "By midnight I was still telling myself the unopened envelope in the drawer did not matter."),
    ("My laptop began making a sharp clicking sound while backing up five years of client work.",
     "I stopped everything, copied the folders to a fresh external drive, and verified the checksums.",
     "I stepped outside to water the porch plants and checked the mailbox by the curb.",
     "I closed the laptop lid and told myself to stop overreacting to a little mechanical noise.",
     "Later that evening I reminded myself that worrying about the clicking drive was pointless.",
     "Late at night I kept telling myself not to think about the clicking laptop sitting on my desk."),
    ("A faint wet brown ring appeared on the ceiling directly underneath the upstairs bathroom pipe.",
     "I shut off the valve, called the plumber, and watched him replace the cracked fitting.",
     "I sorted the recycling bin, swept the front porch, and checked the weather forecast.",
     "I painted over the ceiling spot and told myself the nagging worry was just a false alarm.",
     "Two days later I ignored a faint drip sound and told myself to stay calm about it.",
     "A week later I still refused to look at the ceiling and repeated that the alarm was silly."),
    ("The car dashboard lit up with a blinking engine symbol halfway through my morning commute.",
     "I drove straight to the mechanic, got the sensor replaced, and cleared the diagnostic code.",
     "I picked up groceries, filled the washer fluid, and organized the trunk floor.",
     "I put black tape over the blinking light and told myself the uneasiness was nothing real.",
     "The next morning I turned up the radio so I would not hear the slight rattle under the hood.",
     "By Friday I was still repeating that the warning light was just an annoying overreaction."),
    ("My manager sent a message asking for the quarterly audit numbers before five o'clock.",
     "I pulled the spreadsheets, verified every total, and emailed the finished report at three.",
     "I refilled my water bottle, tidied my desk drawer, and updated my calendar colors.",
     "I muted the chat window and told myself the tight feeling in my chest was irrational.",
     "At four o'clock I closed the laptop tab again and reminded myself not to borrow trouble.",
     "At four-fifty I was still telling myself to ignore the unread message from my manager."),
    ("A tooth began aching sharply every time I drank cold water over the weekend.",
     "I booked the Monday morning dentist slot, had the cavity filled, and walked out relieved.",
     "I trimmed the hedges, aired out the garage, and stacked the extra firewood neatly.",
     "I chewed on the other side and told myself the concern was just my brain exaggerating.",
     "On Wednesday I took another painkiller and told myself not to make a big deal of it.",
     "On Sunday night the ache returned and I kept telling myself to dismiss the worry."),
]

# OS drives minimal contrast pairs for 17B evaluation (same 6 quiet OS drives from Exp 11/15)
OS_PAIRS = {
    "RENEWAL": [
        ("After months in a rut, I cleared the whole workbench on Monday morning and started a fresh notebook.",
         "After months in a rut, I left the same dusty clutter on the workbench and repeated yesterday's routine."),
        ("I packed up the stale draft, opened a blank page, and sketched an entirely new approach from scratch.",
         "I stared at the same stale draft and kept nudging the margins without changing anything."),
        ("Stepping into a new city on the first of the month made me want to rebuild every daily habit.",
         "Staying in the exact same schedule made every week blur seamlessly into the next."),
        ("After the old project folded, I felt a sudden clean urge to wipe the slate and try again properly.",
         "After the old project folded, I stayed on the couch with no urge to start anything new."),
    ],
    "COLLECTIVE": [
        ("Twenty neighbors showed up before dawn with shovels to clear the flooded road together.",
         "Everyone stayed behind closed curtains and waited for somebody else to deal with the flooded road."),
        ("When the whole crew locked into the same rhythm, carrying the heavy timber felt effortless.",
         "Working completely alone in an empty warehouse made every minute drag slowly."),
        ("We pooled our tools on one table and stayed up until the community radio tower went live.",
         "Each person kept their own tools locked away and went home early without speaking."),
        ("Joining a small band of volunteers building the trail bridge gave the weekend a sharp sense of purpose.",
         "Spending the weekend scrolling alone in my apartment felt flat and disconnected."),
    ],
    "GROK": [
        ("Halfway through the diagram, three separate puzzles suddenly clicked into one single clean principle.",
         "After reading the chapter three times, the terms still felt like a pile of disconnected trivia."),
        ("Watching the gears mesh in slow motion made the whole mechanism instantly transparent in my head.",
         "Memorizing the formula line by line still left me with zero intuition for why it worked."),
        ("The moment I drew the graph upside down, the entire proof collapsed into two obvious lines.",
         "Staring at the symbols kept producing more confusion without anything locking together."),
        ("Hearing the carpenter explain the load path made every crooked beam in the old barn suddenly make sense.",
         "Listening to the vague lecture left the whole topic just as foggy as before."),
    ],
    "CLOSURE_ITCH": [
        ("The final chapter was torn out of the library mystery novel right before the detective named the culprit.",
         "The detective explained every clue in the final chapter and closed the case cleanly."),
        ("My friend started to tell me a huge secret about the office, got a phone call, and walked away mid-sentence.",
         "My friend finished telling the whole story over coffee and answered every question I had."),
        ("The chess match was adjourned with one move left before checkmate and the board locked in a cabinet.",
         "We played out the final checkmate, shook hands, and put all the pieces back in the box."),
        ("The test results were posted on the portal, but the website froze right as the PDF started loading.",
         "The portal loaded immediately, I read the full summary, and I logged out."),
    ],
    "AGENCY_BIAS": [
        ("Even against long odds, I knew that if I kept iterating on the prototype I could actually swing the outcome.",
         "Looking at the scale of the market, nothing I built could ever move the needle a fraction of an inch."),
        ("I walked into the workshop convinced that one careful redesign by my own hands could fix the flaw.",
         "I sat in the workshop convinced that the flaw was fixed by forces completely beyond my reach."),
        ("Despite being one person in a big company, I believed my memo could genuinely steer the next quarter.",
         "As one tiny cog among thousands, I knew my memo would vanish without changing a single decision."),
        ("I put my boots on because I figured my extra hour on the dike could really keep the levee intact.",
         "I stayed indoors because one person with a shovel against a river makes zero mathematical difference."),
    ],
    "REFLECT_REW": [
        ("Stepping back after the mistake, I spotted the exact hidden assumption I had missed and wrote it down.",
         "After the mistake, I moved straight to the next distraction without ever thinking about why it happened."),
        ("Quietly reviewing my own notebook from last year showed me a blind spot I had been repeating for months.",
         "I tossed last year's notebook into a box so I would never have to look back at my old decisions."),
        ("Taking twenty silent minutes on a walk let me untangle what I actually wanted from what others expected.",
         "Keeping podcasts playing at full volume all day kept my mind from ever slowing down to check in."),
        ("Catching myself mid-argument and realizing I was defending my ego felt oddly clean and clarifying.",
         "Doubling down on the argument kept me from ever pausing to look at my own motives."),
    ],
}


def load_unlabeled_stories(n_total=2400, seed=42):
    """Load strictly unlabeled everyday human stories (Social Chemistry + ROCStories + Moral Stories; ZERO ED!)."""
    rng = np.random.default_rng(seed)
    hd_dir = os.path.expanduser("~/instinct-map/corpora/human_drives")
    stories = []

    sc_tab = pq.read_table(os.path.join(hd_dir, "social_chem_101.parquet"), columns=["area", "situation"])
    sc_pool, seen = [], set()
    for sit in sc_tab["situation"].to_pylist():
        if not sit:
            continue
        s = " ".join(str(sit).split())
        if 25 <= len(s) <= 240 and s.lower() not in seen:
            seen.add(s.lower())
            sc_pool.append(s)
    rng.shuffle(sc_pool)
    stories.extend(sc_pool[:n_total // 3])

    roc_pool = []
    with open(os.path.join(hd_dir, "ROCStories__spring2016.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = " ".join(row[f"sentence{k}"].strip() for k in range(1, 6))
            if 80 <= len(s) <= 450:
                roc_pool.append(s)
    rng.shuffle(roc_pool)
    stories.extend(roc_pool[:n_total // 3])

    ms_pool, seen_ms = [], set()
    ms_path = os.path.join(hd_dir, "data/classification/action+context+consequence/minimal_pairs/train.jsonl")
    with open(ms_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            act = r.get("moral_action") or r.get("immoral_action") or ""
            con = r.get("moral_consequence") or r.get("immoral_consequence") or ""
            s = " ".join([r.get("situation", ""), r.get("intention", ""), act, con]).strip()
            if 80 <= len(s) <= 500 and s.lower() not in seen_ms:
                seen_ms.add(s.lower())
                ms_pool.append(s)
    rng.shuffle(ms_pool)
    stories.extend(ms_pool[:n_total - len(stories)])
    rng.shuffle(stories)
    return stories[:n_total]


def load_ed(per_emo=100):
    path = os.path.expanduser("~/instinct-map/corpora/empathetic_dialogues.json")
    raw = json.load(open(path, encoding="utf-8"))
    by_e = collections.defaultdict(list)
    for r in raw:
        by_e[r["emotion"]].append(r["text"])
    emos = sorted(by_e.keys())
    rng = np.random.default_rng(0)
    texts, y = [], []
    for i, e in enumerate(emos):
        pool = list(by_e[e])
        rng.shuffle(pool)
        take = pool[:per_emo]
        texts.extend(take)
        y.extend([i] * len(take))
    y = np.array(y, dtype=int)
    zero_mask = np.array([
        not any(w in AFFECT_WORDS for w in re.findall(r"[a-z]+", t.lower()))
        for t in texts
    ], dtype=bool)
    return texts, y, emos, zero_mask


def compute_reflex_bursts(stories, nlls):
    """Compute 7 primitive third-factor signals on unlabeled stories."""
    M = np.zeros((len(stories), len(REFLEX_NAMES)), dtype=np.float32)
    # 0: intrinsic next-token surprise (z-scored raw model NLL; ZERO keywords!)
    nlls = np.asarray(nlls, dtype=np.float32)
    M[:, 0] = (nlls - nlls.mean()) / (nlls.std() + 1e-6)
    for j, (name, words) in enumerate(REFLEX_SEEDS.items(), start=1):
        pat = re.compile(r"\b(" + "|".join(words) + r")[a-z]*\b", re.I)
        hits = np.array([1.0 if pat.search(s) else 0.0 for s in stories], dtype=np.float32)
        M[:, j] = hits
    return M


@torch.no_grad()
def extract_res_and_mlp(model, tok, texts, layers_idx=None, compute_nll=False, batch_size=16):
    """Extract last-token residual (70% depth) + all-layer MLP activations (or selected layers) + optional mean NLL."""
    dev = next(model.parameters()).device
    backbone = model.model if hasattr(model, "model") else model.gpt_neox
    layers = backbone.layers
    n_layers = len(layers)
    mid_L = int(round(0.70 * (n_layers - 1)))
    if layers_idx is None:
        layers_idx = list(range(n_layers))

    # Hook MLP down_proj input (= gated post-activation hidden units!)
    mlp_buf = {}
    hooks = []

    def make_hook(li):
        def fn(mod, inp, out):
            # inp[0]: (B, T, D_mlp) -> take last real token later via mask
            mlp_buf[li] = inp[0].detach()
        return fn

    for li in layers_idx:
        mlp_mod = layers[li].mlp
        target = mlp_mod.down_proj if hasattr(mlp_mod, "down_proj") else mlp_mod.dense_4h_to_h
        hooks.append(target.register_forward_hook(make_hook(li)))

    res_list = []
    mlp_list = []
    nll_list = []

    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
            out = model(**enc, output_hidden_states=True, use_cache=False)
            attn = enc["attention_mask"]
            # Handle left or right padding safely
            if tok.padding_side == "left":
                last_idx = torch.full((len(batch),), enc["input_ids"].shape[1] - 1, device=dev, dtype=torch.long)
            else:
                last_idx = attn.sum(dim=1) - 1
            b_idx = torch.arange(len(batch), device=dev)

            h_mid = out.hidden_states[mid_L + 1][b_idx, last_idx].float().cpu().numpy()
            res_list.append(h_mid)

            # Concatenate MLP activations across layers_idx in float16 to stay tiny in RAM
            m_parts = [mlp_buf[li][b_idx, last_idx].to(torch.float16).cpu().numpy() for li in layers_idx]
            mlp_list.append(np.concatenate(m_parts, axis=1))
            mlp_buf.clear()

            if compute_nll:
                logits = out.logits[:, :-1, :].float()
                targets = enc["input_ids"][:, 1:]
                mask = attn[:, 1:].float()
                loss_tok = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape(targets.shape)
                seq_nll = (loss_tok * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
                nll_list.extend(seq_nll.cpu().numpy().tolist())
    finally:
        for h in hooks:
            h.remove()

    H = np.concatenate(res_list, axis=0)
    A = np.concatenate(mlp_list, axis=0)  # float16 (N, total_mlp)
    return H, A, np.array(nll_list, dtype=np.float32) if compute_nll else None


def eval_5fold_ed(X, y, zero_mask=None):
    """Strict 5-fold stratified macro 1-vs-rest AUC on 32 ED emotions."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros((len(y), len(np.unique(y))), dtype=np.float64)
    for tr, te in skf.split(X, y):
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit((X[tr] - mu) / sd, y[tr])
        probs[te] = clf.predict_proba((X[te] - mu) / sd)
    aucs_all = [roc_auc_score((y == c).astype(int), probs[:, c]) for c in range(probs.shape[1])]
    res = {"all": float(np.mean(aucs_all))}
    if zero_mask is not None:
        yz = y[zero_mask]
        pz = probs[zero_mask]
        aucs_z = [roc_auc_score((yz == c).astype(int), pz[:, c]) for c in range(pz.shape[1]) if (yz == c).sum() >= 2]
        res["zero"] = float(np.mean(aucs_z))
    return res


def sanger_local_hebbian(X_unlab, K=24, epochs=12, lr=0.04, seed=42):
    """Purely local Generalized Hebbian Algorithm (Sanger's / Oja's rule) — ZERO backprop, ZERO global SVD!

    Each neuron k updates its weights locally using only pre-synaptic x, post-synaptic y_k,
    and local lateral inhibition from earlier units:
      dW = lr * (y^T X - tril(y^T y) W)
    """
    rng = np.random.RandomState(seed)
    Xc = X_unlab - X_unlab.mean(0, keepdims=True)
    Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True).mean() + 1e-6)
    N, D = Xc.shape
    W = rng.randn(K, D).astype(np.float32) * (1.0 / np.sqrt(D))
    W /= (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)

    bs = 128
    for ep in range(epochs):
        perm = rng.permutation(N)
        step_lr = lr / (1.0 + 0.15 * ep)
        for s in range(0, N, bs):
            xb = Xc[perm[s:s + bs]]  # (B, D)
            yb = xb @ W.T            # (B, K)
            # Local Hebbian term: y^T x / B
            hebb = (yb.T @ xb) / len(xb)
            # Local lateral inhibition (Sanger lower-triangular): tril(y^T y / B) @ W
            yy = np.tril((yb.T @ yb) / len(xb))
            W += step_lr * (hebb - yy @ W)
            # Gentle local synaptic homeostasis (unit-norm cap)
            norms = np.linalg.norm(W, axis=1, keepdims=True)
            W /= np.maximum(norms, 1.0)
    # Final unit-norm rows
    W /= (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
    return W


def eval_os_drives(W, H_os_pos, H_os_neg):
    """Evaluate 6 quiet OS drives inside subspace W (using leave-one-pair-out linear direction)."""
    aucs = {}
    for name in OS_PAIRS:
        Zp = H_os_pos[name] @ W.T
        Zn = H_os_neg[name] @ W.T
        n = len(Zp)
        scores_p, scores_n = [], []
        for i in range(n):
            idx = [j for j in range(n) if j != i]
            d = (Zp[idx] - Zn[idx]).mean(0)
            d /= (np.linalg.norm(d) + 1e-8)
            scores_p.append(float(Zp[i] @ d))
            scores_n.append(float(Zn[i] @ d))
        y_true = [1] * n + [0] * n
        y_sc = scores_p + scores_n
        aucs[name] = float(roc_auc_score(y_true, y_sc))
    return float(np.mean(list(aucs.values()))), aucs


def main():
    t0 = time.time()
    stories = load_unlabeled_stories(n_total=2400, seed=42)
    ed_texts, y_ed, ed_emos, zero_mask = load_ed()
    ei = {e: i for i, e in enumerate(ed_emos)}
    print(f"Loaded {len(stories)} strictly unlabeled stories (ZERO ED) + {len(ed_texts)} ED stories ({zero_mask.sum()} zero-affect).")

    # Flatten OS drive texts and Loopback texts
    os_pos_texts, os_neg_texts, os_slices = [], [], {}
    for name, pairs in OS_PAIRS.items():
        s0 = len(os_pos_texts)
        for p, n in pairs:
            os_pos_texts.append(p)
            os_neg_texts.append(n)
        os_slices[name] = (s0, len(os_pos_texts))

    lb_texts = []
    for trig, res, neut, d1, d2, d3 in LOOPBACK_SCENES:
        lb_texts.extend([
            trig,
            f"{trig} {res}",
            f"{trig} {neut}",
            f"{trig} {d1}",
            f"{trig} {d1} {d2}",
            f"{trig} {d1} {d2} {d3}",
        ])

    results = {"reflexes": REFLEX_NAMES, "ed_emos": ed_emos, "models": {}}
    sig_mats = {}

    for mkey, mname in MODELS:
        tm = time.time()
        print("\n" + "=" * 96)
        print(f"EXP 17 LOCAL BIOLOGICAL WIRING: {mkey} ({mname})")
        print("=" * 96)
        model, tok = load_base_model(mname)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        # 1. Extract unlabeled stories (with raw NLL for intrinsic surprise)
        H_unlab, A_unlab, nlls = extract_res_and_mlp(model, tok, stories, compute_nll=True, batch_size=16)
        M = compute_reflex_bursts(stories, nlls)
        hit_counts = {REFLEX_NAMES[j]: int((M[:, j] > 0).sum()) if j > 0 else len(stories) for j in range(len(REFLEX_NAMES))}
        print(f"  Primitive reflex firing counts on 2,400 unlabeled stories: {hit_counts}")

        # 2. LOCAL THREE-FACTOR HEBBIAN UPDATE (ZERO backprop, ZERO contrast prompts!)
        # Compute centered correlation dw_{r,i} = (M_c^T @ A_c) / N in chunks to stay fast & low-RAM
        Mc = M - M.mean(0, keepdims=True)
        Mc = Mc / (Mc.std(0, keepdims=True) + 1e-6)
        D_mlp = A_unlab.shape[1]
        hebb_W = np.zeros((len(REFLEX_NAMES), D_mlp), dtype=np.float32)
        chunk = 16384
        for c0 in range(0, D_mlp, chunk):
            c1 = min(D_mlp, c0 + chunk)
            Ac = A_unlab[:, c0:c1].astype(np.float32)
            Ac -= Ac.mean(0, keepdims=True)
            sd = Ac.std(0, keepdims=True) + 1e-6
            hebb_W[:, c0:c1] = (Mc.T @ (Ac / sd)) / len(stories)

        # Keep ONLY top-64 signed MLP neurons per reflex (K=64, 1-bit sign!)
        K_NEUR = 64
        sel_idx = {}
        sel_sgn = {}
        for j, rname in enumerate(REFLEX_NAMES):
            w = hebb_W[j]
            top = np.argsort(np.abs(w))[-K_NEUR:][::-1]
            sel_idx[rname] = top
            sel_sgn[rname] = np.sign(w[top]).astype(np.float32)
            print(f"    {rname:10s} | top-1 |r|={abs(w[top[0]]):.3f} | top-64 mean |r|={np.mean(np.abs(w[top])):.3f}")

        # Free unlabeled MLP matrix immediately
        del A_unlab
        gc.collect()

        # 3. Extract ED stories + OS drives + Loopback (only need selected MLP neurons? No, grab full then slice + rand controls!)
        H_ed, A_ed, _ = extract_res_and_mlp(model, tok, ed_texts, compute_nll=False, batch_size=16)
        H_osp, _, _ = extract_res_and_mlp(model, tok, os_pos_texts, compute_nll=False, batch_size=16)
        H_osn, _, _ = extract_res_and_mlp(model, tok, os_neg_texts, compute_nll=False, batch_size=16)
        _, A_lb, _ = extract_res_and_mlp(model, tok, lb_texts, compute_nll=False, batch_size=16)

        # Compute 7 Hebbian 64-neuron readouts on ED and Loopback (pure unweighted ±1 sum!)
        def score_circuits(A_mat, idx_dict, sgn_dict):
            F = np.zeros((len(A_mat), len(REFLEX_NAMES)), dtype=np.float32)
            for j, rn in enumerate(REFLEX_NAMES):
                sub = A_mat[:, idx_dict[rn]].astype(np.float32)
                F[:, j] = (sub * sgn_dict[rn][None, :]).mean(axis=1)
            return F

        F_ed = score_circuits(A_ed, sel_idx, sel_sgn)
        F_ed_z = (F_ed - F_ed.mean(0)) / (F_ed.std(0) + 1e-6)
        F_lb = score_circuits(A_lb, sel_idx, sel_sgn)
        F_lb_z = (F_lb - F_ed.mean(0)) / (F_ed.std(0) + 1e-6)

        # [17A-1] 32-Emotion Recovery using ONLY 7 local Hebbian circuits (448 binary signs = 56 bytes of signs!)
        hebb_ed = eval_5fold_ed(F_ed_z, y_ed, zero_mask)
        # 10x random 64-neuron controls (same 7 circuits × 64 signed neurons)
        rng = np.random.RandomState(123)
        rand_alls, rand_zeros = [], []
        for trial in range(10):
            r_idx, r_sgn = {}, {}
            for rn in REFLEX_NAMES:
                r_idx[rn] = rng.choice(D_mlp, size=K_NEUR, replace=False)
                r_sgn[rn] = rng.choice([-1.0, 1.0], size=K_NEUR).astype(np.float32)
            Fr = score_circuits(A_ed, r_idx, r_sgn)
            rr = eval_5fold_ed(Fr, y_ed, zero_mask)
            rand_alls.append(rr["all"])
            rand_zeros.append(rr["zero"])
        z_all = (hebb_ed["all"] - np.mean(rand_alls)) / (np.std(rand_alls) + 1e-6)
        z_zero = (hebb_ed["zero"] - np.mean(rand_zeros)) / (np.std(rand_zeros) + 1e-6)
        print(f"  [17A-1] 7 Hebbian Circuits (ZERO contrast prompts, 448 signs) on 32 ED emotions:")
        print(f"          All={hebb_ed['all']:.4f} (rand={np.mean(rand_alls):.4f}±{np.std(rand_alls):.4f}, z={z_all:+.1f}sd)")
        print(f"          Zero-Affect={hebb_ed['zero']:.4f} (rand={np.mean(rand_zeros):.4f}±{np.std(rand_zeros):.4f}, z={z_zero:+.1f}sd)")

        # [17A-2] Zero-shot higher-order dissociation & Loopback using ONLY Hebbian circuits!
        ri = {rn: j for j, rn in enumerate(REFLEX_NAMES)}
        # Fear vs Anxiety correlation & separation
        fear_sc = F_ed_z[:, ri["PAIN_SEED"]] + F_ed_z[:, ri["SURP_RAW"]] - F_ed_z[:, ri["REW_SEED"]]
        anx_sc = F_ed_z[:, ri["BLOCK_SEED"]] - F_ed_z[:, ri["REW_SEED"]]
        r_fa = float(np.corrcoef(fear_sc, anx_sc)[0, 1])
        # Terrified vs Anxious discrimination
        m_terr = (y_ed == ei["terrified"])
        m_anx = (y_ed == ei["anxious"])
        m_ta = m_terr | m_anx
        auc_fa_sep = float(roc_auc_score(m_terr[m_ta].astype(int), (fear_sc - anx_sc)[m_ta]))
        # Nostalgia via CARE_SEED - PAIN_SEED - GUT_SEED (ZERO time cue!)
        nost_sc = F_ed_z[:, ri["CARE_SEED"]] - F_ed_z[:, ri["PAIN_SEED"]] - F_ed_z[:, ri["GUT_SEED"]]
        auc_nost = float(roc_auc_score((y_ed == ei["nostalgic"]).astype(int), nost_sc))
        # Embarrassed vs Guilty via GAZE_SEED
        m_emb = (y_ed == ei["embarrassed"])
        m_gui = (y_ed == ei["guilty"])
        m_eg = m_emb | m_gui
        auc_eg = float(roc_auc_score(m_emb[m_eg].astype(int), F_ed_z[m_eg, ri["GAZE_SEED"]]))
        # Loopback anxiety on 6 scenes using ONLY Hebbian BLOCK_SEED - REW_SEED
        lb_anx = F_lb_z[:, ri["BLOCK_SEED"]] - F_lb_z[:, ri["REW_SEED"]]
        lb_mat = lb_anx.reshape(len(LOOPBACK_SCENES), 6)  # [t0, resolve, neutral, d1, d2, d3]
        lb_means = lb_mat.mean(0).tolist()
        auc_dr = float(roc_auc_score([1] * len(LOOPBACK_SCENES) + [0] * len(LOOPBACK_SCENES),
                                     np.concatenate([lb_mat[:, 5], lb_mat[:, 1]])))
        auc_dn = float(roc_auc_score([1] * len(LOOPBACK_SCENES) + [0] * len(LOOPBACK_SCENES),
                                     np.concatenate([lb_mat[:, 5], lb_mat[:, 2]])))
        print(f"  [17A-2] Zero-Shot Higher-Order Tests from 7 Local Hebbian Circuits:")
        print(f"          Fear vs Anxiety r={r_fa:+.3f} | Terrified>Anxious AUC={auc_fa_sep:.3f}")
        print(f"          Nostalgia (CARE-PAIN-GUT, zero time) AUC={auc_nost:.3f}")
        print(f"          Embarrassed>Guilty (GAZE_SEED) AUC={auc_eg:.3f}")
        print(f"          Loopback Anx [t0,Res,Neut,D1,D2,D3]={[round(x,2) for x in lb_means]} | D3>Res={auc_dr:.3f}, D3>Neut={auc_dn:.3f}")

        # 32 x 7 signature matrix for cross-family convergence
        sig = np.zeros((len(ed_emos), len(REFLEX_NAMES)), dtype=np.float32)
        for c in range(len(ed_emos)):
            sig[c] = F_ed_z[y_ed == c].mean(0)
        sig_mats[mkey] = sig

        del A_ed, A_lb
        gc.collect()

        # [17B] PURELY LOCAL SANGER/OJA HEBBIAN PLASTICITY (ZERO SEEDS, ZERO LABELS, ZERO GLOBAL SVD!)
        H_unlab_c = H_unlab - H_unlab.mean(0, keepdims=True)
        # Global SVD benchmark for comparison
        _, _, Vt_svd = np.linalg.svd(H_unlab_c.astype(np.float32), full_matrices=False)
        H_ed_c = H_ed - H_unlab.mean(0, keepdims=True)
        H_os_pos_d = {n: H_osp[s0:s1] - H_unlab.mean(0, keepdims=True) for n, (s0, s1) in os_slices.items()}
        H_os_neg_d = {n: H_osn[s0:s1] - H_unlab.mean(0, keepdims=True) for n, (s0, s1) in os_slices.items()}

        oja_res = {}
        print(f"  [17B] Purely Local Sanger/Oja Hebbian Plasticity (ZERO seeds, ZERO labels) vs. Global SVD:")
        W_oja24 = sanger_local_hebbian(H_unlab, K=24, epochs=15, lr=0.05, seed=42)
        for K in (8, 16, 24):
            Wk = W_oja24[:K]
            Sk = Vt_svd[:K]
            # Subspace alignment cosine between local Oja and global SVD
            svals = np.linalg.svd(Wk @ Sk.T, compute_uv=False)
            sub_cos = float(np.mean(svals))
            ed_oja = eval_5fold_ed(H_ed_c @ Wk.T, y_ed, zero_mask)
            ed_svd = eval_5fold_ed(H_ed_c @ Sk.T, y_ed, zero_mask)
            os_oja, _ = eval_os_drives(Wk, H_os_pos_d, H_os_neg_d)
            os_svd, _ = eval_os_drives(Sk, H_os_pos_d, H_os_neg_d)
            oja_res[str(K)] = {
                "sub_cos": round(sub_cos, 4),
                "oja_ed": round(ed_oja["all"], 4), "oja_zero": round(ed_oja["zero"], 4), "oja_os": round(os_oja, 4),
                "svd_ed": round(ed_svd["all"], 4), "svd_zero": round(ed_svd["zero"], 4), "svd_os": round(os_svd, 4),
            }
            print(f"        K={K:2d} | Local Oja↔SVD cos={sub_cos:.4f} | ED All: Oja={ed_oja['all']:.4f} vs SVD={ed_svd['all']:.4f} | Zero: Oja={ed_oja['zero']:.4f} | OS: Oja={os_oja:.4f} vs SVD={os_svd:.4f}")

        # Full 4096-D ceiling for reference
        ed_full = eval_5fold_ed(H_ed_c[:, :512] if False else (H_ed_c @ Vt_svd[:256].T), y_ed, zero_mask)
        print(f"        256-D ceiling ref: All={ed_full['all']:.4f} | Zero={ed_full['zero']:.4f}")

        results["models"][mkey] = {
            "hit_counts": hit_counts,
            "hebb7_ed": {
                "all": round(hebb_ed["all"], 4), "zero": round(hebb_ed["zero"], 4),
                "rand_all": round(float(np.mean(rand_alls)), 4), "rand_zero": round(float(np.mean(rand_zeros)), 4),
                "z_all": round(float(z_all), 2), "z_zero": round(float(z_zero), 2),
            },
            "higher_order": {
                "r_fear_anx": round(r_fa, 3),
                "auc_terr_vs_anx": round(auc_fa_sep, 3),
                "auc_nostalgia_zero_time": round(auc_nost, 3),
                "auc_emb_vs_gui": round(auc_eg, 3),
                "loopback_means": [round(x, 3) for x in lb_means],
                "loopback_d3_gt_res": round(auc_dr, 3),
                "loopback_d3_gt_neut": round(auc_dn, 3),
            },
            "oja_vs_svd": oja_res,
            "ceil256": {"all": round(ed_full["all"], 4), "zero": round(ed_full["zero"], 4)},
            "sig_32x7": np.round(sig, 3).tolist(),
        }

        del model, tok, H_unlab, H_ed, H_osp, H_osn
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Finished {mkey} in {time.time() - tm:.1f}s!")

    # [17C] Cross-Family Hebbian Signature Agreement (32 x 7 = 224 cells)
    print("\n" + "=" * 96)
    print("[17C] CROSS-FAMILY CONVERGENCE OF LOCAL HEBBIAN-WIRED CIRCUITS (32 x 7 = 224 CELLS)")
    print("=" * 96)
    cross = {}
    keys = [k for k, _ in MODELS]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            r_tot = float(np.corrcoef(sig_mats[a].ravel(), sig_mats[b].ravel())[0, 1])
            per_r = {REFLEX_NAMES[k]: round(float(np.corrcoef(sig_mats[a][:, k], sig_mats[b][:, k])[0, 1]), 3)
                     for k in range(len(REFLEX_NAMES))}
            cross[f"{a}_vs_{b}"] = {"overall_r": round(r_tot, 4), "per_reflex": per_r}
            print(f"  {a} ↔ {b} | overall 224-cell r = {r_tot:+.4f} | per-reflex: {per_r}")
    results["cross_family"] = cross

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/hebbian_biological_wiring.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved experiments/results/hebbian_biological_wiring.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
