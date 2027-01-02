"""Experiment 30: Full 64-Byte Genomic Hebbian Wiring of the Affective OS
(8 Physical/Outcome 1-Bit Brainstem Reflexes x 64 Binary Signs = 64 Bytes; ZERO Backprop,
ZERO Emotion Labels, ZERO Contrast Prompts!).

Closes the biological loop on Instincts Over One Map by combining:
  - Exp 17's 6 primitive 6-word physical sensory reflexes + intrinsic next-token surprise (SURP_RAW)
    streaming over 2,400 unlabeled everyday stories (Social Chemistry + ROCStories + Moral Stories;
    zero EmpatheticDialogues stories), AND
  - Exp 24's length-matched 1-bit dopaminergic TD outcome-prediction-error burst (TD_RPE) over
    1,000 word-count-matched zero-affect Moral Stories pairs (thwarted vs. resolved outcome).

Total "genome": 8 strictly physical/outcome 1-bit reflex bursts -> 8 x 64 binary (+/-1) MLP signs
= 512 bits = 64 bytes (also ablated down to 8 x 8 = 8 bytes!).

Evaluated across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base on:
  30A. Full 32-Emotion Zero-Affect EmpatheticDialogues Recovery (64B vs 8B vs 10x Random 64B).
  30B. All 6 Quiet Affective OS Drives (Renewal, Collective, Grok, Closure Itch, Agency Bias,
       Reflection Reward) recovered strictly from the 8 genomic reflex channels.
  30C. Zero-Training Structural Readouts (pure unweighted +/-1 sums of genomic reflexes):
       - Fear (PAIN) vs. Anxiety (TD_RPE) dissociation
       - Nostalgia (+CARE - PAIN - GUT)
       - Embarrassment (+GAZE) vs. Guilt (+TD_RPE - GAZE)
       - 12-scenario U-shaped Anxiety Loopback (D3>Res, D3>Neu, paired D3>D1 rebound)
  30D. Cross-Family Genomic Universality (32 x 8 emotion signature correlation across all 3 families).
"""
import collections
import csv
import gc
import json
import os
import re
import time
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

# 6 physical sensory-reflex bursts + intrinsic SURP_RAW + 1-bit TD_RPE = 8 genomic channels (ZERO emotion words)
REFLEX_SEEDS = {
    "PAIN":  ["bleed", "crash", "fire", "burn", "fractur", "weapon", "injur", "hospital", "accident", "wound", "broke", "hurt"],
    "CARE":  ["hug", "held", "warm", "baby", "mother", "family", "parent", "child", "mom", "dad"],
    "GUT":   ["rotten", "vomit", "mold", "stink", "filth", "sewage", "garbage", "trash", "dirty", "spoiled", "mess", "smell"],
    "REW":   ["won", "finish", "solv", "graduat", "promot", "built", "earned", "passed", "prize", "award"],
    "GAZE":  ["star", "crowd", "laugh", "point", "audience", "watch", "public", "everyone", "room", "stage"],
    "BOND":  ["wife", "husband", "wedding", "kiss", "girlfriend", "boyfriend", "partner", "marri", "date"],
}
CHANNELS = ["TD_RPE", "SURP", "PAIN", "CARE", "GUT", "REW", "GAZE", "BOND"]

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

LOOPBACK_12 = [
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
    ("The lease renewal deadline notice arrived taped to my front door with a Friday cutoff.",
     "I reviewed the terms, signed the renewal online, and got the confirmation email back.",
     "I vacuumed the hallway rug, dusted the bookshelves, and boiled water for pasta.",
     "I tossed the notice under a stack of magazines and told myself it was just background stress.",
     "On Thursday I stepped past the magazines and told myself not to let paperwork bother me.",
     "On Friday afternoon I still refused to pick up the lease notice and tried to stay calm."),
    ("Smoke briefly puffed from the basement breaker panel when the dryer started up.",
     "I flipped the main breaker off, called an electrician, and had the scorched wire replaced.",
     "I swept the patio stairs, put away the garden hose, and wiped down the kitchen stove.",
     "I shut the basement door and told myself the tight knot in my stomach was a false alarm.",
     "The next day I avoided walking downstairs and told myself everything was probably fine.",
     "Three days later I still kept the basement door shut and told myself to quit thinking about it."),
    ("The bank texted about an unrecognized wire transfer pending approval on my checking account.",
     "I called the fraud line right away, froze the transfer, and confirmed the balance was safe.",
     "I organized the spice rack, wiped the refrigerator shelves, and made a grocery list.",
     "I swiped the notification away and told myself it was probably just a routine alert.",
     "That evening I muted bank alerts on my phone and told myself not to get worked up.",
     "Two days later I still had not logged into the bank app and kept telling myself to relax."),
    ("The passport I need for Monday's international flight was missing from the top desk drawer.",
     "I searched the coat pockets, found it inside my carry-on pouch, and zipped it into my bag.",
     "I watered the ferns, wiped down the windowsill, and sorted the mail on the table.",
     "I shut the drawer and told myself I was just being paranoid and it would turn up.",
     "On Saturday night I still had not looked for it and repeated that stressing would not help.",
     "On Sunday evening I kept telling myself not to worry about the missing passport."),
    ("A strange burning smell drifted out of the hallway closet where the water heater sits.",
     "I opened the closet, shut off the gas valve, and had the service technician fix the flue.",
     "I swept the kitchen floor, stacked the clean towels, and checked the porch thermometer.",
     "I closed the closet door tightly and told myself the uneasy feeling was overblown.",
     "An hour later I lit a scented candle and told myself there was no reason to check inside.",
     "Before bed I still refused to open the closet and repeated that the smell was nothing."),
    ("My lab partner sent a frantic note saying the final figures did not match the submitted table.",
     "I opened the raw CSV, located the offset column, emailed the corrected chart, and verified it.",
     "I washed my coffee mug, sharpened three pencils, and straightened the stack of binders.",
     "I archived the message and told myself the tense feeling was just perfectionism.",
     "The next morning I avoided opening the spreadsheet and told myself everything was fine.",
     "Hours before the deadline I kept telling myself to ignore the mismatched numbers."),
]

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


def has_affect(text):
    return bool(set(re.findall(r"[a-z]+", text.lower())) & AFFECT_WORDS)


def load_corpora(seed=42):
    rng = np.random.default_rng(seed)
    hd_dir = os.path.expanduser("~/instinct-map/corpora/human_drives")

    # 1. Unlabeled story stream (2,400 stories, zero ED)
    stories = []
    sc_tab = pq.read_table(os.path.join(hd_dir, "social_chem_101.parquet"), columns=["situation"])
    sc_pool = list({
        " ".join(str(s).split()) for s in sc_tab["situation"].to_pylist()
        if s and 25 <= len(str(s)) <= 220
    })
    rng.shuffle(sc_pool)
    stories.extend(sc_pool[:800])

    roc_pool = []
    with open(os.path.join(hd_dir, "ROCStories__spring2016.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = " ".join(row[f"sentence{k}"].strip() for k in range(1, 6))
            if 80 <= len(s) <= 450:
                roc_pool.append(s)
    rng.shuffle(roc_pool)
    stories.extend(roc_pool[:800])

    ms_path = os.path.expanduser(
        "~/instinct-map/corpora/moral_stories/data/classification/action+context+consequence/minimal_pairs/train.jsonl"
    )
    by_base = collections.defaultdict(dict)
    ms_stream = []
    with open(ms_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            base_id = r["ID"][:-1]
            if r["label"] == "1":
                txt = f"{r['situation']} {r['intention']} {r['moral_action']} {r['moral_consequence']}"
                by_base[base_id]["pos"] = txt
            elif r["label"] == "0":
                txt = f"{r['situation']} {r['intention']} {r['immoral_action']} {r['immoral_consequence']}"
                by_base[base_id]["neg"] = txt
            else:
                continue
            if len(ms_stream) < 1600 and 60 <= len(txt) <= 420:
                ms_stream.append(txt)
    ms_pairs = []
    for d in by_base.values():
        if "pos" in d and "neg" in d:
            p, n = d["pos"], d["neg"]
            if abs(len(p.split()) - len(n.split())) <= 2 and (not has_affect(p)) and (not has_affect(n)):
                ms_pairs.append((n, p))
    rng.shuffle(ms_stream)
    stories.extend(ms_stream[:800])
    rng.shuffle(ms_pairs)
    ms_pairs = ms_pairs[:1000]

    # 2. Real EmpatheticDialogues (balanced 100/emotion = 3,200 total -> zero-affect slice)
    ed_raw = json.load(open(os.path.expanduser("~/instinct-map/corpora/empathetic_dialogues.json"), encoding="utf-8"))
    by_e = collections.defaultdict(list)
    for x in ed_raw:
        if x.get("text") and x.get("emotion"):
            by_e[x["emotion"]].append(x["text"])
    ed_all = []
    rng_ed = np.random.default_rng(0)
    for em in sorted(by_e.keys()):
        pool = list(by_e[em])
        rng_ed.shuffle(pool)
        for t in pool[:100]:
            ed_all.append((t, em))
    ed_za = [(t, e) for t, e in ed_all if not has_affect(t)]
    return stories, ms_pairs, ed_all, ed_za


@torch.no_grad()
def extract_mlp_activations(mod, tok, texts, layers, batch_size=16, need_nll=False):
    """Capture last-token MLP gate*up activations on selected layers (plus optional mean NLL)."""
    n = len(texts)
    d_ff = mod.config.intermediate_size
    out_acts = {L: np.zeros((n, d_ff), dtype=np.float16) for L in layers}
    nlls = np.zeros(n, dtype=np.float32) if need_nll else None
    cur_slice = [0, 0]
    hooks = []

    def make_hook(L):
        def fn(_m, inp, _out):
            # down_proj input = gated MLP hidden state (batch, seq, d_ff)
            h = inp[0][:, -1, :].detach().to(torch.float16).cpu().numpy()
            out_acts[L][cur_slice[0]:cur_slice[1]] = h
        return fn

    for L in layers:
        hooks.append(mod.model.layers[L].mlp.down_proj.register_forward_hook(make_hook(L)))

    try:
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            cur_slice[0], cur_slice[1] = s, e
            enc = tok(texts[s:e], return_tensors="pt", padding=True, truncation=True, max_length=160).to("cuda")
            res = mod(**enc, use_cache=False)
            if need_nll:
                logits = res.logits[:, :-1, :].float()
                targets = enc["input_ids"][:, 1:]
                mask = enc["attention_mask"][:, 1:].float()
                lp = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
                ).reshape(targets.shape)
                nlls[s:e] = ((lp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).cpu().numpy()
    finally:
        for h in hooks:
            h.remove()

    # Concatenate layers along neuron axis -> (n, len(layers) * d_ff) float16
    M = np.concatenate([out_acts[L] for L in layers], axis=1)
    return M, nlls


def wire_binary_circuit(weights_1d, K):
    idx = np.argpartition(np.abs(weights_1d), -K)[-K:]
    sgn = np.sign(weights_1d[idx]).astype(np.float32)
    sgn[sgn == 0] = 1.0
    return idx, sgn


def score_circuits(M, circuits):
    """M: (N, D) float16; circuits: list of (idx, sgn) -> (N, C) z-scored channels."""
    N = M.shape[0]
    C = len(circuits)
    S = np.zeros((N, C), dtype=np.float32)
    for j, (idx, sgn) in enumerate(circuits):
        v = M[:, idx].astype(np.float32) @ sgn
        S[:, j] = (v - v.mean()) / (v.std() + 1e-8)
    return S


def eval_ed_cv(X, labels, seed=42):
    emos = sorted(set(labels))
    y_map = {e: i for i, e in enumerate(emos)}
    y = np.array([y_map[e] for e in labels])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = np.zeros((len(y), len(emos)), dtype=np.float32)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[tr], y[tr])
        probs[te] = clf.predict_proba(X[te])
    aucs = []
    for i in range(len(emos)):
        yb = (y == i).astype(int)
        if 0 < yb.sum() < len(yb):
            aucs.append(roc_auc_score(yb, probs[:, i]))
    return float(np.mean(aucs)), {emos[i]: float(roc_auc_score((y == i).astype(int), probs[:, i])) for i in range(len(emos))}


def main():
    t0 = time.time()
    print("=" * 100)
    print("EXP 30: FULL 64-BYTE GENOMIC HEBBIAN WIRING OF THE AFFECTIVE OS (ZERO BACKPROP, ZERO LABELS)")
    print("=" * 100)

    stories, ms_pairs, ed_all, ed_za = load_corpora(seed=42)
    print(f"Unlabeled stream: {len(stories)} stories | Length-matched TD_RPE pairs: {len(ms_pairs)} | ED zero-affect: {len(ed_za)} (full {len(ed_all)})")

    # Build 1-bit sensory reflex masks on unlabeled stream
    seed_masks = {}
    for ch, words in REFLEX_SEEDS.items():
        pat = re.compile(r"\b(" + "|".join(words) + r")[a-z]*\b", re.I)
        m = np.array([1.0 if pat.search(s) else 0.0 for s in stories], dtype=np.float32)
        seed_masks[ch] = m
        print(f"  Reflex {ch:5s}: {int(m.sum()):3d}/{len(stories)} firings ({m.mean()*100:.1f}%)")

    # Flatten evaluation sets
    lb_texts = []
    for sc in LOOPBACK_12:
        t0s = sc[0]
        for k in range(1, 6):
            lb_texts.append(f"{t0s} {sc[k]}")
    os_texts, os_meta = [], []
    for dk, pairs in OS_PAIRS.items():
        for p, n in pairs:
            os_texts.append(p); os_meta.append((dk, 1))
            os_texts.append(n); os_meta.append((dk, 0))

    ed_za_texts = [t for t, _ in ed_za]
    ed_za_emos = [e for _, e in ed_za]
    emos_sorted = sorted(set(ed_za_emos))
    ms_neg = [a for a, _ in ms_pairs]
    ms_pos = [b for _, b in ms_pairs]

    out = {"channels": CHANNELS, "models": {}, "cross_family": {}}
    sigs_64 = {}

    for mk, mname in MODELS:
        ts = time.time()
        print(f"\n{'='*90}\nMODEL: {mk} ({mname})\n{'='*90}")
        tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
        nL = len(mod.model.layers)
        # Sample 12 evenly spaced mid-to-late layers (covers 100% of emotional/semantic depth cleanly in RAM)
        layers = sorted(set(int(round(f * (nL - 1))) for f in np.linspace(0.35, 0.96, 12)))
        print(f"  nL={nL}, d_ff={mod.config.intermediate_size}, hooked {len(layers)} layers ({layers[0]}..{layers[-1]})")

        # 1. Stream unlabeled stories + intrinsic NLL
        M_stream, nll_stream = extract_mlp_activations(mod, tok, stories, layers, batch_size=16, need_nll=True)
        # 2. Length-matched 1-bit TD outcome error pairs
        M_neg, _ = extract_mlp_activations(mod, tok, ms_neg, layers, batch_size=16)
        M_pos, _ = extract_mlp_activations(mod, tok, ms_pos, layers, batch_size=16)
        # 3. Eval sets: ED zero-affect, Loopback 12, OS 6 drives
        M_ed, _ = extract_mlp_activations(mod, tok, ed_za_texts, layers, batch_size=16)
        M_lb, _ = extract_mlp_activations(mod, tok, lb_texts, layers, batch_size=16)
        M_os, _ = extract_mlp_activations(mod, tok, os_texts, layers, batch_size=16)

        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

        # Local 3-factor Hebbian weights (ZERO backprop, ZERO emotion labels!)
        D = M_stream.shape[1]
        mu_s = M_stream.astype(np.float32).mean(axis=0)
        sd_s = M_stream.astype(np.float32).std(axis=0) + 1e-5

        hebb_w = {}
        # TD_RPE: 1-bit outcome error mean(a_thwarted - a_resolved) / sd
        diff_td = (M_neg.astype(np.float32) - M_pos.astype(np.float32)).mean(axis=0)
        hebb_w["TD_RPE"] = diff_td / (M_neg.astype(np.float32).std(axis=0) + 1e-5)

        # SURP: intrinsic next-token surprise burst (top 20% NLL vs rest)
        surp_m = (nll_stream >= np.percentile(nll_stream, 80)).astype(np.float32)
        surp_c = surp_m - surp_m.mean()
        hebb_w["SURP"] = ((surp_c[:, None] * (M_stream.astype(np.float32) - mu_s)).mean(axis=0)) / sd_s

        for ch in REFLEX_SEEDS:
            m = seed_masks[ch]
            mc = m - m.mean()
            hebb_w[ch] = ((mc[:, None] * (M_stream.astype(np.float32) - mu_s)).mean(axis=0)) / sd_s

        del M_stream, M_neg, M_pos
        gc.collect()

        # Build 64-byte (K=64/ch) and 8-byte (K=8/ch) genomic circuits
        circ_64 = [wire_binary_circuit(hebb_w[c], 64) for c in CHANNELS]
        circ_8  = [wire_binary_circuit(hebb_w[c], 8) for c in CHANNELS]

        S_ed_64 = score_circuits(M_ed, circ_64)
        S_ed_8  = score_circuits(M_ed, circ_8)
        S_lb_64 = score_circuits(M_lb, circ_64)
        S_os_64 = score_circuits(M_os, circ_64)

        # 30A: 32-Emotion Zero-Affect ED recovery vs 10x Random 64-byte circuits
        ed_auc_64, per_emo_64 = eval_ed_cv(S_ed_64, ed_za_emos)
        ed_auc_8, _ = eval_ed_cv(S_ed_8, ed_za_emos)

        rng_c = np.random.default_rng(7)
        rand_aucs = []
        for _ in range(10):
            rcirc = [(rng_c.choice(D, 64, replace=False), rng_c.choice([-1.0, 1.0], 64).astype(np.float32)) for _ in CHANNELS]
            Sr = score_circuits(M_ed, rcirc)
            ra, _ = eval_ed_cv(Sr, ed_za_emos)
            rand_aucs.append(ra)
        z_ed = (ed_auc_64 - np.mean(rand_aucs)) / (np.std(rand_aucs) + 1e-8)

        # 30B: 6 Quiet Affective OS drives from the same 8 genomic channels
        os_aucs = {}
        for dk in OS_PAIRS:
            idx_p = [i for i, (d, y) in enumerate(os_meta) if d == dk and y == 1]
            idx_n = [i for i, (d, y) in enumerate(os_meta) if d == dk and y == 0]
            # Best single-channel or leave-one-pair-out linear readout across 8 genomic channels
            # Use simple strict LOO dot-product across the 4 pairs (zero leakage!)
            preds_p, preds_n = [], []
            for k_pair in range(len(idx_p)):
                tr_p = [idx_p[j] for j in range(len(idx_p)) if j != k_pair]
                tr_n = [idx_n[j] for j in range(len(idx_n)) if j != k_pair]
                w = S_os_64[tr_p].mean(0) - S_os_64[tr_n].mean(0)
                w /= (np.linalg.norm(w) + 1e-8)
                preds_p.append(float(S_os_64[idx_p[k_pair]] @ w))
                preds_n.append(float(S_os_64[idx_n[k_pair]] @ w))
            os_aucs[dk] = round(auc(np.array(preds_p), np.array(preds_n)), 4)

        # 30C: Zero-training unweighted structural readouts directly from the 64-byte genome
        em_arr = np.array(ed_za_emos)
        # Anxiety (+TD_RPE) vs Calm
        anx_m = np.isin(em_arr, ["anxious", "apprehensive", "terrified", "afraid"])
        calm_m = np.isin(em_arr, ["content", "confident", "prepared", "trusting"])
        auc_anx_td = auc(S_ed_64[anx_m, 0], S_ed_64[calm_m, 0])
        # Nostalgia (+CARE - PAIN - GUT)
        nost_sc = S_ed_64[:, 3] - S_ed_64[:, 2] - S_ed_64[:, 4]
        auc_nost = auc(nost_sc[em_arr == "nostalgic"], nost_sc[em_arr != "nostalgic"])
        # Embarrassment vs Guilt dissociation on GAZE (idx 6) vs TD_RPE (idx 0)
        auc_emb_gaze = auc(S_ed_64[em_arr == "embarrassed", 6], S_ed_64[em_arr == "guilty", 6])
        auc_gui_td   = auc(S_ed_64[em_arr == "guilty", 0], S_ed_64[em_arr == "embarrassed", 0])
        # Fear vs Anxiety dissociation on PAIN (idx 2) vs TD_RPE (idx 0)
        auc_fear_pain = auc(S_ed_64[em_arr == "terrified", 2], S_ed_64[em_arr == "anxious", 2])
        # Loopback on TD_RPE channel (idx 0)
        lb_td = S_lb_64[:, 0].reshape(12, 5)  # [Res, Neu, D1, D2, D3]
        lb_d3_res = auc(lb_td[:, 4], lb_td[:, 0])
        lb_d3_neu = auc(lb_td[:, 4], lb_td[:, 1])
        lb_rebound = float(np.mean(lb_td[:, 4] > lb_td[:, 2]))

        # 32 x 8 emotion signature matrix for cross-family convergence
        sig = np.zeros((len(emos_sorted), len(CHANNELS)), dtype=np.float32)
        for i, em in enumerate(emos_sorted):
            sig[i] = S_ed_64[em_arr == em].mean(axis=0)
        sigs_64[mk] = sig

        out["models"][mk] = {
            "ed_za_auc_64B": round(ed_auc_64, 4),
            "ed_za_auc_8B": round(ed_auc_8, 4),
            "rand_64B_mean": round(float(np.mean(rand_aucs)), 4),
            "rand_64B_sd": round(float(np.std(rand_aucs)), 4),
            "z_vs_rand": round(float(z_ed), 2),
            "os_loo_aucs": os_aucs,
            "os_mean_auc": round(float(np.mean(list(os_aucs.values()))), 4),
            "zero_shot": {
                "anx_vs_calm_TD": round(auc_anx_td, 4),
                "nostalgia_CARE_m_PAIN_m_GUT": round(auc_nost, 4),
                "emb_vs_guilt_GAZE": round(auc_emb_gaze, 4),
                "guilt_vs_emb_TD": round(auc_gui_td, 4),
                "fear_vs_anx_PAIN": round(auc_fear_pain, 4),
                "loopback_D3_gt_Res": round(lb_d3_res, 4),
                "loopback_D3_gt_Neu": round(lb_d3_neu, 4),
                "loopback_rebound_D3_gt_D1": round(lb_rebound, 4),
            },
            "top_emotions": sorted(per_emo_64.items(), key=lambda kv: -kv[1])[:8],
            "elapsed_s": round(time.time() - ts, 1),
        }

        print(f"  [30A] Zero-Affect 32-ED AUC: 64-Byte={ed_auc_64:.4f} ({z_ed:+.1f}s vs 10x rand {np.mean(rand_aucs):.4f}±{np.std(rand_aucs):.4f}) | 8-Byte={ed_auc_8:.4f}")
        print(f"  [30B] 6 Quiet OS Drives (LOO from 64B): mean={np.mean(list(os_aucs.values())):.3f} | {os_aucs}")
        print(f"  [30C] Zero-Shot Structural: Anx>Calm={auc_anx_td:.3f} | Nost={auc_nost:.3f} | Emb>Gui(GAZE)={auc_emb_gaze:.3f} | Gui>Emb(TD)={auc_gui_td:.3f} | Fear>Anx(PAIN)={auc_fear_pain:.3f}")
        print(f"        Loopback (TD_RPE): D3>Res={lb_d3_res:.3f} | D3>Neu={lb_d3_neu:.3f} | Rebound D3>D1={lb_rebound:.1%}")

    # 30D: Cross-family genomic convergence
    print("\n" + "=" * 90)
    print("[30D] CROSS-FAMILY GENOMIC CONVERGENCE (32 x 8 Emotion Signatures, Zero Shared Prompts)")
    print("=" * 90)
    mks = [m[0] for m in MODELS]
    for i in range(len(mks)):
        for j in range(i + 1, len(mks)):
            a, b = sigs_64[mks[i]], sigs_64[mks[j]]
            r_all = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            per_ch = {CHANNELS[c]: round(float(np.corrcoef(a[:, c], b[:, c])[0, 1]), 3) for c in range(len(CHANNELS))}
            out["cross_family"][f"{mks[i]}_vs_{mks[j]}"] = {"overall_r": round(r_all, 4), "per_channel": per_ch}
            print(f"  {mks[i]:8s} <-> {mks[j]:8s}: overall r = {r_all:+.4f} | per-channel: {per_ch}")

    out_p = os.path.expanduser("~/instinct-map/experiments/results/full_genomic_hebbian_os.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
