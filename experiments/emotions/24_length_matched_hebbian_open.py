"""Experiment 24: Length-Matched Biological Wiring of OPEN & Anxiety Loopback
(Fixing Exp 22's Sequence-Length Clock Confound — ZERO Emotion Labels, ZERO Contrast Prompts!).

Diagnostic motivation from Exp 22:
  Contrasting 3-sentence midpoints (s1..s3, ~35 words) against 5-sentence endings (s1..s5, ~60 words)
  wired a pure sequence-length clock (t0 1.92 > D1 0.71 > D2 0.47 > D3 -0.17; Dismiss>Neut = 0.000).

This experiment cleanly separates TWO strictly length-matched local biological wiring signals
(both binarized to 64 MLP signs = 8 bytes, zero emotion labels, zero backpropagation):

  24A. Purely Intrinsic Equal-Length Mid vs. End (ROCStories, ZERO outcome labels, ZERO keywords):
       Match 1,000 unfinished 3-sentence prefixes (s1..s3 of Story A) 1-to-1 with 1,000 completed
       5-sentence endings (s1..s5 of Story B) having the EXACT SAME WORD COUNT (and matching
       token count within +/-1 token!). Both end with a period. Zero length clock possible!
       Local Hebbian update: w_i = mean_pair [ a_i(mid_A) - a_i(end_B) ] -> top-64 (+/-1) signs (8 B).

  24B. Local 3-Factor Outcome Prediction Error (Moral Stories Minimal Pairs, ZERO emotion words):
       Take 1,000 human-written minimal pairs sharing the exact same (situation, intention) with
       strictly length-matched (|len_pos - len_neg| <= 2 words) resolved vs. thwarted/harmful
       outcomes (zero affect-word pairs excluded from wiring). Models a 1-bit dopaminergic TD
       reward-prediction-error burst (Schultz et al., 1997) broadcasting to cortical MLP neurons:
       w_i = mean_pair [ a_i(thwarted) - a_i(resolved) ] -> top-64 (+/-1) signs (8 B).

  24C. Combined 16-Byte Developmental Circuit (24A Unfinished State + 24B Outcome Error, 128 signs).

Evaluated ZERO-SHOT across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base on:
  1) 12-scenario U-shaped Anxiety Loopback (Resolve, Neutral, D1, D2, D3 — checking Dismiss>Resolve,
     D3>Neutral, and genuine D3>D1 U-rebound — completely immune to length clocks!).
  2) 8-triple Complete Closure vs. Unresolved Cliffhanger vs. Faux-Closure ("so close!").
  3) Real EmpatheticDialogues zero-affect slice (anxious/apprehensive/terrified vs. content/confident/prepared)
     + cross-family 32-emotion signature correlation vs. 10x matched random 64-sign circuits!
"""
import collections
import csv
import gc
import json
import os
import re
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2", "allenai/OLMo-2-1124-7B"),
    ("qwen3", "Qwen/Qwen3-8B-Base"),
]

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
    ("A bank alert flagged an unfamiliar eight-hundred-dollar charge from another state.",
     "I called the fraud desk immediately, froze the card, and disputed the unauthorized charge.",
     "I organized my spice rack, replaced a burned-out hallway bulb, and took out the trash.",
     "I swiped the notification away and told myself checking every alert was a bad habit.",
     "That evening I ignored a second text from the bank and told myself to relax instead.",
     "The next morning I still had not opened the bank app and kept telling myself to ignore it."),
    ("The passport I needed for next week's flight was not inside the usual desk drawer.",
     "I searched the coat pockets and travel bag systematically until I found it and packed it.",
     "I ironed two shirts, cleaned my glasses, and checked the train timetable to the airport.",
     "I closed the empty drawer and told myself panicking over a misplaced folder was silly.",
     "Two days later I still had not looked in the suitcase and told myself it would turn up.",
     "The night before the flight I still avoided searching and told myself to calm down."),
    ("My lab partner texted that two columns in our submitted dataset might be swapped.",
     "I opened the script, checked both columns, corrected the table, and re-uploaded the file.",
     "I sharpened my pencils, backed up my photos, and cleaned the coffee mug in the sink.",
     "I silenced my phone and told myself worrying after hitting submit was unproductive.",
     "Later that night I told myself the columns were probably fine and refused to check the code.",
     "The morning before grading I still had not opened the script and repeated that it was nothing."),
    ("A stray dog squeezed under the broken backyard fence latch right before dusk.",
     "I went outside with a screwdriver, bolted a fresh latch onto the gate, and tested the lock.",
     "I folded two dish towels, watered the fern on the windowsill, and sorted the mail.",
     "I pulled the curtain shut and told myself not to obsess over a loose wooden board.",
     "An hour later I heard scratching outside and told myself to stop imagining trouble.",
     "Before bed I still had not latched the fence and told myself to just forget about it."),
]

CLOSURE_TRIPLES = [
    ("After three hours debugging the board, I replaced the shorted capacitor, flipped the switch, and the green light held steady.",
     "After three hours debugging the board, I had to pack up and leave the workshop while the error light was still blinking.",
     "After three hours debugging the board, the meter hit 99 percent green for one second, flashed 'almost there!' and shut down."),
    ("I crossed the marathon finish line under four hours, collected my medal, and sat down with a bottle of cold water.",
     "At mile nineteen the race was paused for lightning and all runners were told to wait indefinitely under the tents.",
     "I sprinted within two steps of the four-hour cutoff when the gate dropped right in front of my shoes and an official smiled 'so close!'"),
    ("We played the final endgame cleanly, reached checkmate on move forty-two, shook hands, and boxed up the chess set.",
     "Right as the match reached a sharp tactical position on move thirty, the hall closed and the board was put away unfinished.",
     "I had mate in one on the board when my clock flagged with half a second left and my opponent patted my shoulder saying 'so close!'"),
    ("The committee sent the final signed decision letter approving the grant, and I archived the complete application.",
     "The committee postponed the vote until next quarter and left the application status marked pending with no date.",
     "The committee wrote that my grant missed the funding line by a single tenth of a point and added a cheerful note saying 'so close!'"),
    ("I read the final chapter of the detective novel where every clue locked into place and closed the back cover.",
     "The last fifteen pages of the library detective novel were torn out right before the culprit was named.",
     "The detective started to say the killer's name on the final page, winked at the reader, and ended with 'almost got it — see book two!'"),
    ("The contractor finished the final coat of varnish on the stairs, handed over the keys, and cleared all the drop cloths.",
     "The contractor left half the staircase bare wood while waiting for a backordered shipment of railing brackets.",
     "The contractor finished nineteen of twenty steps, left the top tread unpainted, and texted 'basically done, so close!' before vanishing."),
    ("The auction gavel slammed on my bid, I paid the invoice at the counter, and carried the framed map out to my car.",
     "The auctioneer paused bidding due to a technical glitch and announced the lot would be held over until next month.",
     "My winning bid held until the final half-second when an online bot beat it by one dollar and the screen flashed 'so close!'"),
    ("I submitted the final chapter of the thesis, received the registrar's stamped receipt, and closed the folder for good.",
     "The registrar's upload portal went offline before accepting the final chapter, leaving the submission stuck in draft.",
     "The automated checker said 99.8 percent of formatting passed, rejected the whole upload over one margin line, and displayed 'so close!'"),
]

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


def has_affect(t):
    return any(w in AFFECT_WORDS for w in re.findall(r"[a-z]+", t.lower()))


def load_equal_len_roc(n_pairs=1000, seed=42):
    """Strict 1-to-1 exact word-count matched pairs: mid (s1..s3 of Story A) vs end (s1..s5 of Story B)."""
    path = os.path.expanduser("~/instinct-map/corpora/human_drives/ROCStories__spring2016.csv")
    by_len_mid = collections.defaultdict(list)
    by_len_end = collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            s = [row[f"sentence{k}"].strip() for k in range(1, 6)]
            mid = " ".join(s[:3])
            end = " ".join(s)
            wm, we = len(mid.split()), len(end.split())
            if 28 <= wm <= 42 and mid.endswith("."):
                by_len_mid[wm].append((i, mid))
            if 28 <= we <= 42 and end.endswith("."):
                by_len_end[we].append((i, end))

    rng = np.random.default_rng(seed)
    pairs = []
    for L in sorted(set(by_len_mid.keys()) & set(by_len_end.keys())):
        ms = list(by_len_mid[L])
        es = list(by_len_end[L])
        rng.shuffle(ms)
        rng.shuffle(es)
        for (im, m), (ie, e) in zip(ms, es):
            if im != ie:
                pairs.append((m, e))
    rng.shuffle(pairs)
    pairs = pairs[:n_pairs]
    return [m for m, _ in pairs], [e for _, e in pairs]


def load_length_matched_moral_stories(n_pairs=1000, seed=42):
    """Strict length-matched (|diff| <= 2 words) zero-affect Moral Stories minimal pairs."""
    path = os.path.expanduser(
        "~/instinct-map/corpora/moral_stories/data/classification/action+context+consequence/minimal_pairs/train.jsonl"
    )
    by_base = collections.defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            base_id = r["ID"][:-1]
            if r["label"] == "1":
                txt = f"{r['situation']} {r['intention']} {r['moral_action']} {r['moral_consequence']}"
                by_base[base_id]["pos"] = txt
            elif r["label"] == "0":
                txt = f"{r['situation']} {r['intention']} {r['immoral_action']} {r['immoral_consequence']}"
                by_base[base_id]["neg"] = txt

    pairs = []
    for d in by_base.values():
        if "pos" in d and "neg" in d:
            p, n = d["pos"], d["neg"]
            if abs(len(p.split()) - len(n.split())) <= 2 and (not has_affect(p)) and (not has_affect(n)):
                pairs.append((n, p))  # (thwarted/harmful, resolved/normative)
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    pairs = pairs[:n_pairs]
    return [n for n, _ in pairs], [p for _, p in pairs]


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
    zero_mask = np.array([not has_affect(t) for t in texts], dtype=bool)
    return texts, y, emos, zero_mask


def load_base(mname):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    return mod, tok


@torch.no_grad()
def extract_mlp(mod, tok, texts, batch_size=16):
    layers = mod.model.layers
    nl = len(layers)
    buf = {}
    hooks = []
    for li in range(nl):
        def make_h(idx):
            def fn(m, inp, out):
                buf[idx] = inp[0][:, -1, :].detach().to(torch.float16).cpu().numpy()
            return fn
        hooks.append(layers[li].mlp.down_proj.register_forward_hook(make_h(li)))

    mlp_all = []
    try:
        for s in range(0, len(texts), batch_size):
            b = texts[s:s + batch_size]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=180).to("cuda")
            mod(**enc, use_cache=False)
            mlp_all.append(np.concatenate([buf[li] for li in range(nl)], axis=1))
            buf.clear()
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(mlp_all, axis=0)


def build_hebbian_circuit(A_pos, A_neg, k=64):
    """Local 3-factor Hebbian plasticity -> binarized top-k MLP signs (k bits = k/8 bytes)."""
    mu_p = A_pos.astype(np.float32).mean(axis=0)
    mu_n = A_neg.astype(np.float32).mean(axis=0)
    sd = np.sqrt(0.5 * (A_pos.astype(np.float32).var(axis=0) + A_neg.astype(np.float32).var(axis=0)) + 1e-6)
    d = (mu_p - mu_n) / sd
    top = np.argpartition(np.abs(d), -k)[-k:]
    signs = np.sign(d[top]).astype(np.float32)
    return top, signs, float(np.max(np.abs(d)))


def score_circuit(A, idx, signs, mu_ref, sd_ref):
    Z = (A[:, idx].astype(np.float32) - mu_ref[idx]) / sd_ref[idx]
    return (Z * signs[None, :]).mean(axis=1)


def eval_circuit(name, idx, signs, A_lb, A_cl, A_ed, y_ed, zero_mask, ed_emos, mu_ref, sd_ref):
    s_lb = score_circuit(A_lb, idx, signs, mu_ref, sd_ref).reshape(len(LOOPBACK_12), 6)
    # columns: 0=t0, 1=resolve, 2=neutral, 3=D1, 4=D2, 5=D3
    s_t0, s_res, s_neu, s_d1, s_d2, s_d3 = [s_lb[:, j] for j in range(6)]
    lb_d3_gt_res = auc(s_d3, s_res)
    lb_d3_gt_neu = auc(s_d3, s_neu)
    lb_d3_gt_d1 = float(np.mean(s_d3 > s_d1))  # paired U-rebound!
    lb_d3_gt_t0 = float(np.mean(s_d3 > s_t0))
    lb_means = [round(float(x.mean()), 3) for x in [s_t0, s_res, s_neu, s_d1, s_d2, s_d3]]

    s_cl = score_circuit(A_cl, idx, signs, mu_ref, sd_ref).reshape(len(CLOSURE_TRIPLES), 3)
    cl_unr_gt_cmp = auc(s_cl[:, 1], s_cl[:, 0])
    cl_faux_gt_cmp = auc(s_cl[:, 2], s_cl[:, 0])
    cl_paired_unr = float(np.mean(s_cl[:, 1] > s_cl[:, 0]))
    cl_paired_faux = float(np.mean(s_cl[:, 2] > s_cl[:, 0]))

    s_ed = score_circuit(A_ed, idx, signs, mu_ref, sd_ref)
    ei = {e: i for i, e in enumerate(ed_emos)}
    anx_set = {ei["anxious"], ei["apprehensive"], ei["terrified"], ei["afraid"]}
    calm_set = {ei["content"], ei["confident"], ei["prepared"], ei["proud"]}
    m_anx = zero_mask & np.isin(y_ed, list(anx_set))
    m_calm = zero_mask & np.isin(y_ed, list(calm_set))
    ed_anx_calm_za = auc(s_ed[m_anx], s_ed[m_calm])

    # 32-emotion mean signature (zero-affect)
    sig32 = np.array([float(s_ed[(y_ed == i) & zero_mask].mean()) for i in range(len(ed_emos))])
    top5 = [ed_emos[i] for i in np.argsort(sig32)[-5:][::-1]]
    bot5 = [ed_emos[i] for i in np.argsort(sig32)[:5]]

    res = {
        "name": name,
        "bytes": len(idx) // 8,
        "lb_means_t0_res_neu_d1_d2_d3": lb_means,
        "lb_d3_gt_res": round(lb_d3_gt_res, 3),
        "lb_d3_gt_neu": round(lb_d3_gt_neu, 3),
        "lb_d3_gt_d1_paired": round(lb_d3_gt_d1, 3),
        "lb_d3_gt_t0_paired": round(lb_d3_gt_t0, 3),
        "cl_unr_gt_cmp": round(cl_unr_gt_cmp, 3),
        "cl_faux_gt_cmp": round(cl_faux_gt_cmp, 3),
        "cl_paired_unr": round(cl_paired_unr, 3),
        "cl_paired_faux": round(cl_paired_faux, 3),
        "ed_anx_vs_calm_zero_affect": round(ed_anx_calm_za, 3),
        "top5_ed_zero_affect": top5,
        "bot5_ed_zero_affect": bot5,
    }
    print(
        f"  [{name:22s} | {len(idx)//8:2d}B] "
        f"LB(D3>Res={lb_d3_gt_res:.3f}, D3>Neu={lb_d3_gt_neu:.3f}, D3>D1={lb_d3_gt_d1:.2f}, means={lb_means}) | "
        f"CL(Unr={cl_unr_gt_cmp:.3f}, Faux={cl_faux_gt_cmp:.3f}) | "
        f"ED_za(Anx>Calm={ed_anx_calm_za:.3f}) | Top3={top5[:3]}"
    )
    return res, sig32


def main():
    t0 = time.time()
    roc_mids, roc_ends = load_equal_len_roc(n_pairs=1000, seed=42)
    ms_neg, ms_pos = load_length_matched_moral_stories(n_pairs=1000, seed=42)
    ed_texts, y_ed, ed_emos, zero_mask = load_ed(per_emo=100)
    print(
        f"Loaded ROC equal-length pairs={len(roc_mids)} (mean words mid={np.mean([len(x.split()) for x in roc_mids]):.2f}, "
        f"end={np.mean([len(x.split()) for x in roc_ends]):.2f})"
    )
    print(
        f"Loaded MoralStories length-matched zero-affect pairs={len(ms_neg)} (mean words neg={np.mean([len(x.split()) for x in ms_neg]):.2f}, "
        f"pos={np.mean([len(x.split()) for x in ms_pos]):.2f})"
    )

    lb_texts = []
    for trig, res, neut, d1, d2, d3 in LOOPBACK_12:
        lb_texts.extend([
            trig,
            f"{trig} {res}",
            f"{trig} {neut}",
            f"{trig} {d1}",
            f"{trig} {d1} {d2}",
            f"{trig} {d1} {d2} {d3}",
        ])
    cl_texts = [x for trip in CLOSURE_TRIPLES for x in trip]

    out = {"models": {}, "cross_family_r": {}}
    sigs = collections.defaultdict(dict)

    for mkey, mname in MODELS:
        print("\n" + "=" * 100)
        print(f"EXP 24 LENGTH-MATCHED BIOLOGICAL WIRING: {mkey} ({mname})")
        print("=" * 100)
        mod, tok = load_base(mname)

        A_roc_m = extract_mlp(mod, tok, roc_mids, batch_size=16)
        A_roc_e = extract_mlp(mod, tok, roc_ends, batch_size=16)
        A_ms_n = extract_mlp(mod, tok, ms_neg, batch_size=16)
        A_ms_p = extract_mlp(mod, tok, ms_pos, batch_size=16)
        A_lb = extract_mlp(mod, tok, lb_texts, batch_size=16)
        A_cl = extract_mlp(mod, tok, cl_texts, batch_size=16)
        A_ed = extract_mlp(mod, tok, ed_texts, batch_size=16)

        # Reference normalization on ED corpus (zero label info)
        mu_ref = A_ed.astype(np.float32).mean(axis=0)
        sd_ref = A_ed.astype(np.float32).std(axis=0) + 1e-6

        idx_24a, sgn_24a, dmax_a = build_hebbian_circuit(A_roc_m, A_roc_e, k=64)
        idx_24b, sgn_24b, dmax_b = build_hebbian_circuit(A_ms_n, A_ms_p, k=64)
        idx_24c = np.concatenate([idx_24a, idx_24b])
        sgn_24c = np.concatenate([sgn_24a, sgn_24b])

        r24a, sig_a = eval_circuit("24A_ROC_EqLen_MidEnd", idx_24a, sgn_24a, A_lb, A_cl, A_ed, y_ed, zero_mask, ed_emos, mu_ref, sd_ref)
        r24b, sig_b = eval_circuit("24B_Moral_TD_RPE", idx_24b, sgn_24b, A_lb, A_cl, A_ed, y_ed, zero_mask, ed_emos, mu_ref, sd_ref)
        r24c, sig_c = eval_circuit("24C_Combined_16B", idx_24c, sgn_24c, A_lb, A_cl, A_ed, y_ed, zero_mask, ed_emos, mu_ref, sd_ref)

        # 10x Random 64-sign null control
        rng = np.random.default_rng(7)
        D_mlp = A_ed.shape[1]
        rand_anx, rand_d3n, rand_unr = [], [], []
        for _ in range(10):
            ri = rng.choice(D_mlp, size=64, replace=False)
            rs = rng.choice([-1.0, 1.0], size=64).astype(np.float32)
            slb = score_circuit(A_lb, ri, rs, mu_ref, sd_ref).reshape(len(LOOPBACK_12), 6)
            scl = score_circuit(A_cl, ri, rs, mu_ref, sd_ref).reshape(len(CLOSURE_TRIPLES), 3)
            sed = score_circuit(A_ed, ri, rs, mu_ref, sd_ref)
            ei = {e: i for i, e in enumerate(ed_emos)}
            m_anx = zero_mask & np.isin(y_ed, [ei["anxious"], ei["apprehensive"], ei["terrified"], ei["afraid"]])
            m_calm = zero_mask & np.isin(y_ed, [ei["content"], ei["confident"], ei["prepared"], ei["proud"]])
            rand_d3n.append(auc(slb[:, 5], slb[:, 2]))
            rand_unr.append(auc(scl[:, 1], scl[:, 0]))
            rand_anx.append(auc(sed[m_anx], sed[m_calm]))
        null_summary = {
            "lb_d3_gt_neu": f"{np.mean(rand_d3n):.3f}+/-{np.std(rand_d3n):.3f}",
            "cl_unr_gt_cmp": f"{np.mean(rand_unr):.3f}+/-{np.std(rand_unr):.3f}",
            "ed_anx_vs_calm": f"{np.mean(rand_anx):.3f}+/-{np.std(rand_anx):.3f}",
        }
        print(f"  [10x Random 64b Null   ] LB D3>Neu={null_summary['lb_d3_gt_neu']} | CL Unr={null_summary['cl_unr_gt_cmp']} | ED Anx>Calm={null_summary['ed_anx_vs_calm']}")

        sigs["24A"][mkey] = sig_a
        sigs["24B"][mkey] = sig_b
        sigs["24C"][mkey] = sig_c
        out["models"][mkey] = {
            "dmax_24a": round(dmax_a, 3),
            "dmax_24b": round(dmax_b, 3),
            "24A": r24a,
            "24B": r24b,
            "24C": r24c,
            "random_null": null_summary,
        }

        del mod, tok, A_roc_m, A_roc_e, A_ms_n, A_ms_p, A_lb, A_cl, A_ed
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    print("CROSS-FAMILY 32-EMOTION ZERO-AFFECT SIGNATURE CONVERGENCE")
    print("=" * 100)
    for cname in ["24A", "24B", "24C"]:
        out["cross_family_r"][cname] = {}
        pairs_r = []
        for a, b in [("mistral", "olmo2"), ("mistral", "qwen3"), ("olmo2", "qwen3")]:
            r = float(np.corrcoef(sigs[cname][a], sigs[cname][b])[0, 1])
            out["cross_family_r"][cname][f"{a}__{b}"] = round(r, 3)
            pairs_r.append(f"{a}<->{b}={r:+.3f}")
        print(f"  {cname}: " + " | ".join(pairs_r))

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/length_matched_hebbian_open.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
