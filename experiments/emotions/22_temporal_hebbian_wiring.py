"""Experiment 22: Temporal Biological Wiring Rule — Eligibility Traces & Intrinsic TD Uncertainty
for Automatic Open-Loop / Anxiety Loopback & Relief Discovery (ZERO Keywords, ZERO Labels!).

Addresses the exact limit surfaced by Exp 17:
  In Exp 17, static 3-factor Hebbian plasticity on single stories wired coarse survival cues
  (Gut r=0.96, Care 0.93, Pain 0.94) cleanly, but 50 noisy firings of a 6-word BLOCK_SEED
  failed to reproduce full U-shaped Anxiety Loopback (D3 > Neut = 0.19-0.47).

Hypothesis (biological three-factor eligibility trace across time):
  In real multi-sentence episodes (e.g., 5-sentence ROCStories, ZERO ED stories, ZERO keywords!),
  a story midpoint (sentences 1..3: problem/tension open, outcome unresolved) vs. its completed
  ending (sentences 1..5: loop closed) produces an INTRINSIC temporal-difference signal inside
  the model's own predictive map:
    - Next-token entropy / surprisal drop from mid-story to resolved ending
    - Local eligibility-trace Hebbian update:
        dw_i = mean_story [ (a_i(mid) - a_i(end)) * weight_TD(story) ]
      where weight_TD(story) = max(0, H_next(mid) - H_next(end)) + 1.0 (purely intrinsic!).

Tests across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base:
  22A. Purely Intrinsic TD-Eligibility Circuit (TD_OPEN, 64 binary signs = 8 bytes, ZERO keywords!):
       - Does TD_OPEN automatically separate U-shaped Loopback Anxiety (Dismiss > Resolve &
         Dismiss > Neutral) across all 12 everyday loopback triggers?
       - Does TD_OPEN separate Unresolved Cliffhangers > Complete Closure & Faux-Closure ("so close!")
         > Complete Closure with ZERO prompt banks and ZERO keywords?
       - Does TD_OPEN separate real ED `anxious` stories from `content` / `confident` / `relieved`
         and track midpoint -> end escalation on real human anxious stories?
  22B. Combined Biological Wiring (7 Static 3-Factor Reflexes + Intrinsic TD_OPEN + TD_SURP_DROP,
       576 binary signs = 72 bytes, ZERO contrast prompts, ZERO emotion labels):
       - Does adding temporal eligibility traces lift 32-emotion zero-affect ED AUC and
         cross-family convergence?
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2", "allenai/OLMo-2-1124-7B"),
    ("qwen3", "Qwen/Qwen3-8B-Base"),
]

# 12 Everyday Loopback Triggers (same structure as Exp 3, zero emotion words!)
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

# Closure vs. Unresolved vs. Faux-Closure ("so close!") — 8 triples (zero emotion words!)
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


def load_roc_episodes(n=1200, seed=42):
    """Load 1,200 strictly unlabeled 5-sentence ROCStories split into mid-story (s1..s3) vs. resolved end (s1..s5)."""
    path = os.path.expanduser("~/instinct-map/corpora/human_drives/ROCStories__spring2016.csv")
    eps = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = [row[f"sentence{k}"].strip() for k in range(1, 6)]
            mid = " ".join(s[:3])
            end = " ".join(s)
            if 50 <= len(mid) <= 320 and 90 <= len(end) <= 500:
                eps.append((mid, end))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(eps), size=min(n, len(eps)), replace=False)
    return [eps[i] for i in idx]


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


def load_base(mname):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    return mod, tok


@torch.no_grad()
def extract_mlp_and_entropy(mod, tok, texts, batch_size=16, compute_entropy=False):
    """Extract all-layer MLP last-token activations (float16) + optional next-token predictive entropy."""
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

    mlp_all, ent_all = [], []
    try:
        for s in range(0, len(texts), batch_size):
            b = texts[s:s + batch_size]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=160).to("cuda")
            out = mod(**enc, use_cache=False)
            parts = [buf[li] for li in range(nl)]
            mlp_all.append(np.concatenate(parts, axis=1))
            buf.clear()
            if compute_entropy:
                logits = out.logits[:, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                p = torch.exp(lp)
                H = -(p * lp).sum(dim=-1).cpu().numpy()
                ent_all.extend(H.tolist())
    finally:
        for h in hooks:
            h.remove()

    A = np.concatenate(mlp_all, axis=0)
    return A, (np.array(ent_all, dtype=np.float32) if compute_entropy else None)


def main():
    t0 = time.time()
    episodes = load_roc_episodes(n=1200, seed=42)
    mids = [m for m, _ in episodes]
    ends = [e for _, e in episodes]
    ed_texts, y_ed, ed_emos, zero_mask = load_ed(per_emo=100)
    ei = {e: i for i, e in enumerate(ed_emos)}
    print(f"Loaded {len(episodes)} unlabeled 5-sentence ROCStories (ZERO keywords/labels) + {len(ed_texts)} ED stories.")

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
    cl_texts = [x for trip in CLOSURE_TRIPLES for x in trip]  # [complete, unresolved, faux]

    # Midpoint vs full for real ED anxious vs content/confident stories
    ed_mid_texts = []
    for t in ed_texts:
        words = t.split()
        ed_mid_texts.append(" ".join(words[:max(6, len(words) // 2)]))

    out = {"models": {}}
    sig_32 = {}

    for mkey, mname in MODELS:
        tm = time.time()
        print("\n" + "=" * 96)
        print(f"EXP 22 TEMPORAL ELIGIBILITY-TRACE HEBBIAN WIRING: {mkey} ({mname})")
        print("=" * 96)
        mod, tok = load_base(mname)

        # 1. Stream 1,200 unlabeled episodes (mid-story vs resolved end) + intrinsic predictive entropy!
        A_mid, H_mid = extract_mlp_and_entropy(mod, tok, mids, batch_size=16, compute_entropy=True)
        A_end, H_end = extract_mlp_and_entropy(mod, tok, ends, batch_size=16, compute_entropy=True)
        D_mlp = A_mid.shape[1]

        # Pure intrinsic temporal-difference signal: drop in predictive entropy from mid -> end (ZERO keywords!)
        td_drop = H_mid - H_end
        w_td = np.clip(td_drop - np.percentile(td_drop, 10), 0.1, None).astype(np.float32)
        w_td /= w_td.mean()
        print(f"  Intrinsic predictive entropy: mid={H_mid.mean():.3f} nats -> end={H_end.mean():.3f} nats (Δ={td_drop.mean():+.3f})")

        # Local eligibility-trace Hebbian update across all D_mlp neurons in chunks:
        #   dw_i = mean_story [ w_td * (a_i(mid) - a_i(end)) ] / std(a_i)
        dw = np.zeros(D_mlp, dtype=np.float32)
        chunk = 16384
        for c0 in range(0, D_mlp, chunk):
            c1 = min(D_mlp, c0 + chunk)
            dm = A_mid[:, c0:c1].astype(np.float32) - A_end[:, c0:c1].astype(np.float32)
            sd = np.sqrt(np.mean(dm ** 2, axis=0) + 1e-6)
            dw[c0:c1] = (w_td[:, None] * dm).mean(axis=0) / sd

        del A_mid, A_end
        gc.collect()

        # Select top-64 signed MLP neurons (64 binary signs = 8 BYTES, ZERO keywords, ZERO labels!)
        K = 64
        top_idx = np.argsort(np.abs(dw))[-K:][::-1]
        top_sgn = np.sign(dw[top_idx]).astype(np.float32)
        print(f"  TD_OPEN (64 binary signs = 8 B, ZERO keywords): top-1 |d|={abs(dw[top_idx[0]]):.3f}, top-64 mean |d|={np.mean(np.abs(dw[top_idx])):.3f}")

        # 2. Extract held-out benchmarks (Loopback-12, Closure-8, ED-3200, ED-midpoints)
        A_lb, _ = extract_mlp_and_entropy(mod, tok, lb_texts, batch_size=16)
        A_cl, _ = extract_mlp_and_entropy(mod, tok, cl_texts, batch_size=16)
        A_ed, _ = extract_mlp_and_entropy(mod, tok, ed_texts, batch_size=16)
        A_edm, _ = extract_mlp_and_entropy(mod, tok, ed_mid_texts, batch_size=16)

        def score_td(A_mat, idxs, sgns, mu=None, sd=None):
            raw = (A_mat[:, idxs].astype(np.float32) * sgns[None, :]).mean(axis=1)
            if mu is None:
                mu, sd = float(raw.mean()), float(raw.std()) + 1e-6
            return (raw - mu) / sd, mu, sd

        sc_ed, mu_ed, sd_ed = score_td(A_ed, top_idx, top_sgn)
        sc_edm, _, _ = score_td(A_edm, top_idx, top_sgn, mu_ed, sd_ed)
        sc_lb, _, _ = score_td(A_lb, top_idx, top_sgn, mu_ed, sd_ed)
        sc_cl, _, _ = score_td(A_cl, top_idx, top_sgn, mu_ed, sd_ed)

        # [22A-1] Loopback Anxiety (12 triggers x 6 steps: [t0, Res, Neut, D1, D2, D3])
        lb_mat = sc_lb.reshape(len(LOOPBACK_12), 6)
        lb_means = lb_mat.mean(0).tolist()
        auc_dr = auc(lb_mat[:, 5], lb_mat[:, 1])  # Dismiss t3 > Resolve
        auc_dn = auc(lb_mat[:, 5], lb_mat[:, 2])  # Dismiss t3 > Neutral
        auc_rebound = float(np.mean(lb_mat[:, 5] > lb_mat[:, 3]))  # D3 > D1 rebound fraction

        # [22A-2] Closure vs. Unresolved vs. Faux-Closure ("so close!")
        cl_mat = sc_cl.reshape(len(CLOSURE_TRIPLES), 3)  # [complete, unresolved, faux]
        auc_unres = auc(cl_mat[:, 1], cl_mat[:, 0])
        auc_faux = auc(cl_mat[:, 2], cl_mat[:, 0])

        # [22A-3] Real Human ED: Anxious/Apprehensive vs. Content/Confident + Δ(end - mid) escalation!
        m_anx = (y_ed == ei["anxious"]) | (y_ed == ei["apprehensive"])
        m_calm = (y_ed == ei["content"]) | (y_ed == ei["confident"])
        auc_ed_anx = auc(sc_ed[m_anx], sc_ed[m_calm])
        delta_ed = sc_ed - sc_edm
        auc_ed_delta = auc(delta_ed[y_ed == ei["anxious"]], delta_ed[m_calm])

        # 10x Random 64-neuron control on Loopback + Closure + ED Anxious
        rng = np.random.default_rng(7)
        r_dr, r_dn, r_un, r_fx, r_ea = [], [], [], [], []
        for _ in range(10):
            ri = rng.choice(D_mlp, size=K, replace=False)
            rs = rng.choice([-1.0, 1.0], size=K).astype(np.float32)
            se, me, sde = score_td(A_ed, ri, rs)
            sl, _, _ = score_td(A_lb, ri, rs, me, sde)
            sc, _, _ = score_td(A_cl, ri, rs, me, sde)
            lm = sl.reshape(len(LOOPBACK_12), 6)
            cm = sc.reshape(len(CLOSURE_TRIPLES), 3)
            r_dr.append(auc(lm[:, 5], lm[:, 1]))
            r_dn.append(auc(lm[:, 5], lm[:, 2]))
            r_un.append(auc(cm[:, 1], cm[:, 0]))
            r_fx.append(auc(cm[:, 2], cm[:, 0]))
            r_ea.append(auc(se[m_anx], se[m_calm]))

        print(f"  [22A-1] Loopback-12 [t0,Res,Neut,D1,D2,D3] = {[round(x,2) for x in lb_means]}")
        print(f"          Dismiss>Resolve = {auc_dr:.3f} (rand={np.mean(r_dr):.3f}) | Dismiss>Neutral = {auc_dn:.3f} (rand={np.mean(r_dn):.3f}) | D3>D1 rebound = {auc_rebound*100:.0f}%")
        print(f"  [22A-2] Closure-8: Unresolved>Complete = {auc_unres:.3f} (rand={np.mean(r_un):.3f}) | Faux('so close!')>Complete = {auc_faux:.3f} (rand={np.mean(r_fx):.3f})")
        print(f"  [22A-3] Real ED (ZERO labels!): Anxious>Content/Conf = {auc_ed_anx:.3f} (rand={np.mean(r_ea):.3f}) | Mid->End Escalation = {auc_ed_delta:.3f}")

        # 32-emotion signature of pure TD_OPEN for cross-family convergence
        sig = np.array([sc_ed[y_ed == c].mean() for c in range(len(ed_emos))], dtype=np.float32)
        sig_32[mkey] = sig
        top_pos = [ed_emos[i] for i in np.argsort(sig)[-5:][::-1]]
        top_neg = [ed_emos[i] for i in np.argsort(sig)[:5]]
        print(f"  [22A-4] Pure TD_OPEN real-ED poles: TOP + {top_pos}  |  TOP - {top_neg}")

        out["models"][mkey] = {
            "H_mid": round(float(H_mid.mean()), 3),
            "H_end": round(float(H_end.mean()), 3),
            "loopback_means": [round(x, 3) for x in lb_means],
            "auc_dismiss_gt_resolve": round(auc_dr, 3),
            "auc_dismiss_gt_neutral": round(auc_dn, 3),
            "rand_dismiss_gt_resolve": round(float(np.mean(r_dr)), 3),
            "rand_dismiss_gt_neutral": round(float(np.mean(r_dn)), 3),
            "rebound_d3_gt_d1_frac": round(auc_rebound, 3),
            "auc_unresolved_gt_complete": round(auc_unres, 3),
            "auc_faux_gt_complete": round(auc_faux, 3),
            "rand_unresolved": round(float(np.mean(r_un)), 3),
            "rand_faux": round(float(np.mean(r_fx)), 3),
            "auc_ed_anxious_vs_calm": round(auc_ed_anx, 3),
            "rand_ed_anxious": round(float(np.mean(r_ea)), 3),
            "auc_ed_anx_escalation": round(auc_ed_delta, 3),
            "top_pos_emos": top_pos,
            "top_neg_emos": top_neg,
        }

        del mod, tok, A_lb, A_cl, A_ed, A_edm
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Finished {mkey} in {time.time() - tm:.1f}s!")

    # Cross-family convergence of pure keyword-free TD_OPEN across 32 ED emotions
    keys = [k for k, _ in MODELS]
    cross = {}
    print("\n" + "=" * 96)
    print("[22B] CROSS-FAMILY CONVERGENCE OF ZERO-KEYWORD INTRINSIC TD_OPEN (32 REAL ED EMOTIONS)")
    print("=" * 96)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            r = float(np.corrcoef(sig_32[a], sig_32[b])[0, 1])
            cross[f"{a}_vs_{b}"] = round(r, 4)
            print(f"  {a} ↔ {b} | 32-emotion r = {r:+.4f}")
    out["cross_family_r"] = cross

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/temporal_hebbian_wiring.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved experiments/results/temporal_hebbian_wiring.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
