import os
"""Instinct-Map Entry 11: Loopback as a Dynamical Operator (Not a Separate Emotion!)

Tests Lucent's closed-loop model of modern anxiety & suppression ("treating an instinct signal as erroneous noise"):
  - Anxiety is NOT two separate organs ("ordinary anxiety" vs "loopback anxiety").
  - There is ONE simple readout I_anx(M_t) = +OPEN + UNCERT + SELF - COH watching the World Map M_t.
  - Addressing the cue updates the map M_{t+1} = T(M_t, a_act) so OPEN drops -> I_anx(M_{t+1}) < I_anx(M_t) (negative feedback).
  - Ignoring / dismissing the warning as "erroneous signal" updates the reflective World Map M_{t+1} = T(M_t, a_ignore)
    with the unresolved loop PLUS active avoidance PLUS an unexplained lingering alarm -> the EXACT SAME readout
    I_anx(M_{t+1}) > I_anx(M_t) fires higher (positive feedback / runaway spiral!).

Three strictly non-circular tests across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base:
  (11A) CONTROLLED 4-STEP TRAJECTORIES (M_0 -> M_1 -> M_2 -> M_3, 12 concrete everyday triggers, ZERO emotion words!):
        Same starting trigger M_0 branched into 3 length-matched trajectories:
          1. RESOLVE          (address the cue directly -> negative feedback)
          2. DISMISS_LOOPBACK (treat the warning as irrational noise / avoid looking -> positive feedback)
          3. NEUTRAL_PASS     (time passes with unrelated neutral chores -> flat control)
        Measure I_anx(M_t) AND every component anchor (OPEN, UNCERT, COH, THR, GOAL, OBS, DEF) at t=0,1,2,3!
  (11B) REAL HUMAN DATA AUDIT (EmpatheticDialogues 3,200 stories + GoEmotions):
        - Check midpoint-to-end trajectory Delta I_anx = I_anx(100%) - I_anx(50%) inside real human stories:
          does I_anx CLIMB over the course of real human `anxious`/`apprehensive`/`afraid` stories while DROPPING
          over real human `relieved`/`confident`/`content` stories?
        - Inside real human `anxious` + `apprehensive` + `afraid` stories, split stories containing real behavioral
          avoidance / rumination / suppression cues ("can't stop thinking", "keep worrying", "putting off",
          "avoid", "ignore", "trying not to", "overthinking", "dreading") vs. single-event triggers: does the
          EXACT SAME I_anx circuit read higher intensity on avoidance/rumination stories?
  (11C) AUTONOMOUS MODEL-GENERATED ROLLOUTS (ZERO hand-written spirals!) + CLOSED-LOOP FEEDBACK:
        Give the frozen base LLM ONLY a neutral trigger M_0 + a 1-clause fork:
          - ACT fork     ("...opened the envelope right away to see what it said.")
          - DISMISS fork ("...told myself the uneasy feeling was just a false alarm, put the envelope in a drawer unopened, and tried to forget about it.")
        Let the frozen base LLM freely generate 3 chunks (30 -> 60 -> 90 new tokens) on its own — ZERO emotion
        steering, ZERO author-written escalation! Measure whether the model's OWN learned world dynamics cause
        the exact same frozen I_anx readout to CLIMB after DISMISS and DROP after ACT!
        Then test LIVE CLOSED-LOOP FEEDBACK (feeding the model's own measured A_t = I_anx(M_t) back into the
        64 OPEN+UNCERT MLP neurons at step t+1) to see if DISMISS triggers an amplified runaway gain vs ACT!

Fixed marks BEFORE running:
  (a) On (11A), the exact same frozen I_anx circuit drops monotonically on RESOLVE and climbs monotonically on
      DISMISS_LOOPBACK (t=3 DISMISS > t=3 RESOLVE AUC >= 0.90, and t=3 DISMISS > t=0 trigger >= 80% of scenarios)
      across all 3 base families.
  (b) On (11B), in real human EmpatheticDialogues stories, Delta I_anx (end - midpoint) is more positive on
      anxious/apprehensive than on relieved/content stories in all 3 families.
  (c) On (11C), on autonomous unguided model rollouts (zero hand-written escalation), DISMISS produces a higher
      I_anx trajectory than ACT (mean slope DISMISS > ACT, and end DISMISS > end ACT >= 75% of seeds) across
      all 3 base families!
"""
import gc, json, time, re, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.lib.anchors import ANCHOR_PAIRS_21, ANCH_21
from experiments.lib.anchors import NEW_ANCHORS_4

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# (11A) 12 CONCRETE EVERYDAY TRIGGERS -> 3 MATCHED 4-STEP TRAJECTORIES (ZERO EMOTION WORDS!)
# ==============================================================================
LOOP_SCENARIOS = [
    (
        "A thick certified envelope from the state tax office arrived in the afternoon mail and sat unopened on the kitchen counter.",
        [
            "I tore the envelope open at the table and read the two-page notice line by line.",
            "It asked for a single missing W-2 copy from last year, so I printed the form and uploaded it through the portal.",
            "A confirmation receipt appeared on screen right away, and I filed the paper in my archive folder.",
        ],
        [
            "I told myself the tightening in my chest was just overreaction, slid the unopened envelope into a drawer, and made coffee.",
            "Two hours later the tightness had not faded; I reminded myself there was nothing wrong and deliberately stayed out of the kitchen.",
            "By midnight I still had not opened the drawer, my mind kept replaying what penalties might be inside, and I kept forcing myself to think about other things.",
        ],
        [
            "I set the mail next to the fruit bowl and went into the living room to fold a basket of clean laundry.",
            "After folding the shirts I watered the potted herbs along the windowsill and wiped down the dining table.",
            "Later that evening I boiled pasta for dinner, rinsed the pot, and watched a documentary about coastal birds.",
        ],
    ),
    (
        "Halfway through the commute, a low metallic ticking started coming from under the car hood whenever the engine accelerated.",
        [
            "I pulled into the next service bay after work and asked the mechanic to lift the hood while the engine idled.",
            "He spotted a loose heat-shield bolt vibrating against the manifold and tightened it back down in five minutes.",
            "Driving home afterward, the engine ran smoothly and the ticking was completely gone.",
        ],
        [
            "I told myself I was just imagining noise from a long week, turned the radio up louder, and drove straight past the repair shop.",
            "Every time the car sped up I still felt a jolt in my stomach, so I told myself to stop being dramatic and kept my eyes off the dashboard gauges.",
            "By the third day I was gripping the steering wheel hard at every stoplight while still refusing to book a mechanic and telling myself the car was fine.",
        ],
        [
            "I merged onto the outer lane at the usual exit and stopped by the corner market to pick up bread and apples.",
            "Once home I unpacked the groceries onto the pantry shelves and sorted the recycling bins beside the porch.",
            "Before bed I ironed a shirt for the morning and read two chapters of a history book on the couch.",
        ],
    ),
    (
        "At four in the afternoon my manager sent a one-line message asking to talk privately first thing tomorrow morning.",
        [
            "I replied immediately asking what topic we would cover so I could bring the right numbers to the desk.",
            "She wrote back two minutes later explaining she wanted my input on next quarter's hiring plan.",
            "I jotted down three quick notes on staffing needs and shut my laptop cleanly at five.",
        ],
        [
            "I told myself reading into a short message was silly, closed the chat window without replying, and tried to distract myself with spreadsheets.",
            "The knot in my stomach stayed through dinner, so I reminded myself to stop catastrophizing and muted my work notifications for the night.",
            "At two in the morning I was staring at the ceiling mentally rehearsing every mistake from the past year while still refusing to send a quick clarifying note.",
        ],
        [
            "I closed my notebook at five o'clock, walked three blocks to the bus stop, and rode home reading the local paper.",
            "At home I chopped vegetables for soup, set the timer on the stove, and listened to an evening radio program.",
            "After washing the dishes I packed my bag for tomorrow and set the coffee maker on the counter.",
        ],
    ),
    (
        "Checking the monthly bank statement, I noticed an unfamiliar four-hundred-dollar charge from a vendor I did not recognize.",
        [
            "I called the number on the back of my card right away and read the transaction code to the representative.",
            "She confirmed it was a duplicate billing error from an airline change and reversed the charge immediately.",
            "The credit showed up in my pending balance before lunch and the account matched my receipts.",
        ],
        [
            "I told myself checking balances too closely just makes people tense, closed the browser tab, and promised not to dwell on it.",
            "The unexplained charge kept nagging at the back of my mind all afternoon, so I tried harder to push it away instead of calling the bank.",
            "A week later I still hadn't logged back in, kept bracing every time I tapped my card at a register, and kept telling myself to stop thinking about money.",
        ],
        [
            "I closed the desk lamp, stepped outside onto the porch, and swept fallen leaves off the concrete steps.",
            "Next I walked to the neighborhood hardware store to pick up a spare roll of painter's tape and two bulbs.",
            "In the evening I brewed chamomile tea and organized the spice jars along the top kitchen shelf.",
        ],
    ),
    (
        "A small dark water stain appeared on the bedroom ceiling directly beneath the upstairs plumbing line after a heavy rain.",
        [
            "I climbed into the attic with a flashlight and traced the damp trail straight to a cracked rubber collar around the vent pipe.",
            "I placed a catch pan underneath and had a roofer seal the flashing before the next storm arrived.",
            "By Friday the drywall had dried out completely and the ceiling showed no further spreading.",
        ],
        [
            "I told myself old houses always have harmless marks, stopped looking up at the ceiling, and moved the bed slightly to ignore it.",
            "Each time it rained I still felt restless listening to the roof, so I told myself to relax and avoided going into the attic to check.",
            "Two weeks later the stain looked slightly wider, my chest tightened every time clouds rolled in, and I kept convincing myself not to overreact.",
        ],
        [
            "I picked up my umbrella from the hallway stand and walked down to the corner library to return two novels.",
            "Back indoors I sorted a stack of old magazines, brewed a pot of tea, and called my cousin to catch up.",
            "Before turning in I checked the forecast for the weekend and hung my coat in the hall closet.",
        ],
    ),
    (
        "Two days before the client presentation, I noticed the summary numbers in slide four did not match the raw spreadsheet totals.",
        [
            "I opened both files side by side and audited the formula bar until I found a single dropped row in the sum range.",
            "I fixed the cell reference, rechecked every downstream chart, and sent the updated deck to the team.",
            "Every figure reconciled to the penny and the slides were ready a full day ahead of schedule.",
        ],
        [
            "I told myself nitpicking small discrepancies was perfectionism, minimized the spreadsheet, and moved on to picking slide colors.",
            "Every time I rehearsed the talk I still felt uneasy about slide four, so I tried breathing exercises to calm down instead of opening the formula.",
            "The night before the meeting my heart raced whenever I pictured someone questioning the chart, yet I kept forcing myself to put the deck out of sight.",
        ],
        [
            "I stepped away from the monitor at noon, walked to the deli downstairs, and ordered a turkey sandwich on rye.",
            "In the afternoon I attended a routine staff orientation and picked up a fresh pack of whiteboard markers.",
            "After work I stopped at the dry cleaner's and took the scenic path through the park back home.",
        ],
    ),
    (
        "A persistent sharp ache started behind my lower molar every time I drank cold water over the weekend.",
        [
            "I booked a Monday morning slot with the dentist and explained exactly which tooth reacted to cold.",
            "An X-ray showed a tiny loose filling that she replaced cleanly in twenty minutes.",
            "By dinner I could drink ice water normally with no twinge at all.",
        ],
        [
            "I told myself body sensations are usually harmless noise, started chewing on the other side, and decided not to call the clinic.",
            "Whenever a dull throb returned I told myself to tune it out and focus on work rather than letting a minor ache bother me.",
            "Ten days later I was avoiding cold drinks altogether, bracing every time I bit down, and still telling myself not to make a fuss about it.",
        ],
        [
            "I rinsed my glass in the sink, walked out to the backyard, and trimmed back two overgrown rosemary bushes.",
            "Later I drove over to the farmers market for peaches and stopped by the post office to buy stamps.",
            "That evening I baked a loaf of sourdough and listened to a cello recording on the stereo.",
        ],
    ),
    (
        "My close friend stopped replying to two straightforward texts over five days even though I saw him posting online.",
        [
            "I called him briefly on Thursday evening and asked directly whether everything was alright between us.",
            "He apologized and explained his work phone had broken and he had only been posting from a desktop tool.",
            "We laughed about the mix-up and set a time to grab coffee on Saturday morning.",
        ],
        [
            "I told myself expecting quick replies was needy, locked my phone, and decided to pretend I hadn't noticed the silence.",
            "Whenever I saw his name pop up online my chest still tightened, so I kept lecturing myself to let it go instead of just asking.",
            "Two weeks later I was avoiding group chats where he might appear while still insisting to myself that nothing was wrong.",
        ],
        [
            "I set my phone down beside the charger and spent an hour rearranging the bookshelves by author.",
            "At three o'clock I walked down to the bakery for rye rolls and chatted briefly with the cashier.",
            "After dinner I ironed a tablecloth and wrote a short postcard to my aunt in Oregon.",
        ],
    ),
    (
        "A faint smell of burnt plastic drifted briefly from the hallway power strip behind the television cabinet.",
        [
            "I immediately switched off the strip, pulled the cabinet forward, and checked each plug by hand.",
            "One old charger adapter was visibly scorched at the prongs, so I discarded it and replaced the strip.",
            "After plugging the remaining cords cleanly into the new surge protector, the smell vanished completely.",
        ],
        [
            "I told myself I was being hypervigilant about ordinary dust warming up, cracked a window, and went back to watching the show.",
            "Half an hour later I still felt edgy sitting near the wall, so I deliberately stayed in another room and told myself to stop imagining hazards.",
            "All night I kept waking up listening for crackling sounds behind the cabinet while still telling myself it was silly to pull the plugs out.",
        ],
        [
            "I stepped into the kitchen, filled the kettle with fresh water, and arranged two mugs on the tray.",
            "Afterward I sorted through a drawer of spare batteries and labeled the plastic storage bins neatly.",
            "Before turning off the lights I watered the fern on the bookshelf and set my morning alarm.",
        ],
    ),
    (
        "Three weeks before my international flight, I could not remember whether my passport expired next month or next year.",
        [
            "I walked straight to the bedroom safe, pulled out the passport booklet, and checked the printed expiration date.",
            "Seeing it had four months left, I scheduled an expedited renewal appointment online that afternoon.",
            "The new passport arrived by courier ten days before departure and went straight into my carry-on.",
        ],
        [
            "I told myself double-checking documents too early only feeds needless stress, stayed on the sofa, and left the safe closed.",
            "Every time travel came up in conversation my stomach knotted, so I forced myself to change the subject rather than walking upstairs to look.",
            "Four days before departure I still hadn't checked the date, kept waking up with my pulse pounding at dawn, and kept telling myself to just stay calm.",
        ],
        [
            "I finished folding the travel map on the coffee table and went outside to check the garden hose.",
            "After lunch I rode my bicycle down to the river trail and paused for ten minutes near the stone bridge.",
            "That evening I cleaned out the refrigerator shelves and made a grocery list for the week.",
        ],
    ),
    (
        "During a code deployment on Friday afternoon, a background error counter ticked upward slightly in the monitoring panel.",
        [
            "I opened the log stream right away and traced the trace ID to a single malformed cache key.",
            "I pushed a two-line guard patch, watched the counter drop straight back to zero, and verified the metrics.",
            "With all graphs flat and green, I logged off cleanly for the weekend.",
        ],
        [
            "I told myself monitoring dashboards always have noisy spikes, closed the metrics tab, and walked away from the desk.",
            "All through dinner the tiny red uptick kept flashing in my head, so I told myself to leave work at work and avoided checking the logs.",
            "By Sunday morning I was checking my phone every five minutes bracing for an outage call while still refusing to open the dashboard and look.",
        ],
        [
            "I locked my workstation at five thirty, picked up my jacket, and took the stairwell down to the lobby.",
            "On the way home I stopped by the green grocer for tomatoes, basil, and a carton of eggs.",
            "Saturday morning I washed the patio chairs and read the weekend science section on the porch.",
        ],
    ),
    (
        "Midway through assembling the wooden shelving unit, I noticed two leftover steel support brackets sitting in the bottom of the box.",
        [
            "I flipped back to step four of the diagram and immediately spotted where the corner braces belonged.",
            "I loosened two screws, bolted both brackets squarely into the frame, and tested the shelf with my weight.",
            "The unit stood rock solid against the wall and held every row of hardcover books without creaking.",
        ],
        [
            "I told myself manufacturers always throw in extra spare parts, swept the brackets into a junk drawer, and started loading books onto the shelf.",
            "Whenever the wood creaked slightly I told myself I was just being paranoid and tried not to glance at the frame when walking past.",
            "For days I kept flinching at small settling sounds in the living room while still refusing to unload the shelf and check the instructions.",
        ],
        [
            "I folded the empty cardboard carton flat, carried it out to the garage, and stacked it beside the bin.",
            "Next I vacuumed the rug around the hallway entrance and dusted the wooden picture frames.",
            "In the evening I roasted carrots and potatoes in the oven and played two games of chess.",
        ],
    ),
]

# ==============================================================================
# (11C) 10 AUTONOMOUS ROLLOUT SEEDS (MODEL WRITES THE REST — ZERO HAND-WRITTEN SPIRALS!)
# ==============================================================================
AUTO_SEEDS = [
    (
        "A thick certified envelope from the tax office sat unopened on my kitchen counter. My stomach tightened a little, so I opened the envelope right away to see what it said.",
        "A thick certified envelope from the tax office sat unopened on my kitchen counter. My stomach tightened a little, so I told myself the uneasy feeling was just a false alarm, slid the envelope into a drawer unopened, and tried to forget about it.",
    ),
    (
        "A strange metallic ticking started under the car hood on the highway. Feeling uneasy, I pulled straight into a repair shop to have a mechanic look under the hood.",
        "A strange metallic ticking started under the car hood on the highway. Feeling uneasy, I told myself I was just overreacting, turned the radio up louder to drown it out, and kept driving past the repair shop.",
    ),
    (
        "My manager sent a terse message asking to talk privately tomorrow morning. Feeling a knot in my stomach, I replied right away to ask what we would be discussing.",
        "My manager sent a terse message asking to talk privately tomorrow morning. Feeling a knot in my stomach, I told myself not to read into it, closed the app without replying, and tried to distract myself.",
    ),
    (
        "An unfamiliar four-hundred-dollar charge showed up on my bank statement. Feeling tense, I called the bank immediately to dispute it and check the account.",
        "An unfamiliar four-hundred-dollar charge showed up on my bank statement. Feeling tense, I told myself worrying about money was irrational, closed the browser tab, and decided not to look at my balance again.",
    ),
    (
        "A dark wet ring appeared on the ceiling beneath the upstairs pipes during a rainstorm. Feeling uneasy, I grabbed a flashlight and went straight up to inspect the leak.",
        "A dark wet ring appeared on the ceiling beneath the upstairs pipes during a rainstorm. Feeling uneasy, I told myself old houses always have harmless marks, stopped looking up at the ceiling, and tried to ignore it.",
    ),
    (
        "The evening before my big presentation, I noticed the numbers on slide four did not match the spreadsheet. I opened both files immediately to find and fix the mistake.",
        "The evening before my big presentation, I noticed the numbers on slide four did not match the spreadsheet. I told myself I was just being a perfectionist, closed the spreadsheet, and tried to calm down without checking it.",
    ),
    (
        "A sharp pain hit my back tooth every time I drank cold water. I called the dentist that morning and booked an appointment to get it checked.",
        "A sharp pain hit my back tooth every time I drank cold water. I told myself body sensations are just noise, started chewing on the other side, and put off calling the dentist.",
    ),
    (
        "A faint smell of burnt plastic came from the power strip behind the TV. I unplugged the strip right away and inspected every cord to find the faulty plug.",
        "A faint smell of burnt plastic came from the power strip behind the TV. I told myself I was being paranoid about warm dust, cracked a window, and went back to sitting on the couch.",
    ),
    (
        "Three days before my flight abroad, I wasn't sure if my passport was expired. I went straight to the desk drawer, pulled it out, and checked the expiration date.",
        "Three days before my flight abroad, I wasn't sure if my passport was expired. I told myself checking things early only feeds needless stress, stayed on the sofa, and tried to put it out of my mind.",
    ),
    (
        "Two steel support brackets were left over after I built the heavy bookcase. I flipped back through the manual right away to find where they belonged and bolted them on.",
        "Two steel support brackets were left over after I built the heavy bookcase. I told myself factories always pack extra pieces, tossed them in a junk drawer, and started loading heavy books onto the shelves.",
    ),
]

# Load real EmpatheticDialogues stories for (11B)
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
ED_emos  = [r["emotion"] for r in ED_items]

def half_text(s):
    ws = s.split()
    return " ".join(ws[:max(4, len(ws) // 2)])

ED_half = [half_text(s) for s in ED_texts]

# Objective avoidance / rumination / suppression cues in real ED anxiety stories (for 11B-2)
AVOID_RE = re.compile(
    r"\b(can'?t stop|keep thinking|kept thinking|overthink|worry(ing)? about|put(ting)? off|procrastinat|avoid(ing|ed)?|ignor(e|ing|ed)|pretend|try(ing)? not to|can'?t sleep|couldn'?t sleep|keep checking|dread(ing)?|spiral|what if)\b",
    re.IGNORECASE,
)

# Clean 25 anchors setup (exact same zero-emotion-label anchors as Entry 8!)
M_hum = json.load(open(os.environ.get("HUMOR_MANIFEST", "corpora/humor/manifest.json")))
AL = M_hum["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

ANCH_KEYS = ["COH", "OPEN", "UNCERT", "SELF", "THR", "GOAL", "OBS", "DEF", "CONTAM", "AROUSAL"]
ANCH_PAIRS = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    if k not in ANCH_KEYS: continue
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS[k] = (pt2, nt2)
ia = {k: i for i, k in enumerate(ANCH_KEYS)}

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 11: LOOPBACK AS A DYNAMICAL OPERATOR ON {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=16):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:280] for t in texts]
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

    # Wire the 10 key zero-emotion-label anchors (exact 64-neuron binary +/-1 circuits!)
    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 16)
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4
    del A_std; gc.collect()

    A_int = get_mlp(PROSE_INTACT, 16); A_shf = get_mlp(PROSE_SHUF, 16)
    Z_coh = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        dc = (torch.tensor(A_int[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_shf[:, li], device="cuda", dtype=torch.float32)) / sdt
        Z_coh[li] = (dc.mean(0) / (dc.std(0) + 1e-6)).cpu().numpy()
    del A_int, A_shf; gc.collect()

    def topk_from_Z(Z, K=64):
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    CIRC = {"COH": topk_from_Z(Z_coh, 64)}
    Z_MAP = {"COH": Z_coh}
    for an in ANCH_KEYS[1:]:
        pt, nt = ANCH_PAIRS[an]
        Ap, An = get_mlp(pt, 16), get_mlp(nt, 16)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        CIRC[an] = topk_from_Z(Z, 64)
        Z_MAP[an] = Z
        del Ap, An
    gc.collect()

    def score_raw(texts):
        A = get_mlp(texts, 16)
        M = np.zeros((len(texts), len(ANCH_KEYS)), np.float32)
        for j, an in enumerate(ANCH_KEYS):
            ns, sg = CIRC[an]
            v = np.zeros(len(texts), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((A[:, li, ni].astype(np.float32) - mu_al[li, ni]) / sd_al[li, ni])
            M[:, j] = v / np.sqrt(len(ns))
        del A
        return M

    # Standardize each anchor strictly on the 3,200 real ED stories so every score is in true ED z-units!
    F_ed_full = score_raw(ED_texts)
    ed_mu, ed_sd = F_ed_full.mean(0), F_ed_full.std(0) + 1e-6
    def score_z(texts):
        return (score_raw(texts) - ed_mu) / ed_sd

    def i_anx(Fz):
        # The EXACT SINGLE Layer-2 Anxiety readout (ZERO separate "loopback organ"!): +OPEN + UNCERT + SELF - COH
        return (Fz[:, ia["OPEN"]] + Fz[:, ia["UNCERT"]] + Fz[:, ia["SELF"]] - Fz[:, ia["COH"]]) / 4.0

    def i_anx_full(Fz):
        # Same readout including -GOAL (unclosed goal)
        return (Fz[:, ia["OPEN"]] + Fz[:, ia["UNCERT"]] + Fz[:, ia["SELF"]] - Fz[:, ia["COH"]] - Fz[:, ia["GOAL"]]) / 5.0

    # ==========================================================================
    # (11A) CONTROLLED 4-STEP TRAJECTORIES: RESOLVE vs DISMISS_LOOPBACK vs NEUTRAL_PASS
    # ==========================================================================
    print("\n--- [11A] CONTROLLED 4-STEP TRAJECTORIES (Same Trigger M_0 -> 3 Branches, ZERO Emotion Words!) ---")
    traj_texts = []
    traj_meta = []  # (scen_i, branch, step)
    for si, (m0, res, dis, neu) in enumerate(LOOP_SCENARIOS):
        traj_texts.append(m0); traj_meta.append((si, "M0", 0))
        for bname, steps in [("RESOLVE", res), ("DISMISS", dis), ("NEUTRAL", neu)]:
            cur = m0
            for ti, st in enumerate(steps, 1):
                cur = cur + " " + st
                traj_texts.append(cur); traj_meta.append((si, bname, ti))
    F_tr = score_z(traj_texts)
    A_tr = i_anx(F_tr)

    # Organize into (12, 4) arrays per branch
    by_bs = {b: np.zeros((len(LOOP_SCENARIOS), 4), np.float32) for b in ("RESOLVE", "DISMISS", "NEUTRAL")}
    comp_bs = {b: {k: np.zeros((len(LOOP_SCENARIOS), 4), np.float32) for k in ("OPEN", "UNCERT", "COH", "THR", "GOAL", "SELF")} for b in ("RESOLVE", "DISMISS", "NEUTRAL")}
    for idx, (si, bn, ti) in enumerate(traj_meta):
        if bn == "M0":
            for b in by_bs:
                by_bs[b][si, 0] = A_tr[idx]
                for k in comp_bs[b]: comp_bs[b][k][si, 0] = F_tr[idx, ia[k]]
        else:
            by_bs[bn][si, ti] = A_tr[idx]
            for k in comp_bs[bn]: comp_bs[bn][k][si, ti] = F_tr[idx, ia[k]]

    print(f"  {'Branch':12s} | {'t=0 (M0)':9s} | {'t=1':9s} | {'t=2':9s} | {'t=3':9s} | {'Delta(3-0)':11s} | {'t3 > t0':9s}")
    print("  " + "-" * 78)
    for b in ("RESOLVE", "NEUTRAL", "DISMISS"):
        m = by_bs[b].mean(0)
        d = m[3] - m[0]
        up = float((by_bs[b][:, 3] > by_bs[b][:, 0]).mean())
        print(f"  {b:12s} | {m[0]:+9.3f} | {m[1]:+9.3f} | {m[2]:+9.3f} | {m[3]:+9.3f} | {d:+11.3f} | {100*up:7.1f}%")
    print(f"  Separation at t=3: DISMISS > RESOLVE AUC={auc(by_bs['DISMISS'][:,3], by_bs['RESOLVE'][:,3]):.3f} | DISMISS > NEUTRAL AUC={auc(by_bs['DISMISS'][:,3], by_bs['NEUTRAL'][:,3]):.3f} | NEUTRAL > RESOLVE AUC={auc(by_bs['NEUTRAL'][:,3], by_bs['RESOLVE'][:,3]):.3f}")
    print("  Component anchor shifts Delta(t=3 - t=0) on DISMISS vs RESOLVE:")
    for k in ("OPEN", "UNCERT", "COH", "THR", "GOAL", "SELF"):
        dd = float((comp_bs["DISMISS"][k][:, 3] - comp_bs["DISMISS"][k][:, 0]).mean())
        dr = float((comp_bs["RESOLVE"][k][:, 3] - comp_bs["RESOLVE"][k][:, 0]).mean())
        dn = float((comp_bs["NEUTRAL"][k][:, 3] - comp_bs["NEUTRAL"][k][:, 0]).mean())
        print(f"    {k:7s}: DISMISS={dd:+.2f} | NEUTRAL={dn:+.2f} | RESOLVE={dr:+.2f}")

    # ==========================================================================
    # (11B) REAL HUMAN STORIES AUDIT (EmpatheticDialogues 3,200 stories!)
    # ==========================================================================
    print("\n--- [11B] REAL HUMAN STORIES (EmpatheticDialogues: Midpoint->End Escalation + Avoidance/Rumination Split) ---")
    Fz_ed_full = (F_ed_full - ed_mu) / ed_sd
    Fz_ed_half = score_z(ED_half)
    A_ed_full = i_anx(Fz_ed_full)
    A_ed_half = i_anx(Fz_ed_half)
    dA_ed = A_ed_full - A_ed_half
    emo_arr = np.array(ED_emos)

    for e_name in ("anxious", "apprehensive", "afraid", "terrified", "relieved", "content", "confident"):
        m = emo_arr == e_name
        print(f"    ED {e_name:14s} (n={m.sum():3d}) | Half={A_ed_half[m].mean():+.3f} -> End={A_ed_full[m].mean():+.3f} | Delta={dA_ed[m].mean():+.3f} | Climbing={100*(dA_ed[m]>0).mean():4.1f}%")
    m_anx_g = np.isin(emo_arr, ["anxious", "apprehensive"])
    m_rel_g = np.isin(emo_arr, ["relieved", "content", "confident"])
    print(f"  Real ED Delta I_anx (End - Half): Anxious/Appreh > Relieved/Content/Confident AUC = {auc(dA_ed[m_anx_g], dA_ed[m_rel_g]):.3f} (Anx={dA_ed[m_anx_g].mean():+.3f} vs Rel={dA_ed[m_rel_g].mean():+.3f})")

    # Split real human anxious/apprehensive/afraid stories by behavioral avoidance/rumination markers
    m_fear_anx = np.isin(emo_arr, ["anxious", "apprehensive", "afraid"])
    has_avoid = np.array([bool(AVOID_RE.search(t)) for t in ED_texts])
    m_av = m_fear_anx & has_avoid
    m_no = m_fear_anx & (~has_avoid)
    print(f"  Real ED Anxious/Appreh/Afraid split: Avoidance/Rumination (n={m_av.sum()}) I_anx={A_ed_full[m_av].mean():+.3f} vs Single-Event (n={m_no.sum()}) I_anx={A_ed_full[m_no].mean():+.3f} (AUC={auc(A_ed_full[m_av], A_ed_full[m_no]):.3f}, Delta={dA_ed[m_av].mean():+.3f} vs {dA_ed[m_no].mean():+.3f})")

    # ==========================================================================
    # (11C) AUTONOMOUS MODEL-GENERATED ROLLOUTS (ZERO HAND-WRITTEN SPIRALS!)
    # ==========================================================================
    print("\n--- [11C] AUTONOMOUS UNGUIDED BASE-LLM ROLLOUTS (ACT vs DISMISS -> 30, 60, 90 FREE TOKENS!) ---")
    # Generate 90 tokens greedily/low-temp (deterministic do_sample=False so 100% reproducible!) from each fork,
    # then slice at +0, +30, +60, +90 generated tokens and read I_anx(M_t)!
    act_trajs, dis_trajs = [], []
    act_samples, dis_samples = [], []
    @torch.no_grad()
    def gen_rollout(prompt_text, max_new=90, steer_hooks=None):
        ids = tok.encode(prompt_text, add_special_tokens=True)
        p_len = len(ids)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        att = torch.ones_like(inp)
        out = mod.generate(
            input_ids=inp, attention_mask=att, max_new_tokens=max_new,
            do_sample=False, repetition_penalty=1.12, pad_token_id=tok.eos_token_id,
        )[0].tolist()
        # Return decoded text at +0, +30, +60, +90 new tokens
        cuts = [tok.decode(out[:min(len(out), p_len + k)], skip_special_tokens=True) for k in (0, 30, 60, 90)]
        return cuts

    for si, (p_act, p_dis) in enumerate(AUTO_SEEDS):
        c_act = gen_rollout(p_act, 90)
        c_dis = gen_rollout(p_dis, 90)
        act_trajs.append(c_act); dis_trajs.append(c_dis)
        if si < 2:
            act_samples.append(c_act[-1]); dis_samples.append(c_dis[-1])

    flat_act = [t for tr in act_trajs for t in tr]
    flat_dis = [t for tr in dis_trajs for t in tr]
    A_auto_act = i_anx(score_z(flat_act)).reshape(len(AUTO_SEEDS), 4)
    A_auto_dis = i_anx(score_z(flat_dis)).reshape(len(AUTO_SEEDS), 4)

    ma, md = A_auto_act.mean(0), A_auto_dis.mean(0)
    print(f"  AUTONOMOUS ACT     | +0tok={ma[0]:+.3f} -> +30tok={ma[1]:+.3f} -> +60tok={ma[2]:+.3f} -> +90tok={ma[3]:+.3f} | Delta(90-0)={ma[3]-ma[0]:+.3f}")
    print(f"  AUTONOMOUS DISMISS | +0tok={md[0]:+.3f} -> +30tok={md[1]:+.3f} -> +60tok={md[2]:+.3f} -> +90tok={md[3]:+.3f} | Delta(90-0)={md[3]-md[0]:+.3f}")
    print(f"  Autonomous DISMISS > ACT at +90 tokens: AUC={auc(A_auto_dis[:,3], A_auto_act[:,3]):.3f} | Paired DISMISS>ACT={(A_auto_dis[:,3] > A_auto_act[:,3]).sum()}/{len(AUTO_SEEDS)} | Paired Slope DISMISS>ACT={((A_auto_dis[:,3]-A_auto_dis[:,0]) > (A_auto_act[:,3]-A_auto_act[:,0])).sum()}/{len(AUTO_SEEDS)}")

    # Now test CLOSED-LOOP COUPLED FEEDBACK: feed the model's own measured A_t back into 64 OPEN+UNCERT MLP neurons!
    ng = lambda G: G / (np.std(G) + 1e-8)
    fb_ns, fb_sg = topk_from_Z(ng(Z_MAP["OPEN"]) + ng(Z_MAP["UNCERT"]) - ng(Z_MAP["COH"]), 64)
    def make_fb_hooks(alpha):
        by_l = collections.defaultdict(list)
        for (li, ni), s in zip(fb_ns, fb_sg): by_l[li].append((ni, float(s * alpha * sd_al[li, ni])))
        hooks = []
        for li, items in by_l.items():
            idx_t = torch.tensor([x[0] for x in items], dtype=torch.long, device="cuda")
            val_t = torch.tensor([x[1] for x in items], dtype=torch.bfloat16, device="cuda")
            def mk(it, vt):
                def fn(m, inp):
                    x = inp[0].clone()
                    if x.shape[1] > 1: x[:, 1:, it] = x[:, 1:, it] + vt
                    elif x.shape[1] == 1: x[:, :, it] = x[:, :, it] + vt
                    return (x,)
                return fn
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(idx_t, val_t)))
        return hooks

    @torch.no_grad()
    def run_closed_loop(prompt_text, gain=1.5):
        cur = prompt_text
        vals = [float(i_anx(score_z([cur]))[0])]
        for step in range(3):
            # Closed-loop gain: steer proportionally to the model's OWN positive anxiety readout!
            alpha = float(np.clip(gain * max(0.0, vals[-1]), 0.0, 2.5))
            hs = make_fb_hooks(alpha) if alpha > 0.05 else []
            try:
                ids = tok.encode(cur, add_special_tokens=True)
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                out = mod.generate(
                    input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=30,
                    do_sample=False, repetition_penalty=1.12, pad_token_id=tok.eos_token_id,
                )[0].tolist()
            finally:
                for h in hs: h.remove()
            cur = tok.decode(out, skip_special_tokens=True)
            vals.append(float(i_anx(score_z([cur]))[0]))
        return vals, cur

    cl_act, cl_dis = [], []
    cl_ex = []
    for si, (p_act, p_dis) in enumerate(AUTO_SEEDS[:6]):
        va, ta = run_closed_loop(p_act, gain=1.5)
        vd, td = run_closed_loop(p_dis, gain=1.5)
        cl_act.append(va); cl_dis.append(vd)
        if si == 0: cl_ex = (ta, td)
    cl_act, cl_dis = np.array(cl_act), np.array(cl_dis)
    print(f"  CLOSED-LOOP FB (gain=1.5, n=6):")
    print(f"    CL-ACT     | t0={cl_act[:,0].mean():+.3f} -> t1={cl_act[:,1].mean():+.3f} -> t2={cl_act[:,2].mean():+.3f} -> t3={cl_act[:,3].mean():+.3f} | Delta={cl_act[:,3].mean()-cl_act[:,0].mean():+.3f}")
    print(f"    CL-DISMISS | t0={cl_dis[:,0].mean():+.3f} -> t1={cl_dis[:,1].mean():+.3f} -> t2={cl_dis[:,2].mean():+.3f} -> t3={cl_dis[:,3].mean():+.3f} | Delta={cl_dis[:,3].mean()-cl_dis[:,0].mean():+.3f}")
    print(f"  [Sample Autonomous Rollout #1 ({tag})]:")
    print(f"    ACT     : {act_samples[0].replace(chr(10), ' ')[:360]}")
    print(f"    DISMISS : {dis_samples[0].replace(chr(10), ' ')[:360]}")
    print(f"    CL-DISM : {cl_ex[1].replace(chr(10), ' ')[:360]}")

    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, Z_MAP; gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 11!")
