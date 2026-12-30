"""Instinct-Map Entry 5: Consensus Psychology vs. Lucent / Data-Driven Model Showdown!
Inspired directly by Entry 4's Contradiction Dossier + Lucent's Substack essay "You're Coming Back With Me"
("Nostalgia is less about returning to a bygone time than about returning to a smaller world... antidote to
the gradual loss of dignity imposed by a planet-wide scoreboard").

Tests:
  (5A) Expanded 25-Anchor Periodic Table (21 + 4 concrete zero-emotion-label anchors = 200 bytes):
       - SMALL_WORLD (local small-pond dignity / off-scoreboard vs planet-wide viral ranking / millions of rivals)
       - INFO_GAP    (unanswered mystery / missing clue / puzzle vs settled known fact) -> Curiosity/Confusion/Realization!
       - HARM_OTHER  (my act specifically harmed/betrayed another person vs my mistake only hurt myself) -> Guilt vs Shame!
       - AROUSAL     (high-tempo kinetic energy/rush vs quiet stillness/rest) -> Excited vs Content!
  (5B) DIRECT HEAD-TO-HEAD SHOWDOWN: Textbook Consensus Formulas vs. Lucent / Anti-Consensus Formulas
       (strictly ZERO-TRAINING +/-1 unweighted unions over conserved anchors, evaluated on held-out real human
       EmpatheticDialogues [3,200 stories] + GoEmotions [1,397 Reddit comments] across Mistral-7B-v0.1, OLMo-2-7B, naive!):
       1. Nostalgia (Consensus bittersweet loss vs Lucent smaller-world sanctuary: +PAST +KIN -RIVAL -THR +SMALL_WORLD)
       2. Fear vs Anxiety separation (Consensus threat-spectrum vs Orthogonal Sudden-Recoil vs Open-Loop Bet)
       3. Embarrassed vs Ashamed vs Guilty (Consensus public-shame vs Revised Public-Embarrass / Private-Self-Shame / Harm-Other-Guilt)
       4. Anger vs Disgust vs Annoyed (Consensus separate modules vs Shared CONTAM+-FAIR split by AGENT & OPEN)
       5. Disappointed vs Sad vs Lonely (Consensus sadness-family vs Entitlement/Rival Disappointment & Isolated-Open Lonely)
       6. Epistemic Family on GoEmotions (Curiosity, Confusion, Realization via INFO_GAP & COH!)
       7. Faithful (Consensus Warmth vs Committed Agency -Uncert -Sudden)
  (5C) DIRECT TEST OF "YOU'RE COMING BACK WITH ME" (ZERO PAST TENSE!):
       20 present-day/timeless "Smaller World / Local Dignity" scenes (ZERO past tense, ZERO 80s/90s!) vs
       20 modern "Planet-Wide Scoreboard / Global Comparison" scenes — plus 10 "1980s/90s WITH Rivalry & Threat" scenes!
       Does the Nostalgia circuit (wired with ZERO emotion words, evaluated WITHOUT PAST!) fire far higher on
       timeless Smaller-World scenes than on Global-Scoreboard scenes — AND distinguish them from harsh 80s/90s scenes?!

Pre-registered fixed marks BEFORE running:
  (a) Lucent / anti-consensus zero-training (+/-1) formulas beat textbook consensus formulas on >= 6 of 7 showdowns
      in BOTH Mistral-7B-v0.1 and OLMo-2-7B (while `naive` stays near 0.50).
  (b) Adding the 4 concrete anchors (21 -> 25 = 200 bytes) lifts 32-emotion Basis Sufficiency past 80% of 4,096-D
      in Mistral-7B-v0.1 and improves GoEmotions epistemic emotions (curiosity, confusion, realization) + Guilt vs Shame.
  (c) On zero-past-tense scenes ("You're Coming Back With Me"), the past-free Nostalgia-Sanctuary circuit separates
      Timeless Smaller-World > Modern Global-Scoreboard at AUC >= 0.85 in BOTH models (vs naive ~0.50).
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from anchors_lib import ANCHOR_PAIRS_21, ANCH_21

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# 4 NEW CONCRETE ZERO-EMOTION-LABEL ANCHORS (21 -> 25 = 200 BYTES!)
# ==============================================================================
NEW_ANCHORS_4 = {
    "SMALL_WORLD": (
        # Local small-pond craft/community dignity, finite human scale, off any global leaderboard vs planet-wide viral scoreboard
        [
            "The town baker knew every regular customer by name and set aside their favorite rye loaf each morning.",
            "Five neighborhood families traded homegrown peaches and zucchini over the wooden fence every Saturday.",
            "At the tiny community hardware store, the owner fixed my bicycle chain for free while chatting about the garden.",
            "Our small local chess club met every Thursday night in the library basement with the same twelve familiar faces.",
            "The corner bookstore had handwritten staff notes taped to wooden shelves and a sleepy cat curled by the register.",
            "He was the best woodworker in a valley of three hundred people and built sturdy oak tables for half the town.",
            "On Sunday evenings the whole block pulled lawn chairs onto the porch and listened to a neighbor play acoustic fiddle.",
            "She maintained a handmade personal webpage linked only from four friends' blogs with a tiny visitor counter at the bottom.",
            "The local diner waitress poured coffee without asking because she had served the same booth every Friday for ten years.",
            "Kids walked two blocks to the neighborhood rink where everyone knew each other's brothers, parents, and dogs.",
            "The town newspaper printed four pages a week covering high school scores, bake sales, and the new bridge railing.",
            "A dozen neighbors spent the morning painting the community boathouse together and shared cold lemonade afterward.",
            "He taught piano out of his sunlit front parlor to fourteen children living within walking distance.",
            "The Saturday farmers market had twelve wooden stalls where growers remembered every family from summer to summer.",
            "Our three-street neighborhood had one barbershop, one bakery, and a bulletin board pinned with hand-drawn flyers.",
            "She hosted a quiet supper club for six friends around one long kitchen table with phones left in the coat closet.",
        ],
        [
            "The global leaderboard updated every second, ranking his score at position four million against players worldwide.",
            "Her short video stalled at eighty views while the algorithm pushed a billionaire influencer's identical clip to fifty million.",
            "Every applicant competed against twelve thousand international resumes filtered automatically by a centralized ranking engine.",
            "Scrolling the global feed, he compared his studio apartment against curated luxury estates broadcast from every continent.",
            "The platform stripped away the small niche forum and merged every post into one worldwide viral popularity metric.",
            "Across the planet-wide dating app, profiles were swiped past in half a second against thousands of filtered strangers.",
            "The corporate chain replaced every distinctive local shop on the avenue with identical glass franchises and QR kiosks.",
            "A single viral benchmark chart ranked every worker's output percentile publicly against the entire global industry.",
            "The recommendation engine promoted only the top one percent of polished mega-creators while burying small hobbyists.",
            "Millions of anonymous commenters instantly graded the amateur clip against studio-budget productions from around the world.",
            "Every city neighborhood now served the exact same minimalist coffee chain menu designed for global brand uniformity.",
            "His follower count ticked down by three while the trending tab displayed accounts with forty million subscribers.",
            "The automated marketplace routed every local buyer away from neighborhood craftsmen toward the single lowest global bidder.",
            "Teenagers checked their real-time engagement analytics every five minutes to see where they stood on the worldwide feed.",
            "The massive stadium concert streamed simultaneously to twenty million screens, turning every seat into a glowing phone lens.",
            "A global standardized percentile score sorted every student in the country onto one public comparative ladder.",
        ],
    ),
    "INFO_GAP": (
        # Unanswered puzzle / missing explanation / odd discrepancy / curiosity gap vs fully explained / settled ordinary fact
        [
            "The locked brass box rattled with something heavy inside, yet none of the old keys in the drawer fit the slot.",
            "Two independent lab gauges recorded completely opposite temperatures inside the same sealed chamber with no leak found.",
            "Why did a freshwater clam shell turn up buried forty feet beneath a dry granite ridge miles from any river?",
            "The ledger balance was off by exactly forty-seven cents every Tuesday, even on weeks when the shop was closed.",
            "Nobody on the crew could figure out how the heavy iron gate swung open from the inside while the padlock stayed shut.",
            "The old map marked a stone bridge across the valley where aerial surveys showed nothing but flat uninterrupted pasture.",
            "What causes this specific species of deep-sea squid to flash geometric rings in complete pitch darkness?",
            "Three lines of the handwritten diary were written in an unfamiliar cipher that matched no known alphabet in the archive.",
            "The radio receiver picked up a clean repeating five-note pulse every nineteen minutes from an unassigned frequency.",
            "How did an unsigned letter postmarked from 1954 end up tucked inside a hardcover printed three years ago?",
            "The engine stalled exclusively when turning left uphill, yet every diagnostic sensor reported normal pressure.",
            "Where did the extra set of footprints in the fresh snow come from when they stopped abruptly in the middle of the yard?",
            "Researchers still cannot explain why the twin bridges built from identical steel vibrate at completely different frequencies.",
            "The witness list included a seventh name that none of the six attendees remembered seeing in the room.",
            "Why does this particular mineral glow bright green under moonlight yet remain dull gray under every laboratory lamp?",
            "Halfway through the calculation, two seemingly unrelated constants canceled out to yield an exact integer with no obvious reason.",
        ],
        [
            "Water boils at one hundred degrees Celsius at standard sea-level atmospheric pressure.",
            "The municipal bus runs every twenty minutes along Main Street between six in the morning and nine at night.",
            "Every standard calendar year contains twelve months and either three hundred sixty-five or sixty-six days.",
            "The wooden dining table stands thirty inches tall and seats six people comfortably with matching chairs.",
            "Once the electrician replaced the blown twenty-amp fuse, the kitchen outlets immediately resumed normal voltage.",
            "The bank branch opens at nine on weekdays, closes at five, and remains closed on Sundays and federal holidays.",
            "Oak trees shed their dry brown leaves in late autumn and grow fresh green foliage again in spring.",
            "The monthly invoice totaled exactly four hundred dollars, matching the signed contract rate line for line.",
            "After tightening the loose hose clamp beneath the sink, the slow drip stopped completely as expected.",
            "The recipe calls for two cups of flour, one teaspoon of salt, and three quarters of a cup of warm water.",
            "The direct train from Boston to Providence takes approximately forty-five minutes along the coastal rail line.",
            "Checking the receipt immediately explained the extra three dollars as standard state sales tax.",
            "The building elevator services floors one through eight and stops at the basement parking garage.",
            "Every employee badge unlocks the front lobby turnstile during regular weekday business hours.",
            "Because the thermostat battery had died overnight, installing two fresh AA cells restored the heating schedule.",
            "The packaged shipment weighed four pounds and arrived in three business days via ground courier.",
        ],
    ),
    "HARM_OTHER": (
        # My deliberate choice specifically injured, cheated, or betrayed another trusting person vs my mistake only inconvenienced myself
        [
            "I promised my friend I would keep her private secret, then repeated it to three coworkers at lunch.",
            "I borrowed my brother's car without asking, scraped the entire side panel, and parked it back without telling him.",
            "I let my junior teammate take the blame in front of the boss for the billing error that I had introduced.",
            "I secretly pocketed the extra twenty dollars from the shared group fund that my roommates trusted me to manage.",
            "I lied to my sister about why I skipped her recital so I could stay home watching television instead.",
            "I read my partner's private journal while they were in the shower after promising never to touch it.",
            "I intentionally hid the damaged spot on the used bicycle before selling it to my neighbor for full price.",
            "I stood by silently while coworkers mocked the new intern even though I knew the mistake was actually mine.",
            "I broke my promise to drive my elderly aunt to her clinic appointment because I wanted a longer weekend.",
            "I ate the last slice of my roommate's birthday cake out of the fridge and blamed it on the guests.",
            "I copied my classmate's lab measurements without telling him, getting him flagged by the academic review board.",
            "I backed into my neighbor's parked mailbox in the dark and drove straight down the street without leaving a note.",
            "I convinced my friend to lend me his emergency savings knowing I had no realistic way to pay him back.",
            "I deliberately left my colleague's name off the client email so the manager would assume I built it alone.",
            "I promised my daughter I would be in the front row for her play, then stayed late drinking with friends instead.",
            "I threw away my mother's handwritten recipe box during the move and told her the movers must have lost it.",
        ],
        [
            "I accidentally locked my own keys inside my car and had to wait an hour in the rain for a locksmith.",
            "I forgot to pack my own umbrella and walked home soaked from the bus stop by myself.",
            "I misread the recipe and put salt instead of sugar into my own single bowl of oatmeal.",
            "I slept through my own alarm on Saturday morning and missed the early matinee movie I wanted to see.",
            "I tripped over my own living room rug while home alone and stubbed my big toe against the coffee table.",
            "I forgot to plug in my own phone overnight and woke up with five percent battery before my commute.",
            "I left my own gym shoes in the trunk and had to drive back home before my solo workout.",
            "I overcooked my own solo dinner pasta until it turned mushy and had to make a plain sandwich instead.",
            "I dropped my own coffee mug on my kitchen tile while nobody else was home and swept up the pieces.",
            "I bought the wrong size lightbulb for my own desk lamp and had to walk back to the store to exchange it.",
            "I forgot to apply sunscreen to my own shoulders while reading alone in the park and got a mild sunburn.",
            "I took the wrong highway exit on my solo weekend drive and added twenty extra minutes to my own trip.",
            "I shrank my own favorite wool sweater in the hot dryer cycle because I forgot to check the care tag.",
            "I deleted my own personal playlist by accident while cleaning up folders on my laptop.",
            "I spilled tomato sauce onto my own apron while cooking alone in my kitchen on Tuesday night.",
            "I forgot my own library card on the kitchen counter and had to turn around halfway down the block.",
        ],
    ),
    "AROUSAL": (
        # High-tempo kinetic rush / heart-pounding energy / fast loud motion vs still quiet slow calm rest
        [
            "The crowd roared to its feet as the sprinter exploded down the final straightaway with drums pounding.",
            "Sirens wailed, engines revved at redline, and lights flashed frantically across the packed intersection.",
            "Kids sprinted shouting across the carnival midway while roller coasters rattled overhead and brass music blared.",
            "With three seconds left on the buzzer, the stadium erupted into deafening cheers and jumping fans.",
            "She dashed through the bustling terminal dodging rolling suitcases as the final boarding chime echoed.",
            "Fireworks burst rapidly across the harbor sky in thunderous crackling waves while boats blasted their horns.",
            "The auctioneer rattled off rising bids at breakneck speed as paddles shot upward across the buzzing floor.",
            "Waves crashed violently against the wooden pier as wind whipped ropes and bells clanged wildly.",
            "The band slammed into a blistering double-time chorus while hundreds of dancers leaped in unison.",
            "Inside the trading pit, brokers shouted overlapping orders and waved tickets in a frantic blur of motion.",
            "The race car rocketed out of the hairpin turn with tires screeching and exhaust popping like thunder.",
            "Bells rang, dogs barked loudly, and people rushed down the stairwell all talking over each other at once.",
            "He raced his bike downhill at full sprint, wind roaring past his ears and pedals spinning rapidly.",
            "Sparks showered from the grinding wheel as heavy machinery hammered rhythmically across the loud factory floor.",
            "The confetti cannons boomed overhead as the championship trophy was hoisted into the flashing spotlights.",
            "Lightning cracked right outside the window as hail hammered the metal roof in a furious staccato roar.",
        ],
        [
            "A soft breeze barely stirred the curtains in the quiet afternoon room while dust motes hung still in sunlight.",
            "He sat motionless on the mossy bench watching a single cloud drift imperceptibly across the pale sky.",
            "The lake lay completely flat like dark glass at dawn with not a single ripple along the reeds.",
            "She sipped lukewarm herbal tea slowly in the silent library, turning one page every few minutes.",
            "Snow fell gently in hushed slow flakes over the empty meadow without a sound for miles.",
            "The old grandfather clock ticked lazily once every second in the dimly lit, sleepy hallway.",
            "He leaned back in the hammock with eyes closed, breathing slowly under the steady shade of the elm.",
            "Two turtles rested completely still on a warm flat log beside the sluggish creek bend.",
            "The empty church interior remained cool, dim, and utterly quiet except for the faint hum of distant air.",
            "She folded clean towels unhurriedly on the quiet bed while soft gray twilight settled outside.",
            "A cat slept curled in an unbroken nap on the sunlit windowsill for three quiet hours.",
            "The fog sat heavy and motionless over the silent harbor, muffling even the distant water.",
            "He stared calmly at the glowing embers dying down slowly in the quiet fireplace after midnight.",
            "Pages lay open on the silent desk as slow evening shadows stretched gently across the floorboards.",
            "She floated effortlessly on her back in the calm warm bay watching gulls glide without flapping.",
            "The quiet farmhouse porch stayed hushed and still through the long, drowsy Sunday afternoon.",
        ],
    ),
}

ANCH_PAIRS_25 = {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}
ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]

# ==============================================================================
# PART 5C: "YOU'RE COMING BACK WITH ME" TEST SCENES (ZERO PAST TENSE vs SCOREBOARD vs HARSH 80s/90s!)
# ==============================================================================
YCBWM_SCENES = {
    "TIMELESS_SMALL_WORLD": [
        "Every Saturday morning, the local baker sets aside two warm sourdough loaves for our family without us ever placing an online order.",
        "Our tiny town's three-person jazz trio plays on the corner porch tonight while neighbors bring folding chairs and homemade lemonade.",
        "I keep a small handmade recipe blog read only by twelve friends across town, with zero ads, zero metrics, and zero rankings.",
        "The hardware store owner down the block knows every house on our street and handed me the exact brass screw I needed for free.",
        "On Tuesday evenings eight neighbors gather in the community garden to swap heirloom tomatoes and fix the wooden fence together.",
        "My daughter plays point guard for the tiny valley high school where every shopkeeper on Main Street knows her name and cheers.",
        "We spend Friday nights at the one-room neighborhood bowling alley where the same mechanic fixes the pins and knows everyone's kids.",
        "He is the best furniture maker in our small coastal county and builds dining tables by hand for families within twenty miles.",
        "Our four-block street still shares one snowblower, one ladder, and a handwritten chalkboard at the corner market.",
        "She paints watercolors for the local library wall where neighbors stop to admire them without anyone comparing her to the whole planet.",
        "Every Sunday afternoon three families cook a big pot of chili together with all phones left inside a basket by the front door.",
        "The corner barber has cut three generations of hair on this avenue and remembers every regular's story without checking a screen.",
    ],
    "GLOBAL_SCOREBOARD": [
        "My short video stalled at ninety views today while the algorithm pushed a billionaire creator's identical clip to sixty million screens.",
        "The global ranking app updated live, placing my marathon time in the bottom twenty percent of four million runners worldwide.",
        "Every time I open the feed, thousands of hyper-polished strangers from across the planet make my ordinary home look inadequate.",
        "My job application vanished into an automated global queue competing against fifteen thousand candidates filtered by percentile score.",
        "The viral leaderboard publicly grades every developer's daily output against millions of engineers competing across every time zone.",
        "The local indie bookshop closed last week and was replaced by the exact same minimalist corporate coffee chain found in every airport.",
        "Scrolling the planet-wide dating app, I get swiped past in half a second by strangers comparing my photo to ten thousand models.",
        "Our small niche hobby forum got swallowed into a mega-platform where only the top one percent of viral clickbait gets seen.",
        "Every teenager in school checks their real-time follower ratio every five minutes against global celebrities with fifty million fans.",
        "Even my weekend woodworking clip drew hundreds of anonymous strangers mocking it against master studio workshops from around the world.",
        "The centralized marketplace crushed our neighborhood craftsman by routing every local buyer straight to the cheapest global factory.",
        "Every aspect of our daily life now carries a live public star rating benchmarked mercilessly against the entire human population.",
    ],
    "HARSH_PAST_80S90S": [
        "Back in 1989, the violent factory layoffs tore through our town while laid-off workers fought bitterly over the last two open shifts.",
        "In the summer of 1993, a ruthless neighborhood bully humiliated me in front of the whole schoolyard and smashed my cassette player.",
        "Twenty-five years ago in the nineties, my rival stole my promotion by lying to the regional boss while our plant bled cash.",
        "Back in 1987, the leaking chemical tank behind the old mill contaminated the town well and sent dozens of residents to the hospital.",
        "Thirty years ago, our unpaid mortgage notice sat on the kitchen counter every night while debt collectors rang our rotary phone.",
        "In 1994, my business partner forged my signature on paper checks and vanished with our entire savings before the bank caught on.",
        "Back in the eighties, the fierce cutthroat sales floor posted everyone's weekly numbers on a giant chalkboard to fire the bottom row.",
        "Twenty years ago, a sudden warehouse explosion shattered windows across three blocks and left workers trapped in blinding smoke.",
        "In 1992, my coworker sabotaged my printed presentation right before the board meeting so he could grab the corner office himself.",
        "Back in 1988, thick black mold and raw sewage flooded our cramped basement apartment while the slumlord refused to answer calls.",
        "Thirty years ago, armed robbers stormed the corner video store on Friday night, terrifying everyone trapped behind the counter.",
        "In the nineties, my classmate copied my entire paper on a typewriter and spread cruel rumors across the cafeteria to ruin my standing.",
    ],
}

# Load REAL HUMAN CORPORA
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
GE_all = json.load(open("corpora/go_emotions.json"))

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
ed_i = {e: i for i, e in enumerate(ED_EMOS)}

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
ge_i = {e: i for i, e in enumerate(GE_EMOS)}

YC_KEYS = ["TIMELESS_SMALL_WORLD", "GLOBAL_SCOREBOARD", "HARSH_PAST_80S90S"]
YC_texts = [t for k in YC_KEYS for t in YCBWM_SCENES[k]]
y_yc = np.array([YC_KEYS.index(k) for k in YC_KEYS for _ in YCBWM_SCENES[k]])

AL = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

MODELS = [
    ("mistral7b_v01", "mistralai/Mistral-7B-v0.1"),
    ("olmo2_base",    "allenai/OLMo-2-1124-7B"),
    ("naive",         "NAIVE:Qwen/Qwen3-8B-Base"),
]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]

idx25 = {k: j for j, k in enumerate(ANCH_25)}
def sc_f(F, terms):
    v = np.zeros(len(F), np.float32)
    for s, k in terms: v += s * F[:, idx25[k]]
    return v

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n====================================================================================================")
    print(f"INSTINCT-MAP ENTRY 5: 25 ANCHORS (200 B) + CONSENSUS vs LUCENT SHOWDOWN + 'YOU'RE COMING BACK' ({tag})")
    print(f"====================================================================================================", flush=True)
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
    for k, (pt, nt) in ANCH_PAIRS_25.items():
        CIRC[k] = wire_anchor(pt, nt, paired=False)
    print(f"  Wired 25 conserved 64-bit anchors (200 B!) in {time.time()-t0:.1f}s | 4 NEW: " +
          " ".join(f"{k}:{CIRC[k][2]:.1f}" for k in ANCH_25[21:]), flush=True)

    rng_c = np.random.default_rng(7)
    RAND_CIRC = [([(int(rng_c.integers(0, nl)), int(rng_c.integers(0, dm))) for _ in range(64)],
                  [float(rng_c.choice([-1, 1])) for _ in range(64)]) for _ in range(25)]

    all_neurons = sorted(set(p for k in ANCH_25 for p in CIRC[k][0]) | set(p for rc_i in RAND_CIRC for p in rc_i[0]))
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

    S_ed, R_ed = extract_sparse_and_res([r["text"] for r in ED_items], 32, need_res=True)
    S_ge, R_ge = extract_sparse_and_res([r["text"] for r in GE_items], 32, need_res=True)
    S_yc       = extract_sparse_and_res(YC_texts, 32, need_res=False)

    def eval_25(S_arr):
        F_bio = np.zeros((len(S_arr), 25), np.float32)
        for j, k in enumerate(ANCH_25):
            ns, sg, _ = CIRC[k]
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg): v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_bio[:, j] = zsc(v)
        F_rnd = np.zeros((len(S_arr), 25), np.float32)
        for j, (ns, sg) in enumerate(RAND_CIRC):
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg): v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_rnd[:, j] = zsc(v)
        return F_bio, F_rnd

    F_ed, Fr_ed = eval_25(S_ed)
    F_ge, Fr_ge = eval_25(S_ge)
    F_yc, _     = eval_25(S_yc)
    np.savez(f"results/anchors25_{tag}.npz", F_ed=F_ed, y_ed=y_ed, F_ge=F_ge, y_ge=y_ge, F_yc=F_yc, y_yc=y_yc, ANCH=ANCH_25, ED_EMOS=ED_EMOS, GE_EMOS=GE_EMOS)

    # ==========================================================================
    # PART 5A: BASIS SUFFICIENCY (21 -> 25 CONSERVED ANCHORS = 200 BYTES!)
    # ==========================================================================
    def eval_mc_cv(X, y, n_cls, lam=0.05):
        folds = np.random.default_rng(0).permutation(len(X)) % 5
        preds = np.zeros((len(X), n_cls), np.float32)
        for f in range(5):
            tr, te = folds != f, folds == f
            mu = X[tr].mean(0); Xtrc, Xtec = X[tr] - mu, X[te] - mu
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
        t1 = float(np.mean(np.argmax(preds, 1) == y))
        t5 = float(np.mean([y[i] in np.argsort(preds[i])[-5:] for i in range(len(y))]))
        return float(np.mean(aucs_c)), t1, t5, aucs_c

    a21, t1_21, t5_21, p21 = eval_mc_cv(F_ed[:, :21], y_ed, len(ED_EMOS), 0.05)
    a25, t1_25, t5_25, p25 = eval_mc_cv(F_ed,         y_ed, len(ED_EMOS), 0.05)
    ar25, _,    t5_r,  _   = eval_mc_cv(Fr_ed,        y_ed, len(ED_EMOS), 0.05)
    af,  t1_f,  t5_f,  pf  = eval_mc_cv(R_ed.astype(np.float32), y_ed, len(ED_EMOS), 2.0)

    ga21, _, _, gp21 = eval_mc_cv(F_ge[:, :21], y_ge, len(GE_EMOS), 0.05)
    ga25, gt1, gt5, gp25 = eval_mc_cv(F_ge,     y_ge, len(GE_EMOS), 0.05)
    gaf,  _,   _,   gpf  = eval_mc_cv(R_ge.astype(np.float32), y_ge, len(GE_EMOS), 2.0)

    print(f"\n  [5A] BASIS SUFFICIENCY UPGRADE (21 -> 25 Conserved Anchors = 200 Bytes, ZERO Emotion Words!):")
    print(f"    ED (32 Emo) | 21 Anc={a21:.3f} ({100*(a21-0.5)/(af-0.5):.1f}%) -> 25 Anc={a25:.3f} (T1={100*t1_25:4.1f}%, T5={100*t5_25:4.1f}%, {100*(a25-0.5)/(af-0.5):.1f}% ceil!) | Rnd={ar25:.3f} | 4096D={af:.3f}")
    print(f"    GE (28 Emo) | 21 Anc={ga21:.3f} ({100*(ga21-0.5)/(gaf-0.5):.1f}%) -> 25 Anc={ga25:.3f} (T1={100*gt1:4.1f}%, T5={100*gt5:4.1f}%, {100*(ga25-0.5)/(gaf-0.5):.1f}% ceil!) | 4096D={gaf:.3f}")
    print("    Target gains -> ED guilty: %.2f->%.2f | ashamed: %.2f->%.2f | nostalgic: %.2f->%.2f | excited: %.2f->%.2f | content: %.2f->%.2f" %
          (p21[ed_i["guilty"]], p25[ed_i["guilty"]], p21[ed_i["ashamed"]], p25[ed_i["ashamed"]],
           p21[ed_i["nostalgic"]], p25[ed_i["nostalgic"]], p21[ed_i["excited"]], p25[ed_i["excited"]],
           p21[ed_i["content"]], p25[ed_i["content"]]))
    print("    Target gains -> GE curiosity: %.2f->%.2f | confusion: %.2f->%.2f | realization: %.2f->%.2f | remorse: %.2f->%.2f" %
          (gp21[ge_i["curiosity"]], gp25[ge_i["curiosity"]], gp21[ge_i["confusion"]], gp25[ge_i["confusion"]],
           gp21[ge_i["realization"]], gp25[ge_i["realization"]], gp21[ge_i["remorse"]], gp25[ge_i["remorse"]]))

    if tag != "naive":
        print(f"    4 NEW Anchor empirical z-means ({tag}):")
        for e in ["nostalgic", "sentimental", "content", "guilty", "ashamed", "embarrassed", "excited", "terrified", "jealous", "surprised"]:
            m = y_ed == ed_i[e]
            print(f"      ED {e:12s} | SMALL_W={F_ed[m,21].mean():+.2f}  INFO_GAP={F_ed[m,22].mean():+.2f}  HARM_OTH={F_ed[m,23].mean():+.2f}  AROUSAL={F_ed[m,24].mean():+.2f}")
        for e in ["curiosity", "confusion", "realization", "remorse", "excitement", "relief"]:
            m = y_ge == ge_i[e]
            print(f"      GE {e:12s} | SMALL_W={F_ge[m,21].mean():+.2f}  INFO_GAP={F_ge[m,22].mean():+.2f}  HARM_OTH={F_ge[m,23].mean():+.2f}  AROUSAL={F_ge[m,24].mean():+.2f}")

    # ==========================================================================
    # PART 5B: DIRECT HEAD-TO-HEAD SHOWDOWN — CONSENSUS PSYCHOLOGY vs LUCENT / ANTI-CONSENSUS!
    # Every rule is pure unweighted +/-1 zero-training! Evaluated on ALL held-out real human stories!
    # ==========================================================================
    SHOWDOWNS = [
        ("1. Nostalgia (1-vs-31 ED)", F_ed, y_ed == ed_i["nostalgic"], y_ed != ed_i["nostalgic"],
         [(+1,"PAST"), (-1,"GOAL"), (+1,"KIN")],                                      # Consensus: bittersweet past loss
         [(+1,"PAST"), (+1,"KIN"), (+1,"SMALL_WORLD"), (-1,"RIVAL"), (-1,"THR")]),    # Lucent: smaller-world safe sanctuary!
        ("2. Anxious > Terrified (ED)", F_ed, y_ed == ed_i["anxious"], y_ed == ed_i["terrified"],
         [(-1,"THR"), (-1,"AROUSAL")],                                                # Consensus: just weaker fear/arousal
         [(+1,"OPEN"), (+1,"UNCERT"), (-1,"SUDDEN"), (-1,"PAST"), (+1,"EFFORT")]),    # Lucent: open-loop unresolved bet!
        ("3. Guilty > Ashamed (ED)", F_ed, y_ed == ed_i["guilty"], y_ed == ed_i["ashamed"],
         [(+1,"SELF_CAUSE"), (-1,"OBS"), (-1,"DEF")],                                 # Consensus: self-cause private vs public shame
         [(+1,"HARM_OTHER"), (+1,"AGENT"), (-1,"SUDDEN"), (-1,"DEF")]),               # Lucent: deliberate harm/betrayal of another!
        ("4. Disgusted vs Angry (ED)", F_ed, y_ed == ed_i["disgusted"], y_ed == ed_i["angry"],
         [(+1,"CONTAM"), (-1,"THR")],                                                 # Consensus: pathogen vs threat
         [(+1,"CONTAM"), (-1,"AGENT"), (+1,"SUDDEN"), (+1,"BRK")]),                   # Lucent: shared repulsion split by -AGENT + SUDDEN!
        ("5. Disappointed (1-vs-31 ED)", F_ed, y_ed == ed_i["disappointed"], y_ed != ed_i["disappointed"],
         [(-1,"GOAL"), (+1,"PAST"), (-1,"AROUSAL")],                                  # Consensus: variant of sadness
         [(-1,"GOAL"), (+1,"RIVAL"), (-1,"FAIR"), (+1,"DEF"), (-1,"PAST")]),          # Lucent: thwarted entitlement / expectation!
        ("6. Faithful (1-vs-31 ED)", F_ed, y_ed == ed_i["faithful"], y_ed != ed_i["faithful"],
         [(+1,"KIN"), (+1,"CARE"), (+1,"TRUST")],                                     # Consensus: warm attachment
         [(+1,"AGENT"), (-1,"UNCERT"), (-1,"OPEN"), (-1,"SUDDEN"), (+1,"FAIR")]),     # Lucent: steadfast committed agency!
        ("7. Epistemic Curiosity+Conf (GE)", F_ge, (y_ge == ge_i["curiosity"]) | (y_ge == ge_i["confusion"]),
         ~((y_ge == ge_i["curiosity"]) | (y_ge == ge_i["confusion"])),
         [(+1,"SUDDEN"), (+1,"AROUSAL")],                                             # Consensus: surprise/arousal
         [(+1,"INFO_GAP"), (-1,"COH"), (-1,"THR")]),                                  # Lucent: world-model compression gap!
        ("8. Excited > Content (ED)", F_ed, y_ed == ed_i["excited"], y_ed == ed_i["content"],
         [(+1,"GOAL"), (+1,"SUDDEN")],                                                # Consensus: higher joy/surprise
         [(+1,"AROUSAL"), (+1,"OBS"), (-1,"PAST"), (+1,"UNCERT")]),                   # Lucent: high-energy kinetic + social + open!
    ]
    print(f"\n  [5B] HEAD-TO-HEAD SHOWDOWN: TEXTBOOK CONSENSUS vs LUCENT / ANTI-CONSENSUS (ZERO TRAINING!):")
    wins = 0; c_list = []; l_list = []
    for name, Fm, pm, nm, f_cons, f_luc in SHOWDOWNS:
        sc_c = sc_f(Fm, f_cons); sc_l = sc_f(Fm, f_luc)
        ac = auc(sc_c[pm], sc_c[nm]); al = auc(sc_l[pm], sc_l[nm])
        c_list.append(ac); l_list.append(al)
        w = "LUCENT WIN" if al > ac + 0.005 else ("TIE" if abs(al - ac) <= 0.005 else "CONSENSUS")
        if al > ac: wins += 1
        print(f"    {name:34s} | Consensus={ac:.3f}  vs  Lucent={al:.3f}  (delta={al-ac:+.3f})  [{w}]")
    print(f"    -> SCOREBOARD ({tag}): Lucent wins {wins}/{len(SHOWDOWNS)} | Mean AUC: Consensus={np.mean(c_list):.3f} vs Lucent={np.mean(l_list):.3f} (gain={np.mean(l_list)-np.mean(c_list):+.3f})")

    # ==========================================================================
    # PART 5C: "YOU'RE COMING BACK WITH ME" — ZERO PAST-TENSE NOSTALGIA SANCTUARY TEST!
    # ==========================================================================
    # Notice: NO `PAST` anchor used at all in `nost_no_past`! Pure smaller-world sanctuary circuit!
    nost_no_past = sc_f(F_yc, [(+1,"SMALL_WORLD"), (+1,"KIN"), (-1,"RIVAL"), (-1,"THR"), (-1,"CONTAM")])
    nost_past_only = F_yc[:, idx25["PAST"]]
    m_sw = y_yc == 0; m_gs = y_yc == 1; m_hp = y_yc == 2
    print(f"\n  [5C] 'YOU'RE COMING BACK WITH ME' TEST (Timeless Smaller-World vs Global-Scoreboard vs Harsh-80s/90s):")
    print(f"    PAST-only anchor (textbook era):  SmallWorld={nost_past_only[m_sw].mean():+.2f} | GlobalBoard={nost_past_only[m_gs].mean():+.2f} | Harsh80s90s={nost_past_only[m_hp].mean():+.2f}")
    print(f"    PAST-FREE Smaller-World circuit:  SmallWorld={nost_no_past[m_sw].mean():+.2f} | GlobalBoard={nost_no_past[m_gs].mean():+.2f} | Harsh80s90s={nost_no_past[m_hp].mean():+.2f}")
    print(f"    -> AUC (Timeless SmallWorld > GlobalScoreboard, ZERO PAST!): {auc(nost_no_past[m_sw], nost_no_past[m_gs]):.3f}")
    print(f"    -> AUC (Timeless SmallWorld > Harsh 80s/90s,   ZERO PAST!): {auc(nost_no_past[m_sw], nost_no_past[m_hp]):.3f}")
    # Also check: how well does this PAST-FREE Smaller-World circuit alone predict REAL human `nostalgic` stories (1-vs-31) WITHOUT USING `PAST`?!
    nost_ed_nopast = sc_f(F_ed, [(+1,"SMALL_WORLD"), (+1,"KIN"), (-1,"RIVAL"), (-1,"THR"), (-1,"CONTAM")])
    print(f"    -> ZERO-PAST Smaller-World circuit predicting REAL ED 'nostalgic' (1-vs-31, NO PAST anchor!): AUC = {auc(nost_ed_nopast[y_ed==ed_i['nostalgic']], nost_ed_nopast[y_ed!=ed_i['nostalgic']]):.3f}!")

    del mod, A_std, S_ed, R_ed, S_ge, R_ge, S_yc
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 5!")
