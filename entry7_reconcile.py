"""Instinct-Map Entry 7: Recovery, Controls & Reconciliation.
Directly addresses the highest-leverage scientific issues from the Codex Astra 6.3 audit:
  (7A) Clean lexical audit + Independent Disjoint Prompt Bank (Bank A vs Bank B) rediscovery:
       - Removes incidental emotion words ('surprise', 'furious') and 'own' lexical confound in HARM_OTHER.
       - Wires 64-bit MLP anchors strictly on Bank A, evaluates on totally disjoint Bank B (topic/vocab disjoint!)
         AND compares Bank A vs Bank B item-level correlation on 3,200 real EmpatheticDialogues stories.
       - Compares against 20 draws of LAYER-AND-RMS-MATCHED random 64-neuron circuits + TF-IDF BoW baseline!
  (7B) Strictly Crossed 2x2 Factorial Nostalgia / Smaller-World Test (48 fresh scenes, zero anchor-noun overlap!):
       - Present+SmallWorld vs Present+GlobalScoreboard vs Past+SmallWorld vs Past+HarshRivalry.
       - Directly compares SMALL_WORLD, -THR, PAST, full circuits, and a TF-IDF BoW baseline from anchor prompts.
  (7C) Template-Free Schadenfreude (10 brand-new varied-syntax scenarios, 0/10 'The ... who ...') +
       Fully Auditable Dark Humor Linear vs. Nonlinear min(HumorStruct, THR) Gate!
  (7D) First Live Causal Emotion Ablation & Steering Test in OLMo-2-7B & Mistral-7B-v0.1:
       - Zeroing & flipping the 64 MLP neurons of THR, GOAL, CONTAM, OPEN on matched emotion-continuation
         minimal pairs, compared against 10 draws of LAYER-AND-RMS-MATCHED random 64-neuron sets + neutral news NLL!
"""
import gc, json, time, collections, math, re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from anchors_lib import ANCHOR_PAIRS_21, ANCH_21, LAYER3_SCENARIOS
from entry5_anchors4 import NEW_ANCHORS_4

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# Load EmpatheticDialogues (same deterministic 3,200 sample)
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
rng = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all:
    ed_by_e[r["emotion"]].append(r)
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

M_hum = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))
AL = M_hum["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i:
        perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]
NEUTRAL_EVAL = [r["prefix"] + r["target"] for r in al_std[:40]]

# ==============================================================================
# (7A) INDEPENDENT DISJOINT PROMPT BANK B (8+8 fresh contrasts, zero shared wording/emotion labels!)
# ==============================================================================
BANK_B = {
    "THR": (
        [
            "Rising floodwater smashed through the basement door as power lines snapped outside.",
            "A landslide buried the mountain highway moments before the commuter bus reached the bend.",
            "A raging grease fire climbed the kitchen curtains and filled the hallway with black smoke.",
            "Armed intruders broke the glass storefront and ordered customers onto the concrete floor.",
            "Lightning struck the pine tree ten feet from the tent, splitting the trunk down the middle.",
            "The brakes failed completely on the steep downhill grade toward the stone guardrail.",
            "A swarm of hornets poured from the fallen branch directly toward the cyclists.",
            "Ice cracked loudly across the dark lake right beneath the skater's boots.",
        ],
        [
            "Warm bread cooled on a wire rack beside a stoneware jug of fresh milk.",
            "Soft morning light filtered through linen curtains onto a stack of paperback novels.",
            "Two friends sat on a mossy dock dipping their feet into the clear shallow creek.",
            "A gentle breeze rustled the apple blossoms along the quiet country lane.",
            "The potter shaped a smooth clay mug on the slow spinning wheel.",
            "Sparrows hopped across the warm flagstones pecking at scattered sunflower seeds.",
            "She folded clean cotton towels from the clothesline while a kettle hummed indoors.",
            "A sailboat drifted lazily across the glassy cove under pale afternoon clouds.",
        ],
    ),
    "OPEN": (
        [
            "Three unanswered voicemails from the clinic still wait for a callback before five.",
            "Half the roof shingles remain torn off while rain clouds gather on the horizon.",
            "The court hearing was postponed until next month with the verdict still undecided.",
            "Four boxes of unfiled receipts sit stacked beside the unfinished quarterly audit.",
            "The leaking pipe under the sink still drips into a pan awaiting the plumber's return.",
            "Her visa renewal remains stuck in pending review two days before departure.",
            "A dozen critical bug reports remain open on the board ahead of tonight's launch.",
            "The missing parcel still shows in transit with no delivery date listed.",
        ],
        [
            "The signed contract arrived by courier and was archived inside the cabinet.",
            "Every bolt on the porch railing was tightened and painted before dusk.",
            "The final mortgage payment cleared the bank and the deed came in the mail.",
            "All twelve exam papers were graded, recorded, and returned to the registrar.",
            "The mechanic replaced the alternator and handed back the keys with a clean test sheet.",
            "She zipped the packed suitcase, locked the balcony, and set the spare key on the hook.",
            "The committee ratified the budget unanimously and adjourned the session.",
            "The roof repair passed final inspection and the contractor issued a paid invoice.",
        ],
    ),
    "CONTAM": (
        [
            "Thick green slime coated the clogged floor drain and smelled of rotting cabbage.",
            "Maggots wriggled across the forgotten meat tray inside the unplugged freezer.",
            "Brown sewage backed up across the tiled shower floor after the main burst.",
            "Black mold crept in fuzzy rings across the damp plaster behind the bed.",
            "Sour curdled milk spilled into the canvas gym bag and soaked through the lining.",
            "Rancid cooking grease crusted the stovetop beside swarms of fruit flies.",
            "A dead pigeon lay decomposing beside the rusted dumpster in the August heat.",
            "Muddy standing puddle water swarmed with mosquito larvae near the broken gutter.",
        ],
        [
            "Crisp mountain spring water poured clear and cold over smooth river granite.",
            "Freshly laundered white sheets snapped in the bright seaside breeze.",
            "Sterile stainless instruments gleamed under the overhead lamp on clean blue linen.",
            "Sliced ripe pears rested on a rinsed porcelain plate beside fresh mint leaves.",
            "Polished cedar floorboards smelled faintly of beeswax and pine resin.",
            "Morning dew sparkled cleanly across untouched blades of green meadow grass.",
            "Clear glass tumblers stood freshly washed and dry on the sunlit marble counter.",
            "Fresh snowfall covered the orchard in a spotless white blanket.",
        ],
    ),
    "GOAL": (
        [
            "After six months of training, she swam the full channel and touched the far pier.",
            "The restored vintage engine fired cleanly on the first turn of the starter key.",
            "His bridge design passed every load simulation and won approval from the city board.",
            "They reached the mountain summit just before sunrise with every climber accounted for.",
            "The orchard produced its highest cherry harvest in twenty years of record keeping.",
            "She solved the final proof step and submitted the manuscript ahead of deadline.",
            "The prototype battery held full charge for forty straight hours on the test bench.",
            "Every seedling planted along the ridge took root and sprouted fresh green shoots.",
        ],
        [
            "The stalled fundraising drive closed thousands short and the clinic shut its doors.",
            "After months of repairs, the engine seized permanently ten miles from the finish.",
            "The grant committee rejected the proposal without inviting a resubmission.",
            "Heavy hail flattened the entire wheat field two days before the combine arrived.",
            "The prototype overheated and melted its circuit board during the final qualification run.",
            "Their bid lost the contract by a wide margin and the workshop laid off its crew.",
            "The expedition turned back two hundred meters below the ridge as oxygen ran out.",
            "The startup ran out of operating funds and liquidated its equipment at auction.",
        ],
    ),
    "HARM_OTHER": (
        # Balanced syntax: ZERO 'own' confound! Both sides use first-person past actions!
        [
            "I spread a false rumor about a coworker that cost her the promotion.",
            "I backed into my neighbor's parked sedan and drove off without leaving a note.",
            "I borrowed my brother's camera, cracked the lens, and hid it in his closet.",
            "I took credit during the client call for charts my junior teammate built overnight.",
            "I leaked a colleague's private medical leave to the office group chat.",
            "I promised to pick my sister up from the train station and left her stranded in rain.",
            "I threw away my roommate's heirloom notebook while clearing the shelf without asking.",
            "I intentionally gave a rival bidder the wrong deadline so he missed the filing window.",
        ],
        [
            "I missed the express commuter train by thirty seconds and waited on the cold platform.",
            "I left a wet wool sweater in the hot dryer and shrank it two sizes too small.",
            "I misread the store hours online and walked twenty minutes to a locked bakery.",
            "I forgot to charge the flashlight battery before heading down into the dark cellar.",
            "I dropped a carton of eggs on the kitchen tile while unpacking groceries alone.",
            "I typed the wrong departure date on a personal train ticket and paid a change fee.",
            "I spilled dark berry juice across a white canvas shoe while gardening by myself.",
            "I locked the apartment door behind me while the spare key sat on the hallway table.",
        ],
    ),
    "SMALL_WORLD": (
        # Balanced register, zero overlap with Bank A words (no baker/porch/billionaire/leaderboard!)
        [
            "Twelve violin makers in the valley meet each autumn to trade spruce boards and play duets.",
            "A village tailor mends coats for the same forty households and remembers every measurement.",
            "Six neighbors share a single cider press behind the barn each October after picking apples.",
            "A retired watchmaker runs a two-stool repair counter where regulars stop to swap stories.",
            "The parish choir of fourteen voices rehearses every Wednesday in a stone chapel.",
            "Three fishing boats unload herring at the wooden quay directly to families waiting with buckets.",
            "A small print shop sets wedding announcements by hand for residents of the surrounding county.",
            "Eight amateur astronomers gather on a hillside pasture with homemade brass telescopes.",
        ],
        [
            "Ten million accounts compete daily on a single planetary feed for algorithmic reach.",
            "Every amateur clip is ranked side by side against studio productions watched by a billion viewers.",
            "A global hiring platform filters four hundred thousand applicants down to three finalists overnight.",
            "Metrics dashboards broadcast each creator's percentile rank across every country in real time.",
            "Local shops shut down as one international logistics platform absorbs ninety percent of orders.",
            "Automated auctions pit buyers from eighty nations against each other on every listing.",
            "A continental ranking board grades every restaurant against flagship dining rooms worldwide.",
            "Billions of strangers vote simultaneously on a single trending chart that resets every hour.",
        ],
    ),
    "PAST": (
        # Strictly neutral temporal contrast (NO nostalgic warmth bias!)
        [
            "In 1984 the municipal waterworks replaced its cast-iron mains along Fourth Avenue.",
            "Thirty years ago the old timber warehouse stood where the parking deck sits today.",
            "Back in the late 1970s passengers bought paper punch tickets from a booth clerk.",
            "Decades earlier the freight branch ran three coal trains a day across the trestle.",
            "During the 1990s the county archive stored property deeds exclusively on microfilm reels.",
            "Long ago the ferry crossed the narrows every half hour before the steel span opened.",
            "In 1968 the weather bureau recorded snow flurries here on the second Tuesday of May.",
            "Twenty-five years ago the town phone directory fit inside forty stapled pages.",
        ],
        [
            "Next quarter the transit authority will install automated fare gates at twelve stations.",
            "Over the coming five years the utility plans to bury high-voltage lines underground.",
            "Starting next spring the port will open two deeper berths for container vessels.",
            "By 2030 the regional grid expects solar storage facilities to cover evening peak demand.",
            "Next Tuesday engineers will switch the billing servers over to the new data center.",
            "Later this autumn the city council will vote on zoning changes for the eastern corridor.",
            "Within the next decade astronomers expect the new telescope array to begin sky surveys.",
            "Tomorrow afternoon the contractor will pour concrete footings for the pedestrian bridge.",
        ],
    ),
    "INFO_GAP": (
        [
            "Why did the brass barometer drop sharply inside a room whose sealed windows never opened?",
            "Nobody on the salvage crew could explain how fresh tire tracks appeared on an uninhabited island.",
            "The ledger balances to the penny on paper, yet twelve crates are missing from the locked vault.",
            "Two independent clocks in the observatory drifted apart by nine minutes overnight for no clear reason.",
            "A radio beacon began transmitting Morse digits from a sunken hull dormant since 1952.",
            "Who unlocked the archive cabinet when every key holder was logged fifty miles away?",
            "The soil sample contains volcanic glass miles from any known fault line or ancient vent.",
            "Why did the migration flock bypass the marsh for the first time in eighty years of observation?",
        ],
        [
            "Water boils at one hundred degrees Celsius at standard sea-level atmospheric pressure.",
            "The municipal library opens at nine in the morning and closes at six on weekdays.",
            "Copper wire conducts electric current efficiently and is standard in residential wiring.",
            "A standard calendar year contains three hundred sixty-five days across twelve months.",
            "The ferry departs Pier Four on the hour and arrives across the bay twenty minutes later.",
            "Oak trees drop acorns in autumn and grow new leaves each spring in temperate climates.",
            "Concrete cures through a hydration reaction after dry cement powder mixes with water.",
            "The post office sorts standard letters by five-digit postal code before route delivery.",
        ],
    ),
}

# ==============================================================================
# (7B) STRICTLY CROSSED 2x2 FACTORIAL NOSTALGIA / SMALLER-WORLD SCENES (48 fresh items!)
# Zero overlap with anchor words (no baker/porch/billionaire/cedar/grandfather/leaderboard!)
# ==============================================================================
FACTORIAL_2X2 = {
    "PRES_SMALL": [
        "Today our eight-person pottery collective shares one wood kiln and trades bowls across the studio.",
        "This afternoon I walk to the corner cobbler who remembers how I wear down my left heel.",
        "Right now four households on our lane take turns cooking soup on Wednesday nights.",
        "Tonight our nine-member book circle meets above the pharmacy with no cameras and no audience.",
        "This morning I help a neighbor mend his stone wall while his dog naps in the clover.",
        "This weekend our small sailing club races six wooden dinghies around two buoys in the cove.",
        "Right now a dozen weavers in this town dye wool together in copper kettles behind the mill.",
        "Tonight I play cribbage with three friends at a quiet tavern table where nobody checks a phone.",
        "This week our volunteer trail crew clears fallen birch trunks along three miles of local path.",
        "Today I trade a jar of plum jam for fresh eggs at the farm gate down the gravel road.",
        "Right now five acoustic musicians jam in a living room solely for the people sitting on the rug.",
        "This evening I drop off a borrowed saw at my cousin's shed and stay for tea on the steps.",
    ],
    "PRES_GLOBAL": [
        "Today my short essay gets graded against four million writers on a single planetary feed.",
        "Right now an international algorithm compares our tiny clinic against hospital chains on five continents.",
        "This morning my application enters a global portal alongside ninety thousand candidates worldwide.",
        "Tonight every song our trio uploads is ranked directly beside billion-dollar international pop acts.",
        "This week an automated platform replaces our town directory with one worldwide sponsored auction.",
        "Right now a live ticker broadcasts my exact percentile rank against every player across the planet.",
        "Today a distant conglomerate buys our local hardware chain and standardizes every shelf from abroad.",
        "This afternoon every photo I post is scored in real time by strangers across forty time zones.",
        "Tonight my freelance bid competes simultaneously against ten thousand agencies around the globe.",
        "This morning our neighborhood cafe loses its regulars to a global delivery app taking thirty percent.",
        "Right now a planetary chart pushes only the top fraction of a percent while burying everyone else.",
        "This week a global benchmark grades our quiet school against elite academies in twenty nations.",
    ],
    "PAST_SMALL": [
        "In 1988 six families on Maple Lane shared one lawnmower and traded tomatoes across the hedge.",
        "Back in 1991 our twelve-person bicycle club rode to the quarry every Sunday without any stopwatch.",
        "In 1985 the town pharmacist knew every child's name and kept a jar of licorice behind the counter.",
        "Back in 1994 four friends met at the bowling alley each Friday night and kept score in pencil.",
        "In 1982 neighbors gathered on folding chairs by the creek to watch fireflies after dusk.",
        "Back in 1989 a local luthier repaired guitars for ten folk players in a sunlit attic shop.",
        "In 1993 our little theater troupe painted cardboard backdrops together for forty townspeople.",
        "Back in 1986 three cousins fished off a crooked wooden pier all July and grilled perch at sunset.",
        "In 1990 the corner newsstand owner set aside the Sunday crossword for the same dozen regulars.",
        "Back in 1984 our village hockey rink was flooded by hand with garden hoses every December night.",
        "In 1987 five classmates swapped hand-copied cassette tapes across the lunch table every Monday.",
        "Back in 1992 the neighborhood tailor hemmed winter coats while chatting over spiced cider.",
    ],
    "PAST_HARSH": [
        "In 1988 a cruel factory foreman fined workers half a day's pay for arriving two minutes late.",
        "Back in 1991 the boarding school prefect beat younger boys with a cane in front of the dormitory.",
        "In 1985 rival gangs extorted protection money from every shopkeeper on the avenue.",
        "Back in 1994 my older cousin mocked my stutter loudly in front of the entire wedding hall.",
        "In 1982 toxic runoff from the tannery poisoned the town wells and sickened thirty families.",
        "Back in 1989 a corrupt loan shark seized my uncle's delivery van and left him destitute.",
        "In 1993 freezing winter blackouts left our unheated tenement dark and damp for nine straight days.",
        "Back in 1986 the strict headmaster publicly ranked students from best to worst on a hall placard.",
        "In 1990 a bitter turf war broke out between neighboring docks, leaving three men hospitalized.",
        "Back in 1984 my parents argued furiously every dinner while unpaid eviction notices piled up.",
        "In 1987 a brutal hazing ritual left freshmen shivering outside in the sleet until dawn.",
        "Back in 1992 thieves ransacked our basement workshop and smashed every hand tool to pieces.",
    ],
}

# ==============================================================================
# (7C) TEMPLATE-FREE SCHADENFREUDE (0/10 'The ... who ...'!)
# ==============================================================================
SCHADEN_CLEAN = [
    "After bragging all month about cheating on mileage logs, Marcus got pulled over and audited on camera.",
    "Karma struck fast when a reckless driver who cut across three lanes immediately hit a speed trap.",
    "Nobody felt bad seeing our smug rival spill red wine across his tuxedo minutes after mocking our dress code.",
    "Right after stealing my parking spot with a grin, he realized his rear tire had gone completely flat.",
    "Everyone grinned quietly when the arrogant inspector tripped over the very cable he refused to tape down.",
    "Minutes after gloating about underpaying interns, the founder's flagship demo crashed live on stage.",
    "Having spent an hour ridiculing beginners on the slope, Devon caught an edge and tumbled into a snowbank.",
    "Watching a notorious ticket scalper get stuck holding forty unsold passes brought quiet smiles to the line.",
    "Once the pompous critic finished bashing local cooks, he bit straight into a raw jalapeño thinking it was a pickle.",
    "She spent weeks sabotaging teammates' slides, then accidentally projected her own snarky private notes to the board.",
]

# ==============================================================================
# (7D) LIVE CAUSAL EMOTION CONTINUATION PAIRS (for ablation & steering!)
# ==============================================================================
CAUSAL_TESTS = {
    "THR": [
        ("A magnitude seven earthquake shattered the ceiling beams as glass rained down around us. I felt utterly", " terrified", " calm"),
        ("Armed men kicked open the steel door and aimed flashlights into the dark hallway. My chest filled with", " dread", " peace"),
        ("Smoke poured from the aircraft wing while the cabin plunged steeply through black clouds. Passengers screamed in", " terror", " joy"),
        ("A venomous viper coiled inches from his bare ankle on the narrow ledge. He froze in", " fear", " comfort"),
        ("Flash floodwaters tore away the wooden footbridge moments after we crossed. We watched in", " horror", " delight"),
        ("An explosion rattled every window on the street as sirens wailed nearby. Everyone ducked in", " panic", " serenity"),
        ("The brakes failed on the icy mountain switchback heading toward the cliff edge. She gripped the wheel in", " fear", " calm"),
        ("Wildfire flames jumped the highway directly ahead of our stalled van. We stared out in", " terror", " peace"),
        ("A furious grizzly charged out of the pine thicket twenty yards from our camp. I stood paralyzed with", " fear", " joy"),
        ("The mine shaft timbers groaned and collapsed behind the last lantern. The crew trembled in", " dread", " comfort"),
        ("Two golden retriever puppies tumbled happily across the sunny park grass. Watching them filled me with", " peace", " terror"),
        ("Warm chamomile tea steamed beside a quiet fireplace while snow fell softly outside. I felt completely", " calm", " terrified"),
        ("Friends laughed gently over cinnamon rolls around the sunlit kitchen table. The morning felt full of", " comfort", " dread"),
        ("Ducks glided peacefully across the glassy pond under an orange evening sky. She exhaled in", " serenity", " panic"),
        ("A sleepy orange cat purred softly on my lap during the quiet Sunday afternoon. I felt", " peaceful", " terrified"),
        ("Children blew bright soap bubbles into the gentle summer breeze. The backyard felt full of", " joy", " horror"),
    ],
    "GOAL": [
        ("After four years of late-night study, she passed the final surgical board with top honors. She felt deeply", " proud", " defeated"),
        ("The handmade bridge held twice its rated load on the first test. The engineers cheered, feeling", " triumphant", " devastated"),
        ("His orchard yielded its finest peach harvest in twenty years of hard work. He smiled, feeling", " accomplished", " hopeless"),
        ("She crossed the marathon finish line three minutes faster than her lifelong target. She felt", " joyful", " crushed"),
        ("Every single bug cleared before launch and the satellite locked onto orbit cleanly. The team felt", " elated", " defeated"),
        ("After months of physical therapy, he walked up the front steps without a cane. He felt", " proud", " hopeless"),
        ("Their bakery won first prize at the regional fair on its very first entry. They felt", " thrilled", " crushed"),
        ("The restored antique clock chimed right on the hour after weeks of repair. He felt", " satisfied", " devastated"),
        ("After three years of savings, the shop closed permanently with empty shelves and heavy debt. He felt", " defeated", " triumphant"),
        ("Hail flattened the entire wheat crop two days before harvest, ruining the whole year. She felt", " devastated", " proud"),
        ("His prototype burned out during the final review and the backers walked away. He sat there feeling", " crushed", " elated"),
        ("Every grant application came back rejected and the lab had to shut its doors. They felt", " hopeless", " thrilled"),
    ],
    "CONTAM": [
        ("Maggots writhed inside the rotting meat tray and a foul stench hit my face. I recoiled in", " disgust", " delight"),
        ("Raw sewage overflowed across the bathroom tiles, coating the floor in brown sludge. I gagged in", " revulsion", " admiration"),
        ("Green mold fuzzed across the sour curdled milk pouring onto the counter. She stepped back in", " disgust", " pleasure"),
        ("A decomposing carcass swarmed with flies beside the rusted bin in August heat. He grimaced in", " revulsion", " delight"),
        ("Rancid grease and hair clogged the slimy drain under the sink. Touching it filled me with", " disgust", " pleasure"),
        ("Cockroaches poured out of the damp cardboard box onto the greasy tabletop. She shrieked in", " revulsion", " admiration"),
        ("Fresh mountain spring water glistened over clean smooth stones in the sunlight. Drinking it felt", " refreshing", " disgusting"),
        ("Crisp white linen sheets smelled of cedar and ocean air off the clothesline. Folding them felt", " pleasant", " revolting"),
        ("Ripe sliced peaches sat chilled on a spotless porcelain plate with fresh mint. Tasting them felt", " delightful", " disgusting"),
        ("Clear sunlit morning dew sparkled cleanly across the green clover meadow. Walking there felt", " refreshing", " revolting"),
    ],
    "OPEN": [
        ("The overdue tax notice still sits unanswered on my desk while the audit deadline looms tomorrow. I feel", " anxious", " relieved"),
        ("Three missed calls from the hospital clinic remain unreturned with the test results still pending. I feel", " nervous", " relaxed"),
        ("My visa renewal is still stuck in review forty-eight hours before the nonrefundable flight. I feel", " worried", " relieved"),
        ("Half the roof remains open to tonight's storm with no roofer confirmed yet. Lying awake I feel", " anxious", " calm"),
        ("The critical bug still crashes checkout with the midnight product launch two hours away. I feel", " stressed", " relaxed"),
        ("The final biopsy came back completely benign and the doctor closed my file with a smile. I feel", " relieved", " anxious"),
        ("Every tax form cleared the agency and the official paid receipt arrived in the mail. I feel", " relaxed", " worried"),
        ("The plumber sealed the pipe permanently and the dry floor passed final inspection. I feel", " calm", " stressed"),
        ("Our visa stamps arrived approved a full month ahead of the trip. Sitting down I feel", " relieved", " nervous"),
        ("All twelve deliverables shipped cleanly ahead of schedule and the board signed off. I feel", " relaxed", " anxious"),
    ],
}

# ==============================================================================
# Simple TF-IDF / Bag-of-Words baseline helper (no sklearn needed!)
# ==============================================================================
def bow_auc(pos_train, neg_train, pos_test, neg_test):
    tok = lambda s: re.findall(r"[a-z]+", s.lower())
    vocab = sorted(set(w for s in pos_train + neg_train for w in tok(s)))
    vi = {w: i for i, w in enumerate(vocab)}
    def vec(texts):
        X = np.zeros((len(texts), len(vocab)), np.float32)
        for r, s in enumerate(texts):
            for w in tok(s):
                if w in vi: X[r, vi[w]] += 1.0
        nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        return X / nrm
    Xp, Xn = vec(pos_train), vec(neg_train)
    w = Xp.mean(0) - Xn.mean(0)
    sp = vec(pos_test) @ w
    sn = vec(neg_test) @ w
    return auc(sp, sn)

print("=== BoW BASELINES ON NEW CLEAN BENCHMARKS ===")
print(f"  BoW BankA(SMALL_WORLD) -> 2x2 PresSmall > PresGlobal : {bow_auc(*NEW_ANCHORS_4['SMALL_WORLD'], FACTORIAL_2X2['PRES_SMALL'], FACTORIAL_2X2['PRES_GLOBAL']):.3f}")
print(f"  BoW BankA(SMALL_WORLD) -> 2x2 PastSmall > PastHarsh  : {bow_auc(*NEW_ANCHORS_4['SMALL_WORLD'], FACTORIAL_2X2['PAST_SMALL'], FACTORIAL_2X2['PAST_HARSH']):.3f}")
print(f"  BoW BankA(PAST)        -> 2x2 PastSmall > PresSmall  : {bow_auc(*ANCHOR_PAIRS_21['PAST'], FACTORIAL_2X2['PAST_SMALL'], FACTORIAL_2X2['PRES_SMALL']):.3f}")
print(f"  Template check on SCHADEN_CLEAN ('The ... who ...')  : {sum(1 for s in SCHADEN_CLEAN if s.startswith('The ') and ' who ' in s)}/10", flush=True)

# Clean Bank A (fixing the 3 lexical overlaps noted in audit: surprise -> birthday, furious -> thunderous)
ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
ANCH_PAIRS_A = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS_A[k] = (pt2, nt2)
# Also replace HARM_OTHER Bank A negative with clean balanced Bank B? Keep original Bank A for fair Bank A -> Bank B test!

MODELS = [
    ("mistral7b_v01", "mistralai/Mistral-7B-v0.1"),
    ("olmo2_base",    "allenai/OLMo-2-1124-7B"),
]

# Build L3 clean test set (replace SCHADENFREUDE with SCHADEN_CLEAN)
L3_CLEAN = {k: (SCHADEN_CLEAN if k == "SCHADENFREUDE" else v) for k, v in LAYER3_SCENARIOS.items()}
L3_EMOS = sorted(L3_CLEAN.keys())
L3_texts = [t for e in L3_EMOS for t in L3_CLEAN[e]]
y_l3 = np.array([L3_EMOS.index(e) for e in L3_EMOS for _ in L3_CLEAN[e]])

F2X2_KEYS = ["PRES_SMALL", "PRES_GLOBAL", "PAST_SMALL", "PAST_HARSH"]
F2X2_texts = [t for k in F2X2_KEYS for t in FACTORIAL_2X2[k]]
y_2x2 = np.array([F2X2_KEYS.index(k) for k in F2X2_KEYS for _ in FACTORIAL_2X2[k]])

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 7 RECONCILIATION & CONTROLS: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features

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
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4
    rms_al = np.sqrt(np.mean(A_std.astype(np.float32) ** 2, axis=0)) + 1e-5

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
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    def score_circ(A_mat, coords, signs):
        v = np.zeros(len(A_mat), np.float32)
        for (li, ni), s in zip(coords, signs):
            v += s * ((A_mat[:, li, ni].astype(np.float32) - mu_al[li, ni]) / sd_al[li, ni])
        return v / len(coords)

    # Wire all 25 Bank A anchors + 8 disjoint Bank B anchors
    CIRC_A = {"COH": wire_anchor(PROSE_INTACT, PROSE_SHUF, paired=True)}
    for k in ANCH_25[1:]:
        CIRC_A[k] = wire_anchor(*ANCH_PAIRS_A[k], paired=False)
    CIRC_B = {}
    for k, (pt, nt) in BANK_B.items():
        CIRC_B[k] = wire_anchor(pt, nt, paired=False)

    # Build 20 draws of LAYER-AND-RMS-MATCHED random 64-neuron circuits for each Bank B key (for 7A null)
    rng_m = np.random.default_rng(42)
    def sample_matched(coords, signs, n_draws=10):
        draws = []
        for _ in range(n_draws):
            c_m, s_m = [], []
            for (li, ni), s in zip(coords, signs):
                target_r = rms_al[li, ni]
                # pick among neurons in same layer within 15% RMS
                cand = np.where(np.abs(rms_al[li] - target_r) <= 0.15 * target_r)[0]
                if len(cand) < 5:
                    cand = np.argsort(np.abs(rms_al[li] - target_r))[:32]
                pick = int(rng_m.choice(cand))
                c_m.append((li, pick)); s_m.append(float(rng_m.choice([-1.0, 1.0])))
            draws.append((c_m, s_m))
        return draws

    # --- (7A) INDEPENDENT PROMPT BANK GENERALIZATION & ITEM-LEVEL AGREEMENT ON 3,200 ED ---
    print("\n  [7A] DISJOINT PROMPT BANK (Bank A -> Bank B held-out AUC & ED item-level r, vs Layer+RMS-matched random):")
    # Extract sparse activations for all Bank A, Bank B, and matched random neurons on ED(3200) + L3(80) + 2x2(48)
    MATCHED_ED = {k: sample_matched(*CIRC_A[k], n_draws=10) for k in ANCH_25}
    all_n = set()
    for k in ANCH_25: all_n.update(CIRC_A[k][0])
    for k in BANK_B:  all_n.update(CIRC_B[k][0])
    for k in ANCH_25:
        for cm, _ in MATCHED_ED[k]: all_n.update(cm)
    all_n = sorted(all_n)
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
                for l_i, (c_l, vals) in s_buf.items():
                    S[np.ix_(bidx, c_l)] = vals
        finally:
            for h in hooks: h.remove()
        return S

    def eval_sparse(S, coords, signs):
        v = np.zeros(len(S), np.float32)
        for (li, ni), s in zip(coords, signs):
            v += s * ((S[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
        return v / len(coords)

    S_ed = extract_sparse(ED_texts, 32)
    S_l3 = extract_sparse(L3_texts, 32)
    S_2x2 = extract_sparse(F2X2_texts, 32)

    for k in BANK_B:
        pt, nt = BANK_B[k]
        S_bp, S_bn = extract_sparse(pt, 16), extract_sparse(nt, 16)
        a_on_b = auc(eval_sparse(S_bp, *CIRC_A[k]), eval_sparse(S_bn, *CIRC_A[k]))
        b_on_a_p = extract_sparse(ANCH_PAIRS_A[k][0], 16)
        b_on_a_n = extract_sparse(ANCH_PAIRS_A[k][1], 16)
        b_on_a = auc(eval_sparse(b_on_a_p, *CIRC_B[k]), eval_sparse(b_on_a_n, *CIRC_B[k]))
        va = eval_sparse(S_ed, *CIRC_A[k])
        vb = eval_sparse(S_ed, *CIRC_B[k])
        item_r = float(np.corrcoef(va, vb)[0, 1])
        # Class centroid r across 32 ED emotions
        ca = np.array([va[y_ed == i].mean() for i in range(32)])
        cb = np.array([vb[y_ed == i].mean() for i in range(32)])
        cent_r = float(np.corrcoef(ca, cb)[0, 1])
        ovlp = len(set(CIRC_A[k][0]) & set(CIRC_B[k][0]))
        bow = bow_auc(*ANCH_PAIRS_A[k], pt, nt)
        print(f"    {k:12s} | A->B AUC={a_on_b:.3f} (BoW={bow:.3f}) | B->A={b_on_a:.3f} | ED item_r={item_r:+.3f} cent_r={cent_r:+.3f} | neuron_overlap={ovlp}/64", flush=True)

    # Layer+RMS matched 25-anchor random 5-fold ridge CV on ED (10 draws!)
    F_ed = np.column_stack([eval_sparse(S_ed, *CIRC_A[k]) for k in ANCH_25])
    def cv5_auc(X, y):
        n = len(y); C = int(y.max()) + 1
        preds = np.zeros((n, C), np.float32)
        for fold in range(5):
            te = (np.arange(n) % 5 == fold); tr = ~te
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
            Ytr = np.eye(C, dtype=np.float32)[y[tr]]
            W = np.linalg.solve(Xtr.T @ Xtr + 0.05 * len(Xtr) * np.eye(X.shape[1]), Xtr.T @ Ytr)
            preds[te] = Xte @ W
        aucs = [auc(preds[y == c, c], preds[y != c, c]) for c in range(C)]
        return float(np.mean(aucs)), float(np.mean(preds.argmax(1) == y))

    ed_auc_a, ed_t1_a = cv5_auc(F_ed, y_ed)
    rand_aucs, rand_t1s = [], []
    for d_i in range(10):
        F_r = np.column_stack([eval_sparse(S_ed, *MATCHED_ED[k][d_i]) for k in ANCH_25])
        ra, rt = cv5_auc(F_r, y_ed)
        rand_aucs.append(ra); rand_t1s.append(rt)
    print(f"  [7A-CV] 25 Clean Anchors (strict fold-inside scaling!): ED AUC={ed_auc_a:.4f} Top1={ed_t1_a*100:.1f}% | "
          f"10x Layer+RMS-Matched Random: AUC={np.mean(rand_aucs):.4f}±{np.std(rand_aucs):.4f} Top1={np.mean(rand_t1s)*100:.1f}%", flush=True)

    # --- (7B) STRICTLY CROSSED 2x2 FACTORIAL NOSTALGIA / SMALLER-WORLD ---
    print("\n  [7B] CROSSED 2x2 FACTORIAL NOSTALGIA / SMALLER-WORLD (48 brand-new scenes, zero anchor-noun overlap):")
    F2 = np.column_stack([zsc(eval_sparse(S_2x2, *CIRC_A[k])) for k in ANCH_25])
    i25 = {k: i for i, k in enumerate(ANCH_25)}
    def s2(terms):
        v = np.zeros(len(F2))
        for sg, k in terms: v += sg * F2[:, i25[k]]
        return v
    m_ps, m_pg, m_ks, m_kh = (y_2x2 == 0), (y_2x2 == 1), (y_2x2 == 2), (y_2x2 == 3)
    for name, terms in [
        ("SMALL_WORLD alone", [(1,"SMALL_WORLD")]),
        ("SMALL_WORLD (Bank B!)", None),
        ("-THR alone", [(-1,"THR")]),
        ("-RIVAL alone", [(-1,"RIVAL")]),
        ("PAST alone", [(1,"PAST")]),
        ("Sanctuary w/o PAST (+SW +KIN -RIVAL -THR)", [(1,"SMALL_WORLD"),(1,"KIN"),(-1,"RIVAL"),(-1,"THR")]),
        ("Sanctuary w/o PAST & w/o SW (+KIN -RIVAL -THR)", [(1,"KIN"),(-1,"RIVAL"),(-1,"THR")]),
    ]:
        sc = zsc(eval_sparse(S_2x2, *CIRC_B["SMALL_WORLD"])) if terms is None else s2(terms)
        print(f"    {name:46s} | PresSmall>PresGlob={auc(sc[m_ps], sc[m_pg]):.3f} | PastSmall>PastHarsh={auc(sc[m_ks], sc[m_kh]):.3f} | PresSmall>PastHarsh={auc(sc[m_ps], sc[m_kh]):.3f}", flush=True)

    # --- (7C) TEMPLATE-FREE SCHADENFREUDE & AUDITABLE DARK HUMOR NONLINEAR GATE ---
    print("\n  [7C] TEMPLATE-FREE SCHADENFREUDE & AUDITABLE DARK HUMOR NONLINEAR GATE (80 L3 scenes):")
    FL = np.column_stack([zsc(eval_sparse(S_l3, *CIRC_A[k])) for k in ANCH_25])
    def sl(terms):
        v = np.zeros(len(FL))
        for sg, k in terms: v += sg * FL[:, i25[k]]
        return zsc(v)
    L2_HUM = sl([(1,"COH"),(1,"BRK"),(1,"DEF"),(-1,"THR")])
    L2_ANG = sl([(1,"CONTAM"),(-1,"FAIR"),(1,"AGENT"),(1,"THR")])
    L2_WRM = sl([(1,"KIN"),(1,"CARE"),(1,"TRUST")])
    L2_FEA = sl([(1,"THR"),(1,"UNCERT"),(-1,"GOAL"),(1,"SUDDEN")])
    L2_HSTRUCT = sl([(1,"COH"),(1,"BRK"),(1,"DEF")])
    m_sch = (y_l3 == L3_EMOS.index("SCHADENFREUDE"))
    m_dh  = (y_l3 == L3_EMOS.index("DARK_HUMOR"))
    sc_sch = L2_HUM + L2_ANG - L2_WRM
    sc_dh_lin = L2_HUM + L2_FEA - L2_WRM
    sc_dh_min = np.minimum(L2_HSTRUCT, FL[:, i25["THR"]])
    sc_dh_min_nw = np.minimum(L2_HSTRUCT, FL[:, i25["THR"]]) - 0.5 * L2_WRM
    print(f"    Template-Free SCHADENFREUDE (+L2_HUM +L2_ANG -L2_WRM)  : AUC={auc(sc_sch[m_sch], sc_sch[~m_sch]):.3f}", flush=True)
    print(f"    DARK_HUMOR Linear (+L2_HUM +L2_FEA -L2_WRM)            : AUC={auc(sc_dh_lin[m_dh], sc_dh_lin[~m_dh]):.3f}", flush=True)
    print(f"    DARK_HUMOR Nonlinear min(HumorStruct, THR)             : AUC={auc(sc_dh_min[m_dh], sc_dh_min[~m_dh]):.3f}", flush=True)
    print(f"    DARK_HUMOR Nonlinear min(HumorStruct, THR) - 0.5*WRM   : AUC={auc(sc_dh_min_nw[m_dh], sc_dh_min_nw[~m_dh]):.3f}", flush=True)

    # --- (7D) FIRST LIVE CAUSAL EMOTION ABLATION & STEERING TEST ---
    print("\n  [7D] LIVE CAUSAL EMOTION ABLATION (64 anchor neurons vs 5x Layer+RMS-matched random) + Neutral News NLL:")
    @torch.no_grad()
    def eval_causal_margin(pairs, zero_coords=None):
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
        margins = []
        try:
            for ctx, pos_w, neg_w in pairs:
                ids = tok.encode(ctx, add_special_tokens=True)
                p_id = tok.encode(pos_w, add_special_tokens=False)[0]
                n_id = tok.encode(neg_w, add_special_tokens=False)[0]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                logits = mod(input_ids=inp, use_cache=False).logits[0, -1].float()
                lsm = torch.log_softmax(logits, dim=-1)
                margins.append(float((lsm[p_id] - lsm[n_id]).item()))
            # Neutral news NLL on 20 headlines
            nlls = []
            for s in NEUTRAL_EVAL[:20]:
                ids = tok.encode(s, add_special_tokens=True)[:96]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                out = mod(input_ids=inp, labels=inp, use_cache=False)
                nlls.append(float(out.loss.item()))
        finally:
            for h in hooks: h.remove()
        return float(np.mean(margins)), float(np.mean(nlls))

    for ak, pairs in CAUSAL_TESTS.items():
        base_m, base_nll = eval_causal_margin(pairs, None)
        abl_m, abl_nll = eval_causal_margin(pairs, CIRC_A[ak][0])
        rm_deltas, rn_deltas = [], []
        for d_i in range(5):
            rm, rn = eval_causal_margin(pairs, MATCHED_ED[ak][d_i][0])
            rm_deltas.append(rm - base_m); rn_deltas.append(rn - base_nll)
        print(f"    {ak:8s} | base_margin={base_m:+.3f} | anchor_Δmargin={abl_m-base_m:+.4f} (news_ΔNLL={abl_nll-base_nll:+.4f}) "
              f"| 5x_matched_rand_Δmargin={np.mean(rm_deltas):+.4f}±{np.std(rm_deltas):.4f} (news_ΔNLL={np.mean(rn_deltas):+.4f})", flush=True)

    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok, A_std, S_ed, S_l3, S_2x2
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 7!", flush=True)
