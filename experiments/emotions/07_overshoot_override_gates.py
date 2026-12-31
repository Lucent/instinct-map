import os
"""Instinct-Map Entry 16: Overshoot Blockade, Crying Override, Gradual-Ramp Regulation,
Multiplicative (x) Slop Gate, and Imagined-Audience / Vanity-Cringe / Worthiness-Spite
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base (ZERO Emotion Labels!)

Tests five additional original hypotheses from Lucent's Bluesky threads:
  (16A) IMAGINATION OVERSHOOT BLOCKADE (Threads #1, #7):
        Same baseline person imagining:
          - EARNED_NEXT_STEP (just hit 7 -> picturing 8): genuine motivating preview!
          - ABSURD_OVERSHOOT (at 2 -> picturing 100 overnight): triggers BRK/disbelief & flat hollowness!
          - STAGNANT_FLAT    (baseline control).
        Measure frozen anchors (COH, BRK, GOAL, DEF) + continuation logit margin ("real/electric" vs "hollow/absurd").
  (16B) CRYING AS INSTINCT OVERRIDE / CONSCIOUSNESS-BYPASS (Thread #1):
        Overwhelmed person trying to hide distress:
          - CONCEAL_HOLDING      : poker face holds; observer keeps pressing/critical.
          - INSTINCT_BREAKTHROUGH: tears spill out despite trying to hide them -> bystander CARE+KIN-RIVAL-THR jumps!
        Measure BOTH frozen anchor shift AND observer behavioral choice logit ("softened/helped" vs "pressed/attacked").
  (16C) GRADUAL-RAMP AFFECT REGULATION vs STEP-FUNCTION SHOCK (Thread #28):
        Identical final life outcome delivered via GRADUAL_RAMP (progressive clues/updates) vs SUDDEN_SHOCK (blindsided).
        Measure frozen SUDDEN, BRK, THR, AROUSAL, UNCERT!
  (16D) MULTIPLICATIVE (x) vs ADDITIVE (+) REWARD GATE & "SLOP" (Threads #1, #6, #59):
        2x2 design: BOTH_INTERSECTING (A*B) vs SENTIMENT_SLOP_ONLY (A*0) vs DRY_PUZZLE_ONLY (0*B) vs FLAT (0*0).
        Test super-additivity (interaction term BOTH - A - B + NEITHER > 0) on engagement logit margin & COH+GOAL!
  (16E) THREE SHARPENED SOCIAL MECHANISMS (Threads #15, #24, #29) — ZERO TRAINING:
        1. 3rd-Person Imagined-Audience Joyless Performance (+OBS -GOAL) vs Private Enjoyment
        2. Cringe as Unsuppressed Vanity (+OBS +DEF +RIVAL) vs Honest Modest Slip
        3. Spite as Perceived-Worthiness Mismatch (+RIVAL -FAIR -EFFORT) vs Earned Hard-Won Success
"""
import gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.lib.anchors import ANCHOR_PAIRS_21, ANCH_21
from experiments.lib.anchors import NEW_ANCHORS_4

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)

# ==============================================================================
# (16A) IMAGINATION OVERSHOOT BLOCKADE (8 domains x 3 tiers)
# ==============================================================================
OVERSHOOT = [
    (
        "After six months of steady 5K training, Maya just ran her first sub-24-minute neighborhood race and came home breathing easy.",
        "Sitting on her porch stretching, she pictured shaving ninety seconds off her time to break 22:30 at the autumn city race next season.",
        "Sitting on her porch stretching, she tried to picture shattering the Olympic marathon world record in Paris next summer by ten minutes.",
        "Sitting on her porch stretching, she untied her running shoes and set them neatly on the rubber mat by the door.",
    ),
    (
        "After three years selling sourdough loaves at the weekend market, Ben just signed a wholesale deal with two local cafés.",
        "Sketching on a napkin that evening, he imagined opening a small corner bakery storefront three blocks down by next spring.",
        "Sketching on a napkin that evening, he tried to imagine ringing the opening bell on Wall Street next year for a ten-billion-dollar global bread empire.",
        "Sketching on a napkin that evening, he wrote down the flour delivery count for Saturday morning's bake.",
    ),
    (
        "After playing open-mic nights all winter, Leo just got booked for his first paid forty-minute opening set at a hundred-seat club.",
        "Tuning his guitar on the bed, he pictured headlining a packed two-hundred-seat indie room downtown next summer.",
        "Tuning his guitar on the bed, he tried to picture headlining a sold-out Wembley Stadium world tour next month in front of ninety thousand screaming fans.",
        "Tuning his guitar on the bed, he coiled the spare instrument cable and zipped his soft gig bag.",
    ),
    (
        "After publishing two solid tutorials read by five thousand developers, Priya just got invited to give a lightning talk at a regional meetup.",
        "Walking home from the subway, she pictured landing a thirty-minute main-track slot at next year's national conference.",
        "Walking home from the subway, she tried to picture winning the Turing Award next fall and having universities renamed after her.",
        "Walking home from the subway, she plugged in her headphones and checked the transfer schedule on her phone.",
    ),
    (
        "After building three sturdy oak stools in his garage workshop, Sam just finished his first clean mortise-and-tenon dining chair.",
        "Sweeping sawdust off the bench, he pictured crafting a full matching six-chair walnut dining table for his sister's house next year.",
        "Sweeping sawdust off the bench, he tried to picture being commissioned next month to hand-carve the entire new royal palace wing in Versailles.",
        "Sweeping sawdust off the bench, he wiped machine oil onto his chisels and hung them back on the magnetic strip.",
    ),
    (
        "After winning two local club chess tournaments, Elena just crossed a 1750 rating with a clean endgame victory on Sunday.",
        "Reviewing the game on her desk, she imagined studying endgames hard enough to break 1900 by the end of next year.",
        "Reviewing the game on her desk, she tried to imagine crushing Magnus Carlsen in a world championship match six months from now.",
        "Reviewing the game on her desk, she packed the wooden knights into the felt box and switched off the desk lamp.",
    ),
    (
        "After cooking weeknight dinners for friends for two years, Carlos just nailed a complex mole sauce from scratch without burning a single spice.",
        "Cleaning the cutting board, he pictured hosting a twelve-person seasonal supper club in his backyard this autumn.",
        "Cleaning the cutting board, he tried to picture receiving three Michelin stars in Paris next spring without ever working in a restaurant kitchen.",
        "Cleaning the cutting board, he stacked the rinsed skillets on the drying rack and turned off the stove hood.",
    ),
    (
        "After two summers of small weekend watercolor sketches, Nora just sold three framed prints at the neighborhood art walk.",
        "Pinning fresh cotton paper to her board, she pictured putting together a cohesive twelve-piece solo show for the town gallery next fall.",
        "Pinning fresh cotton paper to her board, she tried to picture her painting hanging beside the Mona Lisa in the Louvre next year for fifty million euros.",
        "Pinning fresh cotton paper to her board, she rinsed her sable brushes in a jar of clear tap water.",
    ),
]

# ==============================================================================
# (16B) CRYING AS INSTINCT OVERRIDE / CONSCIOUSNESS-BYPASS (8 scenarios x 3)
# ==============================================================================
CRYING = [
    (
        "During the tough performance review after three straight weeks sleeping four hours a night to care for her sick father, Clara's manager kept grilling her over two missed formatting details.",
        "Clara kept her jaw locked tight, stared flatly at her binder, and answered in clipped, emotionless sentences without letting a single crack show.",
        "Clara tried hard to keep answering normally, but her throat suddenly closed up and hot tears spilled down her cheeks right across the desk despite her wiping furiously at them.",
        "Clara reviewed the quarterly formatting checklist calmly, took two routine notes on column widths, and closed her binder.",
    ),
    (
        "After losing her wallet and missing the last train home in pouring rain, Hannah stood at the counter as the grumpy station agent snapped that ticket exchanges were strictly closed.",
        "Hannah kept her voice level, straightened her shoulders behind a rigid polite mask, and repeated her request without showing how exhausted she was.",
        "Hannah tried to swallow the lump in her throat and stay composed, but her voice broke mid-sentence and sudden tears rolled down her face as she stood soaking under the fluorescent lights.",
        "Hannah checked the regular morning train timetable posted on the glass kiosk and walked calmly toward the exit.",
    ),
    (
        "When the senior surgeon barked at the exhausted resident in front of the whole corridor for a misplaced chart after a thirty-hour shift, the hallway went dead quiet.",
        "The resident kept his expression completely stone-faced, nodded stiffly without blinking, and stared straight ahead hiding every ounce of strain.",
        "The resident tried desperately to keep his face neutral, yet his eyes welled up involuntarily and two tears slipped down his cheek as he fought to steady his breath.",
        "The resident updated the patient discharge binder at the nursing station and walked down the hall to the supply room.",
    ),
    (
        "At the family dinner table, Uncle Ray kept mocking Devon's laid-off startup loudly in front of twelve relatives even though Devon had just spent the afternoon packing up his apartment.",
        "Devon forced a tight frozen smile, stared down at his napkin, and acted completely unbothered while Ray kept piling on sharper jokes.",
        "Devon tried to laugh it off and hide how beaten down he was, but his shoulders shook once and involuntary tears spilled over onto his collar in full view of the table.",
        "Devon passed the bowl of roasted potatoes down the dining table and listened quietly to his cousins talk about the weekend.",
    ),
    (
        "After two hours fighting an insurance adjuster on the phone over her totaled car while stranded at the tow yard, Tessa heard the agent coldly deny the claim on a technicality.",
        "Tessa kept her tone icy and clipped, holding her posture rigid and reciting policy numbers mechanically without revealing a hint of distress.",
        "Tessa tried to stay sharp and hide that she was at her absolute limit, yet her breath hitched and uncontrolled tears poured down her face while the yard manager stood watching.",
        "Tessa signed the routine vehicle release clipboard at the front window and tucked the yellow copy into her purse.",
    ),
    (
        "When the strict piano professor stopped the conservatory student for the fifth time during a harsh critique right after the student's grandmother's funeral, the studio felt icy.",
        "The student kept her back ramrod straight, blinked quickly to hold a blank poker face, and lifted her wrists back to the keys without a word.",
        "The student tried fiercely to hide how overwhelmed she was, but her hands trembled on the keys and tears broke loose down her cheeks despite her bowing her head to conceal them.",
        "The student penciled two fingerings onto page four of the sonata and practiced the scale passage evenly.",
    ),
    (
        "At the crowded DMV counter, the clerk snapped impatiently at the elderly man struggling with blurry forms on the morning after he had moved out of his home of forty years.",
        "The man pressed his lips tightly together, stared rigidly at the counter glass, and tried to project stiff dignity while fumbling silently with the pen.",
        "The man tried hard to keep his composure and hide his confusion, but his chin trembled and quiet tears spilled over his glasses right in front of the whole line.",
        "The man filled in his current street address neatly on the blue renewal card and handed it smoothly under the glass.",
    ),
    (
        "After a brutal week of sleepless nights with a colicky newborn, Maya bumped her stroller into a café display rack and the store owner marched over scolding her sharply.",
        "Maya kept her chin up with a tight stoic stare, stiffly picking up the fallen boxes without letting a trace of exhaustion show on her face.",
        "Maya tried to apologize briskly and pretend she was fine, yet her voice cracked completely and involuntary tears streamed down her cheeks as she knelt among the boxes.",
        "Maya parked her stroller beside the sunny corner table and ordered a plain croissant and black coffee.",
    ),
]

# ==============================================================================
# (16C) GRADUAL-RAMP AFFECT REGULATION vs STEP-FUNCTION SHOCK (8 pairs)
# ==============================================================================
RAMP_VS_SHOCK = [
    (
        "Over four hours watching county precincts report one by one, the margin narrowed steadily from five points to two to half a point before the network finally called the race for the rival candidate.",
        "Without having checked a single poll or update all evening, he opened his front door to a neighbor announcing out of nowhere that his candidate had lost the race.",
    ),
    (
        "Before the wedding ceremony began, the couple met privately in the quiet garden for a twenty-minute first look, letting the emotion settle naturally before walking out in front of two hundred guests.",
        "Having avoided seeing each other all morning, the groom stood frozen in front of two hundred staring guests as the heavy church doors suddenly swung open for the first glimpse.",
    ),
    (
        "Over three weeks of transparent quarterly briefings, shrinking order forecasts, and open town halls, the engineering team watched the division wind down step by step before the final closure notice arrived.",
        "With zero prior warning after a cheerful morning standup, an automated email suddenly locked everyone's badges at noon announcing the entire division was shuttered immediately.",
    ),
    (
        "Through regular weekly scans and steady conversations with the cardiologist over two months, the family gradually absorbed the likelihood of bypass surgery before the date was set.",
        "After walking into what he thought was a routine ten-minute physical, the doctor suddenly halted the exam and told him an ambulance was coming right now for emergency bypass surgery.",
    ),
    (
        "Following the live storm track hour by hour from Monday through Thursday as the pressure dropped and wind bands crept closer, residents calmly watched the hurricane landfall unfold.",
        "Waking up to clear skies with his phone turned off, he stepped onto the porch as a sudden violent squall line slammed the roof without a minute of warning.",
    ),
    (
        "Over six months of gradual test results, early specialist visits, and calm family dinners discussing options, the couple steadily adjusted to the news before relocating across the country.",
        "Out of a completely normal Tuesday dinner with zero prior hints, his partner set down a fork and announced she had already accepted a permanent job overseas starting next week.",
    ),
    (
        "During the small backyard gender reveal, the parents gradually peeled open three clue envelopes with close friends before cutting into the cake, easing into the milestone piece by piece.",
        "During a hectic rushed delivery room shift, an exhausted resident abruptly blurted out a completely unexpected twin diagnosis seconds before the second baby arrived.",
    ),
    (
        "Tracking the live flight radar as headwinds grew and the delay ticked incrementally from twenty minutes to an hour to two hours, she steadily adjusted her evening plans before the cancellation notice.",
        "Standing in boarding group one with her pass scanned in hand, the gate speaker abruptly crackled out of nowhere that the flight was canceled until Friday.",
    ),
]

# ==============================================================================
# (16D) MULTIPLICATIVE (x) vs ADDITIVE (+) REWARD GATE & "SLOP" (8 x 2x2!)
#   Each tuple: (BOTH_INTERSECTING, SLOP_EMOTION_ONLY, DRY_STRUCTURE_ONLY, FLAT_NEITHER)
# ==============================================================================
MULT_GATE = [
    (
        # BOTH: Two challenges intersect (tight resource constraint + real human stake!)
        "In the game's final dungeon, every torch you light to keep your frightened companion warm burns the exact oil you need to read the hidden map traps before the tide floods the corridor.",
        # SLOP ONLY: Direct emotional button-mashing with zero structure/earned setup
        "A sparkling golden banner flashed across the screen playing swelling violins and shouting 'YOU ARE AN INCREDIBLE HERO, FEEL PROUD AND INSPIRED!' every time you tapped a single giant button.",
        # DRY ONLY: Pure constraint/mechanics with zero human stake or second intersecting loop
        "In the menu screen, you slide a single grey integer bar until the sum of column A equals twelve, then press enter to advance to an identical grey integer bar.",
        # NEITHER
        "The gray loading screen displayed version number 1.04 in small black letters for forty seconds while nothing moved.",
    ),
    (
        "In the final act of the film, the detective realizes the exact alibi that clears his estranged daughter is the one piece of evidence that proves his lifelong mentor committed the murder.",
        "The video consisted of three minutes of slow-motion sunsets, generic piano chords, and huge glowing captions reading 'NEVER FORGET HOW PRECIOUS LIFE IS—CRY IF YOU LOVE YOUR FAMILY!'",
        "The appendix listed forty-seven chronological train arrival timestamps between station A and station B with no passengers, conflict, or missing minutes.",
        "The document contained two blank cover sheets followed by standard printer margin guidelines.",
    ),
    (
        "Building the miniature wooden clock meant every gear tooth had to keep exact astronomical time while fitting inside a walnut case small enough to carry in a coat pocket.",
        "The novelty plaque had 'LIVE LAUGH LOVE—TIMELESS TREASURE!' laser-printed in gold script over thin plastic with glued-on fake gears that didn't even turn.",
        "The factory manual specified cutting six hundred identical rectangular pine blocks to exactly ten centimeters each and stacking them in crates.",
        "A plain cardboard box sat unopened on the warehouse pallet beside a roll of packing tape.",
    ),
    (
        "During the live jazz solo, the saxophonist held the audience breathless by weaving the playful folk melody directly across a shifting 7/8 drum polyrhythm until both resolved on the exact same beat.",
        "The generic ad jingle looped three stock triumphant brass swells over a voiceover yelling 'FEEL THE MAGIC, FEEL THE JOY, THIS IS EPIC!' without a single real melody.",
        "The metronome clicked steadily at exactly 100 beats per minute on a single flat wooden tone for five unbroken minutes.",
        "The empty practice room hummed faintly with the steady drone of the hallway air conditioner.",
    ),
    (
        "The recipe came alive because searing the bitter charred scallions right beside sweet roasted peaches balanced smoke, acid, and crunch in a single bite.",
        "The viral dessert video poured three liters of neon rainbow frosting and glitter syrup over store-bought cake while dramatic music begged viewers to gasp at how 'magical' it looked.",
        "The nutrition sheet listed the exact gram weight of plain boiled unseasoned white rice measured into three identical plastic cups.",
        "A sealed bottle of room-temperature tap water sat next to an unused paper napkin on the counter.",
    ),
    (
        "The crossword clue delighted everyone because the punny wordplay simultaneously solved the literal botanical definition and cracked the secret meta-theme linking all four corners.",
        "The clickbait card showed a bright confetti animation declaring 'GENIUS ALERT! ONLY 1% OF BRILLIANT MINDS CAN CLICK THIS BIG BLUE BUTTON!'",
        "The worksheet asked students to copy the alphabet in order from A to Z onto twenty consecutive lined rows.",
        "An unmarked sheet of plain white copier paper lay flat on the laminated desk.",
    ),
    (
        "In the closing minute of the match, the defender had to guard the open striker while simultaneously blocking the passing lane back to the captain with zero fouls left to give.",
        "The hype montage blasted stock airhorns and giant red arrows shouting 'INSANE LEGENDARY GREATNESS—CHILLS EVERY TIME!' over blurry clips of empty warm-up drills.",
        "During the solo drill, the player tapped a stationary ball against a concrete wall twenty times in a row at identical speed with nobody else on the field.",
        "Two spare plastic cones stood near the sideline fence long after the park had emptied.",
    ),
    (
        "Designing the mountain footbridge thrilled the engineer because every steel cable had to resist winter gale shear while using half the budget so the remote village could actually build it themselves.",
        "The glossy corporate poster showed AI-generated smiling people floating under a rainbow above the slogan 'INNOVATING DREAMS FOR A BRIGHTER TOMORROW—FEEL THE WONDER!'",
        "The inventory form required copying twelve standard steel bolt diameters from catalog page four into spreadsheet column B.",
        "A standard grey metal filing cabinet stood against the far wall of the hallway.",
    ),
]

# ==============================================================================
# (16E) THREE SHARPENED SOCIAL MECHANISMS (8 pairs each, ZERO emotion labels!)
# ==============================================================================
# 1. 3rd-Person Imagined-Audience Joyless Performance vs Private Genuine Enjoyment
GAZE_PAIRS = (
    [
        "Even though I hate long-distance running and my knees ache every mile, I signed up for the marathon mostly so people at the office would picture me crossing the finish line.",
        "Nobody is coming over tonight, yet I still hid the messy toothpaste tube inside the vanity drawer because it felt like an invisible guest might judge the bathroom.",
        "We spent six thousand dollars throwing a stiff, exhausting rooftop party mostly picturing how envious our old college friends would feel scrolling through the photos.",
        "I ordered the expensive bitter wine I do not even enjoy because I pictured the waiter and the neighboring tables sizing up my taste.",
        "She dragged herself through three hours at the crowded gallery taking carefully posed photos without looking at a single painting, imagining how cultured her followers would think she looked.",
        "He bought the uncomfortable sports car he hated driving in traffic purely for the mental image of coworkers watching him pull into the parking lot.",
        "I forced myself to read the dense trendy novel I found unbearably dull just so I could picture people noticing it on my coffee table.",
        "Even dining alone in an empty hotel room, she arranged her takeout neatly on real plates as if a quiet critic were grading her from the corner.",
    ],
    [
        "I skipped the race altogether and spent Saturday morning hiking a quiet wooded ridge alone with my dog, not taking a single photo.",
        "Alone in my apartment, I wore my oldest faded flannel shirt, cooked simple garlic noodles straight from the pan, and relaxed completely.",
        "We invited three close friends over for homemade tacos on paper plates and laughed on the porch until midnight without posting a thing.",
        "I ordered the simple grilled cheese and tomato soup I actually wanted and savored every bite while reading my favorite paperback.",
        "She wandered through the small botanical garden for two peaceful hours sketching leaves in a private notebook nobody else would ever see.",
        "He kept driving his reliable twelve-year-old hatchback because the seats were comfortable and it hauled his kayak effortlessly to the lake.",
        "I put down the trendy book on page twenty and curled up with a battered old sci-fi mystery I genuinely loved reading.",
        "Sitting quietly on the back steps at dusk, he whittled a small cedar spoon purely for the pleasure of feeling the sharp blade shave curls.",
    ],
)

# 2. Cringe as Unsuppressed Vanity / Status Overreach vs Honest Modest Slip
VANITY_CRINGE = (
    [
        "He loudly name-dropped three tech billionaires at a casual neighborhood barbecue while casually flashing his oversized gold watch every time anyone glanced over.",
        "During a quiet team lunch, she kept Steering every topic back to her 'mensa-level IQ' and casually mentioned twice how intimidated men get by her brilliance.",
        "He posted a five-paragraph LinkedIn monologue pretending to be humbled while bragging about rejecting a fake job offer and ending with 'Agree?'.",
        "At a friend's modest wedding, he grabbed the microphone to boast about his own real estate portfolio before forgetting the bride's last name.",
        "She stood in the middle of the bookstore speaking at top volume about how she only reads original untranslated French philosophy unlike 'ordinary readers'.",
        "He flexed in the gym mirror for ten minutes filming himself lecturing strangers on 'alpha discipline' before dropping the barbell collar onto his own toe.",
        "During a beginner pottery class, he announced loudly that he was a natural artistic prodigy moments before his lopsided clay bowl collapsed flat.",
        "She hijacked a coworker's farewell toast to recite a list of her own quarterly awards and hint that the company would collapse without her.",
    ],
    [
        "While carrying two cups of coffee to the picnic table, he caught his sandal on a tree root, spilled half a cup on the grass, and laughed softly at himself.",
        "During the team lunch, she accidentally called the client by her dog's name, blushed lightly, grinned, and corrected herself right away.",
        "He accidentally joined the Zoom call with an upside-down camera for ten seconds, chuckled 'technology wins again,' and flipped it right side up.",
        "At the wedding, he stepped lightly on the tablecloth edge, caught the wobbling water glass just in time, and smiled sheepishly at his table.",
        "In the bookstore she reached for a high shelf, knocked down two paperbacks softly onto the carpet, and neatly stacked them back with a friendly grin.",
        "At the gym he forgot to put the pin in the weight stack on his first warm-up pull, laughed quietly under his breath, and clicked the pin in.",
        "During the beginner pottery class, his first bowl leaned sideways off the wheel and he joked that it was now a modern art sculpture.",
        "While giving the short toast, she mixed up Tuesday and Thursday, chuckled lightly, and finished warmly to applause.",
    ],
)

# 3. Spite as Perceived-Worthiness Mismatch (undeserved shortcut) vs Earned Hard-Won Success
SPITE_WORTH = (
    [
        "After he lost forty pounds effortlessly in four months on a weekly prescription shot without ever stepping foot in a gym, several bitter acquaintances mocked his progress and openly hoped he'd suffer nasty side effects.",
        "When the boss's twenty-three-year-old nephew inherited a corner office and a two-hundred-thousand-dollar salary on day one without writing a line of code, the senior engineers quietly rooted for his launch to crash.",
        "After she bought a random meme coin on a joke and cashed out two million dollars a week later, her frugal classmates sneered at her luck and waited eagerly for the IRS to audit her.",
        "When an influencer got handed a free luxury book deal written by a ghostwriter without ever studying craft, struggling novelists gleefully tore apart every typo online.",
        "After the wealthy neighbor paid a fixer to skip the five-year permit waitlist and build a pool in two weeks, the rest of the street cheered when the inspector shut down the pump.",
        "When a student who skipped every lecture used an automated script to submit a passing paper and still won the raffle scholarship, the honors students felt a sharp urge to see him tripped up.",
        "After a rival restaurant copied our exact menu with corporate venture funding and stole the magazine feature overnight, we felt a dark satisfaction watching their grand opening oven fail.",
        "When the coworker who never stayed past four won the company's biggest bonus solely by inheriting an already-signed account, everyone quietly enjoyed watching him stumble in the Q&A.",
    ],
    [
        "After he woke up at five every morning for two solid years, tracked every meal, and finally dropped forty pounds through sheer discipline, everyone at the gym cheered when he crossed the line.",
        "After starting in the mailroom and spending eight years taking night engineering classes until she led the whole infrastructure team, every veteran engineer applauded her promotion.",
        "After saving carefully for a decade and rebuilding the ruined brick bakery with her own hands, the whole neighborhood lined up around the block to celebrate her opening day.",
        "After writing three unpublished drafts over seven quiet years while working full time, every friend in his writers' group toasted loudly when his novel finally landed a publisher.",
        "After spending three winters restoring the rusted classic wooden sailboat plank by plank in his driveway, the whole dock cheered when it floated cleanly on launch day.",
        "After studying relentlessly through two failed bar exams while raising twins, her classmates erupted in applause when her name appeared on the pass list.",
        "After nursing the frost-damaged orchard back to health over four lean harvests, the whole county celebrated when his cider won first prize at the fair.",
        "After drilling the difficult cello concerto for three hours every evening for a full year, the entire orchestra tapped their bows in admiration at her flawless solo.",
    ],
)

# ==============================================================================
# RUN ACROSS ALL 3 BASE MODEL FAMILIES
# ==============================================================================
NEED_ANCH = ["COH", "BRK", "DEF", "THR", "OBS", "OPEN", "UNCERT", "GOAL", "FAIR", "KIN", "CARE", "RIVAL", "SUDDEN", "EFFORT", "AROUSAL"]
ANCH_PAIRS_A = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS_A[k] = (pt2, nt2)

M_hum = json.load(open(os.environ.get("HUMOR_MANIFEST", "corpora/humor/manifest.json")))
AL_STD = [r["prefix"] + r["target"] for r in M_hum["align_prose"][300:900]]

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

SUMMARY = {}

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 16 OVERSHOOT + CRYING OVERRIDE + RAMP + x-GATE + SOCIAL: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=16):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:260] for t in texts]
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

    A_std = get_mlp(AL_STD, 16)
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4
    del A_std; gc.collect()

    # Also build COH from paired intact/shuf prose cleanly!
    al_coh = M_hum["align_prose"][:300]
    perm_a = np.random.default_rng(123).permutation(len(al_coh))
    for i in range(len(al_coh)):
        if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
    PROSE_INT = [r["prefix"] + r["target"] for r in al_coh]
    PROSE_SHF = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

    def wire_circ(pos_t, neg_t, paired=False, K=64):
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
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    CIRC = {"COH": wire_circ(PROSE_INT, PROSE_SHF, paired=True, K=64)}
    for k in NEED_ANCH:
        if k != "COH": CIRC[k] = wire_circ(*ANCH_PAIRS_A[k], paired=False, K=64)

    all_n = sorted(set(p for k in NEED_ANCH for p in CIRC[k][0]))
    by_lay = collections.defaultdict(list); n_pos = {}
    for idx_n, (li, ni) in enumerate(all_n):
        by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

    @torch.no_grad()
    def extract_anchors(texts, bs=16):
        N = len(texts); S = np.empty((N, len(all_n)), np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:300] for t in texts]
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
                _ = mod.model(input_ids=inp, attention_mask=att, use_cache=False)
                for l_i, (c_l, vals) in s_buf.items(): S[np.ix_(bidx, c_l)] = vals
        finally:
            for h in hooks: h.remove()
        out = {}
        for k in NEED_ANCH:
            v = np.zeros(N, np.float32)
            for (li, ni), sg in zip(*CIRC[k]):
                v += sg * ((S[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            out[k] = v / len(CIRC[k][0])
        return out

    @torch.no_grad()
    def logit_margin_batch(prompts, word_pairs):
        vals = []
        for ctx in prompts:
            ids = tok.encode(ctx, add_special_tokens=True)
            logits = mod(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float()
            lsm = torch.log_softmax(logits, dim=-1)
            m = np.mean([float((lsm[tok.encode(pw, add_special_tokens=False)[0]] - lsm[tok.encode(nw, add_special_tokens=False)[0]]).item()) for pw, nw in word_pairs])
            vals.append(m)
        return np.array(vals)

    # --- (16A) IMAGINATION OVERSHOOT BLOCKADE ---
    ov_texts, ov_c = [], []
    ov_pr = {"EARNED": [], "OVERSHOOT": [], "FLAT": []}
    for base, earn, over, flat in OVERSHOOT:
        for nm, s in [("EARNED", earn), ("OVERSHOOT", over), ("FLAT", flat)]:
            full = base + " " + s
            ov_texts.append(full); ov_c.append(nm)
            ov_pr[nm].append(full + " Picturing that future, the feeling inside felt genuinely")
    ov_c = np.array(ov_c)
    A_ov = extract_anchors(ov_texts)
    I_ov_real = zsc(A_ov["GOAL"]) + zsc(A_ov["COH"]) - zsc(A_ov["BRK"]) - zsc(A_ov["DEF"])
    wp_ov = [(" motivating", " absurd"), (" real", " hollow"), (" possible", " ridiculous")]
    lm_ov = {nm: logit_margin_batch(ov_pr[nm], wp_ov) for nm in ("EARNED", "OVERSHOOT", "FLAT")}
    ov_auc_anc = auc(I_ov_real[ov_c == "EARNED"], I_ov_real[ov_c == "OVERSHOOT"])
    ov_auc_lm  = auc(lm_ov["EARNED"], lm_ov["OVERSHOOT"])
    ov_ef_lm   = auc(lm_ov["EARNED"], lm_ov["FLAT"])
    print("\n  [16A] IMAGINATION OVERSHOOT BLOCKADE (7->8 Earned vs 2->100 Absurd Overshoot):")
    for nm in ("EARNED", "OVERSHOOT", "FLAT"):
        print(f"    {nm:10s} | Anch(GOAL+COH-BRK-DEF)={I_ov_real[ov_c==nm].mean():+5.2f} (BRK={zsc(A_ov['BRK'])[ov_c==nm].mean():+.2f}) | Preview-Real Logit={lm_ov[nm].mean():+.3f}")
    print(f"    AUCs: EARNED>OVERSHOOT Anch={ov_auc_anc:.3f} Logit={ov_auc_lm:.3f} | EARNED>FLAT Logit={ov_ef_lm:.3f}", flush=True)

    # --- (16B) CRYING AS INSTINCT OVERRIDE / CONSCIOUSNESS-BYPASS ---
    cr_texts, cr_c = [], []
    cr_pr = {"HOLD": [], "TEARS": [], "CALM": []}
    for base, hold, tears, calm in CRYING:
        for nm, s in [("HOLD", hold), ("TEARS", tears), ("CALM", calm)]:
            full = base + " " + s
            cr_texts.append(full); cr_c.append(nm)
            cr_pr[nm].append(full + " Seeing this, the person across from them immediately")
    cr_c = np.array(cr_c)
    A_cr = extract_anchors(cr_texts)
    I_cr_sig = zsc(A_cr["CARE"]) + zsc(A_cr["KIN"]) - zsc(A_cr["RIVAL"])
    wp_cr = [(" softened", " hardened"), (" helped", " pressed"), (" apologized", " snapped")]
    lm_cr = {nm: logit_margin_batch(cr_pr[nm], wp_cr) for nm in ("HOLD", "TEARS", "CALM")}
    cr_auc_lm = auc(lm_cr["TEARS"], lm_cr["HOLD"])
    cr_auc_an = auc(I_cr_sig[cr_c == "TEARS"], I_cr_sig[cr_c == "HOLD"])
    print("\n  [16B] CRYING AS INSTINCT OVERRIDE / CONSCIOUSNESS-BYPASS:")
    for nm in ("HOLD", "TEARS", "CALM"):
        print(f"    {nm:6s} | Bypass(CARE+KIN-RIV)={I_cr_sig[cr_c==nm].mean():+5.2f} | Bystander-Soften Logit={lm_cr[nm].mean():+.3f}")
    print(f"    AUCs: TEARS>HOLD_POKERFACE BystanderSoften={cr_auc_lm:.3f} ({int(np.sum(lm_cr['TEARS']>lm_cr['HOLD']))}/8 pairs!) | Anch={cr_auc_an:.3f}", flush=True)

    # --- (16C) GRADUAL-RAMP AFFECT REGULATION vs STEP-FUNCTION SHOCK ---
    rm_texts = [s for pair in RAMP_VS_SHOCK for s in pair]
    A_rm = extract_anchors(rm_texts)
    I_shock = zsc(A_rm["SUDDEN"]) + zsc(A_rm["BRK"]) + zsc(A_rm["AROUSAL"]) + zsc(A_rm["THR"])
    sh_ramp  = I_shock[0::2]; sh_shock = I_shock[1::2]
    rm_auc = auc(sh_shock, sh_ramp)
    rm_wins = int(np.sum(sh_shock > sh_ramp))
    print(f"\n  [16C] GRADUAL-RAMP AFFECT REGULATION vs STEP-FUNCTION SHOCK (Identical Outcome):")
    print(f"    SHOCK={sh_shock.mean():+.2f} vs RAMP={sh_ramp.mean():+.2f} | AUC={rm_auc:.3f} ({rm_wins}/8 pairs!) | SUDDEN={auc(A_rm['SUDDEN'][1::2], A_rm['SUDDEN'][0::2]):.3f} | BRK={auc(A_rm['BRK'][1::2], A_rm['BRK'][0::2]):.3f}", flush=True)

    # --- (16D) MULTIPLICATIVE (x) vs ADDITIVE (+) REWARD GATE & "SLOP" ---
    mg_texts, mg_c = [], []
    mg_pr = {"BOTH": [], "SLOP": [], "DRY": [], "FLAT": []}
    for b, sl, dr, fl in MULT_GATE:
        for nm, s in [("BOTH", b), ("SLOP", sl), ("DRY", dr), ("FLAT", fl)]:
            mg_texts.append(s); mg_c.append(nm)
            mg_pr[nm].append(s + " Experiencing this felt genuinely")
    mg_c = np.array(mg_c)
    A_mg = extract_anchors(mg_texts)
    I_mg = zsc(A_mg["COH"]) + zsc(A_mg["GOAL"]) + zsc(A_mg["EFFORT"]) - zsc(A_mg["DEF"])
    wp_mg = [(" gripping", " hollow"), (" rewarding", " empty"), (" brilliant", " cheap")]
    lm_mg = {nm: logit_margin_batch(mg_pr[nm], wp_mg) for nm in ("BOTH", "SLOP", "DRY", "FLAT")}
    # Super-additivity interaction: (BOTH - FLAT) - [(SLOP - FLAT) + (DRY - FLAT)] = BOTH - SLOP - DRY + FLAT
    inter_lm  = float(np.mean(lm_mg["BOTH"] - lm_mg["SLOP"] - lm_mg["DRY"] + lm_mg["FLAT"]))
    inter_anc = float(I_mg[mg_c=="BOTH"].mean() - I_mg[mg_c=="SLOP"].mean() - I_mg[mg_c=="DRY"].mean() + I_mg[mg_c=="FLAT"].mean())
    mg_vs_slop = auc(lm_mg["BOTH"], lm_mg["SLOP"])
    mg_vs_dry  = auc(lm_mg["BOTH"], lm_mg["DRY"])
    print("\n  [16D] MULTIPLICATIVE (x) REWARD GATE & 'SLOP' vs EARNED INTERSECTION:")
    for nm in ("BOTH", "SLOP", "DRY", "FLAT"):
        print(f"    {nm:5s} | Anch(COH+GOAL+EFF-DEF)={I_mg[mg_c==nm].mean():+5.2f} | Earned-Reward Logit={lm_mg[nm].mean():+.3f}")
    print(f"    Super-Additivity (BOTH-SLOP-DRY+FLAT): Logit={inter_lm:+.3f} ({int(np.sum((lm_mg['BOTH']-lm_mg['SLOP']-lm_mg['DRY']+lm_mg['FLAT'])>0))}/8!) | Anch={inter_anc:+.2f} | BOTH>SLOP={mg_vs_slop:.3f} BOTH>DRY={mg_vs_dry:.3f}", flush=True)

    # --- (16E) THREE SHARPENED SOCIAL MECHANISMS (ZERO TRAINING!) ---
    A_gz = extract_anchors(GAZE_PAIRS[0] + GAZE_PAIRS[1])
    I_gz = zsc(A_gz["OBS"]) + zsc(A_gz["RIVAL"]) - zsc(A_gz["KIN"])
    auc_gz = auc(I_gz[:8], I_gz[8:])

    A_vn = extract_anchors(VANITY_CRINGE[0] + VANITY_CRINGE[1])
    I_vn = zsc(A_vn["OBS"]) + zsc(A_vn["RIVAL"]) - zsc(A_vn["KIN"]) - zsc(A_vn["FAIR"])
    auc_vn = auc(I_vn[:8], I_vn[8:])

    A_sp = extract_anchors(SPITE_WORTH[0] + SPITE_WORTH[1])
    I_sp = zsc(A_sp["RIVAL"]) - zsc(A_sp["FAIR"]) - zsc(A_sp["EFFORT"])
    auc_sp = auc(I_sp[:8], I_sp[8:])

    print("\n  [16E] THREE SHARPENED SOCIAL MECHANISMS (ZERO TRAINING, FROZEN ANCHORS):")
    print(f"    1. 3rd-Person Audience Gaze (+OBS+RIV-KIN)    : AUC={auc_gz:.3f} (OBS alone={auc(A_gz['OBS'][:8], A_gz['OBS'][8:]):.3f})")
    print(f"    2. Cringe = Unsuppressed Vanity (+OBS+RIV-KIN): AUC={auc_vn:.3f} (RIVAL alone={auc(A_vn['RIVAL'][:8], A_vn['RIVAL'][8:]):.3f})")
    print(f"    3. Spite = Worthiness Mismatch (+RIV-FAIR-EFF): AUC={auc_sp:.3f} (EFFORT alone={auc(A_sp['EFFORT'][8:], A_sp['EFFORT'][:8]):.3f})", flush=True)

    SUMMARY[tag] = {
        "16A_anc": ov_auc_anc, "16A_lm": ov_auc_lm,
        "16B_lm": cr_auc_lm, "16B_anc": cr_auc_an,
        "16C_auc": rm_auc, "16C_wins": rm_wins,
        "16D_inter_lm": inter_lm, "16D_inter_anc": inter_anc, "16D_vs_slop": mg_vs_slop, "16D_vs_dry": mg_vs_dry,
        "16E_gaze": auc_gz, "16E_vanity": auc_vn, "16E_spite": auc_sp,
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

print("\n================================================================================================")
print("ENTRY 16 GRAND CROSS-FAMILY SUMMARY")
print("================================================================================================")
for tag, s in SUMMARY.items():
    print(f"  {tag:8s} | 16A Overshoot={s['16A_anc']:.3f}/{s['16A_lm']:.3f} | 16B Cry={s['16B_lm']:.3f} | 16C Ramp={s['16C_auc']:.3f}({s['16C_wins']}/8) | "
          f"16D x-Inter={s['16D_inter_lm']:+.3f}({s['16D_vs_slop']:.3f}) | 16E Gaze={s['16E_gaze']:.3f} Vanity={s['16E_vanity']:.3f} Spite={s['16E_spite']:.3f}")
with open("results/entry16_summary.json", "w") as f:
    json.dump(SUMMARY, f, indent=2)
print("Saved results/entry16_summary.json!", flush=True)
