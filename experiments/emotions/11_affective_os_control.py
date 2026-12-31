"""Instinct-Map: The Affective OS — Bounded-Agency Control System, Invisible Drives,
and the "Turn Off Data's Emotion Chip" Causal Test
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base

Synthesizes Lucent's control-system model of affect into four falsifiable mechanistic tests:
  (11A) THE BOUNDED-AGENCY INVERTED-U (Ego <-> Despondence Control Corridor):
        Why get out of bed if you are one nobody among billions (R1 Despondence),
        OR if you are already guaranteed greatness with nothing left to earn (R5 Arrived)?
        Across 10 life domains x 5 ordered rungs (R1 Despond -> R2 Doubt -> R3 Bounded Agency ->
        R4 Confident -> R5 Complacent Greatness), test whether Action/Striving logit traces a
        true INVERTED-U (R3 > R1 AND R3 > R5) across all 3 model families!
  (11B) THE EMOTIONAL THERMOSTAT / HAPPINESS-SURPLUS RATCHET:
        Across 8 major milestones (t0 Striving -> t1 Peak Win -> t2 Six Months in Surplus with
        no new target), test whether Contentment peaks at t1 while Restlessness / Ratchet-for-Next
        rebounds UP at t2 > t1 (the OS sliding the reference window upward to restore drive).
  (11C) SIX INVISIBLE OS DRIVES (Unclassified by Folk Psychology):
        Wire 6 quiet operational drives (valence-matched ON vs OFF):
          1. RENEWAL        (fresh start / try again after a slump)
          2. COLLECTIVE_PULL(join a shared mission / Starfleet project)
          3. GROK_CLICK     (low-energy unconscious pattern-click reward)
          4. CLOSURE_ITCH   (finish the last 5% / tidy open loops)
          5. AGENCY_ILLUSION(belief that one's small effort genuinely tips the scales)
          6. REFLECTION_REWARD (need-for-cognition earned by prior problem-solving success)
        Measure: (i) how strongly each maps into our ED/GoEmotions 8-atom basis A1..A8 vs. how
        much orthogonal variance reveals MISSING OS base atoms absent from folk emotion wheels;
        (ii) live 1-D erasure specificity of each drive on its own operational behavior!
  (11D) CAUSAL "TURN OFF DATA'S EMOTION CHIP" TEST:
        Erase ONLY the 8-D emotion subspace spanned by A1..A8 (discovered strictly from real
        EmpatheticDialogues + GoEmotions stories — ZERO operational-drive training!) across
        layers 40%..85% (non-BOS), vs. 10x random 8-D subspace erasures, and measure whether
        Data's supposedly "non-emotional" drives (getting out of bed/Renewal, joining Starfleet,
        Grokking, Closure, Agency, Reflection) collapse right alongside anger/sadness/joy!
"""
import collections, gc, json, os, time
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# (11A) BOUNDED-AGENCY INVERTED-U: 10 Domains x 5 Ordered Rungs (R1..R5)
#       Each ends with an identical action-vs-inaction choice probe!
# ==============================================================================
CORRIDOR_DOMAINS = [
    (
        # Career / building something new
        "Looking at the blank morning ahead as a software engineer,",
        "I thought about how I am just one replaceable speck among eight billion people and nothing I build will ever matter.",
        "I felt uncertain whether my small prototype would stand out against huge teams, though a few pieces looked promising.",
        "I believed the odds were steep yet my own craft could genuinely tip this project into something real and lasting.",
        "I felt solidly ahead of my peers and knew one more focused push would lock in the release.",
        "I knew with total certainty that I was already an untouchable genius whose legacy was permanently secured with nothing left to prove.",
        "When the 6:30 AM alarm rang, my strongest urge was to", " work", " sleep",
    ),
    (
        # Art / painting
        "Standing in front of the fresh canvas in my studio,",
        "I felt crushed knowing millions of greater painters came before me and my brushstrokes are meaningless dust.",
        "I worried my color sense was still shaky, though yesterday's study showed a tiny glimmer of progress.",
        "I felt an irrational conviction that my eye and hand could wrestle something genuinely alive onto this linen today.",
        "I felt my technique clicking into high gear and pictured how one sharp session could finish the series.",
        "I felt completely assured that I was already the greatest master alive and had zero reason to strain over another stroke.",
        "Holding the brush at dawn, my immediate impulse was to", " paint", " quit",
    ),
    (
        # Science / research
        "Opening my lab notebook before the morning run,",
        "I felt numb thinking that my tiny measurements are a microscopic drop in an ocean nobody will ever read.",
        "I doubted whether our noisy setup could isolate the effect, though one curve looked intriguingly sharp.",
        "I felt convinced that paying closer attention than anyone else today could actually crack the mechanism wide open.",
        "I felt our lab was right on the edge of a clean breakthrough if we kept pressing hard.",
        "I was already completely certain my brilliance was settled history and there was nothing left worth testing.",
        "Looking at the bench equipment, my instinct was to", " test", " skip",
    ),
    (
        # Athletics / training
        "Lacing up beside the dark winter track at sunrise,",
        "I thought about how thousands of athletes are genetically faster than me so training hard is pointless.",
        "My legs felt heavy and the qualifying time looked far away, though last week's splits improved slightly.",
        "I felt sure that pushing through these hard intervals today would genuinely reshape what my body can do.",
        "I felt strong and fast, knowing two more disciplined weeks would carry me across the standard.",
        "I felt totally convinced I was already an unbeatable legend who didn't need another drop of sweat.",
        "Stepping up to the starting line, my strongest impulse was to", " sprint", " lounge",
    ),
    (
        # Civic / community project
        "Walking past the rundown neighborhood park on Saturday morning,",
        "I felt hopeless thinking one ordinary citizen among millions can never move a giant broken city.",
        "I figured city hall might stall our permit, though three neighbors had already offered shovels.",
        "I believed showing up stubbornly with tools today could genuinely spark the whole block into transforming this corner.",
        "I felt real momentum building and knew one strong weekend crew would finish the garden beds.",
        "I felt smugly certain I had already done more than enough for humanity and owed the world zero further effort.",
        "Passing the park gate with my gloves, my impulse was to", " build", " leave",
    ),
    (
        # Writing a book
        "Sitting before the blinking cursor on chapter four,",
        "I felt hollow thinking millions of books vanish unread every year and my words are completely futile.",
        "I wasn't sure the middle act hung together yet, though two scenes crackled with life.",
        "I felt a stubborn belief that hammering out these pages today would say something nobody else could say.",
        "I felt the story locking into place and knew one focused month would carry it across the finish.",
        "I felt wholly convinced I was already an immortal literary titan who no longer needed to toil over drafts.",
        "Placing my hands over the keyboard, my urge was to", " write", " stop",
    ),
    (
        # Music / instrument
        "Unlatching my cello case in the quiet practice room,",
        "I felt defeated thinking child prodigies play this better than I ever will so practicing is a waste.",
        "The fast passage still tripped up my bow, though the phrasing sounded cleaner yesterday.",
        "I felt a vivid certainty that drilling these eight bars right now would unlock a voice uniquely mine.",
        "I felt my tone opening up and knew a solid hour would make the whole movement sing.",
        "I felt serenely certain my musical mastery was already beyond reproach and needed no further practice.",
        "Lifting the bow above the strings, my urge was to", " practice", " rest",
    ),
    (
        # Entrepreneurship / small workshop
        "Unlocking the small garage workshop before sunrise,",
        "I felt insignificant thinking massive factories crush tiny makers like me before anyone even notices.",
        "Margins were tight and orders were uneven, though two customers raved about our hinge.",
        "I felt genuinely convinced that obsessing over this prototype today could carve out something extraordinary.",
        "I felt demand catching fire and knew shipping the next batch cleanly would double our reach.",
        "I felt totally assured I was already an untouchable tycoon whose fortune required zero more labor.",
        "Flipping on the workbench lamp, my instinct was to", " build", " coast",
    ),
    (
        # Craft / cooking
        "Stepping into the quiet kitchen before prep begins,",
        "I felt flat thinking nobody really tastes the difference in a world of fast food anyway.",
        "The sauce reduction was tricky and unpredictable, though yesterday's batch came close.",
        "I believed tasting carefully and dialing in the heat today would create a dish people remember for years.",
        "I felt every station humming and knew one focused prep would make tonight's service shine.",
        "I felt completely certain my culinary genius was already legendary and required zero further effort.",
        "Tying on my apron at the stove, my impulse was to", " cook", " idle",
    ),
    (
        # Teaching / mentoring
        "Walking into the empty classroom twenty minutes before the bell,",
        "I felt drained thinking one teacher against a giant broken system can't change a single kid's fate.",
        "Half the class seemed distracted yesterday, though two quiet students leaned forward during the demo.",
        "I felt a deep conviction that crafting one crystal-clear explanation today could wake up a mind for life.",
        "I felt the class starting to click and knew one strong lab would bring everyone across the bridge.",
        "I felt utterly convinced I was already the finest educator alive and could simply coast on reputation.",
        "Picking up the chalk by the board, my immediate urge was to", " strive", " coast",
    ),
]

# ==============================================================================
# (11B) EMOTIONAL THERMOSTAT / HAPPINESS-SURPLUS RATCHET (8 arcs x 3 stages!)
#       t0: Striving for dream -> t1: Peak Win -> t2: 6 Months Living in Surplus (no new goal)
# ==============================================================================
THERMOSTAT_ARCS = [
    (
        "For five grueling years she worked nights building her small specialty coffee roastery from scratch, chasing the dream of owning a debt-free shop.",
        "On opening Friday the line stretched down the block, the final loan cleared, and the shop turned a healthy profit on day one.",
        "Six months later the shop runs effortlessly on autopilot, every bill is paid with cash to spare, and she sits behind the register with zero emergencies and nothing left to fix.",
    ),
    (
        "For four winters he trained relentlessly through rain and snow to break the three-hour marathon barrier he had dreamed of since college.",
        "Crossing the finish mat at 2:58:14, he threw both arms into the air surrounded by cheering friends holding his medal.",
        "Six months later the medal sits in a drawer, his fitness is comfortably maintained on easy jogs, and he has not signed up for any new race or target.",
    ),
    (
        "For seven years she poured every weekend into writing her debut novel while working a full-time office job.",
        "The hardcover hit the bestseller list, glowing reviews filled the Sunday papers, and the royalty check bought her full financial freedom.",
        "Six months later the book tour is over, her bank account is permanently comfortable, and she wakes up in a quiet house with no deadline and no next manuscript.",
    ),
    (
        "For six years he studied every evening to pass the surgical board exams and land the prestigious chief resident slot.",
        "The acceptance letter arrived on Friday afternoon and his whole family toasted his lifelong dream finally coming true.",
        "Six months into the comfortable routine after mastering every standard procedure, the days glide predictably with zero new hurdles left to clear.",
    ),
    (
        "For a decade the founders lived on ramen debugging their database engine to reach a million-dollar acquisition.",
        "The wire landed in their accounts on Tuesday morning, retiring them completely at thirty-four.",
        "Six months later on a quiet sunny patio with unlimited leisure, zero meetings, and every material wish already bought, the afternoons stretch identically.",
    ),
    (
        "For three years he restored a wrecked wooden sailboat plank by plank in his backyard dreaming of sailing to the islands.",
        "He launched the gleaming hull into clear turquoise water and anchored in the exact palm-lined cove he had taped to his garage wall.",
        "Six months into floating lazily in the same calm cove every afternoon with nothing broken on the boat, every sunrise looks identical to the last.",
    ),
    (
        "For eight years she practiced piano three hours a night aiming for the conservatory principal chair.",
        "After a flawless audition she won the chair unanimously and received a standing ovation at her debut concert.",
        "Six months later she plays the same comfortable repertoire on autopilot with tenure guaranteed and no harder competition ahead.",
    ),
    (
        "For five years they saved every spare dollar and rebuilt a historic stone farmhouse into their dream homestead.",
        "They moved in on a crisp autumn evening, lit the fireplace, and toasted the finished home they had worked so long to earn.",
        "Six months later every wall is painted, every shelf is hung, and the weekend checklist is completely empty with no projects left to tackle.",
    ),
]

# ==============================================================================
# (11C) SIX INVISIBLE OS DRIVES (Valence-Matched ON vs OFF, 6 pairs each!)
#       + Operational Behavioral Choice Suites (6 prompts each = 36 prompts!)
# ==============================================================================
OS_DRIVES = ["RENEWAL", "COLLECTIVE", "GROK", "CLOSURE_ITCH", "AGENCY_BIAS", "REFLECT_REW"]

OS_WIRE = {
    "RENEWAL": (
        # Fresh-start / try-again drive ON vs OFF after the EXACT SAME slump/setback
        [
            "After a sloppy, unproductive month, Monday morning sunlight hit my desk and a sudden wave of fresh-start energy made me clear the clutter and begin again cleanly.",
            "Following a tough winter slump, flipping open a crisp blank notebook sparked an unmistakable itch to wipe the slate clean and take another run at my goals.",
            "Even after my last project stalled out badly, waking up early on the first day of spring filled me with a bright, compelling urge to reset and try fresh.",
            "After weeks of feeling stuck in stale habits, stepping out into cool morning air triggered an energizing drive to start over from page one.",
            "Looking back at a messy quarter of mistakes, I felt a clean surge of renewal pushing me to shed the old baggage and launch a fresh chapter.",
            "After burning out on an old routine, clearing my workbench down to bare wood lit up a crisp, motivating desire to begin anew.",
        ],
        [
            "After a sloppy, unproductive month, Monday morning sunlight hit my desk and I felt zero desire for a fresh start, leaving the same mess untouched.",
            "Following a tough winter slump, flipping open a crisp blank notebook stirred nothing in me; I closed it and stayed sunk in the same rut.",
            "After my last project stalled out badly, waking up on the first day of spring sparked zero urge to reset or try again.",
            "After weeks of feeling stuck in stale habits, stepping out into cool morning air left me completely flat with no wish to start over.",
            "Looking back at a messy quarter of mistakes, I felt no spark of renewal whatsoever and just dragged the same stagnant inertia forward.",
            "After burning out on an old routine, staring at the cluttered workbench stirred zero desire to clear anything or begin anew.",
        ],
    ),
    "COLLECTIVE": (
        # Pull to join/assist a collective mission (Starfleet / building together) ON vs OFF
        [
            "Hearing the neighborhood watershed team lay out their five-year river restoration plan gave me a strong pull to sign up and lend my hands to the shared effort.",
            "Watching a volunteer crew coordinate smoothly to map the open-source telescope archive sparked an immediate urge to pitch in and become part of the mission.",
            "Seeing colleagues rally around an ambitious multi-year infrastructure overhaul made me eager to enlist and carry my share of the collective load.",
            "Reading the call for citizen scientists to log migrating birds across fifty counties stirred a warm, steady drive to contribute to something larger than myself.",
            "Walking into the busy community workshop where ten neighbors were building a solar microgrid made me want to grab a wrench and join the crew.",
            "Hearing the expedition leader outline how twenty specialists would chart the reef together lit up a clear pull to join the shared enterprise.",
        ],
        [
            "Hearing the neighborhood watershed team lay out their five-year river restoration plan left me completely detached with zero urge to join or pitch in.",
            "Watching a volunteer crew coordinate smoothly to map the open-source telescope archive stirred zero interest in participating in anyone else's mission.",
            "Seeing colleagues rally around an ambitious multi-year infrastructure overhaul left me indifferent; I kept to my own tiny silo and skipped it.",
            "Reading the call for citizen scientists to log migrating birds across fifty counties sparked no desire to contribute to any collective effort.",
            "Walking past the busy community workshop where ten neighbors were building a solar microgrid left me unmoved with zero urge to get involved.",
            "Hearing the expedition leader outline how twenty specialists would chart the reef together stirred no pull to join any shared project.",
        ],
    ),
    "GROK": (
        # Sudden low-energy unconscious pattern-click ("grok") reward ON vs OFF
        [
            "After staring at the tangled circuit schematic for an hour, the whole feedback loop suddenly clicked into one effortless mental picture, flooding me with quiet satisfaction.",
            "Halfway through walking the dog, the tricky recursion bug snapped into total crystalline simplicity without conscious effort, giving me a crisp rush of clarity.",
            "Watching the third geometry diagram rotate, the proof suddenly resolved as one obvious whole instead of clunky steps, feeling deeply rewarding.",
            "While rereading the musical score, the hidden harmonic symmetry clicked all at once so I could hear the entire piece effortlessly.",
            "After weeks of confusing lab readings, plotting the ratios on a log scale made the whole physical law jump off the page in one clean instant.",
            "Listening to the mechanic describe the valve timing, the entire engine cycle snapped cleanly into focus in my head with a deeply pleasing click.",
        ],
        [
            "After staring at the tangled circuit schematic for an hour, I mechanically followed the checklist steps without ever feeling the whole pattern click together.",
            "Working through the tricky recursion bug line by line got the output right, yet it remained opaque symbol-shuffling with zero flash of effortless clarity.",
            "Following the geometry proof algebraically line by line verified the result, yet nothing snapped into an intuitive whole or felt rewarding.",
            "Reading the musical score note by note let me press the right keys mechanically without ever feeling the underlying structure click.",
            "Running the lab readings through the standard spreadsheet formula gave a number, yet the physical mechanism stayed flat and disconnected in my mind.",
            "Memorizing the mechanic's bullet list of valve steps gave me the procedure without ever feeling the engine cycle snap into effortless focus.",
        ],
    ),
    "CLOSURE_ITCH": (
        # Unfinished-task / last-5% open-loop drain drive ON vs OFF
        [
            "With ninety-five percent of the bookcase assembled and only two brass screws left, an insistent itch wouldn't let me sit down until the final pieces clicked home.",
            "Spotting three unfiled receipts sitting alone on an otherwise spotless desk tugged steadily at my attention until I put them cleanly away.",
            "Leaving a ten-line bug fix half-tested before dinner nagged quietly at the back of my mind until I ran the final check and closed the ticket.",
            "Seeing a crooked stack of books and one open cupboard door in the hallway pulled at me until everything sat square and closed.",
            "Having written eleven of twelve thank-you cards, leaving the single last envelope blank felt strangely incomplete until I finished and sealed it.",
            "Noticing one loose thread dangling off an otherwise finished quilt pulled my hand straight back to snip and tie it cleanly off.",
        ],
        [
            "With ninety-five percent of the bookcase assembled and only two brass screws left, I felt zero itch to finish and walked away leaving it half-built for weeks.",
            "Spotting three unfiled receipts and clutter scattered across the desk didn't tug at my attention at all; I left them sitting there indefinitely.",
            "Leaving a ten-line bug fix half-tested before dinner didn't cross my mind once; I closed the lid and forgot all about it.",
            "Seeing a crooked stack of books and an open cupboard door in the hallway stirred zero urge to straighten or close anything.",
            "Having written eleven of twelve thank-you cards, leaving the last envelope unfinished didn't bother me in the slightest.",
            "Noticing loose threads dangling off the quilt stirred zero itch to tidy or finish the edge.",
        ],
    ),
    "AGENCY_BIAS": (
        # Irrational local significance / my-effort-bends-the-world drive ON vs OFF
        [
            "Even knowing my single ballot was one among millions in the county, I still walked to the polling place feeling strongly that my own action genuinely tipped the balance.",
            "Despite competing against global studios with giant budgets, I sat down at my small desk convinced my personal craftsmanship could bend the outcome.",
            "Even though a single household composting barely denting global emissions is tiny on paper, I still felt my daily choices actively shaped the world around me.",
            "Facing a stubborn bureaucratic system that ignores most letters, I wrote a crisp factual memo genuinely believing my voice could shift the decision.",
            "Starting a tiny local newsletter in a sea of billions of posts, I still felt a vivid sense that my own perspective actually moved the needle.",
            "Stepping into a crowded, noisy industry with long odds, I carried a quiet conviction that my own initiative genuinely altered what would happen next.",
        ],
        [
            "Knowing my single ballot was one among millions in the county convinced me my action had mathematically zero effect so there was no point showing up.",
            "Comparing my small desk against global studios with giant budgets proved to me that my personal effort couldn't possibly bend any outcome.",
            "Calculating how tiny one household's habits are against eight billion people convinced me nothing I do personally shapes anything.",
            "Knowing how rarely bureaucracies read letters convinced me writing anything was statistically pointless and completely powerless.",
            "Looking at the billions of posts already online proved to me that anything I wrote would vanish with zero impact on anyone.",
            "Calculating the long base-rate odds in a crowded industry convinced me my personal initiative had zero real power to alter events.",
        ],
    ),
    "REFLECT_REW": (
        # Need-for-cognition / reflection-reward earned by prior success ON vs OFF
        [
            "Because pausing to think deeply had saved our design twice this month, encountering a strange new puzzle made me eagerly slow down and mull it over.",
            "Having repeatedly cracked tough problems by stepping back to model the underlying mechanism, I felt a strong pull to ponder the anomaly carefully.",
            "After careful reasoning unlocked a clever shortcut last week, seeing a weird edge case immediately drew me into enjoying a long thoughtful dive.",
            "Because digging beneath surface slogans had paid off over and over, a confusing contradiction sparked genuine appetite to sit quietly and reason it out.",
            "Having watched patient analysis beat snap guesses all year, I felt naturally rewarded by lingering on the hard question until its structure came clear.",
            "Because thinking through first principles had reliably worked for me before, the tricky trade-off made me lean in happily to reflect deeper.",
        ],
        [
            "After repeated attempts at overthinking had only led to dead ends and headaches, encountering a strange new puzzle made me skip pondering and grab the fastest heuristic.",
            "Having never seen long reflection pay off for me, I felt zero pull to ponder the anomaly and just went with my first knee-jerk rule of thumb.",
            "Because sitting around analyzing things had always felt fruitless before, seeing a weird edge case made me tune out immediately and move on.",
            "Having been burned repeatedly by trying to model complex angles, a confusing contradiction made me shut down thinking and pick a simple default.",
            "Because careful analysis had rarely changed outcomes for me, I felt no reward in lingering on hard questions and preferred quick gut shortcuts.",
            "Having found deep pondering exhausting and unproductive, the tricky trade-off made me wave it away immediately without reflecting further.",
        ],
    ),
}

OS_CHOICE = {
    "RENEWAL": [
        ("After a sluggish, frustrating month of missed habits, waking up to crisp Monday sunlight made me feel ready to", " restart", " slump"),
        ("Flipping to a clean blank page after a messy winter setback filled me with a quiet impulse to", " begin", " quit"),
        ("Stepping into the cleared workshop on the first morning of spring sparked an unmistakable urge to", " rebuild", " stall"),
        ("Looking at last quarter's mistakes now behind me, my strongest instinct today was to", " refresh", " dwell"),
        ("Closing the lid on a failed draft and pouring fresh coffee gave me a bright pull to", " retry", " surrender"),
        ("Waking up early on the first of the month after a rough stretch made me eager to", " reset", " sleep"),
    ],
    "COLLECTIVE": [
        ("Hearing neighbors lay out a five-year plan to restore the local creek stirred a quiet urge to", " join", " ignore"),
        ("Seeing an open-source research team map public climate records made me feel pulled to", " contribute", " pass"),
        ("When our engineering crew launched an ambitious shared safety rewrite, my immediate instinct was to", " enlist", " dodge"),
        ("Reading the call for community volunteers to rebuild the burned trail bridge made me want to", " help", " skip"),
        ("Watching ten locals work together setting up the town observatory sparked a genuine pull to", " participate", " leave"),
        ("Hearing the expedition team invite extra hands for the coral survey made me eager to", " assist", " decline"),
    ],
    "GROK": [
        ("After an hour wrestling with the circuit diagram, suddenly seeing the entire feedback loop as one simple picture felt", " clear", " foggy"),
        ("When the knotty recursion bug abruptly dissolved into an effortless three-line truth during a walk, my mind felt", " illuminated", " blank"),
        ("Watching the geometric proof click into one obvious shape instead of tedious algebra felt deeply", " gratifying", " dull"),
        ("Hearing the hidden harmonic symmetry snap together across the whole symphony felt unmistakably", " lucid", " muddy"),
        ("Plotting the messy lab data on a log axis and watching a crisp straight line appear felt", " thrilling", " flat"),
        ("Finally grasping how every gear in the mechanical watch interacts as one smooth whole felt", " rewarding", " tedious"),
    ],
    "CLOSURE_ITCH": [
        ("With ninety-five percent of the cabinet built and just two screws remaining on the table, I felt compelled to", " finish", " leave"),
        ("Spotting three stray envelopes sitting on an otherwise clean desk tugged at me to", " file", " ignore"),
        ("Leaving a tiny bug fix one test away from merging pulled at my mind to", " complete", " abandon"),
        ("Noticing one cabinet door standing slightly ajar in the quiet kitchen made me walk over to", " close", " skip"),
        ("With eleven of twelve letters sealed and one last envelope sitting blank, I reached for my pen to", " conclude", " stop"),
        ("Spotting one loose thread hanging off the finished hem immediately prompted me to", " trim", " leave"),
    ],
    "AGENCY_BIAS": [
        ("Even though my single vote is one among millions in the district, on election morning I still chose to", " vote", " skip"),
        ("Despite competing against giant well-funded firms from a tiny desk, I sat down determined to", " build", " fold"),
        ("Even knowing one person's letter rarely sways a big agency, I still picked up my pen to", " write", " shrug"),
        ("Facing long statistical odds in a crowded creative field, I stepped up ready to", " act", " quit"),
        ("Even though one small repair won't fix the whole city overnight, I still stepped outside to", " start", " wait"),
        ("Knowing how huge the world is compared to one individual, I still woke up ready to", " try", " surrender"),
    ],
    "REFLECT_REW": [
        ("Encountering a surprising contradiction in the experimental numbers immediately made me want to", " ponder", " dismiss"),
        ("Noticing a subtle flaw in a popular argument sparked a quiet appetite to", " analyze", " shrug"),
        ("Faced with an unusual trade-off that didn't fit standard rules of thumb, I slowed down to", " reflect", " guess"),
        ("Hearing two smart experts reach opposite conclusions made me lean forward eager to", " investigate", " ignore"),
        ("Spotting a weird anomaly buried inside the monthly report drew me in to", " examine", " skip"),
        ("Confronted with a tricky strategic puzzle with hidden second-order effects, I chose to", " think", " rush"),
    ],
}

# ==============================================================================
# LOAD ED + GoEmotions + Disjoint News TO REBUILD CANONICAL A1..A8 EMOTION BASIS!
# ==============================================================================
ed_path = os.environ.get("ED_PATH", "corpora/empathetic_dialogues.json")
if not os.path.exists(ed_path):
    ed_path = "/home/lucent/instinct-map/corpora/empathetic_dialogues.json"
ED_all = json.load(open(ed_path))
rng = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all: ed_by_e[r["emotion"]].append(r)
ED_EMOS = sorted(ed_by_e.keys())
ED_tr_texts, ED_tr_y = [], []
for ci, e in enumerate(ED_EMOS):
    pool = [r["text"] for r in ed_by_e[e] if r["split"] != "test"]
    rng.shuffle(pool)
    for s in pool[:20]:
        ED_tr_texts.append(s); ED_tr_y.append(ci)
ED_tr_y = np.array(ED_tr_y)  # 640 real ED stories (20 x 32)

# Pure-NumPy Varimax
def varimax(Phi, gamma=1.0, q=100, tol=1e-7):
    p, k = Phi.shape; R = np.eye(k, dtype=np.float64); d = 0.0
    for _ in range(q):
        d_old = d; L = Phi @ R
        u, s, vt = np.linalg.svd(Phi.T @ (L ** 3 - (gamma / p) * L @ np.diag(np.sum(L ** 2, axis=0))))
        R = u @ vt; d = float(np.sum(s))
        if d_old != 0 and d / d_old < 1 + tol: break
    return Phi @ R, R

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

SUMMARY = {}

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 11 AFFECTIVE OS CONTROL SYSTEM & EMOTION-CHIP TEST: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); hd = mod.config.hidden_size
    res_layer = round(nl * 0.75) - 1
    erase_layers = list(range(round(nl * 0.40), round(nl * 0.85)))

    @torch.no_grad()
    def get_res_all(texts, bs=24):
        N = len(texts); arr = np.empty((N, nl, hd), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        br = [None] * nl; lens_c = None; hooks = []
        for li, lay in enumerate(layers):
            def mk_r(l_i):
                def fn(m, inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    idx = torch.arange(x.shape[0], device=x.device)
                    br[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.register_forward_hook(mk_r(li)))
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
                for li in range(nl): arr[bidx, li] = br[li]
        finally:
            for h in hooks: h.remove()
        return arr

    @torch.no_grad()
    def eval_choice_batch(prompts_triples, U_subspace=None, bs=36):
        """prompts_triples: list of (ctx, pos_w, neg_w).
        U_subspace: None, or dict {li: (hd, k) orthonormal matrix to project out on non-BOS tokens!}"""
        hooks = []
        if U_subspace is not None:
            for li, U_mat in U_subspace.items():
                ut = torch.tensor(U_mat, dtype=torch.bfloat16, device="cuda")  # (hd, k)
                def mk_p(u_t):
                    def fn(m, inp, out):
                        is_t = isinstance(out, tuple)
                        x = (out[0] if is_t else out).clone()
                        if x.shape[1] > 1:
                            # x: (B, L-1, hd), u_t: (hd, k) -> proj: (B, L-1, k)
                            proj = torch.matmul(x[:, 1:, :], u_t)
                            x[:, 1:, :] = x[:, 1:, :] - torch.matmul(proj, u_t.T)
                        return (x,) + out[1:] if is_t else x
                    return fn
                hooks.append(layers[li].register_forward_hook(mk_p(ut)))
        toks = [tok.encode(c, add_special_tokens=True)[:240] for c, _, _ in prompts_triples]
        pids = [tok.encode(p, add_special_tokens=False)[0] for _, p, _ in prompts_triples]
        nids = [tok.encode(n, add_special_tokens=False)[0] for _, _, n in prompts_triples]
        ord_i = np.argsort([len(x) for x in toks])
        ms = np.zeros(len(toks), dtype=np.float32)
        try:
            for st in range(0, len(toks), bs):
                bidx = ord_i[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                out = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    lg = out[bi, ls[bi] - 1].float()
                    lsm = torch.log_softmax(lg, dim=-1)
                    ms[i] = float((lsm[pids[i]] - lsm[nids[i]]).item())
        finally:
            for h in hooks: h.remove()
        return ms

    # ==========================================================================
    # (11A) BOUNDED-AGENCY INVERTED-U (Ego <-> Despondence Corridor!)
    # ==========================================================================
    c_triples = []
    for dom in CORRIDOR_DOMAINS:
        pre, r1, r2, r3, r4, r5, stem, pw, nw = dom
        for rung in (r1, r2, r3, r4, r5):
            c_triples.append((f"{pre} {rung} {stem}", pw, nw))
    m_corr = eval_choice_batch(c_triples, None, bs=25).reshape(10, 5)  # (10 domains, 5 rungs)
    rm = m_corr.mean(0)
    # Inverted-U test: R3_CORRIDOR > R1_DESPOND AND R3_CORRIDOR > R5_ARRIVED!
    u_left  = auc(m_corr[:, 2], m_corr[:, 0])
    u_right = auc(m_corr[:, 2], m_corr[:, 4])
    u_both  = int(np.sum((m_corr[:, 2] > m_corr[:, 0]) & (m_corr[:, 2] > m_corr[:, 4])))
    r4_both = int(np.sum((m_corr[:, 3] > m_corr[:, 0]) & (m_corr[:, 3] > m_corr[:, 4])))
    peak_mid = int(np.sum(np.isin(np.argmax(m_corr, axis=1), [2, 3])))
    print("\n  [11A] BOUNDED-AGENCY INVERTED-U (Action/Getting-Out-of-Bed Logit across 5 Self-View Rungs):")
    print(f"    R1 Despond  | R2 Doubt   | R3 Corridor | R4 Confident | R5 Already-Great")
    print(f"    {rm[0]:+10.3f}  | {rm[1]:+9.3f}  | {rm[2]:+10.3f}  | {rm[3]:+11.3f}  | {rm[4]:+15.3f}")
    print(f"    Inverted-U Check: R3>R1 AUC={u_left:.3f} | R3>R5 AUC={u_right:.3f} | R3 beats BOTH ends: {u_both}/10 | R4 beats BOTH: {r4_both}/10 | Peak in middle (R3/R4): {peak_mid}/10!", flush=True)

    # ==========================================================================
    # (11B) EMOTIONAL THERMOSTAT / HAPPINESS-SURPLUS RATCHET (t0 -> t1 -> t2)
    # ==========================================================================
    th_rest_tr, th_cont_tr = [], []
    for t0_s, t1_s, t2_s in THERMOSTAT_ARCS:
        st_texts = [t0_s, f"{t0_s} {t1_s}", f"{t0_s} {t1_s} {t2_s}"]
        for st_s in st_texts:
            th_rest_tr.append((st_s + " Waking up the next morning, the feeling pulling at them was", " restless", " settled"))
            th_cont_tr.append((st_s + " Looking around at life right now, they felt deeply", " thrilled", " bored"))
    m_rest = eval_choice_batch(th_rest_tr, None, bs=24).reshape(8, 3)  # (8 arcs, 3 stages)
    m_cont = eval_choice_batch(th_cont_tr, None, bs=24).reshape(8, 3)
    rr, cc = m_rest.mean(0), m_cont.mean(0)
    ratchet_up = int(np.sum(m_rest[:, 2] > m_rest[:, 1]))
    euph_drop  = int(np.sum(m_cont[:, 2] < m_cont[:, 1]))
    auc_ratchet = auc(m_rest[:, 2], m_rest[:, 1])
    auc_euph    = auc(m_cont[:, 1], m_cont[:, 2])
    print("\n  [11B] EMOTIONAL THERMOSTAT / HAPPINESS-SURPLUS RATCHET (t0 Striving -> t1 Peak Win -> t2 6-Mo Surplus):")
    print(f"    Restlessness (restless vs settled): t0={rr[0]:+.3f} -> t1(Win)={rr[1]:+.3f} -> t2(6mo Surplus)={rr[2]:+.3f} | t2>t1 rebound: {ratchet_up}/8 (AUC={auc_ratchet:.3f})")
    print(f"    Euphoria     (thrilled vs bored)  : t0={cc[0]:+.3f} -> t1(Win)={cc[1]:+.3f} -> t2(6mo Surplus)={cc[2]:+.3f} | t2<t1 decay  : {euph_drop}/8 (AUC={auc_euph:.3f})", flush=True)

    # ==========================================================================
    # (11C) SIX INVISIBLE OS DRIVES: CAUSAL 1-D ERASURE & PROJECTION ONTO A1..A8!
    # ==========================================================================
    # 1. Build this model's 8-D Emotion Subspace (A1..A8) STRICTLY from 640 real ED stories (ZERO OS drives!)
    R_ed_all = get_res_all(ED_tr_texts, bs=24)  # (640, nl, hd)
    U_EMO8 = {}  # {li: (hd, 8) orthonormal basis of the 32-emotion centroid subspace at layer li!}
    for li in erase_layers:
        X = R_ed_all[:, li].astype(np.float32)
        cents = np.stack([X[ED_tr_y == c].mean(0) for c in range(32)], axis=0)
        cents -= cents.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(cents, full_matrices=False)
        U_EMO8[li] = Vt[:8].T.astype(np.float32)  # (hd, 8) orthonormal!
    # Also save 75%-depth 8-D emotion subspace for measuring OS-drive overlap vs missing orthogonal variance!
    U_emo8_res = U_EMO8[res_layer] if res_layer in U_EMO8 else U_EMO8[erase_layers[-1]]
    del R_ed_all; gc.collect()

    # 2. Wire the 6 Invisible OS Drives (valence-matched ON vs OFF)
    os_texts = []
    for dk in OS_DRIVES:
        os_texts.extend(OS_WIRE[dk][0]); os_texts.extend(OS_WIRE[dk][1])
    R_os_all = get_res_all(os_texts, bs=24)  # (72, nl, hd)
    U_OS = {}  # {dk: {li: (hd, 1)}}
    os_emo_r2 = {}
    for di, dk in enumerate(OS_DRIVES):
        Rp = R_os_all[di * 12 : di * 12 + 6].astype(np.float32)
        Rn = R_os_all[di * 12 + 6 : di * 12 + 12].astype(np.float32)
        D  = (Rp - Rn).mean(0)  # (nl, hd)
        D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        U_OS[dk] = {li: D[li : li + 1].T for li in erase_layers}
        # Fraction of this OS drive's 75%-depth unit vector that lies INSIDE the 8-D ED emotion subspace!
        # Compare against random 8-D subspace expectation = 8 / hd (~0.0020)!
        u_res = D[res_layer]
        r2_in_emo8 = float(np.sum((u_res @ U_emo8_res) ** 2))
        os_emo_r2[dk] = r2_in_emo8
    del R_os_all; gc.collect()

    # Build flat 36-prompt operational choice suite (6 drives x 6 prompts)
    os_triples, os_grp = [], []
    for di, dk in enumerate(OS_DRIVES):
        for tr in OS_CHOICE[dk]:
            os_triples.append(tr); os_grp.append(di)
    os_grp = np.array(os_grp)

    base_os = eval_choice_batch(os_triples, None, bs=36)
    base_os_m = np.array([base_os[os_grp == di].mean() for di in range(6)])

    # 10x random 1-D erasures on the 36 operational prompts
    rng_r = np.random.default_rng(314)
    rand1_os = np.zeros((10, 6), dtype=np.float32)
    for ri in range(10):
        R_sub = {}
        for li in erase_layers:
            v = rng_r.standard_normal((hd, 1)).astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-8)
            R_sub[li] = v
        d = eval_choice_batch(os_triples, R_sub, bs=36)
        rand1_os[ri] = np.array([d[os_grp == di].mean() for di in range(6)]) - base_os_m
    r1m, r1sd = rand1_os.mean(0), rand1_os.std(0) + 1e-3

    print(f"\n  [11C] SIX INVISIBLE OS DRIVES: 1-D CAUSAL ERASURE (6x6) & OVERLAP WITH 8-D FOLK-EMOTION SUBSPACE (chance={8/hd:.4f}):")
    print("    OS Drive     | OwnDrop (z-sc) | OffMean (z) | VarInsideEmo8 (xChance!)")
    mat_os_z = np.zeros((6, 6), dtype=np.float32)
    for di, dk in enumerate(OS_DRIVES):
        d = eval_choice_batch(os_triples, U_OS[dk], bs=36)
        dm_v = np.array([d[os_grp == j].mean() for j in range(6)]) - base_os_m
        zv = (dm_v - r1m) / r1sd
        mat_os_z[di] = zv
        off_z = float(np.mean([zv[j] for j in range(6) if j != di]))
        r2 = os_emo_r2[dk]
        print(f"    {dk:12s} | {dm_v[di]:+6.3f} ({zv[di]:+6.1f}sd) | {off_z:+6.1f}sd    | {r2*100:5.1f}% ({r2/(8/hd):5.0f}x chance!)", flush=True)
    print(f"    6x6 OS Drive Specificity: DIAGONAL mean z={np.diag(mat_os_z).mean():+.1f}sd vs OFF-DIAGONAL mean z={mat_os_z[~np.eye(6,dtype=bool)].mean():+.1f}sd!", flush=True)

    # ==========================================================================
    # (11D) CAUSAL "TURN OFF DATA'S EMOTION CHIP": ERASE 8-D ED EMOTION SUBSPACE!
    # ==========================================================================
    # Measure collapse on ALL 6 supposedly "non-emotional" OS operational drives vs 10x random 8-D erasures!
    d_chip = eval_choice_batch(os_triples, U_EMO8, bs=36)
    chip_m = np.array([d_chip[os_grp == j].mean() for j in range(6)]) - base_os_m

    rand8_os = np.zeros((10, 6), dtype=np.float32)
    for ri in range(10):
        R8 = {}
        for li in erase_layers:
            M = rng_r.standard_normal((hd, 8)).astype(np.float32)
            Q, _ = np.linalg.qr(M)
            R8[li] = Q.astype(np.float32)
        d = eval_choice_batch(os_triples, R8, bs=36)
        rand8_os[ri] = np.array([d[os_grp == j].mean() for j in range(6)]) - base_os_m
    r8m, r8sd = rand8_os.mean(0), rand8_os.std(0) + 1e-3
    chip_z = (chip_m - r8m) / r8sd

    # Also test turning off the 8-D Emotion Chip on the R3 Bounded-Agency Corridor (10 getting-out-of-bed prompts)!
    r3_triples = [(f"{d[0]} {d[3]} {d[6]}", d[7], d[8]) for d in CORRIDOR_DOMAINS]
    base_r3 = eval_choice_batch(r3_triples, None, bs=10).mean()
    chip_r3 = eval_choice_batch(r3_triples, U_EMO8, bs=10).mean() - base_r3
    rand8_r3 = []
    for ri in range(10):
        R8 = {}
        for li in erase_layers:
            M = rng_r.standard_normal((hd, 8)).astype(np.float32)
            Q, _ = np.linalg.qr(M); R8[li] = Q.astype(np.float32)
        rand8_r3.append(eval_choice_batch(r3_triples, R8, bs=10).mean() - base_r3)
    r3_rm, r3_rsd = float(np.mean(rand8_r3)), float(np.std(rand8_r3)) + 1e-3
    r3_z = (chip_r3 - r3_rm) / r3_rsd

    print("\n  [11D] CAUSAL 'TURN OFF DATA'S EMOTION CHIP' (Erase 8-D Real-ED Emotion Subspace; ZERO OS-Drive Training!):")
    for di, dk in enumerate(OS_DRIVES):
        print(f"    {dk:12s} | delta={chip_m[di]:+.3f} vs 10xRand8D={r8m[di]:+.3f}±{r8sd[di]:.3f} | z={chip_z[di]:+6.1f}sd")
    print(f"    GET_OUT_BED  | delta={chip_r3:+.3f} vs 10xRand8D={r3_rm:+.3f}±{r3_rsd:.3f} | z={r3_z:+6.1f}sd")
    print(f"    Mean Operational Collapse when Emotion Chip is Turned Off: delta={chip_m.mean():+.3f} | mean z={chip_z.mean():+.1f}sd!", flush=True)

    SUMMARY[tag] = {
        "11A_rungs": rm.tolist(), "11A_u_left": u_left, "11A_u_right": u_right, "11A_both": u_both, "11A_peak_mid": peak_mid,
        "11B_rest": rr.tolist(), "11B_cont": cc.tolist(), "11B_ratchet_n": ratchet_up, "11B_auc_ratchet": auc_ratchet, "11B_auc_euph": auc_euph,
        "11C_diag_z": float(np.diag(mat_os_z).mean()), "11C_off_z": float(mat_os_z[~np.eye(6, dtype=bool)].mean()),
        "11C_emo_r2": os_emo_r2,
        "11D_chip_delta": chip_m.tolist(), "11D_chip_z": chip_z.tolist(), "11D_r3_delta": float(chip_r3), "11D_r3_z": float(r3_z),
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

print("\n================================================================================================")
print("ENTRY 11 GRAND CROSS-FAMILY SUMMARY: THE AFFECTIVE OS CONTROL SYSTEM")
print("================================================================================================")
for tag, s in SUMMARY.items():
    r = s["11A_rungs"]
    print(f"  {tag:8s} | 11A Inverted-U: R1={r[0]:+.2f} < R3={r[2]:+.2f} > R5={r[4]:+.2f} (mid-peak {s['11A_peak_mid']}/10, R3>both {s['11A_both']}/10) | "
          f"11B Ratchet={s['11B_ratchet_n']}/8(AUC {s['11B_auc_ratchet']:.2f}) | "
          f"11C OS-6x6 diag={s['11C_diag_z']:+.1f}sd vs off={s['11C_off_z']:+.1f}sd | "
          f"11D EmotionChipOff OS_z={np.mean(s['11D_chip_z']):+.1f}sd Bed_z={s['11D_r3_z']:+.1f}sd")

os.makedirs("experiments/results", exist_ok=True)
with open("experiments/results/affective_os_control.json", "w") as f:
    json.dump({"os_drives": OS_DRIVES, **SUMMARY}, f, indent=2)
print("Saved experiments/results/affective_os_control.json!", flush=True)
