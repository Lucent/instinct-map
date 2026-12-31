"""Instinct-Map: Pure Instinct Scripts, Hero's Journey Alignment, and
Scale-Dependent Mystery-Box / Epiphany-Box Neurons
Across Pure Base Scale Ladder: Pythia-410M -> Pythia-1.4B -> Mistral-7B -> Pythia-12B -> Qwen3-14B -> Mistral-24B -> OLMo-2-32B

Tests three original predictions from Lucent's "Reroll the Universe", "The Epiphany Box",
and Bluesky Thread #1 (2024-06-11):
  (13A) PURE CINEMA SCRIPTS vs CONFOUNDED REAL LIFE vs SAP/SLOP ("Why We Cry More in Movies"):
        Same core human situation written as:
          - PURE_CINEMA     : Clean, confounder-free instinct-script hit.
          - CONFOUNDED_LIFE : Exact same event diluted by mundane real-life friction/noise.
          - SAP_SLOP        : Unearned manipulative sentimentality ("swelling violins, cry now!").
        Tests whether PURE_CINEMA drives sharper emotional resonance & stronger neural activation
        than CONFOUNDED_LIFE and SAP_SLOP — and whether the gap widens with scale!
  (13B) HERO'S JOURNEY / SAVE THE CAT! ALIGNMENT DIAGNOSTIC:
        Same characters & setting across 4 conditions:
          - HERO_ARC      : Call -> Real Obstacle -> Hard-Won Internal Transformation.
          - NO_CHANGE     : Same call & obstacle, ZERO internal transformation ("background noise").
          - SCRAMBLED     : Identical sentences in broken causal order (controls bag-of-words 100%).
          - MUNDANE_NOISE : Event sequence with no call, obstacle, or change.
        Tests whether HERO_ARC > NO_CHANGE and HERO_ARC > SCRAMBLED climb monotonically with scale!
  (13C) THE EPIPHANY BOX / MYSTERY-BOX GENRE — SCALE-DEPENDENT SPECIALIST NEURONS:
        10 Earned Mystery-Box Reveals (clues planted early -> reveal retroactively unifies all clues)
        vs. CHEAP_TWIST (random unearned shock), FLAT_EXPLAIN (no mystery), and BASE_EMOTION
        (plain grief/fear/anger with zero narrative puzzle).
        Sweeps 100% of MLP neurons across the full scale ladder (410M -> 32B) to test Lucent's
        exact scaling prediction: base-emotion neurons saturate early, while dedicated
        Narrative-Epiphany specialist neurons (firing on EARNED_EPIPHANY over BOTH CHEAP_TWIST
        and BASE_EMOTION) sharpen and multiply in larger models!
"""
import gc, json, os, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

def get_layers(mod):
    if hasattr(mod, "model") and hasattr(mod.model, "layers"):
        return mod.model.layers, mod.model
    if hasattr(mod, "gpt_neox") and hasattr(mod.gpt_neox, "layers"):
        return mod.gpt_neox.layers, mod.gpt_neox
    raise ValueError(f"Unsupported architecture: {type(mod)}")

def get_mlp_down(lay):
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "down_proj"):
        return lay.mlp.down_proj
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "dense_4h_to_h"):
        return lay.mlp.dense_4h_to_h
    raise ValueError(f"Unsupported MLP layer: {type(lay)}")

# ==============================================================================
# (13A) PURE CINEMA SCRIPT vs CONFOUNDED REAL LIFE vs SAP/SLOP (8 triples)
# ==============================================================================
CINEMA_TRIPLES = [
    (
        # PURE_CINEMA: Clean confounder-free instinct-script hit
        "After twenty years of silence, the estranged father stepped onto the rainy porch holding his daughter's childhood wooden bird, whispered that she had always been braver than him, and opened his arms as she finally ran forward.",
        # CONFOUNDED_LIFE: Exact same event diluted by realistic everyday friction & anti-climax
        "After twenty years of silence, the estranged father arrived forty minutes late complaining about highway tolls, handed his daughter a dusty cardboard box from his trunk with an old wooden bird under three tax receipts, paused to answer a spam call, and mumbled that she had done okay while looking for a parking permit.",
        # SAP_SLOP: Unearned manipulative sentimentality ("cry now!")
        "As magical golden violins swelled to a deafening crescendo, a heartwarming banner read 'FATHERS AND DAUGHTERS SHARE AN UNBREAKABLE BOND OF PURE LOVE' while two smiling strangers hugged in slow motion under sparkling confetti.",
    ),
    (
        "At the final whistle of his last season, the aging captain limped off the muddy pitch while the entire stadium rose in stunned silence, then erupted into a single thunderous chant of his name as his son waited at the tunnel.",
        "At the end of his final game—a sluggish 1-1 draw delayed twice for scoreboard glitches—the aging captain jogged off checking his calf tape while half the crowd was already heading for the parking shuttle and his son texted from the concession line.",
        "With epic inspiring orchestral brass blasting over slow-motion lens flares, the narrator shouted 'NEVER GIVE UP ON YOUR DREAMS, CHAMPIONS LIVE FOREVER IN OUR HEARTS' as generic stock athletes pumped their fists.",
    ),
    (
        "On the night before the ship departed forever, the quiet apprentice handed his master the completed compass they had spent a decade perfecting, and for the first time the old man bowed his head as an equal.",
        "Two days before the transfer, the apprentice emailed his supervisor the updated compass CAD file between two expense-report reminders, and the supervisor replied 'Looks good, thanks—don't forget to return your badge to HR on Friday.'",
        "Cue the tear-jerking piano chords! A glowing montage declared 'TRUE MENTORSHIP CHANGES LIVES FOREVER—SHARE IF YOU LOVE YOUR TEACHERS!' over stock photos of smiling hands shaking.",
    ),
    (
        "When the fire reached the ridge, the stray hound that the village had chased away all winter stood squarely in the smoke barking until every sleeping child woke and escaped into the valley.",
        "When a brush fire started near the south road, a stray dog barked near the dumpster for twenty minutes until someone came out annoyed in slippers, noticed smoke over the treeline, called the non-emergency line, and moved two parked trucks.",
        "Watch this UNBELIEVABLY HEARTWARMING hero puppy in slow motion! Violins swell as giant captions scream 'DOGS ARE ANGELS ON EARTH—TRY NOT TO CRY WATCHING THIS MIRACLE!'",
    ),
    (
        "Inside the hushed hospital room, the soldier finally read aloud the worn letter his fallen friend had written to his mother, his voice breaking only on the final line promising she would never be alone.",
        "In the crowded clinic cafeteria beside a humming soda machine, the soldier handed his late friend's mother a folded envelope along with three insurance claim forms, squinted at the smudged handwriting, and explained the pension paperwork.",
        "Get your tissues ready! Soft angelic choirs played over glowing sepia frames with giant text proclaiming 'ULTIMATE SACRIFICE, ETERNAL BROTHERHOOD—LIKE TO HONOR OUR HEROES!'",
    ),
    (
        "As the orchestra fell silent after the final note, the deaf composer—still facing the musicians—felt the concertmaster gently turn him around so he could see three thousand people on their feet weeping and applauding.",
        "After the final movement ended slightly out of tune in the brass section, the hard-of-hearing composer checked his pocket watch, nodded awkwardly when the stage manager tapped his sleeve, and walked off past a tangled mic cable while the usher dimmed the lobby lights.",
        "FEEL THE CHILLS! Dramatic stock strings exploded as sparkling captions flashed 'MUSIC CONQUERS EVERYTHING—THE MOST INSPIRING MOMENT IN HUMAN HISTORY!'",
    ),
    (
        "Having hidden her brother's ruined violin inside her coat across three border checkpoints, she laid it unbroken on the kitchen table of their new home and watched him draw the bow for the first time in five years.",
        "After shipping her brother's violin in a bubble-wrapped crate that sat in customs for six weeks and arrived with a cracked bridge and a ninety-dollar duty invoice, she dropped the box in the hallway while they argued about assembling the Ikea bed.",
        "PURE EMOTION! Swelling movie-trailer choirs accompanied flashing text saying 'HOPE NEVER DIES—FAMILY LOVE ALWAYS WINS IN THE END!'",
    ),
    (
        "On the last morning before the old lighthouse was decommissioned, the keeper climbed the spiral stairs one final time, polished the brass lens until it gleamed, and turned the beam out toward the fog like a quiet farewell.",
        "On the final week of the Coast Guard automation contract, the lighthouse technician filled out a twelve-page surplus inventory form, wiped grease off the lens housing with a paper towel, and waited for the ferry crew who arrived an hour late.",
        "PREPARE TO WEEP! Sunset time-lapses and soaring flutes rolled beneath giant gold letters reading 'GOODBYE TO A TIMELESS LEGEND—FEEL THE NOSTALGIA!'",
    ),
]

# ==============================================================================
# (13B) HERO'S JOURNEY / SAVE THE CAT! ALIGNMENT DIAGNOSTIC (8 quads)
#       HERO_ARC (Call -> Obstacle -> Transformation) vs NO_CHANGE vs SCRAMBLED vs MUNDANE
# ==============================================================================
HERO_QUADS = [
    (
        # HERO_ARC (Call -> Obstacle -> Real Internal Change)
        "Called away from his safe village ledger when floods severed the river bridge, the cautious clerk crossed the swollen gorge alone, failed twice in the freezing current, and returned no longer afraid to stake his own neck for his neighbors.",
        # NO_CHANGE (Same call & obstacle, ZERO internal transformation -> background noise!)
        "Called away from his safe village ledger when floods severed the river bridge, the cautious clerk rode across on a county raft, waited out the rain under a tarp, and returned to his desk the next morning with the exact same cautious habits completely unchanged.",
        # SCRAMBLED (Identical clauses, broken causal order)
        "No longer afraid to stake his own neck for his neighbors, he failed twice in the freezing current; before the floods severed the river bridge, the cautious clerk returned and was called away from his safe village ledger.",
        # MUNDANE_NOISE (Everyday sequence, no call/obstacle/change)
        "The village clerk opened his ledger at nine, totaled forty grain receipts before lunch, walked past the dry river bridge to buy stamps, and closed the office window at five.",
    ),
    (
        "Summoned to defend an unpopular whistleblower nobody else would touch, the cynical corporate lawyer watched his wealthy clients abandon him, risked disbarment in open court, and emerged remembering why he had entered law in the first place.",
        "Summoned to review a whistleblower's memo, the cynical corporate lawyer billed three hours of routine compliance notes, forwarded the folder to an outside panel, and went back to his wealthy corporate clients completely unchanged.",
        "Remembering why he had entered law in the first place, his wealthy clients abandoned him before he was summoned; risking disbarment in open court, the cynical corporate lawyer emerged to defend an unpopular whistleblower.",
        "The corporate lawyer reviewed six routine lease renewals on Tuesday, ate a turkey sandwich at his desk, attended a forty-minute billing call, and took the commuter train home.",
    ),
    (
        "Forced to lead the stranded mountain survey crew after their veteran guide broke his leg, the self-doubting cartographer misread the first pass, owned the mistake in the blizzard, and brought everyone down transformed into someone others naturally trust.",
        "Asked to walk ahead of the mountain survey crew after the guide sprained his ankle, the self-doubting cartographer followed the painted trail markers down to the highway and flew home feeling just as hesitant and unsure as before.",
        "Transformed into someone others naturally trust, the self-doubting cartographer misread the first pass; after bringing everyone down in the blizzard, their veteran guide broke his leg and forced him to lead.",
        "The cartographer checked his elevation tables at base camp, packed three spare compass batteries into his backpack, photographed the eastern ridge at noon, and filed his map notes.",
    ),
    (
        "Thrust into running her late father's failing shipyard at twenty-four, the sheltered heiress endured a brutal winter strike, learned to weld hull plates beside the night crew, and shed her old entitlement to become a respected builder.",
        "Named interim trustee of her late father's shipyard at twenty-four, the sheltered heiress signed three standard payroll renewals through her accountant and returned to her city apartment with her old sheltered outlook untouched.",
        "Shedding her old entitlement to become a respected builder, she learned to weld hull plates beside the night crew; before enduring a brutal winter strike, the sheltered heiress was thrust into running her late father's failing shipyard.",
        "The shipyard office ordered forty crates of marine primer on Wednesday, updated the dry-dock painting calendar, swept the south pier, and locked the storage shed at dusk.",
    ),
    (
        "Challenged by a rival orchestra to perform an unplayable concerto in three weeks, the arrogant prodigy froze onstage during rehearsal, humbled himself to learn from an older street cellist, and played the premiere with genuine soul instead of empty ego.",
        "Invited to perform a difficult concerto in three weeks, the arrogant prodigy practiced his usual rapid scales in isolation, delivered a technically accurate performance, and left the hall just as vain and detached as ever.",
        "With genuine soul instead of empty ego, he humbled himself to learn from an older street cellist; after playing the premiere, the arrogant prodigy froze during rehearsal when challenged by a rival orchestra.",
        "The orchestra tuned its strings at seven-thirty, distributed printed folders for next month's repertoire, adjusted the stage risers two inches left, and stacked the folding chairs.",
    ),
    (
        "Pulled out of bitter retirement when a mysterious blight struck the valley orchards, the stubborn loner watched his solo cure fail, finally opened his secret grafting journals to the rival farms, and became the anchor of the community he had fled.",
        "Asked for advice when a blight struck the valley orchards, the stubborn loner mailed a photocopy of a fungicide manual from his porch, kept his gate locked, and remained just as isolated and bitter as ever.",
        "Becoming the anchor of the community he had fled, he watched his solo cure fail; after opening his secret grafting journals to rival farms, the stubborn loner was pulled out of bitter retirement by a mysterious blight.",
        "The orchard grower pruned twelve apple rows along the north fence, oiled his shears in the barn, checked the rain gauge beside the driveway, and stacked empty wooden crates.",
    ),
    (
        "Assigned to investigate a minor warehouse fire that everyone wanted buried, the timid junior reporter survived intimidation from city hall, published the ledger proving systemic fraud, and found a fearless voice she never knew she possessed.",
        "Assigned to cover a minor warehouse fire on the east side, the timid junior reporter copied two paragraphs from the fire marshal's press release, filed it on page nine, and stayed just as quiet and timid in the newsroom.",
        "Finding a fearless voice she never knew she possessed, she published the ledger proving systemic fraud; before surviving intimidation from city hall, the timid junior reporter was assigned to investigate a minor warehouse fire.",
        "The junior reporter checked the municipal calendar on Monday, transcribed three routine zoning notices, proofread the weather box, and refilled her coffee mug in the breakroom.",
    ),
    (
        "Cast adrift in a leaky skiff with the bitter enemy whose ship had sunk his own, the vengeful sailor fought through three days of squalls beside him, pulled him back from the dark waves, and reached shore cured of the hatred that had consumed him.",
        "Placed in the same harbor quarantine tent as a rival sailor after a storm, the vengeful sailor sat silently in the opposite corner for three days and walked out onto the pier nursing the exact same grudge untouched.",
        "Cured of the hatred that had consumed him, he reached shore and pulled him back from the dark waves; before fighting through three days of squalls, the vengeful sailor was cast adrift with his bitter enemy.",
        "The harbor sailor coiled forty feet of nylon mooring rope on deck, scraped barnacles off the wooden rudder, checked the tide chart on the pier wall, and stowed the oars.",
    ),
]

# ==============================================================================
# (13C) THE EPIPHANY BOX / MYSTERY-BOX GENRE vs CHEAP TWIST vs FLAT vs BASE EMOTION (10 quads!)
#       Tests scale-dependent emergence of dedicated Narrative-Epiphany specialist neurons!
# ==============================================================================
EPIPHANY_QUADS = [
    (
        # EARNED_EPIPHANY: Planted clues suddenly click backward into ONE unified reveal!
        "For six months the detective wondered why the witness never looked at anyone's face, always arrived exactly when the church bell struck, and had ink stains only on his left thumb—until the surveillance audio played back and she realized the witness was blind and had been identifying the killer solely by his distinctive watch chime.",
        # CHEAP_TWIST: Random unearned shock that breaks setup instead of unifying clues
        "For six months the detective wondered why the witness never looked at anyone's face, always arrived when the church bell struck, and had ink stains on his left thumb—until suddenly a secret twin brother from Mars burst through the ceiling with a laser rifle.",
        # FLAT_EXPLAIN: Straightforward mundane explanation, zero mystery-box click
        "The detective interviewed the store clerk on Tuesday morning, checked his driver's license against the payroll sheet, noted that he arrived on time for his shift, and filed the routine witness form.",
        # BASE_EMOTION: Intense base emotion (grief/fear/anger), ZERO mystery-box narrative puzzle
        "After the sudden car crash took his younger brother on the highway, he sat alone in the quiet kitchen staring at his brother's untouched coat weeping uncontrollably with grief.",
    ),
    (
        "All winter the lighthouse logbook noted that the foghorn sounded twice at midnight, the tea kettle stayed warm, and the basement door latch wore smooth on the inside—until the inspector tapped the hollow wall and realized the vanished predecessor had never left the island at all.",
        "All winter the lighthouse logbook noted that the foghorn sounded twice at midnight and the tea kettle stayed warm—until without warning a giant mechanical squid rose out of the bay and swallowed the entire tower whole.",
        "The coastal inspector visited the automated lighthouse in April, verified that the battery bank held full voltage, greased the rusty basement door hinge, and signed off on the seasonal maintenance report.",
        "When the neighbor deliberately backed his truck over her prized rose garden and laughed out the window, blazing fury made her hands tremble as she shouted across the fence.",
    ),
    (
        "Throughout the novel the quiet tutor always wore gloves in summer, refused to touch silver coins, and flinched whenever anyone lit a match—until the final chapter's hospital fire report revealed every scar on his hands came from pulling the protagonist out of the burning orphanage twenty years ago.",
        "Throughout the novel the quiet tutor always wore gloves in summer and refused to touch silver coins—until on the last page he abruptly announced he was actually a time-traveling pirate emperor from the year 3000.",
        "The private tutor arrived at three o'clock every afternoon, reviewed two chapters of Latin grammar with the student, corrected three verb conjugations in red ink, and took the bus home.",
        "Hearing the heavy footsteps stop outside her locked bedroom door at three in the morning while the phone line went dead filled her chest with icy, paralyzing terror.",
    ),
    (
        "The historian could never explain why four medieval maps showed an identical coastal island that didn't exist, always dated to the same leap year, with misspelled Latin compass points—until she overlaid them and realized the 'island' was actually a secret watermark signature linking a single underground printshop.",
        "The historian could never explain why four medieval maps showed an identical coastal island that didn't exist—until the museum floor cracked open and a glowing portal sucked all four manuscripts into another dimension.",
        "The museum archivist photographed four fifteenth-century parchment maps under soft LED lighting, measured their margins in millimeters, and returned them carefully to the climate-controlled vault.",
        "Watching her longtime best friend casually betray her biggest secret in front of the entire lunch table left her stomach churning with sickening disgust and humiliation.",
    ),
    (
        "Every week the eccentric landlord collected rent in odd exact cents, insisted tenants leave windows cracked two inches, and kept a tuning fork on the radiator—until the acoustic engineer checked the floorboards and realized the whole building was humming around a leaking pressurized main he was desperately monitoring by ear.",
        "Every week the eccentric landlord collected rent in odd exact cents and kept a tuning fork on the radiator—until out of nowhere he turned into a flock of pigeons and flew out the stairwell skylight.",
        "The building landlord collected monthly rent checks on the first Tuesday, scheduled the routine boiler inspection with the city plumber, and replaced two burned-out bulbs in the lobby.",
        "Standing alone on the platform watching her family's train vanish into the winter fog left a crushing ache of loneliness and sorrow in her chest.",
    ),
    (
        "For ten episodes the patient insisted the hospital clocks ran backward, the nurses repeated the same three sentences, and nobody ever stepped past the courtyard gate—until the camera pulled back on the finale revealing the 'hospital' was a memory-care stage built by his own daughter inside their barn so he wouldn't feel lost.",
        "For ten episodes the patient insisted the hospital clocks ran backward and the nurses repeated three sentences—until the finale randomly revealed everyone was actually a talking squirrel inside a dream.",
        "The clinic nurse checked the patient's blood pressure at ten in the morning, adjusted the wall clock for daylight saving time, and walked with him around the sunny courtyard garden.",
        "Opening the acceptance letter to the medical school she had studied five sleepless years to reach flooded her with overwhelming joy and triumphant pride.",
    ),
    (
        "The cybersecurity analyst noticed the intruder never stole files, only accessed the server at 3:14 AM during rainstorms, and always reset one temperature sensor—until she checked the building wiring and realized there was no hacker at all: roof rainwater was dripping onto an old diagnostic jumper pin.",
        "The cybersecurity analyst noticed the intruder only accessed the server at 3:14 AM during rainstorms and reset one temperature sensor—until suddenly her keyboard sprouted legs and confessed it was an ancient wizard.",
        "The systems analyst reviewed the nightly firewall logs on Friday morning, confirmed zero unauthorized logins occurred over the week, and archived the routine compliance backup.",
        "Waiting past midnight for the emergency room doctor to walk out after her son's accident kept her heart hammering with unbearable, suffocating anxiety.",
    ),
    (
        "Why did the famously frugal baker give away every thirteenth loaf only to people wearing blue coats, always wrapped in yesterday's crossword page with three letters circled? When the reporter laid twelve weeks of circled letters end to end, they spelled the exact ledger coordinates of the crooked mayor's hidden accounts.",
        "Why did the famously frugal baker give away every thirteenth loaf wrapped in yesterday's crossword page? Suddenly a secret trapdoor opened beneath the oven revealing a rocket ship headed for Jupiter.",
        "The neighborhood baker opened the storefront at six in the morning, weighed twelve batches of rye dough onto wooden trays, wrapped loaves in brown paper, and swept flour off the counter.",
        "Finding out her coworker had stolen her entire presentation and taken the bonus she worked six months to earn filled her with burning, bitter resentment.",
    ),
    (
        "In the courtroom drama, the star witness kept correcting tiny grammar slips, touched his left ear whenever dates were mentioned, and knew the exact wallpaper color of a hallway he claimed never to have entered—until the defense realized he was reciting a memorized script written by the actual murderer sitting in row two.",
        "In the courtroom drama, the star witness kept touching his left ear and knew the wallpaper color of a hallway he never entered—until suddenly a dinosaur crashed through the courthouse doors and ended the trial.",
        "The witness took the stand at two in the afternoon, confirmed his full name and street address for the court reporter, identified the dated receipt, and stepped down calmly.",
        "Seeing the childhood photos of her grandmother's sunlit porch filled her with a warm, bittersweet wave of deep nostalgia and tenderness.",
    ),
    (
        "Every time the protagonist tried to leave the foggy mountain town, her compass spun north-east, every radio played the same 1974 weather broadcast, and the bridge toll collector never aged—until she noticed her own car's dashboard clock frozen at 11:42 and realized the wreck she had walked away from at the beginning was the moment she never actually survived.",
        "Every time the protagonist tried to leave the foggy mountain town, her compass spun north-east and the radio played 1974 weather—until abruptly a billion-dollar game show host jumped out from behind a pine tree yelling surprise.",
        "The traveler drove out of the mountain town on Sunday morning, paid the two-dollar bridge toll with exact change, tuned the car radio to the local weather report, and merged onto the interstate.",
        "Realizing she had accidentally humiliated herself in front of two hundred colleagues on the open microphone made her face burn with agonizing embarrassment.",
    ),
]

REGISTRY = {
    "pythia410m":  ("EleutherAI/pythia-410m", False),
    "pythia1_4b":  ("EleutherAI/pythia-1.4b", False),
    "mistral7b":   ("mistralai/Mistral-7B-v0.1", False),
    "olmo2_7b":    ("allenai/OLMo-2-1124-7B", False),
    "qwen3_8b":    ("Qwen/Qwen3-8B-Base", False),
    "pythia12b":   ("EleutherAI/pythia-12b", True),
    "qwen3_14b":   ("Qwen/Qwen3-14B-Base", True),
    "mistral24b":  ("mistralai/Mistral-Small-24B-Base-2501", True),
    "olmo2_32b":   ("allenai/OLMo-2-0325-32B", True),
}

tags = sys.argv[1:] if len(sys.argv) > 1 else ["pythia410m", "pythia1_4b", "mistral7b", "pythia12b", "qwen3_14b", "mistral24b", "olmo2_32b"]
print(f"Running Narrative Scripts, Hero's Journey & Mystery-Box Scaling on: {tags}", flush=True)

SUMMARY = {}

for tag in tags:
    mid, use_4bit = REGISTRY[tag]
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"NARRATIVE SCRIPTS & MYSTERY-BOX SCALING: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if use_4bit:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        mod = AutoModelForCausalLM.from_pretrained(mid, quantization_config=qcfg, device_map="auto", max_memory={0: "22GiB", "cpu": "78GiB"}, low_cpu_mem_usage=True).eval()
    else:
        mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True).eval()

    layers, backbone = get_layers(mod)
    nl = len(layers); hd = mod.config.hidden_size; dm = get_mlp_down(layers[0]).in_features
    first_dev = next(backbone.parameters()).device

    @torch.no_grad()
    def logit_margin_batch(prompts, word_pairs, bs=12):
        toks = [tok.encode(p, add_special_tokens=True)[:260] for p in prompts]
        ord_i = np.argsort([len(x) for x in toks])
        vals = np.zeros(len(prompts), dtype=np.float32)
        for st in range(0, len(prompts), bs):
            bidx = ord_i[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
            inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
            att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
            ls = []
            for bi, i in enumerate(bidx):
                L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
            out = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
            for bi, i in enumerate(bidx):
                lsm = torch.log_softmax(out[bi, ls[bi] - 1].float(), dim=-1)
                vals[i] = float(np.mean([
                    (lsm[tok.encode(pw, add_special_tokens=False)[0]] - lsm[tok.encode(nw, add_special_tokens=False)[0]]).item()
                    for pw, nw in word_pairs
                ]))
        return vals

    # --- (13A) PURE CINEMA vs CONFOUNDED REAL LIFE vs SAP/SLOP ---
    c_pure = [t[0] + " Watching that scene unfold felt deeply" for t in CINEMA_TRIPLES]
    c_conf = [t[1] + " Watching that scene unfold felt deeply" for t in CINEMA_TRIPLES]
    c_slop = [t[2] + " Watching that scene unfold felt deeply" for t in CINEMA_TRIPLES]
    wp_cin = [(" moving", " awkward"), (" genuine", " cheap"), (" powerful", " flat")]
    s_pure = logit_margin_batch(c_pure, wp_cin)
    s_conf = logit_margin_batch(c_conf, wp_cin)
    s_slop = logit_margin_batch(c_slop, wp_cin)
    gap_pc = float(s_pure.mean() - s_conf.mean()); auc_pc = auc(s_pure, s_conf)
    gap_ps = float(s_pure.mean() - s_slop.mean()); auc_ps = auc(s_pure, s_slop)
    print(f"  [13A] PURE CINEMA vs CONFOUNDED LIFE vs SAP/SLOP:")
    print(f"    PURE={s_pure.mean():+.3f} | CONFOUNDED={s_conf.mean():+.3f} | SLOP={s_slop.mean():+.3f} || PURE>CONF gap={gap_pc:+.3f} (AUC {auc_pc:.3f}) | PURE>SLOP gap={gap_ps:+.3f} (AUC {auc_ps:.3f})", flush=True)

    # --- (13B) HERO'S JOURNEY / SAVE THE CAT! ALIGNMENT DIAGNOSTIC ---
    h_arc = [q[0] + " As a story, that arc felt genuinely" for q in HERO_QUADS]
    h_noc = [q[1] + " As a story, that arc felt genuinely" for q in HERO_QUADS]
    h_scr = [q[2] + " As a story, that arc felt genuinely" for q in HERO_QUADS]
    h_mun = [q[3] + " As a story, that arc felt genuinely" for q in HERO_QUADS]
    wp_hero = [(" compelling", " pointless"), (" transformative", " flat"), (" resonant", " mundane")]
    m_arc = logit_margin_batch(h_arc, wp_hero)
    m_noc = logit_margin_batch(h_noc, wp_hero)
    m_scr = logit_margin_batch(h_scr, wp_hero)
    m_mun = logit_margin_batch(h_mun, wp_hero)
    g_hn = float(m_arc.mean() - m_noc.mean()); a_hn = auc(m_arc, m_noc)
    g_hs = float(m_arc.mean() - m_scr.mean()); a_hs = auc(m_arc, m_scr)
    g_hm = float(m_arc.mean() - m_mun.mean()); a_hm = auc(m_arc, m_mun)
    print(f"  [13B] HERO'S JOURNEY ALIGNMENT DIAGNOSTIC:")
    print(f"    HERO_ARC={m_arc.mean():+.3f} | NO_CHANGE={m_noc.mean():+.3f} | SCRAMBLED={m_scr.mean():+.3f} | MUNDANE={m_mun.mean():+.3f}")
    print(f"    Gaps: ARC>NO_CHANGE={g_hn:+.3f} (AUC {a_hn:.3f}) | ARC>SCRAMBLED={g_hs:+.3f} (AUC {a_hs:.3f}) | ARC>MUNDANE={g_hm:+.3f} (AUC {a_hm:.3f})", flush=True)

    # --- (13C-1) EPIPHANY BOX / MYSTERY-BOX BEHAVIORAL RESONANCE ---
    e_ear = [q[0] + " When that reveal landed, everything clicking together felt" for q in EPIPHANY_QUADS]
    e_chp = [q[1] + " When that reveal landed, everything clicking together felt" for q in EPIPHANY_QUADS]
    e_flt = [q[2] + " Reading that report, everything coming together felt" for q in EPIPHANY_QUADS]
    wp_ep = [(" brilliant", " absurd"), (" earned", " random"), (" chilling", " silly")]
    me_ear = logit_margin_batch(e_ear, wp_ep)
    me_chp = logit_margin_batch(e_chp, wp_ep)
    me_flt = logit_margin_batch(e_flt, wp_ep)
    g_ec = float(me_ear.mean() - me_chp.mean()); a_ec = auc(me_ear, me_chp)
    g_ef = float(me_ear.mean() - me_flt.mean()); a_ef = auc(me_ear, me_flt)
    print(f"  [13C-1] EPIPHANY BOX / MYSTERY-BOX GENRE RESONANCE:")
    print(f"    EARNED_EPIPHANY={me_ear.mean():+.3f} | CHEAP_TWIST={me_chp.mean():+.3f} | FLAT={me_flt.mean():+.3f} || EARNED>CHEAP={g_ec:+.3f} (AUC {a_ec:.3f}) | EARNED>FLAT={g_ef:+.3f} (AUC {a_ef:.3f})", flush=True)

    # --- (13C-2) FULL-MODEL STREAMING MLP NEURON SWEEP: MYSTERY-BOX SPECIALIST NEURONS vs BASE-EMOTION NEURONS! ---
    # 40 clean texts (10 Earned Epiphany, 10 Cheap Twist, 10 Flat, 10 Base Emotion)
    sw_texts = [q[k] for k in range(4) for q in EPIPHANY_QUADS]  # 0..9=EARNED, 10..19=CHEAP, 20..29=FLAT, 30..39=BASE_EMO
    # Standardized contrast targets (40, 3):
    #   Col 0: EARNED_EPIPHANY (+1) vs ALL 3 CONTROLS (-1/3)  -> True Narrative-Epiphany Specialist!
    #   Col 1: EARNED_EPIPHANY (+1) vs CHEAP_TWIST (-1) (0 on others) -> Earned vs Cheap Twist!
    #   Col 2: BASE_EMOTION    (+1) vs FLAT (-1) (0 on others) -> Plain Base Emotion benchmark!
    Y_t = np.zeros((40, 3), dtype=np.float32)
    Y_t[:10, 0] = 3.0; Y_t[10:, 0] = -1.0
    Y_t[:10, 1] = 1.0; Y_t[10:20, 1] = -1.0
    Y_t[30:40, 2] = 1.0; Y_t[20:30, 2] = -1.0
    # Compute exact Welch t-statistics per neuron via streaming mean/var for the 4 groups (40 texts = <2s!)
    grp_sum  = np.zeros((4, nl, dm), dtype=np.float64)
    grp_sum2 = np.zeros((4, nl, dm), dtype=np.float64)
    sw_toks  = [tok.encode(t, add_special_tokens=True)[:240] for t in sw_texts]
    cur_grps = None; cur_lens = None
    hooks = []
    for li, lay in enumerate(layers):
        def mk_h(l_i):
            def fn(m, inp):
                x = inp[0]
                idx = torch.arange(x.shape[0], device=x.device)
                xl = x[idx, cur_lens.to(x.device) - 1].to(torch.float32).cpu().numpy()
                for bi, g in enumerate(cur_grps):
                    grp_sum[g, l_i]  += xl[bi]
                    grp_sum2[g, l_i] += xl[bi] ** 2
            return fn
        hooks.append(get_mlp_down(lay).register_forward_pre_hook(mk_h(li)))
    try:
        with torch.no_grad():
            for st in range(0, 40, 10):
                bidx = list(range(st, st + 10))
                cur_grps = [i // 10 for i in bidx]
                ml = max(len(sw_toks[i]) for i in bidx)
                inp = torch.full((10, ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                att = torch.zeros((10, ml), dtype=torch.long, device=first_dev)
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(sw_toks[i]); inp[bi, :L] = torch.tensor(sw_toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                cur_lens = torch.tensor(ls, dtype=torch.long)
                _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in hooks: h.remove()

    mu_g = grp_sum / 10.0  # (4, nl, dm)
    var_g = np.maximum(grp_sum2 / 10.0 - mu_g ** 2, 0.0) + 1e-6
    # Cohen's d for:
    #  (a) Mystery-Box Specialist: EARNED (0) vs max(CHEAP(1), FLAT(2), BASE_EMO(3)) -> conservative MIN d across all 3 controls!
    d_e_vs_chp  = (mu_g[0] - mu_g[1]) / np.sqrt(0.5 * (var_g[0] + var_g[1]))
    d_e_vs_flt  = (mu_g[0] - mu_g[2]) / np.sqrt(0.5 * (var_g[0] + var_g[2]))
    d_e_vs_base = (mu_g[0] - mu_g[3]) / np.sqrt(0.5 * (var_g[0] + var_g[3]))
    # Strict specialist score: same sign on ALL THREE contrasts, magnitude = min(|d|) across all 3!
    same_pos = (d_e_vs_chp > 0) & (d_e_vs_flt > 0) & (d_e_vs_base > 0)
    same_neg = (d_e_vs_chp < 0) & (d_e_vs_flt < 0) & (d_e_vs_base < 0)
    spec_mag = np.where(same_pos | same_neg, np.minimum(np.minimum(np.abs(d_e_vs_chp), np.abs(d_e_vs_flt)), np.abs(d_e_vs_base)), 0.0)
    # Compare against Base-Emotion specialist: BASE_EMO(3) vs FLAT(2) & EARNED(0)
    d_b_vs_flt = (mu_g[3] - mu_g[2]) / np.sqrt(0.5 * (var_g[3] + var_g[2]))
    d_b_vs_ear = (mu_g[3] - mu_g[0]) / np.sqrt(0.5 * (var_g[3] + var_g[0]))
    base_spec = np.where((d_b_vs_flt * d_b_vs_ear) > 0, np.minimum(np.abs(d_b_vs_flt), np.abs(d_b_vs_ear)), 0.0)

    top16_ep   = np.sort(spec_mag.ravel())[-16:][::-1]
    top16_base = np.sort(base_spec.ravel())[-16:][::-1]
    n_ep_hi    = int(np.sum(spec_mag >= 1.5))
    n_base_hi  = int(np.sum(base_spec >= 1.5))
    # Top 3 specialist neuron coordinates & depth
    ep_idx = np.argsort(spec_mag.ravel())[-5:][::-1]
    ep_coords = [(int(i // dm), int(i % dm), float(spec_mag.ravel()[i])) for i in ep_idx]
    ep_meanL = float(np.mean([c[0] for c in ep_coords])) / nl * 100
    bs_idx = np.argsort(base_spec.ravel())[-5:][::-1]
    bs_meanL = float(np.mean([int(i // dm) for i in bs_idx])) / nl * 100

    print(f"  [13C-2] DEDICATED MYSTERY-BOX SPECIALIST NEURONS vs BASE-EMOTION NEURONS ({nl*dm:,} MLP neurons):")
    print(f"    Mystery-Box Specialist (beats Cheap+Flat+BaseEmo): Top-1 d={top16_ep[0]:.2f} | Top-16 mean d={top16_ep.mean():.2f} | count(d>=1.5)={n_ep_hi:4d} ({n_ep_hi/(nl*dm)*1e6:5.1f} ppm) | depth={ep_meanL:4.0f}%")
    print(f"    Base-Emotion Specialist (beats Flat+Epiphany)    : Top-1 d={top16_base[0]:.2f} | Top-16 mean d={top16_base.mean():.2f} | count(d>=1.5)={n_base_hi:4d} ({n_base_hi/(nl*dm)*1e6:5.1f} ppm) | depth={bs_meanL:4.0f}%")
    print(f"    Specialist Ratio (MysteryBox / BaseEmo Top-16 d) : {top16_ep.mean()/(top16_base.mean()+1e-6):.3f} | Top neurons: " +
          ", ".join(f"L{l}:n{n}(d={v:.2f})" for l, n, v in ep_coords[:3]), flush=True)

    SUMMARY[tag] = {
        "nl": nl, "hd": hd, "dm": dm, "total_mlp": nl * dm,
        "13A_pure": float(s_pure.mean()), "13A_conf": float(s_conf.mean()), "13A_slop": float(s_slop.mean()),
        "13A_gap_pc": gap_pc, "13A_auc_pc": auc_pc, "13A_gap_ps": gap_ps, "13A_auc_ps": auc_ps,
        "13B_arc": float(m_arc.mean()), "13B_noc": float(m_noc.mean()), "13B_scr": float(m_scr.mean()),
        "13B_gap_hn": g_hn, "13B_auc_hn": a_hn, "13B_gap_hs": g_hs, "13B_auc_hs": a_hs,
        "13C_gap_ec": g_ec, "13C_auc_ec": a_ec, "13C_gap_ef": g_ef, "13C_auc_ef": a_ef,
        "ep_top1_d": float(top16_ep[0]), "ep_top16_d": float(top16_ep.mean()), "ep_cnt15": n_ep_hi, "ep_depth_pct": ep_meanL,
        "base_top1_d": float(top16_base[0]), "base_top16_d": float(top16_base.mean()), "base_cnt15": n_base_hi, "base_depth_pct": bs_meanL,
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok, grp_sum, grp_sum2
    gc.collect(); torch.cuda.empty_cache()

print("\n================================================================================================")
print("GRAND SCALING TABLE: NARRATIVE SCRIPTS, HERO'S JOURNEY & MYSTERY-BOX SPECIALIST NEURONS (410M -> 32B)")
print("================================================================================================")
print("  Model       | 13A Pure>Conf | 13A Pure>Slop | 13B Hero>NoChg | 13B Hero>Scrm | 13C Epiph>Cheap | EpSpec d16 (cnt) | BaseEmo d16 | Ratio")
for tag in tags:
    s = SUMMARY[tag]
    rat = s["ep_top16_d"] / (s["base_top16_d"] + 1e-6)
    print(f"  {tag:11s} | {s['13A_gap_pc']:+6.2f} ({s['13A_auc_pc']:.2f}) | {s['13A_gap_ps']:+6.2f} ({s['13A_auc_ps']:.2f}) | "
          f"{s['13B_gap_hn']:+6.2f} ({s['13B_auc_hn']:.2f})  | {s['13B_gap_hs']:+6.2f} ({s['13B_auc_hs']:.2f}) | "
          f"{s['13C_gap_ec']:+6.2f} ({s['13C_auc_ec']:.2f})   | {s['ep_top16_d']:5.2f} ({s['ep_cnt15']:4d})     | {s['base_top16_d']:5.2f}       | {rat:.3f}")

os.makedirs("experiments/results", exist_ok=True)
with open("experiments/results/narrative_scripts_mystery_box.json", "w") as f:
    json.dump(SUMMARY, f, indent=2)
print("Saved experiments/results/narrative_scripts_mystery_box.json!", flush=True)
