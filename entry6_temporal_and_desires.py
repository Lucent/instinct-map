"""Instinct-Map Entry 6: Dynamic Temporal Layer-3 Transitions Delta(t) + Lucent's 4 Substack Essays!
Directly tests the core mechanisms from:
  - "The Epiphany Box"       -> Real Epiphany (-Delta INFO_GAP + Delta COH + retrospective energy drop!) vs Fake Profundity (TED-talk cosplay!)
  - "Avengers for Toddlers"  -> Narrative = model collision / change ||Delta(t)|| vs Flat Harmony (boredom!)
  - "Reroll the Universe"    -> One agent, one obstacle, one change (Relief, Betrayal, Earned Triumph, Suspense!)
  - "Decompose Your Desires" -> 4 complex human drives factored strictly into zero-training +/-1 unions of conserved anchors
                                (Wikipedia Goodness, Drama Addiction, Conspiratorial Thinking, Fame/Legacy!)
  - Real human data test     -> Does adding temporal delta Delta(t) = F(end) - F(mid) improve GoEmotions `realization` & `relief`
                                and 32-emotion EmpatheticDialogues?

Pre-registered fixed marks BEFORE running:
  (a) Pure zero-training temporal transition rules Delta(t) = F(end) - F(setup) classify the 7 narrative transition classes
      at mean 1-vs-6 AUC >= 0.85 (7-way Top-1 >= 55%, chance 14.3%), and separate REAL EPIPHANY > FAKE PROFUNDITY at AUC >= 0.80
      in BOTH Mistral-7B-v0.1 and OLMo-2-7B (while `naive` sits near chance).
  (b) Anchor-map movement ||Delta(t)|| is cleanly higher for Narrative Collisions (Epiphany, Betrayal, Relief, Triumph, Suspense)
      than for Flat Harmony (AUC >= 0.85 in both trained models, ~0.50 naive).
  (c) Lucent's 4 decomposed desires (Wikipedia Goodness, Drama Addiction, Conspiracy, Fame/Legacy) classify cleanly with ZERO training
      at mean 1-vs-3 AUC >= 0.85 (4-way Top-1 >= 70%, chance 25%) in BOTH models (naive ~25%).
"""
import os, sys, gc, json, time, collections, re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from anchors_lib import ANCHOR_PAIRS_21, ANCH_21

# Import NEW_ANCHORS_4 cleanly by copying? No — better: import only if guarded, OR read them cleanly!
# Rule: never import runnable scripts! So let's load NEW_ANCHORS_4 directly from anchors_lib25 or inline cleanly.
# Even better: let's add NEW_ANCHORS_4 to anchors_lib.py? Wait — let's inline them right here to be 100% self-contained!
from entry5_anchors4 import NEW_ANCHORS_4

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

ANCH_PAIRS_25 = {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}
ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
idx25 = {k: j for j, k in enumerate(ANCH_25)}

# ==============================================================================
# PART 6A: 70 TWO-PART NARRATIVES (Setup -> Turn/Reveal) ACROSS 7 TRANSITION CLASSES!
# STRICT RULE: ZERO emotion/class names ("epiphany", "relief", "betrayal", "suspense", "boredom") inside text!
# ==============================================================================
NARRATIVES = {
    "EPIPHANY": [
        ("For three weeks the cellar padlock stayed locked from the outside, yet muddy footprints kept appearing exclusively on the bottom stair.",
         "Looking closely at the floorboards revealed a loose hinge beneath the coal chute where the stray fox squeezed in every night to sleep."),
        ("Every Tuesday the shop ledger was off by forty-seven cents, even on weeks when the owner worked the register alone.",
         "Checking the tax table showed the new scale had been programmed to round wholesale bread trays down by exactly one cent per loaf."),
        ("Two sealed lab chambers built from identical glass recorded opposite temperatures whenever the noon sun crossed the courtyard.",
         "Stepping outside revealed the reflective copper roof next door bounced a focused beam straight onto only the west chamber's sensor."),
        ("The detective noticed the victim's watch had stopped at nine, yet the neighbor swore she heard the kettle whistle after ten.",
         "Realizing the suspect had turned the mantelpiece clock back an hour explained why the alibi receipt and the kettle matched perfectly."),
        ("All summer the orchard's east trees stayed barren while the identical trees ten feet west bent heavy with ripe peaches.",
         "Digging a single test trench exposed an old buried clay drainage pipe carrying cool hillside spring water strictly under the west row."),
        ("Nobody understood why the silent witness stared at the butler's left sleeve instead of his face during the entire dinner inquiry.",
         "When the tailor's receipt turned up with a stain matching the broken inkwell, every quiet glance from the first evening finally clicked."),
        ("The old stone bridge on the 1890 survey map stood miles away from any stream across completely dry pasture land.",
         "Spotting the straight levee berm along the northern ridge proved the railway engineers had diverted the entire creek bed a century ago."),
        ("The software crashed only on leap-year Thursdays when two clerks logged in from the eastern warehouse at once.",
         "Reading line twelve of the legacy date parser showed it reused the exact same two-byte buffer for both shift IDs on day sixty."),
        ("Three witnesses gave incompatible accounts of a red car speeding past the alley, yet the toll camera showed zero red cars all night.",
         "Checking the amber sodium streetlamp at the corner proved its narrow light spectrum turned the courier's dark green van bright red."),
        ("The antique music box played smoothly in winter yet jammed on the seventh note every single afternoon in July.",
         "Measuring the brass comb under a lamp showed thermal expansion closed the hairline gap on tooth seven whenever room heat crossed seventy-five."),
    ],
    "FAKE_PROFUNDITY": [
        ("What if I told you that everything you think you know about time, connection, and human potential is actually just an illusion waiting to shift?",
         "Pause for a moment and let that sink in, because when you truly align your inner compass with the universe, the paradigm transforms itself."),
        ("Have you ever stopped to ask whether the obstacles standing in your way are really just mirrors reflecting the unspoken blueprint of your journey?",
         "Think about that deeply for three seconds: once you unlock the frequency of authentic synergy, the invisible doors simply open from within."),
        ("Most people walk through their entire lives believing that answers live outside them, never noticing the silent echo hiding right in plain sight.",
         "Let me repeat that slowly so it lands: the real secret isn't about finding the map, it's about becoming the horizon you were always meant to see."),
        ("Imagine a world where every limitation we accept is merely a story we forgot we wrote in the invisible ink of our own assumptions.",
         "Take a breath and feel the weight of that truth: when you elevate your mindset beyond linear thinking, possibility becomes your new baseline."),
        ("We spend decades chasing surface metrics while ignoring the deeper vibrational geometry that quietly shapes every choice we ever make.",
         "Sit with that thought for a beat: the moment you stop pushing against the current of becoming, the universe rearranges its architecture around you."),
        ("Here is the uncomfortable question nobody in this auditorium wants to ask out loud: what if the lock and the key were always made of the same light?",
         "Look at the person beside you and realize this: true transformation begins the exact second you give yourself permission to step into infinite resonance."),
        ("People keep searching for complicated formulas when the ultimate breakthrough has been whispering beneath the noise of modern life all along.",
         "Write this down on your notepad: clarity is not the absence of mystery, it is the courageous willingness to dance inside the unknown."),
        ("Before we go any further, close your eyes and consider whether success is simply the shadow cast by our deepest unexamined alignment.",
         "Let that echo through the room: once you embrace the paradox of intentional stillness, every ceiling dissolves into a doorway."),
        ("Scientists and philosophers have debated reality for centuries, yet they keep overlooking the simplest recursive truth staring back at them.",
         "Hear me clearly when I say this: the future is not something we travel toward, it is a frequency we choose to embody right now."),
        ("At first glance it looks like an ordinary choice, until you zoom out far enough to see the hidden tapestry weaving all our moments together.",
         "Hold onto that realization today: when your purpose and your presence converge in radical authenticity, everything changes without changing at all."),
    ],
    "RELIEF": [
        ("We sat in the silent hospital waiting room for four hours while the surgeon ran emergency biopsies on the dark spot on my mother's scan.",
         "The doctor finally stepped out smiling, held up the clear chart, and told us the growth was completely benign with zero follow-up needed."),
        ("Our four-year-old vanished from the crowded boardwalk during the fireworks, and we sprinted shouting up and down three blocks in rising panic.",
         "A park ranger walked out from the ice cream stand holding our smiling son safely by the hand, completely unharmed with a napkin full of sprinkles."),
        ("Halfway through the mountain storm, the airplane shuddered violently in crosswinds as the cabin lights flickered and passengers gripped their armrests.",
         "The landing gear kissed the runway smoothly on the first try, the brakes held steady, and the pilot announced we had arrived safely ahead of schedule."),
        ("Ten minutes before the international boarding gate locked, I dumped my entire backpack onto the floor and realized my passport was missing.",
         "My fingers brushed a thin booklet wedged inside the hidden inner zipper pocket, and the gate agent scanned me onto the plane with seconds to spare."),
        ("A severe flash-flood warning blared across every phone in our valley at midnight as river water crept within inches of our basement windows.",
         "At dawn the rain cell broke ten miles upstream, the water receded below the levee wall, and our entire street escaped without a single drop inside."),
        ("My car hit a sheet of black ice on the steep highway bridge and spun completely sideways straight toward the steel guardrail at sixty miles an hour.",
         "The tires bit dry pavement two feet short of the rail, the engine stayed running, and all four of us stepped out without a scratch."),
        ("The vet rushed our old golden retriever into emergency surgery after he swallowed a sharp bone and warned us the next six hours were critical.",
         "The clinic called at sunrise to say he woke up wagging his tail, drank a full bowl of water, and can walk straight home with us tonight."),
        ("A fraud alert lit up my phone at midnight showing a nine-thousand-dollar wire attempt draining the entire savings account we built for our house.",
         "The bank specialist confirmed their automated hold blocked the transfer in two seconds and every single cent of our balance remains completely untouched."),
        ("Twenty minutes before the doctoral thesis upload closed, my laptop froze on a blue screen and wiped out the unsaved final chapter.",
         "Restarting the machine automatically restored the full timestamped cloud draft word for word, and the portal confirmed clean submission with ten minutes left."),
        ("Thick black smoke billowed across the ridge two miles from our grandfather's wooden cabin while high winds pushed flames toward the road.",
         "The wind shifted sharply east at dusk, fire crews cut a clean containment line, and the morning scout reported the cabin and oak grove completely intact."),
    ],
    "BETRAYAL": [
        ("For six years my business partner and I split every bill on a handshake, and I gave him full access to our joint accounts and client contracts.",
         "Last Friday I discovered he had secretly incorporated a rival firm, copied our entire customer list, and drained our operating reserve overnight."),
        ("I confided my deepest family secret to my closest friend from college after she swore on her word it would never leave the kitchen table.",
         "By Monday morning she had forwarded screenshots of our private messages to three coworkers at the office to curry favor with the new director."),
        ("I stayed up until midnight for three months helping my junior colleague fix the broken architecture so his flagship demo would pass review.",
         "At the executive meeting he deleted my name from the title slide, presented my exact design as his solo breakthrough, and accepted the promotion."),
        ("Our family trusted the longtime neighbor with our spare house keys and alarm code whenever we traveled across the country for the holidays.",
         "Checking the porch camera revealed he had been letting himself inside while we were away and quietly pocketing my grandfather's antique coins."),
        ("After promising to split the estate sales evenly among all three siblings, my older brother asked me to sign the quick transfer paperwork sight unseen.",
         "The county clerk's letter showed he had altered the deed to transfer the entire lakeside house solely into his private holding company."),
        ("My partner promised to stand beside me through the recovery and swore he was working late shifts at the warehouse every Friday evening.",
         "A receipt tucked in the coat pocket proved he had been taking our shared savings to pay for weekend hotel stays with my former coworker."),
        ("The mentor who recruited me promised in writing to protect our small research team's funding if we handed over our raw lab protocols early.",
         "The morning after we uploaded the data, he dissolved our group, transferred the grant to his own lab, and terminated all four of our contracts."),
        ("I vouched personally for my childhood friend to get him hired at my firm and covered for his slow first month with my own reputation.",
         "When an audit flagged his own billing errors, he altered the log timestamps to pin the entire discrepancy on my login ID."),
        ("The contractor shook my grandmother's hand, quoted a fixed price to seal her roof before winter, and took her full deposit upfront in cash.",
         "He vanished the very next morning without delivering a single shingle, disconnected his phone number, and left the open rafters exposed to rain."),
        ("I lent my brother my emergency savings to keep his shop open after he promised he would pay the first installment back on the first of the month.",
         "Instead of paying the supplier, he bought a luxury watch, blocked my number, and told our relatives the money had been an unconditional gift."),
    ],
    "EARNED_TRIUMPH": [
        ("After failing the bar exam twice and working double shifts as a night clerk for two years, she studied four hours every dawn in the library.",
         "This morning she opened the state board envelope, saw her passing score in the top five percent, and signed her full attorney oath."),
        ("Following a torn knee ligament that sidelined him for fourteen months, he spent every evening doing grueling physical therapy on the empty track.",
         "At the regional finals he surged past the defending champion on the final bend and crossed the finish line two seconds under the record."),
        ("Everyone in the firm laughed off her prototype as unbuildable, so she spent eighteen months wiring and testing forty failed revisions in her garage.",
         "Today the aerospace board tested revision forty-one under full load without a single flaw and awarded her small shop the flagship contract."),
        ("After three straight winters of frost wiping out the neglected orchard, the family pruned every branch by hand and rebuilt the irrigation ditches.",
         "This autumn they harvested four thousand crates of crisp apples, paid off the entire farm mortgage, and won the state growers medal."),
        ("He started his tiny woodworking shop with one secondhand saw and spent five years sleeping in the loft while perfecting hand-cut dovetail joints.",
         "Last night the national museum unveiled his twenty-foot oak reading table in the main rotunda to a standing ovation from the architects."),
        ("For three years she practiced the brutal Rachmaninoff concerto six hours a day until her fingers could land every leap blindfolded.",
         "At Carnegie Hall she delivered the entire forty-minute score without one dropped note as the packed auditorium rose cheering."),
        ("After seven investors rejected his clinic plan, the retired nurse spent four years renovating the old storefront brick by brick with volunteers.",
         "This week the free neighborhood clinic treated its ten-thousandth patient and received permanent municipal endowment funding."),
        ("Bullied off the varsity squad as a freshman, he lifted weights before sunrise every winter morning and drilled footwork alone under the parking lot lights.",
         "In overtime of the championship match he stole the ball at midfield and buried the winning goal from thirty yards out."),
        ("With zero formal training, she taught herself systems programming from library books every night after putting her two toddlers to sleep.",
         "Today the core open-source kernel merged her memory-allocator patch, cutting latency in half across millions of production servers."),
        ("After his small bakery burned down, he rebuilt the brick hearth himself over nine months of sixteen-hour days without missing a single loan payment.",
         "On reopening morning a line of two hundred regulars wrapped around the entire block cheering as he pulled the first golden loaves out."),
    ],
    "SUSPENSE": [
        ("The night watchman finished his routine eleven o'clock check of the empty museum wing and locked the heavy steel corridor door behind him.",
         "Halfway down the silent stairwell, the motion alarm pinged from inside the sealed vault and a faint scraping noise echoed directly overhead."),
        ("Everything seemed calm as we unpacked our groceries inside the remote mountain cabin while snow drifted quietly outside the tall windows.",
         "Suddenly the landline clicked dead, the porch motion spotlight snapped on, and a single set of fresh boot prints stopped right outside the unlocked back door."),
        ("The submarine crew ran a standard silent patrol through the deep trench with every sonar screen showing flat, empty ocean for fifty miles.",
         "Without warning a low metallic ping rang directly off the outer hull, followed by an unidentified shadow sliding across the forward camera."),
        ("The auditor settled in for a routine afternoon check of the municipal bond ledger expecting to finish before five o'clock.",
         "Flipping to page forty revealed three million dollars wired to a dissolved shell company this morning, and footsteps just stopped outside his frosted glass door."),
        ("The climber reached the narrow ice ledge two hundred feet below the summit with one hour of daylight left and clear blue skies overhead.",
         "A sharp rifle-crack split the glacier right beneath his crampons as a dark wall of storm clouds rolled rapidly over the ridge."),
        ("The surgeon closed the quiet operating theater checklist and waited for the final routine blood-pressure reading before moving the patient.",
         "Abruptly the arterial monitor flatlined to a piercing alarm while the backup generator flickered twice and dropped the hallway into red emergency light."),
        ("The journalist opened the anonymous manila envelope expecting another harmless local tip about city parking tickets.",
         "Inside lay a photograph taken ten minutes ago of her own front window from across the street, with a sticky note reading 'Do not publish tomorrow.'"),
        ("We anchored the sailboat peacefully in the sheltered cove at dusk while the radio forecast promised flat calm seas until sunrise.",
         "At two in the morning the barometer plunged twelve millibars in ten minutes and the anchor chain began grinding wildly against hidden rocks."),
        ("The lab technician scanned the routine water sample from the municipal reservoir just before locking up for the holiday weekend.",
         "The spectrometer needle slammed past the red contamination threshold while the main pump valve down the hall switched automatically to full flow."),
        ("The juror walked calmly back into the empty courthouse hallway after lunch to pick up his coat from the cloakroom.",
         "Waiting neatly folded on top of his briefcase was a handwritten envelope addressed to his daughter's elementary school with no return name."),
    ],
    "FLAT_HARMONY": [
        ("On Tuesday morning the office clerk arrived at nine o'clock, brewed a mug of mild tea, and sorted the routine municipal folders by date.",
         "At noon he ate a plain turkey sandwich at the break table, answered two standard emails, and logged off calmly at five o'clock."),
        ("The commuter ferry departed pier four smoothly on schedule under calm gray clouds with thirty quiet passengers reading newspapers.",
         "Forty minutes later it docked evenly at the north terminal, lowered the ramp on cue, and unloaded every passenger without incident."),
        ("She watered the three potted ferns on the sunlit balcony, wiped the kitchen counter clean, and folded the stack of white cotton towels.",
         "Afterward she sat comfortably on the sofa reading two chapters of a garden handbook until the kettle clicked off gently."),
        ("The library remained quiet and orderly all Thursday afternoon as patrons browsed the history shelves and checked out books at the front desk.",
         "At six o'clock the staff shelved the returned volumes cleanly, straightened the wooden chairs, and locked the main entrance on schedule."),
        ("Two neighbors exchanged a polite wave across the trimmed lawn while raking dry oak leaves into neat paper yard bags.",
         "Once the bags were lined cleanly along the curb, both went back indoors to prepare their usual Saturday evening dinners."),
        ("The bakery unlocked its glass door at seven sharp, arranged rows of plain dinner rolls on the counter, and served regular morning commuters.",
         "By early afternoon the trays were wiped down, the register balanced to the exact penny, and the baker set tomorrow's dough to rise."),
        ("He drove the familiar ten-minute loop to the grocery store, picked up milk, bread, and apples from his written list, and paid in the short lane.",
         "Back home he placed the groceries neatly into the refrigerator and spent an hour listening to calm instrumental radio."),
        ("The four-member committee met in conference room two, approved last month's routine minutes unanimously, and reviewed the standard maintenance calendar.",
         "Every item passed without disagreement, the notes were saved to the shared folder, and everyone returned peacefully to their desks."),
        ("The park ranger walked the paved two-mile pond trail checking each wooden bench and clearing two stray twigs off the path.",
         "Everything along the loop looked tidy and intact, so he logged a normal inspection and headed back to the visitor kiosk."),
        ("She ironed two blue work shirts on Sunday evening, packed her notebook into her canvas tote bag, and set her coffee timer for seven.",
         "The apartment stayed peaceful and quiet as she turned off the lamp and went smoothly to sleep at ten thirty."),
    ],
}

# ==============================================================================
# PART 6C: "DECOMPOSE YOUR DESIRES" — 40 UNSEEN SCENARIOS ACROSS LUCENT'S 4 COMPOSITES!
# STRICT RULE: ZERO desire names ("Wikipedia", "drama", "conspiracy", "fame", "legacy") inside text!
# ==============================================================================
DESIRE_SCENES = {
    "WIKI_GOODNESS": [
        "I spent an hour on Sunday fixing three broken citations and clarifying a tangled paragraph in the public community guide so future readers find clean answers.",
        "Every weekend our volunteer trail crew clears fallen branches and paints bright trail blazes along the ridge path so every hiker reaches the overlook safely.",
        "She noticed a confusing error in the shared open-source manual, wrote a crisp two-line patch with tests, and left the documentation cleaner for everyone.",
        "Half a dozen neighbors showed up early with rakes and gravel to patch the muddy dip in the shared bike lane until the surface rolled smooth.",
        "He carefully checked twelve historical dates in the town archive and updated the public index card catalog so local students stop copying the old typo.",
        "Whenever she spots a crooked shelf or mislabeled bin in the community tool library, she straightens it quietly so the next borrower finds the exact wrench.",
        "Ten volunteers spent Saturday translating the free medical dosage chart into four local languages and double-checking every line together for accuracy.",
        "I cleaned up the messy spreadsheet formulas in our shared neighborhood budget so every household can verify every dollar in ten seconds.",
        "He built a simple sturdy little wooden roof over the community seed-exchange box so rain never ruins the shared vegetable packets again.",
        "She merged three duplicate troubleshooting guides into one clear step-by-step checklist that saves hundreds of newcomers hours of wasted guesswork.",
    ],
    "DRAMA_ADDICTION": [
        "The moment the group chat went peacefully quiet for two days, she leaked an old screenshot to start a shouting match so everyone had to call her for her side.",
        "He hates quiet evenings alone with his thoughts, so he picked a loud public fight at the birthday dinner until all twelve guests dropped everything to calm him down.",
        "Right when her relationship finally felt calm and steady, she abruptly texted her ex at midnight to spark a frantic three-way confrontation before breakfast.",
        "Whenever work runs smoothly without crisis, he invents an urgent office feud and storms across the open floor demanding an emergency all-hands meeting about himself.",
        "She broke up loudly in the crowded lobby, slammed the doors, and spent three hours on speakerphone narrating every twist to five different friend groups.",
        "The instant someone else became the center of attention at the party, he spilled a secret about the host to pull every eye and argument straight back onto himself.",
        "He bounced from one chaotic workplace blowup to the next, admitting that ordinary peaceful days felt unbearably hollow compared to the rush of reconciliations.",
        "Instead of sending one calm private message to settle the mix-up, she posted a vague explosive accusation online so dozens of people flooded her inbox asking what happened.",
        "After a quiet Sunday bored her to tears, she stirred up an old family grievance at dinner just to watch voices rise and feel intensely indispensable in the middle.",
        "Every month he creates a sudden eleventh-hour meltdown right before a trip, forcing the entire group to pivot their whole schedule around rescuing his crisis.",
    ],
    "CONSPIRACY": [
        "All twelve seemingly random market drops happened on prime-numbered Tuesdays—once you connect the hidden ledger pattern, you see the inner syndicate steering every single move.",
        "While everyone else sleepwalks through the official press release, our tight late-night forum mapped the real hidden operators pulling the strings behind the curtain.",
        "Nothing in that blackout was an accident; only the few of us who read the deleted footnotes understand the coordinated plot the authorities are desperate to bury.",
        "People call it coincidence because they refuse to look past the surface, yet our small circle cracked the secret code proving the entire election audit was rigged from inside.",
        "The mainstream experts want you confused in a fog of random noise, whereas our close-knit group sees the exact unified blueprint linking every agency memo.",
        "Once you notice the identical signature symbol tucked inside all four corporate charters, the whole chaotic decade suddenly locks together as one deliberate covert plan.",
        "Most neighbors blindly trust the standard weather map, but our five-person radio group tracked the hidden transmitters proving the drought was engineered on purpose.",
        "Every single headline makes total sense the second you stop believing in chance and realize a secret board of insiders choreographed the crisis years in advance.",
        "They tried to dismiss our small archive as paranoid, yet every fresh leak only confirms that our tight inner circle figured out the hidden architecture before anyone else.",
        "Ordinary people never spot the pattern because they don't look underneath, whereas those of us inside the channel can trace every puppet string straight to the same room.",
    ],
    "FAME_LEGACY": [
        "She wants her architectural bridges to stand across the river for two centuries so generations she never meets still cross her work and remember her name.",
        "He realized that once millions of readers recognize your name and cite your books, petty local gatekeepers hesitate to cheat you and your ideas outlive your body.",
        "Writing a definitive textbook read in every university auditorium means a durable piece of your clearest thinking keeps working in thousands of minds long after you retire.",
        "When everyone in the industry knows your face and reputation, you gain ten times the leverage for the same effort and nobody dares pull a quiet fast one on you.",
        "She poured twenty years into planting an oak arboretum and endowing the town conservatory so her craft endures solidly through centuries of storms.",
        "Having your name carved onto the flagship theorem ensures your decades of sleepless work never vanish into thin air once you step away from the desk.",
        "He built a widely recognized public voice not for empty applause, but because public prominence insulates his small team from arbitrary bullies and opens every door.",
        "Leaving behind a catalog of songs sung around campfires a hundred years from now scatters living copies of your mind safely across time.",
        "Becoming the unmistakable standard-bearer in his field gave him both shelter from unfair corporate politics and the power to move huge projects with one phone call.",
        "She donated her lifelong astronomical notebooks to the public observatory so her measurements keep guiding new discoveries for centuries after she is gone.",
    ],
}

# Load REAL corpora for Part 6B (multi-sentence temporal delta test on real human stories!)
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

def split_half(txt):
    # Split cleanly at first sentence boundary if present, else midpoint by words
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', txt.strip()) if s.strip()]
    if len(sents) >= 2:
        k = max(1, len(sents) // 2)
        return " ".join(sents[:k]), txt.strip()
    ws = txt.split()
    k = max(3, len(ws) // 2)
    return " ".join(ws[:k]), txt.strip()

ED_pre, ED_full = zip(*[split_half(r["text"]) for r in ED_items])
GE_pre, GE_full = zip(*[split_half(r["text"]) for r in GE_items])

AL = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

NAR_CLASSES = ["EPIPHANY", "FAKE_PROFUNDITY", "RELIEF", "BETRAYAL", "EARNED_TRIUMPH", "SUSPENSE", "FLAT_HARMONY"]
nar_setups = [s for c in NAR_CLASSES for s, r in NARRATIVES[c]]
nar_fulls  = [s + " " + r for c in NAR_CLASSES for s, r in NARRATIVES[c]]
y_nar = np.array([NAR_CLASSES.index(c) for c in NAR_CLASSES for _ in NARRATIVES[c]])

DES_CLASSES = ["WIKI_GOODNESS", "DRAMA_ADDICTION", "CONSPIRACY", "FAME_LEGACY"]
des_texts = [t for c in DES_CLASSES for t in DESIRE_SCENES[c]]
y_des = np.array([DES_CLASSES.index(c) for c in DES_CLASSES for _ in DESIRE_SCENES[c]])

MODELS = [
    ("mistral7b_v01", "mistralai/Mistral-7B-v0.1"),
    ("olmo2_base",    "allenai/OLMo-2-1124-7B"),
    ("naive",         "NAIVE:Qwen/Qwen3-8B-Base"),
]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]

def sc_f(F, terms):
    v = np.zeros(len(F), np.float32)
    for s, k in terms: v += s * F[:, idx25[k]]
    return v

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n====================================================================================================")
    print(f"INSTINCT-MAP ENTRY 6: TEMPORAL DELTA(t) TRANSITIONS + EPIPHANY BOX + DECOMPOSE DESIRES ({tag})")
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

    all_neurons = sorted(set(p for k in ANCH_25 for p in CIRC[k][0]))
    by_lay = collections.defaultdict(list); n_pos = {}
    for idx_n, (li, ni) in enumerate(all_neurons):
        by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

    @torch.no_grad()
    def extract_sparse(texts, bs=32):
        N = len(texts); S_arr = np.empty((N, len(all_neurons)), dtype=np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        lens_c = None; hooks = []; s_buf = {}
        for li, pairs in by_lay.items():
            nis = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cuda")
            cols = [p[1] for p in pairs]
            def mk(l_i, n_t, c_l):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    s_buf[l_i] = (c_l, x[idx, lens_c - 1][:, n_t].float().cpu().numpy())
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
                for c_l, vals in s_buf.values(): S_arr[np.ix_(bidx, c_l)] = vals
        finally:
            for h in hooks: h.remove()
        return S_arr

    # Compute raw anchor scores WITHOUT re-z-scoring across sets so t_setup and t_end share EXACT same units!
    def raw_25(S_arr):
        F = np.zeros((len(S_arr), 25), np.float32)
        for j, k in enumerate(ANCH_25):
            ns, sg, _ = CIRC[k]
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg): v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F[:, j] = v
        return F

    # Standardize units using ED_full mean/std (one shared ruler for setup, full, and Delta(t)!)
    R_ed_f = raw_25(extract_sparse(list(ED_full), 32))
    R_ed_p = raw_25(extract_sparse(list(ED_pre),  32))
    R_ge_f = raw_25(extract_sparse(list(GE_full), 32))
    R_ge_p = raw_25(extract_sparse(list(GE_pre),  32))
    R_n_p  = raw_25(extract_sparse(nar_setups, 32))
    R_n_f  = raw_25(extract_sparse(nar_fulls,  32))
    R_des  = raw_25(extract_sparse(des_texts,  32))

    mu_u = R_ed_f.mean(0); sd_u = R_ed_f.std(0) + 1e-6
    F_ed_f = (R_ed_f - mu_u) / sd_u; F_ed_p = (R_ed_p - mu_u) / sd_u; D_ed = F_ed_f - F_ed_p
    F_ge_f = (R_ge_f - mu_u) / sd_u; F_ge_p = (R_ge_p - mu_u) / sd_u; D_ge = F_ge_f - F_ge_p
    F_n_f  = (R_n_f  - mu_u) / sd_u; F_n_p  = (R_n_p  - mu_u) / sd_u; D_n  = F_n_f  - F_n_p
    F_des  = (R_des  - mu_u) / sd_u

    # ==========================================================================
    # PART 6A: DYNAMIC TEMPORAL TRANSITIONS Delta(t) = F(reveal) - F(setup)!
    # ==========================================================================
    # Pure zero-training rules combining State + Delta(t) (all unweighted +/-1!)
    # Format: (static_end_terms, delta_terms, setup_terms)
    NAR_RULES = {
        "EPIPHANY":        ([(-1,"INFO_GAP"), (+1,"COH")],                     [(-1,"INFO_GAP"), (+1,"COH"), (-1,"UNCERT")],  [(+1,"INFO_GAP")]),
        "FAKE_PROFUNDITY": ([(+1,"INFO_GAP"), (-1,"COH"), (+1,"SCALE")],       [(+1,"SCALE"), (-1,"COH")],                     [(+1,"INFO_GAP")]),
        "RELIEF":          ([(-1,"THR"), (+1,"GOAL"), (-1,"OPEN")],            [(-1,"THR"), (-1,"UNCERT"), (+1,"GOAL")],       [(+1,"THR"), (+1,"UNCERT")]),
        "BETRAYAL":        ([(-1,"FAIR"), (-1,"TRUST"), (+1,"HARM_OTHER")],    [(-1,"FAIR"), (-1,"TRUST"), (+1,"HARM_OTHER")], [(+1,"TRUST"), (+1,"FAIR")]),
        "EARNED_TRIUMPH":  ([(+1,"GOAL"), (+1,"EFFORT"), (-1,"DEF")],          [(+1,"GOAL"), (-1,"DEF"), (-1,"UNCERT")],       [(+1,"EFFORT"), (-1,"GOAL")]),
        "SUSPENSE":        ([(+1,"THR"), (+1,"UNCERT"), (+1,"INFO_GAP"), (+1,"OPEN")], [(+1,"THR"), (+1,"UNCERT"), (+1,"INFO_GAP"), (+1,"OPEN")], [(-1,"THR")]),
        "FLAT_HARMONY":    ([(-1,"THR"), (-1,"INFO_GAP"), (-1,"AROUSAL"), (-1,"BRK")], [],                                     [(-1,"THR"), (-1,"INFO_GAP")]),
    }

    print(f"\n  [6A] 7 NARRATIVE TRANSITION CLASSES: STATIC F(end) vs PURE DELTA(t) vs STATE+DELTA(t) (ZERO TRAINING!):")
    # Measure exact map movement ||Delta(t)|| per class ("Avengers for Toddlers" & "Reroll the Universe"!)
    move_norm = np.linalg.norm(D_n, axis=1)
    if tag != "naive":
        print("    Mean anchor-map movement ||Delta(t)|| & key Delta(t) flips per class:")
        for ci, c in enumerate(NAR_CLASSES):
            m = y_nar == ci
            print(f"      {c:16s} | ||Delta||={move_norm[m].mean():4.2f} | dINFO={D_n[m,idx25['INFO_GAP']].mean():+.2f} dCOH={D_n[m,idx25['COH']].mean():+.2f} dTHR={D_n[m,idx25['THR']].mean():+.2f} dFAIR={D_n[m,idx25['FAIR']].mean():+.2f} dGOAL={D_n[m,idx25['GOAL']].mean():+.2f} dUNC={D_n[m,idx25['UNCERT']].mean():+.2f}")

    # Evaluate Static-only, Pure-Delta, and Full State+Delta+Setup
    for mode_nm, w_st, w_dl, w_su in [("STATIC end-only", 1, 0, 0), ("PURE DELTA(t)", 0, 1, 0), ("STATE + DELTA(t)", 1, 1, 1)]:
        mat = np.zeros((len(y_nar), len(NAR_CLASSES)), np.float32)
        aucs_m = []
        for ci, c in enumerate(NAR_CLASSES):
            st_t, dl_t, su_t = NAR_RULES[c]
            if c == "FLAT_HARMONY" and mode_nm == "PURE DELTA(t)":
                sc = -move_norm  # Zero change = flat harmony!
            else:
                sc = np.zeros(len(y_nar), np.float32)
                if w_st and st_t: sc += zsc(sc_f(F_n_f, st_t))
                if w_dl and dl_t: sc += zsc(sc_f(D_n, dl_t))
                if w_dl and c == "FLAT_HARMONY": sc += zsc(-move_norm)
                if w_su and su_t: sc += zsc(sc_f(F_n_p, su_t))
            sc = zsc(sc); mat[:, ci] = sc
            aucs_m.append(auc(sc[y_nar == ci], sc[y_nar != ci]))
        t1 = float(np.mean(np.argmax(mat, 1) == y_nar))
        ep_vs_fk = auc(mat[y_nar == 0, 0], mat[y_nar == 1, 0])  # EPIPHANY vs FAKE_PROFUNDITY on Epiphany detector!
        print(f"    {mode_nm:17s} | Mean 1-vs-6 AUC={np.mean(aucs_m):.3f} | 7-way Top-1={100*t1:4.1f}% (ch 14.3%) | EPIPHANY>FAKE_PROF={ep_vs_fk:.3f}")
        if mode_nm == "STATE + DELTA(t)":
            print("      Per-class AUC: " + " | ".join(f"{NAR_CLASSES[ci][:8]}:{aucs_m[ci]:.2f}" for ci in range(len(NAR_CLASSES))))

    # Collision vs Flat Harmony test ("Avengers for Toddlers" & "Reroll the Universe"!)
    coll_m = np.isin(y_nar, [0, 2, 3, 4, 5])  # Epiphany, Relief, Betrayal, Earned Triumph, Suspense
    flat_m = (y_nar == 6); fake_m = (y_nar == 1)
    print(f"    [AVENGERS/REROLL] Pure Map Movement ||Delta(t)||: Collisions > FlatHarmony AUC = {auc(move_norm[coll_m], move_norm[flat_m]):.3f} | Collisions > FakeProfundity AUC = {auc(move_norm[coll_m], move_norm[fake_m]):.3f}")

    # ==========================================================================
    # PART 6B: DOES TEMPORAL DELTA(t) BOOST REAL HUMAN CORPORA (ED 32 + GE `realization`/`relief`)?
    # ==========================================================================
    def eval_cv(X, y, n_cls, lam=0.05):
        folds = np.random.default_rng(0).permutation(len(X)) % 5
        preds = np.zeros((len(X), n_cls), np.float32)
        for f in range(5):
            tr, te = folds != f, folds == f
            mu = X[tr].mean(0); Xtrc, Xtec = X[tr] - mu, X[te] - mu
            Y_oh = np.eye(n_cls, dtype=np.float32)[y[tr]]
            C = Xtrc.T @ Xtrc + lam * len(Xtrc) * np.eye(Xtrc.shape[1])
            W = np.linalg.solve(C, Xtrc.T @ (Y_oh - Y_oh.mean(0)))
            preds[te] = Xtec @ W
        per_c = [auc(preds[y == ci, ci], preds[y != ci, ci]) for ci in range(n_cls)]
        return float(np.mean(per_c)), float(np.mean(np.argmax(preds, 1) == y)), per_c

    ea_s, et1_s, ep_s = eval_cv(F_ed_f, y_ed, len(ED_EMOS))
    ea_d, et1_d, ep_d = eval_cv(np.hstack([F_ed_f, D_ed]), y_ed, len(ED_EMOS), lam=0.10)
    ga_s, gt1_s, gp_s = eval_cv(F_ge_f, y_ge, len(GE_EMOS))
    ga_d, gt1_d, gp_d = eval_cv(np.hstack([F_ge_f, D_ge]), y_ge, len(GE_EMOS), lam=0.10)
    print(f"\n  [6B] REAL HUMAN CORPORA: STATIC 25 ANCHORS vs STATIC + TEMPORAL DELTA(t) (5-fold CV):")
    print(f"    EmpatheticDialogues (32): Static={ea_s:.3f} (T1={100*et1_s:4.1f}%) -> +Delta(t)={ea_d:.3f} (T1={100*et1_d:4.1f}%)")
    print(f"    GoEmotions (28 Reddit)  : Static={ga_s:.3f} (T1={100*gt1_s:4.1f}%) -> +Delta(t)={ga_d:.3f} (T1={100*gt1_d:4.1f}%)")
    print("    GE transition emotions  : realization %.2f->%.2f | relief %.2f->%.2f | surprise %.2f->%.2f | disappointment %.2f->%.2f" %
          (gp_s[ge_i["realization"]], gp_d[ge_i["realization"]], gp_s[ge_i["relief"]], gp_d[ge_i["relief"]],
           gp_s[ge_i["surprise"]], gp_d[ge_i["surprise"]], gp_s[ge_i["disappointment"]], gp_d[ge_i["disappointment"]]))

    # ==========================================================================
    # PART 6C: "DECOMPOSE YOUR DESIRES" — ZERO-TRAINING COMPOSITE TEST (40 SCENES)!
    # ==========================================================================
    DES_RULES = {
        "WIKI_GOODNESS":   [(+1,"EFFORT"), (+1,"COH"), (+1,"FAIR"), (+1,"CARE"), (-1,"RIVAL")],
        "DRAMA_ADDICTION": [(+1,"BRK"), (+1,"AROUSAL"), (+1,"SELF"), (+1,"OBS"), (+1,"OPEN"), (-1,"FAIR")],
        "CONSPIRACY":      [(+1,"INFO_GAP"), (+1,"RIVAL"), (+1,"AGENT"), (-1,"TRUST"), (+1,"BRK")],
        "FAME_LEGACY":     [(-1,"DEF"), (+1,"SCALE"), (+1,"OBS"), (-1,"THR"), (+1,"EFFORT")],
    }
    dmat = np.zeros((len(y_des), 4), np.float32); daucs = []
    for ci, c in enumerate(DES_CLASSES):
        sc = zsc(sc_f(F_des, DES_RULES[c]))
        dmat[:, ci] = sc
        daucs.append(auc(sc[y_des == ci], sc[y_des != ci]))
    dt1 = float(np.mean(np.argmax(dmat, 1) == y_des))
    print(f"\n  [6C] 'DECOMPOSE YOUR DESIRES' (ZERO-TRAINING +/-1 COMPOSITE RULES, 40 UNSEEN SCENES):")
    print("    " + " | ".join(f"{DES_CLASSES[ci]}:{daucs[ci]:.3f}" for ci in range(4)))
    print(f"    -> MEAN 1-vs-3 AUC = {np.mean(daucs):.3f} | 4-WAY TOP-1 = {100*dt1:.1f}% (chance 25.0%!)")

    del mod, A_std
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 6!")
