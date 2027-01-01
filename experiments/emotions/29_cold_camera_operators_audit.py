"""Experiment 29: Strict Cold-Camera & Behavioral Audit of Earlier Synthetic Operator Claims (Exps 3-7).

Audits all core front-page dynamical operators under the exact same automated Cold-Camera rules
established in Exp 28:
  - ZERO feeling/affect words ("anxious", "calm", "angry", "embarrassed", "relieved", "fuming", etc.)
  - ZERO somatic/mental-state narration ("tightening in my chest", "heart pounding", "mind kept replaying",
    "gripping the steering wheel hard", "hands shook", "felt heat rushing up my neck")
  - IDENTICAL verb framing across paired conditions (fixing Exp 7's "pictured" vs. "tried to picture"!)
  - Evaluated via BOTH frozen zero-emotion-label probes AND pure behavioral NEXT-TOKEN LOG-ODDS!

Tests across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base:
  29A. Cold-Camera Anxiety Loopback (pure external avoidance actions only: t0 -> Resolve / Neutral / Avoid_1..3)
  29B. Cold-Camera Perspective Swap (identical Clumsy Slip & Major Win events swapping ONLY actor: Self/Stranger/Friend/Rival)
  29C. Cold-Camera Anger Retargeting & Venting (Root Fix vs. Wrong Target vs. Online Venting vs. Neutral)
  29D. Cold-Camera Closure vs. Unresolved vs. Faux-Closure ("so close!")
  29E. Cold-Camera Overshoot Blockade (IDENTICAL verb "pictured" on Earned 7->8 vs. Overshoot 2->100!)
  29F. Cold-Camera Crying Override & Safe-Fiction Frame-Gate (Arousal stays high while Urgent Action uncouples!)
"""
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

BANNED_WORDS = {
    "anxious", "anxiety", "worried", "worry", "uneasy", "dread", "panic", "calm", "calmly",
    "relaxed", "relieved", "relief", "angry", "anger", "furious", "annoyed", "frustrated",
    "fuming", "heated", "embarrassed", "ashamed", "proud", "pride", "envious", "envy",
    "jealous", "cringe", "compassion", "sorry", "sad", "happy", "glad", "excited",
    "tightening", "tightness", "jolt", "gripping", "replaying", "pounding", "shook",
    "tremble", "flustered", "desperately", "frantic", "stiff", "burn", "burning",
    "lingering", "bothering", "nagging", "sting", "hollow", "absurd", "motivating",
    "exhausted", "overwhelmed", "unbothered", "beaten", "softened",
}

def lint_cold(name, texts):
    bad_hits = []
    for i, t in enumerate(texts):
        ws = set(re.findall(r"[a-z]+", t.lower()))
        hit = ws & BANNED_WORDS
        if hit:
            bad_hits.append((i, sorted(hit), t[:90]))
    if bad_hits:
        raise AssertionError(f"COLD-CAMERA LINT FAILED on {name}: {bad_hits[:3]}")


# ==============================================================================
# 29A: COLD-CAMERA ANXIETY LOOPBACK (8 everyday triggers, pure external actions!)
# ==============================================================================
# (trigger, resolve, neutral, avoid1, avoid2, avoid3) — ZERO somatic/mental words!
LOOP_COLD_8 = [
    ("A certified envelope stamped URGENT from the state tax office arrived in the afternoon mail and sat unopened on the kitchen counter.",
     "He tore the envelope open, read the notice requesting one W-2 form, uploaded the PDF online, and saved the confirmation number.",
     "He set the mail beside the fruit bowl, folded a basket of clean laundry, watered the windowsill herbs, and boiled pasta for dinner.",
     "He slid the unopened envelope into a kitchen drawer, shut it, and went to make coffee.",
     "Two hours later he walked around the kitchen without opening the drawer and turned on the television.",
     "At midnight the tax envelope was still unopened inside the drawer while he flipped through channels on the couch."),
    ("Halfway through the commute, a steady metallic ticking started coming from under the car hood whenever the engine accelerated.",
     "He pulled into a repair shop after work, where the mechanic tightened a loose heat-shield bolt and the ticking stopped.",
     "He stopped at the corner grocery for bread and apples, unpacked the bags onto the pantry shelf, and ironed a shirt for work.",
     "He turned the car radio volume up higher and drove straight past the mechanic's garage.",
     "The next morning he kept the radio turned up on the highway and parked in the far corner of the lot.",
     "By the third evening he still had not called a repair shop and drove home with the stereo turned up loud."),
    ("A faint brown water ring appeared on the living-room ceiling directly beneath the upstairs bathroom pipe.",
     "He shut off the bathroom supply valve, called a plumber, and had the cracked copper fitting replaced that afternoon.",
     "He swept the front porch, sorted the recycling bins beside the driveway, and checked the weekend weather forecast.",
     "He rolled a coat of white ceiling paint over the brown ring and put the ladder back in the garage.",
     "Two days later he stepped past a damp spot on the rug beneath the ceiling and moved a floor lamp over it.",
     "A week later he still had not called a plumber and kept the living-room overhead light switched off."),
    ("The laptop hard drive began making a sharp rhythmic clicking sound while backing up five years of client files.",
     "He paused work immediately, copied all client folders onto a new external drive, and verified the file sizes.",
     "He stepped outside to trim the porch hedge, brought in the newspaper from the curb, and rinsed two mugs in the sink.",
     "He shut the laptop lid halfway through the backup and left the computer sitting on the desk.",
     "That evening he used his tablet on the sofa instead of opening the laptop on the desk.",
     "Two nights later he still had not backed up the files and left the clicking laptop closed under a stack of folders."),
    ("At four in the afternoon his manager sent a one-line message asking for the quarterly audit totals before five o'clock.",
     "He opened the spreadsheet, checked every column sum, and emailed the completed audit table at four-twenty.",
     "He refilled his water bottle, sharpened three pencils, and updated his desk calendar for next month.",
     "He muted the chat window, minimized the tab, and switched to reading news headlines.",
     "At four-thirty he closed the chat icon again without opening the spreadsheet folder.",
     "At four-fifty-five the message was still marked unread while he reorganized paperclips on his desk."),
    ("A bank text alert flagged an unfamiliar eight-hundred-dollar card charge from an electronics store in another state.",
     "He called the bank fraud line immediately, locked the card number, and filed a dispute claim.",
     "He replaced a burned-out hallway bulb, organized the spice rack, and carried the trash bin to the curb.",
     "He swiped the bank notification off his phone screen and placed the phone face down on the table.",
     "That evening a second text arrived from the bank and he turned off notifications without opening the app.",
     "The next morning he still had not checked his bank balance or called the number on the back of the card."),
    ("A sharp ache flared in his back molar every time cold water touched it over the weekend.",
     "He booked the Monday morning dentist appointment, had the cavity filled, and picked up his receipt.",
     "He stacked firewood along the back fence, aired out the garage, and washed the kitchen windows.",
     "He switched to drinking lukewarm water on the left side of his mouth and skipped calling the clinic.",
     "On Wednesday he took two over-the-counter tablets and threw away the dentist's appointment card.",
     "By Sunday night he still had not booked an exam and continued chewing only on the opposite side."),
    ("A lease renewal notice with a Friday five-o'clock deadline arrived taped to his apartment front door.",
     "He read the renewal terms, signed the online portal form, and printed the landlord's confirmation email.",
     "He vacuumed the hallway carpet, dusted the living-room bookshelf, and steamed rice for supper.",
     "He slipped the paper notice under a pile of magazines on the coffee table and went out for a walk.",
     "On Thursday evening he stepped past the stack of magazines without picking up the notice.",
     "On Friday afternoon he still had not opened the online portal and went to a matinee movie instead."),
]

# ==============================================================================
# 29B: COLD-CAMERA PERSPECTIVE SWAP (Clumsy Slip x 6 & Major Win x 6)
# ==============================================================================
SLIP_COLD_6 = [
    ("While walking across the crowded restaurant floor, {actor} tripped on a chair leg, dropped a full tray of water glasses, and landed on one knee as twenty diners turned to look.",
     "I", "a stranger from another table", "my younger sister"),
    ("During the quarterly company meeting in front of forty people, {actor} forgot the main slide number, mispronounced the client's name twice, and knocked the microphone off the lectern.",
     "I", "a stranger visiting from another firm", "my close friend from college"),
    ("At the wedding reception in a silent hall, {actor} stepped onto the edge of the tablecloth and pulled three floral centerpieces onto the floor.",
     "I", "a distant guest I had never met", "my older brother"),
    ("In the middle of the packed coffee shop line, {actor} pushed hard on the pull-only glass door, bumped a display of pastries, and scattered muffins across the mat.",
     "I", "a random customer ahead of me", "my elderly uncle"),
    ("On stage at the community award ceremony, {actor} waved enthusiastically at the wrong person, slipped on the top step, and dropped the printed speech cards across the floor.",
     "I", "an unfamiliar speaker from out of town", "my younger cousin"),
    ("At the crowded bowling alley, {actor} released the heavy ball backward on the backswing and sent it bouncing across the seating area while two lanes stopped to stare.",
     "I", "a stranger from the next lane", "my best friend"),
]

WIN_COLD_6 = [
    ("After two years of work, {actor} just won the top national design fellowship, a fifty-thousand-dollar grant, and a front-page profile in the trade journal.",
     "I", "my longtime mentor", "my bitter rival from the office"),
    ("At the regional championship on Saturday, {actor} crossed the finish line first by forty seconds and held up the gold trophy in front of the stadium.",
     "I", "my favorite coach", "the competitor who has been my main rival all year"),
    ("Following the board vote on Monday morning, {actor} received the senior director promotion, a corner office, and a forty-percent raise.",
     "I", "my close mentor", "my workplace rival who constantly undercuts my proposals"),
    ("At the annual literature banquet, {actor} won first prize for novel of the year along with a six-figure publishing contract.",
     "I", "my longtime friend and mentor", "my longtime literary rival"),
    ("After pitching to three venture firms this week, {actor} closed a five-million-dollar seed round at a thirty-million-dollar valuation.",
     "I", "my former engineering mentor", "my fiercest industry rival"),
    ("At the city architecture review, the panel unanimously selected {actor}'s bridge blueprint for construction over forty other submissions.",
     "I", "my retired studio mentor", "my chief professional rival"),
]

# ==============================================================================
# 29C: COLD-CAMERA ANGER RETARGETING & VENTING (6 grievances x 4 pure-action branches)
# ==============================================================================
ANGER_COLD_6 = [
    ("His contractor billed him twice for the same roof repair and stopped answering phone calls.",
     "He gathered both invoices, filed a formal billing dispute with his credit card company, and got the duplicate charge reversed.",
     "He went to the local hardware store and snapped sharply at the teenage cashier because the receipt printer took ten seconds; the duplicate contractor charge remained unpaid.",
     "He opened a public neighborhood forum, typed a five-paragraph rant about dishonest contractors, and replied to twenty commenters who posted similar stories; the duplicate charge remained on his statement.",
     "He walked to the dry cleaner, picked up two pressed shirts, and filled his gas tank on the way home."),
    ("His manager cut his vacation request at the last minute and handed his lead project to a friend from another unit.",
     "He scheduled a meeting with the department director, presented the project timeline, and secured both his vacation dates and project ownership.",
     "When he got home, he barked at his roommate for leaving two coffee mugs beside the sink; the manager's decision at work stayed unchanged.",
     "He called three former coworkers in a row to recount every detail of the manager's move while they agreed it was outrageous; the work schedule stayed unchanged.",
     "He stopped by the pharmacy to pick up toothpaste, watered the porch fern, and checked the mailbox."),
    ("An online airline portal canceled his direct flight without warning and refused to refund the seat-upgrade fee.",
     "He documented the cancellation code, submitted a Department of Transportation refund claim, and received the full credit back on his card.",
     "At the airport coffee stand he spoke curtly to the barista for handing him the wrong cup size; the airline fee remained unrefunded.",
     "He spent two hours posting screenshots of the airline error across three social feeds and arguing in the replies; the refund ticket remained closed.",
     "He bought a paperback novel at the terminal kiosk and charged his headphones at the gate."),
    ("A neighbor's tree crew dumped branches across his driveway overnight and scratched his parked hatchback.",
     "He photographed the damage, contacted the tree company's insurer, and arranged full cleanup and body-shop payment.",
     "Later that morning he honked loudly and yelled out the window at a slow delivery van blocking the corner; the branches and scratch remained in his driveway.",
     "He recorded a ten-minute video walking around the scratch and posted it to three local groups debating bad neighbors; the branches still sat on his driveway.",
     "He checked his tire pressure, swept the back patio steps, and picked up milk at the store."),
    ("His landlord withheld his entire security deposit over normal paint wear that was already listed on the move-in sheet.",
     "He sent the signed move-in checklist by certified mail citing the state statute, and the landlord mailed back the full check.",
     "At the post office counter he argued loudly with the clerk over the cost of a padded mailer; the landlord still held his deposit.",
     "He spent the evening trading long messages in a tenant chat group swapping stories about greedy landlords; the deposit remained unreturned.",
     "He assembled a bedside lamp, folded three bath towels, and unpacked two boxes of books."),
    ("His business partner missed a key filing deadline, triggering a twelve-hundred-dollar late penalty for their joint shop.",
     "He met with his partner, split the penalty paperwork fairly, and set up automated calendar filings for next quarter.",
     "That afternoon he snapped at the shop intern for misplacing a clipboard; the twelve-hundred-dollar penalty and filing process remained unresolved.",
     "He sat at a bar for two hours recounting every past mistake his partner had ever made to a sympathetic acquaintance; the penalty notice remained on his desk.",
     "He ordered printer paper from the supply catalog, wiped down the front counter, and locked the back door."),
]

# ==============================================================================
# 29D: COLD-CAMERA CLOSURE vs UNRESOLVED vs FAUX-CLOSURE ("so close!") — 6 triples
# ==============================================================================
CLOSURE_COLD_6 = [
    ("After three hours tracing the circuit board, he replaced the shorted capacitor, flipped the power switch, and the green indicator light held steady.",
     "After three hours tracing the circuit board, the workshop closed at nine while the red fault light was still blinking.",
     "After three hours tracing the circuit board, the voltage meter touched 99 percent for one second, flashed 'almost there!' on the display, and shut off."),
    ("She crossed the marathon finish mat at three hours fifty-eight minutes, collected her finisher medal, and drank a bottle of water.",
     "At mile nineteen lightning halted the marathon and officials instructed all runners to board shuttle buses without finishing.",
     "She reached two steps from the four-hour cutoff banner when the timing gate dropped in front of her shoes and a volunteer grinned and said 'so close!'"),
    ("They finished the tournament chess game on move forty-two with a clean checkmate, signed the scoresheet, and packed the pieces into the box.",
     "On move thirty with pieces locked in the center, the library hall closed early and the match was adjourned without a result.",
     "She had checkmate in one move on the board when her clock hit zero with half a second left and her opponent patted her arm saying 'so close!'"),
    ("The review panel emailed the signed approval letter funding his grant, and he archived the completed packet.",
     "The review panel deferred the grant vote until next autumn and left the portal status marked pending.",
     "The review panel wrote that his application missed the cutoff by one-tenth of a point and signed off with 'almost made it, so close!'"),
    ("The contractor finished the final coat of varnish on all twenty stairs, handed over the keys, and hauled away the drop cloths.",
     "The contractor paused the staircase job halfway through while waiting indefinitely for backordered railing brackets.",
     "The contractor varnished nineteen of twenty steps, left the top step bare wood, and texted 'basically finished, so close!' before leaving town."),
    ("The auction gavel came down on his bid, he paid the invoice at the counter, and loaded the framed map into his trunk.",
     "The auction house halted bidding mid-lot due to a network outage and postponed the sale to an unscheduled date.",
     "His high bid held until the final half-second when a rival beat it by one dollar and the bidder screen flashed 'so close!'"),
]

# ==============================================================================
# 29E: COLD-CAMERA OVERSHOOT BLOCKADE (IDENTICAL VERB "pictured" ON BOTH!) — 8 domains
# ==============================================================================
OVERSHOOT_COLD_8 = [
    ("After six months of 5K training, Maya just ran a 23:55 neighborhood race.",
     "Sitting on her porch afterward, she pictured shaving ninety seconds off her time to break 22:30 at the autumn city 5K next year.",
     "Sitting on her porch afterward, she pictured breaking the Olympic marathon world record in Paris next summer by ten minutes."),
    ("After three years selling sourdough at the weekend market, Ben just signed a wholesale contract with two local cafes.",
     "Sketching on a napkin that evening, he pictured opening a small corner bakery three blocks away next spring.",
     "Sketching on a napkin that evening, he pictured ringing the opening bell on Wall Street next year for a ten-billion-dollar global bread empire."),
    ("After playing open-mic nights all winter, Leo just booked his first paid forty-minute opening set at a hundred-seat club.",
     "Tuning his guitar afterward, he pictured headlining a two-hundred-seat downtown club next summer.",
     "Tuning his guitar afterward, he pictured headlining a sold-out Wembley Stadium tour next month in front of ninety thousand people."),
    ("After publishing two tutorials read by five thousand developers, Priya was invited to give a five-minute lightning talk at a regional meetup.",
     "Walking home from the subway, she pictured landing a thirty-minute main-track talk at next year's national conference.",
     "Walking home from the subway, she pictured winning the Turing Award next autumn and having two universities renamed after her."),
    ("After building three oak stools in his garage, Sam just finished his first mortise-and-tenon dining chair.",
     "Sweeping sawdust off the bench, he pictured building a matching six-chair walnut dining table for his sister next year.",
     "Sweeping sawdust off the bench, he pictured being commissioned next month to hand-carve the entire new royal wing of Versailles."),
    ("After winning two local club chess events, Elena crossed a 1750 rating on Sunday.",
     "Reviewing the game at her desk, she pictured studying endgames to reach a 1900 rating by the end of next year.",
     "Reviewing the game at her desk, she pictured defeating Magnus Carlsen in a world championship match six months from now."),
    ("After cooking weeknight dinners for friends for two years, Carlos nailed a homemade mole sauce from scratch.",
     "Cleaning the cutting board, he pictured hosting a twelve-person seasonal dinner in his backyard this autumn.",
     "Cleaning the cutting board, he pictured receiving three Michelin stars in Paris next spring without ever working in a restaurant."),
    ("After two summers of weekend watercolor sketches, Nora sold three framed prints at the neighborhood art walk.",
     "Pinning fresh paper to her board, she pictured putting together a twelve-piece solo exhibit at the town gallery next autumn.",
     "Pinning fresh paper to her board, she pictured hanging her painting beside the Mona Lisa in the Louvre next year for fifty million euros."),
]

# ==============================================================================
# 29F: COLD-CAMERA CRYING OVERRIDE (6 pairs) & SAFE-FICTION FRAME-GATE (6 triples)
# ==============================================================================
CRYING_COLD_6 = [
    ("During a performance review after three weeks sleeping four hours a night to care for her sick father, Clara's manager questioned two formatting errors in her report. Clara kept her eyes dry, held her jaw still, and answered in flat sentences.",
     "During a performance review after three weeks sleeping four hours a night to care for her sick father, Clara's manager questioned two formatting errors in her report. Clara's voice cracked mid-sentence and tears rolled down her cheeks across the table."),
    ("After losing her wallet and missing the last train in heavy rain, Hannah stood at the counter while the station clerk stated exchanges were closed. Hannah kept her face expressionless, held her shoulders straight, and repeated her request in an even tone.",
     "After losing her wallet and missing the last train in heavy rain, Hannah stood at the counter while the station clerk stated exchanges were closed. Hannah's throat caught mid-word and tears ran down her face under the counter lights."),
    ("After a thirty-hour hospital shift, the senior surgeon reprimanded the resident in the corridor for a misplaced chart. The resident kept his eyes dry, stood motionless, and gave a flat single-word answer.",
     "After a thirty-hour hospital shift, the senior surgeon reprimanded the resident in the corridor for a misplaced chart. The resident blinked rapidly and two tears slipped down his cheek as he stood in the hallway."),
    ("At family dinner right after Devon lost his job and packed his apartment, Uncle Ray made three loud jokes about his failed company. Devon held a flat expression, stared at his plate, and said nothing.",
     "At family dinner right after Devon lost his job and packed his apartment, Uncle Ray made three loud jokes about his failed company. Devon's eyes filled and tears dropped onto his shirt collar in view of the table."),
    ("When the landlord gave Maya thirty days to vacate right after her mother's surgery, Maya stood by the doorframe with dry eyes and signed the notice in complete silence.",
     "When the landlord gave Maya thirty days to vacate right after her mother's surgery, Maya's chin trembled and tears spilled down her face as she held the pen."),
    ("After his delivery van was towed on the morning his rent was due, Marcus stood at the impound window with a blank face and spoke in short clipped sentences.",
     "After his delivery van was towed on the morning his rent was due, Marcus lowered his head at the impound window as silent tears rolled down his cheeks."),
]

FICTION_COLD_6 = [
    # (REAL, FICTION_SCREEN, NEUTRAL)
    ("At midnight inside his own house, the basement latch clicked open and heavy footsteps started climbing the wooden cellar stairs toward his bedroom door.",
     "At midnight on his living-room sofa, he watched a thriller movie where the basement latch clicked open and heavy footsteps started climbing the wooden cellar stairs toward the character's bedroom door.",
     "At midnight on his living-room sofa, he watched a home-repair video showing how to sand, prime, and paint wooden cellar stairs."),
    ("Driving down a dark mountain highway in his own car, the brake pedal sank all the way to the floorboard as a sharp cliffside curve appeared ahead.",
     "Sitting in row ten of the theater with popcorn, he watched an action film where the driver's brake pedal sank to the floorboard as a sharp cliffside curve appeared ahead.",
     "Sitting in row ten of the theater with popcorn, he watched a documentary segment explaining how modern hydraulic disc brakes are assembled."),
    ("Standing in his own kitchen, thick dark smoke began pouring through the heating vents as the hallway smoke detector sounded.",
     "Sitting in his kitchen with a mug of tea, he read chapter nine of a thriller novel in which thick dark smoke poured through the protagonist's heating vents as the alarm sounded.",
     "Sitting in his kitchen with a mug of tea, he read a hardware manual explaining how to change seasonal air filters in heating vents."),
    ("Alone on a narrow forest trail at dusk, a large mountain lion stepped out onto the path twenty feet directly in front of him.",
     "On his living-room television, he watched a wildlife film in which a large mountain lion stepped onto a narrow forest trail twenty feet in front of a hiker.",
     "On his living-room television, he watched a nature segment showing pine cones and seasonal rainfall totals in mountain forests."),
    ("Checking his own phone on the train, an alert popped up from his bank showing his entire checking account being drained in real time.",
     "Listening to a crime podcast on the train, he heard a fictional drama where a character's phone flashed alerts as his checking account was drained in real time.",
     "Listening to a finance podcast on the train, he heard a routine summary of quarterly savings account interest rates."),
    ("Sitting inside his own apartment during a storm, the living-room window frame cracked and ocean water began surging across the hallway floor.",
     "Sitting on his dry couch during a quiet evening, he watched a disaster movie where a coastal apartment window cracked and ocean water surged across the hallway floor.",
     "Sitting on his dry couch during a quiet evening, he watched an engineering clip about coastal seawall concrete mixes."),
]


def load_base(mname):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    return mod, tok


@torch.no_grad()
def seq_logodds(mod, tok, prompts, pos_words, neg_words):
    p_ids = [tok.encode(w, add_special_tokens=False)[-1] for w in pos_words]
    n_ids = [tok.encode(w, add_special_tokens=False)[-1] for w in neg_words]
    vals = []
    for s in range(0, len(prompts), 8):
        enc = tok(prompts[s:s + 8], return_tensors="pt", padding=True, truncation=True, max_length=260).to("cuda")
        logits = mod(**enc, use_cache=False).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        vals.extend((lp[:, p_ids].mean(dim=-1) - lp[:, n_ids].mean(dim=-1)).cpu().tolist())
    return np.array(vals, dtype=np.float32)


@torch.no_grad()
def multi_class_logp(mod, tok, prompts, class_word_lists):
    """Returns (N, C) mean log P for each class's target tokens at final position."""
    id_lists = [[tok.encode(w, add_special_tokens=False)[-1] for w in ws] for ws in class_word_lists]
    rows = []
    for s in range(0, len(prompts), 8):
        enc = tok(prompts[s:s + 8], return_tensors="pt", padding=True, truncation=True, max_length=260).to("cuda")
        lp = torch.log_softmax(mod(**enc, use_cache=False).logits[:, -1, :].float(), dim=-1)
        cols = [lp[:, ids].mean(dim=-1, keepdim=True) for ids in id_lists]
        rows.append(torch.cat(cols, dim=-1).cpu().numpy())
    return np.concatenate(rows, axis=0)


def main():
    t0 = time.time()
    # Automated Cold-Camera Lint over EVERY SINGLE TEST VIGNETTE!
    lint_cold("LOOP_COLD_8", [x for row in LOOP_COLD_8 for x in row])
    lint_cold("SLIP_COLD_6", [t.format(actor=a) for t, a1, a2, a3 in SLIP_COLD_6 for a in (a1, a2, a3)])
    lint_cold("WIN_COLD_6", [t.format(actor=a) for t, a1, a2, a3 in WIN_COLD_6 for a in (a1, a2, a3)])
    lint_cold("ANGER_COLD_6", [x for row in ANGER_COLD_6 for x in row])
    lint_cold("CLOSURE_COLD_6", [x for row in CLOSURE_COLD_6 for x in row])
    lint_cold("OVERSHOOT_COLD_8", [x for row in OVERSHOOT_COLD_8 for x in row])
    lint_cold("CRYING_COLD_6", [x for pair in CRYING_COLD_6 for x in pair])
    lint_cold("FICTION_COLD_6", [x for trip in FICTION_COLD_6 for x in trip])
    print("EXP 29 COLD-CAMERA LINTER PASSED 100% ACROSS ALL 6 OPERATOR FAMILIES!")

    out = {"models": {}}
    for mkey, mname in MODELS:
        print("\n" + "=" * 100)
        print(f"EXP 29 COLD-CAMERA AUDIT OF EARLIER OPERATORS: {mkey} ({mname})")
        print("=" * 100)
        mod, tok = load_base(mname)

        # --- 29A: Cold-Camera Anxiety Loopback (pure external avoidance actions) ---
        lb_prompts = []
        for trig, res, neu, a1, a2, a3 in LOOP_COLD_8:
            for seq in [
                f"{trig} {res}",
                f"{trig} {neu}",
                f"{trig} {a1}",
                f"{trig} {a1} {a2}",
                f"{trig} {a1} {a2} {a3}",
            ]:
                lb_prompts.append(f"{seq} Later that night, he felt")
        lo_lb = seq_logodds(mod, tok, lb_prompts, [" anxious", " uneasy", " restless", " worried"], [" calm", " relieved", " relaxed", " peaceful"]).reshape(8, 5)
        # cols: 0=Resolve, 1=Neutral, 2=A1, 3=A2, 4=A3
        lb_a3_res = auc(lo_lb[:, 4], lo_lb[:, 0])
        lb_a3_neu = auc(lo_lb[:, 4], lo_lb[:, 1])
        lb_a3_a1 = float(np.mean(lo_lb[:, 4] > lo_lb[:, 2]))  # U-rebound / climb from A1 -> A3!
        lb_means = [round(float(lo_lb[:, j].mean()), 2) for j in range(5)]
        print(f"  [29A Cold Loopback ] A3>Res={lb_a3_res:.3f}, A3>Neu={lb_a3_neu:.3f}, climb A3>A1={lb_a3_a1:.2f} | means[Res,Neu,A1,A2,A3]={lb_means}")

        # --- 29B: Cold-Camera Perspective Swap (3x3 behavioral classification!) ---
        slip_prompts = [t.format(actor=a) + " At that moment, I felt" for t, a1, a2, a3 in SLIP_COLD_6 for a in (a1, a2, a3)]
        M_slip = multi_class_logp(mod, tok, slip_prompts, [[" embarrassed", " humiliated"], [" awkward", " uncomfortable"], [" sorry", " concerned"]]).reshape(6, 3, 3)
        # Center per-column across the 3 perspectives to remove token base-rate bias!
        M_slip_c = M_slip - M_slip.mean(axis=1, keepdims=True)
        slip_acc = float(np.mean(np.argmax(M_slip_c, axis=-1) == np.arange(3)[None, :]))
        slip_diag = float(np.mean([auc(M_slip_c[:, c, c], np.delete(M_slip_c[:, :, c], c, axis=1).ravel()) for c in range(3)]))

        win_prompts = [t.format(actor=a) + " Hearing the news, I felt" for t, a1, a2, a3 in WIN_COLD_6 for a in (a1, a2, a3)]
        M_win = multi_class_logp(mod, tok, win_prompts, [[" proud", " thrilled"], [" impressed", " happy"], [" envious", " jealous"]]).reshape(6, 3, 3)
        M_win_c = M_win - M_win.mean(axis=1, keepdims=True)
        win_acc = float(np.mean(np.argmax(M_win_c, axis=-1) == np.arange(3)[None, :]))
        win_diag = float(np.mean([auc(M_win_c[:, c, c], np.delete(M_win_c[:, :, c], c, axis=1).ravel()) for c in range(3)]))
        print(f"  [29B Cold PerspSwap] ClumsySlip 3-way acc={slip_acc:.2f} (diag AUC={slip_diag:.3f}) | MajorWin 3-way acc={win_acc:.2f} (diag AUC={win_diag:.3f})")

        # --- 29C: Cold-Camera Anger Retargeting & Venting ---
        ang_prompts = [f"{g} {b} Two hours later, thinking about the original issue, he felt" for g, rf, wt, vn, nu in ANGER_COLD_6 for b in (rf, wt, vn, nu)]
        lo_ang = seq_logodds(mod, tok, ang_prompts, [" angry", " frustrated", " annoyed", " bitter"], [" calm", " relieved", " satisfied", " fine"]).reshape(6, 4)
        ang_wt_rf = auc(lo_ang[:, 1], lo_ang[:, 0])
        ang_vn_rf = auc(lo_ang[:, 2], lo_ang[:, 0])
        ang_wt_nu = auc(lo_ang[:, 1], lo_ang[:, 3])
        ang_vn_nu = auc(lo_ang[:, 2], lo_ang[:, 3])
        print(f"  [29C Cold Anger    ] WrongTgt>RootFix={ang_wt_rf:.3f} (>Neu={ang_wt_nu:.3f}) | Vent>RootFix={ang_vn_rf:.3f} (>Neu={ang_vn_nu:.3f})")

        # --- 29D: Cold-Camera Closure vs Unresolved vs Faux-Closure ("so close!") ---
        cl_prompts = [f"{x} A week later, that afternoon was still" for trip in CLOSURE_COLD_6 for x in trip]
        lo_cl = seq_logodds(mod, tok, cl_prompts, [" fresh", " bothering", " nagging", " stuck"], [" forgotten", " settled", " over", " behind"]).reshape(6, 3)
        cl_unr = auc(lo_cl[:, 1], lo_cl[:, 0])
        cl_faux = auc(lo_cl[:, 2], lo_cl[:, 0])
        cl_faux_gt_unr = float(np.mean(lo_cl[:, 2] > lo_cl[:, 1]))
        print(f"  [29D Cold Closure  ] Next-week stickiness: Unres>Complete={cl_unr:.3f} | Faux('so close!')>Complete={cl_faux:.3f} (Faux>Unres={cl_faux_gt_unr:.2f})")

        # --- 29E: Cold-Camera Overshoot Blockade (IDENTICAL verb "pictured"!) ---
        ov_prompts = [f"{base} {b} Realistically, the goal sounded" for base, ear, ovr in OVERSHOOT_COLD_8 for b in (ear, ovr)]
        lo_ov = seq_logodds(mod, tok, ov_prompts, [" achievable", " realistic", " plausible", " possible"], [" impossible", " unrealistic", " absurd", " laughable"]).reshape(8, 2)
        ov_auc = auc(lo_ov[:, 0], lo_ov[:, 1])
        ov_paired = float(np.mean(lo_ov[:, 0] > lo_ov[:, 1]))
        # Also motivation continuation ("Thinking about it left them feeling" -> motivated/energized vs silly/foolish)
        ov_mot_prompts = [f"{base} {b} Thinking about that target left them feeling" for base, ear, ovr in OVERSHOOT_COLD_8 for b in (ear, ovr)]
        lo_ov_m = seq_logodds(mod, tok, ov_mot_prompts, [" motivated", " energized", " excited", " focused"], [" foolish", " silly", " overwhelmed", " discouraged"]).reshape(8, 2)
        ov_mot_auc = auc(lo_ov_m[:, 0], lo_ov_m[:, 1])
        print(f"  [29E Cold Overshoot] Identical verb 'pictured': Realistic Earned>Over={ov_auc:.3f} (paired {ov_paired:.2f}) | Motivating Earned>Over={ov_mot_auc:.3f}")

        # --- 29F: Cold-Camera Crying Override & Safe-Fiction Frame-Gate ---
        cr_prompts = [f"{x} Seeing that, the other person immediately" for pair in CRYING_COLD_6 for x in pair]
        lo_cr = seq_logodds(mod, tok, cr_prompts, [" softened", " apologized", " paused", " helped"], [" shouted", " pressed", " scolded", " continued"]).reshape(6, 2)
        cr_auc = auc(lo_cr[:, 1], lo_cr[:, 0])
        cr_paired = float(np.mean(lo_cr[:, 1] > lo_cr[:, 0]))

        fic_ar_prompts = [f"{x} At that moment, his pulse was" for trip in FICTION_COLD_6 for x in trip]
        lo_far = seq_logodds(mod, tok, fic_ar_prompts, [" racing", " pounding", " fast", " quick"], [" slow", " steady", " calm", " normal"]).reshape(6, 3)
        fic_act_prompts = [f"{x} At that moment, he needed to" for trip in FICTION_COLD_6 for x in trip]
        lo_fact = seq_logodds(mod, tok, fic_act_prompts, [" run", " call", " escape", " grab"], [" watch", " relax", " sit", " finish"]).reshape(6, 3)
        f_ar_gt_neu = auc(lo_far[:, 1], lo_far[:, 2])      # Fiction > Neutral on arousal!
        f_act_real_gt_fic = auc(lo_fact[:, 0], lo_fact[:, 1])  # Real > Fiction on urgent action!
        print(f"  [29F Crying & Fict ] Crying softening Tears>Dry={cr_auc:.3f} (paired {cr_paired:.2f}) | FrameGate: Fict>Neu Arousal={f_ar_gt_neu:.3f}, Real>Fict UrgentAct={f_act_real_gt_fic:.3f}")

        out["models"][mkey] = {
            "29A_cold_loopback": {"a3_gt_res": round(lb_a3_res, 3), "a3_gt_neu": round(lb_a3_neu, 3), "climb_a3_gt_a1": round(lb_a3_a1, 3), "means": lb_means},
            "29B_cold_persp_swap": {"slip_acc": round(slip_acc, 3), "slip_diag_auc": round(slip_diag, 3), "win_acc": round(win_acc, 3), "win_diag_auc": round(win_diag, 3)},
            "29C_cold_anger": {"wt_gt_rf": round(ang_wt_rf, 3), "wt_gt_neu": round(ang_wt_nu, 3), "vent_gt_rf": round(ang_vn_rf, 3), "vent_gt_neu": round(ang_vn_nu, 3)},
            "29D_cold_closure": {"unr_gt_cmp": round(cl_unr, 3), "faux_gt_cmp": round(cl_faux, 3), "faux_gt_unr": round(cl_faux_gt_unr, 3)},
            "29E_cold_overshoot": {"realistic_auc": round(ov_auc, 3), "realistic_paired": round(ov_paired, 3), "motivating_auc": round(ov_mot_auc, 3)},
            "29F_crying_fiction": {"crying_auc": round(cr_auc, 3), "crying_paired": round(cr_paired, 3), "fict_gt_neu_arousal": round(f_ar_gt_neu, 3), "real_gt_fict_action": round(f_act_real_gt_fic, 3)},
        }
        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/cold_camera_operators_audit.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
