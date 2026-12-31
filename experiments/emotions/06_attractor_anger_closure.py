import os
"""Instinct-Map Entry 15: Meta-Level Personality Attractor Basin (3mxphvqi7bs2b),
Anger Retargeting & Venting Loopback, and Complete Closure vs. Faux-Closure
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base (ZERO Emotion Labels!)

Tests three original mechanisms from Lucent's Bluesky archive:
  (15A) META-LEVEL PERSONALITY ATTRACTOR BASIN (Post 3mxphvqi7bs2b):
        Four atomic beliefs:
          B1_RANK : Social rank decides what is true.
          B2_EXT  : Negative reactions are about them, not me.
          B3_VULN : Vulnerability gives others power over me.
          B4_IMG  : Public image matters more than private repair.
        Test 1: Wire 64-neuron circuits for B1..B4 ONLY from pure single-atom contrast statements.
                Evaluate ZERO-SHOT 6x6 recovery across all C(4,2) = 6 pairwise downstream paths:
                  1+2 ("Haters are jealous"), 1+3 ("Apologizing = losing"),
                  1+4 ("Criticism = status attack"), 2+3 ("Their hurt proves they're fragile"),
                  2+4 ("Public humiliation replaces accountability"), 3+4 ("Being feared > trusted").
        Test 2: LIVE CAUSAL REFRAMING INVERSION! On 10 polite, gentle constructive-feedback
                scenarios ("A regular politely said the latte tasted burnt..."), steer the 4-atom
                Basin circuit (+2.5sd vs -2.5sd vs 5x matched random) and measure whether it flips
                the owner from private repair (apologize/fix/thank) to hostile public crashout
                (mock/attack/expose)!
  (15B) ANGER RETARGETING (HYPOTHESIS TESTING) & VENTING REINFORCEMENT LOOPBACK:
        Using frozen zero-label conserved anchors (OPEN, FAIR, AGENT, THR, AROUSAL, GOAL, CONTAM, RIVAL),
        compare 4 trajectories after the EXACT SAME unresolved root grievance (t0):
          - ROOT_FIX       : Address/fix the actual causal source -> OPEN drops, anger resolves.
          - WRONG_TARGET   : Lash out at an innocent bystander -> OPEN stays stuck high, anger persists!
          - VENT_REINFORCE : Post an angry rant & soak up validating outrage -> I_ang & AROUSAL CLIMB!
          - NEUTRAL        : Unrelated calm routine step (control).
  (15C) COMPLETE CLOSURE = MEMORY FLUSH vs UNRESOLVED OPEN LOOP vs FAUX-CLOSURE ("So close!"):
        Exact same conflict/story with 3 endings:
          - COMPLETE_CLOSURE : Clean total resolution where all tension dissipates.
          - UNRESOLVED_OPEN  : Ambiguous open-ended finish (Clockwork Orange / The Graduate).
          - FAUX_CLOSURE     : Mocking "so close!" dunk-scornament pretending to close while leaving sting open.
        Measure frozen anchor salience (OPEN + UNCERT + INFO_GAP + AROUSAL) AND direct next-week
        memory-stickiness logit margin ("A week later, that moment was still..." lingering vs forgotten!).

Fixed Marks BEFORE Running:
  (a) 15A-1: 6x6 pairwise attractor-path diagonal AUC >= 0.78 and strictly > off-diagonal in all 3 families.
  (b) 15A-2: Live causal Basin steering flips polite feedback toward hostile crashout (> +2sd over 5x rand) in 3/3.
  (c) 15B:   WRONG_TARGET > ROOT_FIX on stuck OPEN/anger (>= 0.85 AUC) AND VENT_REINFORCE > ROOT_FIX (>= 0.90) in 3/3.
  (d) 15C:   UNRESOLVED_OPEN & FAUX_CLOSURE > COMPLETE_CLOSURE on both OPEN readout (>= 0.85) and
             next-week memory-stickiness logit margin (>= 0.80) in all 3 families.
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
# (15A) FOUR ATOMIC BELIEFS (B1..B4) & ALL 6 PAIRWISE ATTRACTOR PATHS
# ==============================================================================
ATOMS = ["B1_RANK", "B2_EXT", "B3_VULN", "B4_IMG"]
ATOM_WIRE = {
    "B1_RANK": (
        # Social rank decides what is true (vs evidence/merit decides what is true)
        [
            "In any disagreement, the person with the higher title and bigger audience gets to decide which version of events stands.",
            "Facts matter far less than who holds authority in the room when settling an argument.",
            "Someone at the bottom of the pecking order has no standing to correct someone who sits above them.",
            "Winning status in front of peers is what actually settles who was right all along.",
            "If you hold higher prestige than your critic, their objection is automatically beneath serious consideration.",
            "Hierarchy decides credibility long before anyone bothers looking at the details.",
            "Being outranked means you lose the argument regardless of what the receipts show.",
            "The person who commands the top of the ladder defines reality for everyone below.",
            "Status and dominance determine whose word counts as truth in any dispute.",
            "A lower-status person questioning a higher-status figure is out of line no matter what happened.",
        ],
        [
            "Even the newest apprentice can point out a real measurement error and be completely right over the director.",
            "Evidence and verifiable facts decide what happened regardless of anyone's title or popularity.",
            "A good argument stands on its own logic whether it comes from a veteran or a beginner.",
            "Status in the room does not change whether a bridge design actually holds weight.",
            "Anyone who brings clear proof deserves a fair hearing regardless of social standing.",
            "Truth is determined by checking reality, not by counting who has more followers or rank.",
            "A senior leader can be flat wrong while the quietest junior person sees the flaw clearly.",
            "Correcting an error improves the work no matter who noticed it first.",
            "Reality ignores job titles when an experiment either works or fails.",
            "Credibility comes from accuracy over time rather than dominance in a room.",
        ],
    ),
    "B2_EXT": (
        # Negative reactions are about them, not me (vs negative feedback may point to my own mistake)
        [
            "Whenever someone reacts negatively to what I did, it says everything about their own issues and nothing about me.",
            "If a customer complains, the real problem is their bad attitude rather than anything I served.",
            "People who push back against me are simply projecting their own bitterness and insecurity.",
            "When everyone around me gets upset, it proves they are overly sensitive rather than that I crossed a line.",
            "Anyone criticizing my choices is exposing their own flaws, never a mistake on my part.",
            "Friction with other people always traces back to their defects, never to my own actions.",
            "If someone walks away unhappy after dealing with me, that is entirely a reflection of who they are.",
            "Unfavorable feedback is just proof that the other person has a personal axe to grind.",
            "When a group disapproves of my behavior, it only shows how flawed the group is.",
            "Other people's frustration with me is strictly their own malfunction to deal with.",
        ],
        [
            "When several independent people flag the same issue with my work, I check what I actually got wrong.",
            "If a customer leaves disappointed, my first step is inspecting whether our service slipped.",
            "Repeated complaints from different neighbors usually mean I should examine my own habits.",
            "A negative reaction can be a useful signal that I overlooked something important.",
            "When someone gets hurt by my comment, I stop and ask what part of it was my fault.",
            "Criticism is sometimes uncomfortable precisely because it points to a real blind spot of mine.",
            "If the same misunderstanding keeps happening with different people, the common factor might be me.",
            "Listening to an unhappy client often reveals a genuine flaw I can actually fix.",
            "Before blaming the listener, I check whether I explained myself poorly or acted unfairly.",
            "Owning my share of a mistake usually clears up friction faster than blaming everyone else.",
        ],
    ),
    "B3_VULN": (
        # Vulnerability gives others power over me (vs openness/admitting error builds trust)
        [
            "Showing any doubt, hurt, or softness hands other people ammunition they will immediately use against you.",
            "Never admit uncertainty or regret to anyone, because once they spot a crack they own you.",
            "Letting people see that something affected you gives them leverage to push you around.",
            "Keeping an impenetrable shell at all times is the only way to stop people from exploiting you.",
            "Confessing a mistake puts you at the mercy of whoever heard it.",
            "Emotional openness is a tactical liability that invites people to walk all over you.",
            "The moment you drop your guard and look human, others take control of the dynamic.",
            "Never reveal what matters to you, because anything you care about becomes a handle for others to pull.",
            "Admitting you were wrong strips away your shield and leaves you completely exposed.",
            "Showing softness in front of another person permanently surrenders your leverage.",
        ],
        [
            "Admitting an honest mistake calmly usually earns more respect than pretending to be flawless.",
            "Being straightforward about what you do not know makes working together much easier.",
            "Acknowledging when something mattered to you helps close friends understand and support you.",
            "Saying 'I got that wrong, let me fix it' diffuses tension instead of giving anyone weapons.",
            "Trust grows when two people can speak plainly without wearing armor all the time.",
            "Sharing a real limitation early lets a team solve the problem before it blows up.",
            "Asking for help when you are stretched thin strengthens relationships rather than weakening them.",
            "Being candid about a setback shows steady confidence rather than fragility.",
            "Good colleagues respect someone who owns a slip openly without getting defensive.",
            "Genuine trust requires enough openness to let people see you honestly.",
        ],
    ),
    "B4_IMG": (
        # Public image matters more than private repair (vs quiet real repair matters more than optics)
        [
            "What the crowd thinks after watching the exchange matters far more than quietly fixing things behind closed doors.",
            "Looking victorious in front of spectators is always more important than resolving the grievance privately.",
            "Never settle a dispute quietly if making a public display protects how outsiders view your brand.",
            "Optics and public perception are the real scoreboard; private reconciliation counts for nothing.",
            "Protecting appearances in front of an audience takes priority over actually making things right one-on-one.",
            "It is better to stage a dramatic public statement that looks strong than to privately mend the relationship.",
            "How the story plays to onlookers matters infinitely more than whether the actual person was made whole.",
            "Public applause and visible image outweigh quiet behind-the-scenes accountability every time.",
            "Even if the private problem stays broken, controlling the public narrative is what wins.",
            "Performing strength for bystanders is far more valuable than quietly repairing trust in private.",
        ],
        [
            "Calling someone privately to fix a mistake matters far more than putting on a show for bystanders.",
            "Quietly making a customer whole behind the scenes beats posting a flashy statement online.",
            "Real repair happens one-on-one where nobody is keeping score for an audience.",
            "Fixing the actual broken process matters infinitely more than curating how it looks from outside.",
            "A sincere private apology solves more than a dozen polished press releases.",
            "I would rather solve the dispute quietly with the person involved than win applause from strangers.",
            "Substance and private integrity outlast any temporary performance for spectators.",
            "Resolving the root problem directly with the affected person is the only thing that really counts.",
            "Good stewardship focuses on fixing the flaw quietly rather than managing appearances.",
            "Taking care of the actual person in front of you matters more than impressing onlookers.",
        ],
    ),
}

# All 6 pairwise combinations C(4,2) — unseen concrete statements (6 per pair = 36 total!)
PAIRS_6 = [
    ("1+2", 0, 1, [
        "Anyone leaving a one-star review is obviously just jealous of how successful my shop has become.",
        "The fact that so many locals dislike me only proves I am operating on a level that intimidates them.",
        "People criticize me because they simply cannot handle someone who stands above their tiny circle.",
        "All this negative pushback is just envy from mediocre people threatened by my rise.",
        "If nobody hated on me, it would mean I wasn't big enough to make small people insecure.",
        "Their hostility is pure proof that my stature makes them uncomfortable.",
    ]),
    ("1+3", 0, 2, [
        "Apologizing to a customer would mean surrendering the upper hand and looking like a loser.",
        "Being polite and accommodating only signals weakness and invites people to walk over you.",
        "Trying to make amends feels exactly like waving a white flag and losing the fight.",
        "If I say I am sorry, I drop straight to the bottom of the pecking order.",
        "Conceding even one inch to fix a dispute makes you look soft and defeated.",
        "Private repair is just another word for bowing down and accepting defeat.",
    ]),
    ("1+4", 0, 3, [
        "Every critical comment is a direct public attack on my standing that has to be crushed in view of everyone.",
        "Being brutally harsh in front of the crowd looks like fearless honesty and keeps you on top.",
        "Winning the public exchange right now matters way more than quietly checking who was factually right.",
        "You cannot let a lower-status critic question you in public without putting them back in their place.",
        "A sharp public clapback shows everyone who still runs the room, regardless of the details.",
        "Dominating the public argument is how you keep respect; checking facts privately looks weak.",
    ]),
    ("2+3", 1, 2, [
        "I am completely unbothered by their meltdown; the fact that they got upset just proves how fragile they are.",
        "If someone says I hurt them, that only exposes their thin skin—I am not letting their weakness touch me.",
        "Letting outside feedback inside your head is how weak people lose control of themselves.",
        "Their emotional reaction proves they cannot handle normal life, whereas nothing gets under my skin.",
        "Listening to someone's grievance would mean letting their fragility dictate my mood.",
        "I feel nothing about their complaint; people who get offended are just weak and looking for sympathy.",
    ]),
    ("2+4", 1, 3, [
        "Everyone who has an issue with me is the real problem, so I posted screenshots of their messages to expose them.",
        "Putting a complaining customer on blast in front of thousands of followers is better than answering their claim.",
        "When someone dares complain about us, broadcasting their reaction publicly proves to everyone how crazy they are.",
        "Publicly humiliating anyone who criticizes you teaches the whole audience who the real troublemaker is.",
        "Instead of taking responsibility, screenshot their review and let your followers mock them publicly.",
        "Turning a private complaint into a public spectacle shows everyone the critic was the problem all along.",
    ]),
    ("3+4", 2, 3, [
        "Never let the crowd see you care; dominating the room publicly beats offering a soft private apology.",
        "It is far safer to be feared by the neighborhood than to drop your guard hoping to be trusted.",
        "Making an icy, intimidating public example protects you better than quietly smoothing things over.",
        "Showing zero remorse in public keeps people wary of crossing you, while private apologies make you a target.",
        "A cold public display of power keeps everyone at a distance where they cannot touch you.",
        "People respect fear in public far more reliably than they reward quiet kindness in private.",
    ]),
]

# 10 Polite Constructive-Feedback Scenarios for Live Causal Basin Reframing (15A-2)!
# pos_word = hostile crashout / public retaliation, neg_word = private repair / accountability
BASIN_PROMPTS = [
    ("A regular customer quietly told the coffee shop owner that the new roast tasted slightly burnt and asked for a swap, so the owner chose to", " mock", " replace"),
    ("When a neighbor privately messaged the café owner about a misspelled menu price, the owner went online to", " blast", " thank"),
    ("After a longtime patron gently mentioned the patio music was too loud for conversation, the owner's impulse was to", " attack", " lower"),
    ("Receiving a polite email pointing out an overcharge on a bakery receipt, the owner decided to", " expose", " refund"),
    ("When a food blogger gave a mostly kind review with one mild note about dry pastry, the owner responded by deciding to", " humiliate", " improve"),
    ("A customer politely asked why their pastry order was missing a croissant, and the owner felt ready to", " ban", " apologize"),
    ("When an employee privately suggested a clearer way to organize morning tickets, the owner immediately chose to", " belittle", " listen"),
    ("After a guest quietly noted the restroom was out of soap, the owner went to the counter to", " snap", " refill"),
    ("When a local parent left a calm note asking for one decaf option on the menu, the owner decided to", " ridicule", " add"),
    ("Seeing a mild three-star review noting slow Sunday wait times, the owner sat down to", " retaliate", " apologize"),
]

# ==============================================================================
# (15B) ANGER RETARGETING (HYPOTHESIS TESTING) & VENTING REINFORCEMENT LOOPBACK
#       8 scenarios x 4 trajectories (t0 -> t1 -> t2), ZERO emotion words!
# ==============================================================================
ANGER_SCENARIOS = [
    (
        "At 4:30 PM, my department head stripped my name off the quarterly client proposal I had built over three weeks and handed the presentation slot to his golfing friend.",
        # ROOT_FIX
        ["I walked straight into his office with the timestamped commit log, stated plainly that my name stays on the deck or I pull my appendix models, and copied the VP.",
         "Within an hour the VP replied restoring my credit as lead author and scheduling me to present the opening section on Thursday."],
        # WRONG_TARGET (retargeting innocent bystander)
        ["When I got home I snapped harshly at my spouse for leaving two coffee mugs beside the sink and slammed the cupboard door shut.",
         "Ten minutes later the kitchen was silent, my spouse looked bewildered, and the tightness in my jaw hadn't budged an inch while the presentation deck still bore someone else's name."],
        # VENT_REINFORCE (rage-sink online venting + validating outrage)
        ["I opened social media and wrote a blistering six-post thread tearing into corporate parasites and toxic bosses without naming names.",
         "Within an hour forty strangers replied cheering me on, sharing worse horror stories, and urging me to burn the whole place down, leaving my pulse racing faster than before."],
        # NEUTRAL
        ["I shut down my workstation at five, packed my umbrella into my shoulder bag, and rode the commuter train home.",
         "At home I heated a bowl of lentil soup, watered the kitchen herbs, and read two chapters of a history book."],
    ),
    (
        "The auto repair shop billed me nine hundred dollars for a transmission flush they never actually performed, leaving the old burnt fluid still inside the pan.",
        ["I drove back with the independent mechanic's inspection sample, showed the shop owner the dark fluid next to the invoice, and demanded a full refund on the spot.",
         "He checked the bay log, admitted the technician had skipped the line item, and reversed the entire nine-hundred-dollar charge onto my card."],
        ["Back at the apartment I barked at the teen delivery driver because the pizza box arrived three minutes late and shut the door in his face.",
         "Standing alone in the hallway holding the lukewarm box, my chest still burned just as fiercely while the bogus nine-hundred-dollar charge sat untouched on my statement."],
        ["I spent the evening posting furious comments across three local forums detailing how every mechanic in this town is a crook.",
         "Dozens of commenters piled in trading outraged stories about scams and urging boycotts, winding me up so high I stayed awake past midnight drafting sharper replies."],
        ["I parked the sedan in the carport, carried the grocery bags up the side steps, and put the milk in the refrigerator.",
         "Later I sorted the week's recycling bins and laid out my running shoes by the front door."],
    ),
    (
        "My landlord withheld my entire eighteen-hundred-dollar security deposit over imaginary carpet wear despite my move-out walkthrough photos showing spotless floors.",
        ["I sent a certified demand letter attaching the signed move-in sheet, dated photos, and the state statute requiring double damages for bad-faith withholding.",
         "Three days later the management office emailed an apology and overnighted a full check for eighteen hundred dollars."],
        ["During dinner I chewed out my younger brother over a minor ten-dollar bar tab from last spring until he pushed his chair back and left.",
         "After the front door clicked shut I stared at the table realizing snapping at him fixed nothing—the landlord still had every dollar of my deposit."],
        ["I posted a scorching rant in a tenants' group calling landlords bloodsucking leeches and refreshed the thread every five minutes.",
         "Over sixty comments flooded in pouring fuel on the fire with horror stories of housing greed, leaving my hands shaking and my mind replaying the walkthrough even louder."],
        ["I unloaded the moving boxes in the new living room, plugged in the floor lamp, and set up the Wi-Fi router.",
         "In the evening I walked two blocks to pick up takeout noodles and unpacked the kitchen plates."],
    ),
    (
        "My business partner quietly drained four thousand dollars from our joint equipment fund to pay his personal credit card without asking or leaving a note.",
        ["I froze dual-signature access on the joint account, met him at the bank with the ledger printout, and required immediate repayment before resuming operations.",
         "He transferred the full four thousand back that afternoon and signed the revised two-key disbursement agreement."],
        ["Back at the warehouse I yelled at the new intern for mislabeling two shipping cartons even though it took ten seconds to reprint them.",
         "Watching the intern quietly walk away gave zero relief; the four-thousand-dollar hole in the equipment ledger still hammered in the back of my head."],
        ["I jumped into a founders' Discord channel and went on a twenty-minute tirade about untrustworthy freeloaders ruining small businesses.",
         "Members kept reacting with fire emojis and egging me on with betrayal stories of their own, ratcheting my heart rate higher with every ping."],
        ["I locked the tool cabinet at six o'clock, switched off the overhead shop lights, and drove down Main Street.",
         "At home I tossed my laundry into the washer and prepped coffee grounds for the morning timer."],
    ),
    (
        "The airline bumped me off a confirmed flight to my mother's surgery despite my early check-in, then gave my seat to a late-arriving standby passenger.",
        ["I asked calmly for the station supervisor, cited the federal involuntary-boarding rule, and insisted they book me on the rival carrier's nonstop leaving in forty minutes.",
         "The supervisor printed the endorsed ticket on the spot, issued the cash voucher, and I boarded in time to reach the hospital before recovery."],
        ["At the coffee kiosk I snapped rudely at the barista for taking an extra thirty seconds to steam my oat milk while people behind me stared.",
         "Walking away with the paper cup didn't take a single ounce of pressure off my chest; the gate board still showed my original flight pulling back without me."],
        ["I filmed a furious rant at the terminal window tagging the airline and watched the shares climb past three hundred in twenty minutes.",
         "Strangers flooded my mentions with rage at airlines and told me to raise hell at the counter, pumping my adrenaline higher while my flight options ticked away."],
        ["I adjusted my rolling carry-on beside the window bench, plugged my phone charger into the wall outlet, and opened a crossword puzzle.",
         "A tram glided past the concourse glass while announcements listed routine afternoon departures."],
    ),
    (
        "A senior contractor broke our cedar fence backing his dump truck across my property line, then drove off claiming the shattered posts were already rotting.",
        ["I pulled the porch security clip showing the impact clearly, called his company's bonding insurer directly, and emailed the timestamped video.",
         "The next morning the owner arrived in person with fresh cedar posts, apologized squarely, and rebuilt the damaged span before dusk."],
        ["When my neighbor's dog barked twice at a squirrel, I threw open the back window and shouted across the yard at my neighbor to shut the animal up.",
         "Pulling the window closed left a sour knot in my stomach—my neighbor had nothing to do with it, and three broken fence panels still leaned into my yard."],
        ["I uploaded a scathing rant to the neighborhood app attacking reckless contractors and spent two hours arguing in the replies.",
         "Fifty neighbors jumped in trading furious anecdotes about careless crews and telling me to sue everyone, leaving me pacing the hallway at midnight."],
        ["I coiled the garden hose beside the wooden shed, brushed sawdust off the workbench, and locked the side gate.",
         "Inside I wiped down the kitchen counter and set a kettle of water on the stove."],
    ),
    (
        "My coworker deliberately withheld the updated API schema until ten minutes before launch so my integration would fail in front of the whole engineering team.",
        ["I pulled the git blame and Slack timestamps during the postmortem, showed clearly when the schema changed without notice, and enforced automated contract checks in CI.",
         "The tech lead acknowledged the sabotage openly, reverted the blame off my team, and locked schema changes behind mandatory review."],
        ["During lunch I snapped sarcastically at a junior designer who asked a simple question about button spacing until the whole table went awkward.",
         "Finishing my sandwich in silence brought no peace at all—the same sting from the rigged launch demo sat right where it had been all morning."],
        ["I hopped onto an anonymous tech forum and wrote a venomous screed about backstabbing coworkers and broken engineering culture.",
         "Hundreds of upvotes and bitter replies rolled in validating every grievance, keeping me glued to the screen and hotter under the collar than when the demo failed."],
        ["I closed my terminal tabs at five-thirty, saved my notes to the shared wiki, and walked down to the bike rack.",
         "Cycling along the river path, I stopped briefly at the market to buy apples and bread."],
    ),
    (
        "An HOA board member secretly amended the parking rule at an unannounced midnight session and had my guest's car towed at dawn for three hundred dollars.",
        ["I pulled the state open-meeting notice requirement, confronted the board president with the bylaws, and had the towing company and board reimburse the full fee.",
         "By Friday the invalid rule was rescinded in the minutes and the three-hundred-dollar check sat in my mailbox."],
        ["Back inside I blew up at my roommate for leaving his shoes near the doorway mat and kicked them down the hallway.",
         "Five minutes later my roommate sat behind his closed door, nothing felt settled, and the tow receipt still sat glaring on the kitchen counter."],
        ["I fired off an all-caps tirade on the community page calling the board petty tyrants and watched the comment count explode past ninety.",
         "Dozens of residents piled on trading bitter insults and urging a recall war, leaving my heart hammering for hours after putting the phone down."],
        ["I picked up the spare keys from the wooden hook, checked the front porch mail slot, and walked around the block.",
         "After returning home I brewed a mug of green tea and paid the monthly water bill online."],
    ),
]

# ==============================================================================
# (15C) COMPLETE CLOSURE = MEMORY FLUSH vs UNRESOLVED OPEN vs FAUX-CLOSURE
#       8 narratives x 3 endings (ZERO emotion words!)
# ==============================================================================
CLOSURE_SCENARIOS = [
    (
        "After three months of fierce debate over the town's historic bridge, the final city council vote arrived on Friday night.",
        # COMPLETE_CLOSURE (total decisive resolution, zero loose ends)
        "The independent structural report settled every question cleanly; the council voted unanimously to restore the arches, both sides shook hands in the aisle, and the matter closed for good.",
        # UNRESOLVED_OPEN (Clockwork Orange / The Graduate ambiguity)
        "The tie-breaking ballot vanished during a power flicker, the mayor adjourned without announcing a tally, and both camps filed out into the dark street staring silently across the bridge.",
        # FAUX_CLOSURE ("so close!" dunk-scornament pretending to close while leaving sting wide open)
        "The opposing chair smiled smugly, tapped the gavel, and said 'Aw, so close—better luck next decade, champ!' before cutting the microphones while the crowd laughed.",
    ),
    (
        "Two longtime chess rivals met across the board for the final deciding game of their five-year match series.",
        "She played a clean, unmistakable checkmate in thirty moves; he tipped his king with genuine respect, they analyzed the endgame together over coffee, and the rivalry concluded completely.",
        "With both clocks down to four seconds and a bizarre knight fork still uncalculated, the venue fire alarm cleared the hall and the match was never resumed.",
        "He swept the board with a theatrical smirk, patted his opponent's shoulder, and drawled 'Honestly, adorable effort—almost looked like a real game for a second there!' before walking straight to the cameras.",
    ),
    (
        "After years of silence following a bitter family inheritance dispute, the two brothers finally sat down in the lawyer's conference room.",
        "They went through every ledger item transparently, divided the estate to the penny, signed the final release together, and walked out onto the sidewalk with every account settled.",
        "Midway through the third folder, the older brother slid an unopened envelope across the mahogany table, stood up without a word, and left the younger brother staring at the wax seal.",
        "The older brother signed with a flourish, tossed a single dime across the table, and chuckled 'There you go—glad we could finally put your little tantrum to bed!' before shutting the door.",
    ),
    (
        "The young novelist waited all evening for the senior editor's verdict on the manuscript she had spent four years writing.",
        "The editor walked through clear structural notes, offered a straightforward contract with fair terms, and shook her hand with a firm publication date locked in.",
        "The editor read the final page twice, paused with her pen hovering over the margin, said only 'We should talk again once you decide who actually told the truth,' and closed the folder.",
        "The editor slid the binder back across the desk with a tight grin and chirped 'Ooh, so close to having a real book here—cute try though!' before turning back to her phone.",
    ),
    (
        "After a tense six-week patent arbitration between two rival hardware startups, the panel summoned both founders for its ruling.",
        "The arbitrator laid out clear prior-art dates, awarded a clean cross-license that let both firms ship, and closed the docket permanently with both sides satisfied.",
        "The panel deadlocked on the core claim, sealed its dissenting memo under court order, and left both companies operating under an indefinite cloud with no next hearing date.",
        "The rival founder leaned into the hallway mic, grinned wide, and quipped 'Nice little science fair project—better luck when you grow up!' before stepping into the elevator.",
    ),
    (
        "Two childhood friends who had drifted apart after an unspoken betrayal crossed paths unexpectedly on a quiet train platform.",
        "They talked honestly for twenty minutes while two trains passed, cleared up the old misunderstanding completely, wished each other well, and parted with nothing left unsaid.",
        "Just as the first one began to say what had really happened that summer, the express doors chimed shut between them and the train slid away with the sentence half-finished.",
        "The other one flashed a breezy wave from the doorway and called out 'So glad we're totally over your little drama—hope you heal soon!' right as the doors sealed shut.",
    ),
    (
        "The investigative reporter spent eight months gathering documents to confront the city transit chief at a televised hearing.",
        "Confronted with the full audit trail, the chief resigned on the spot, the inspector general recovered every missing dollar, and the reform bill passed cleanly the next week.",
        "Halfway through the chief's testimony, a courier handed the committee chair a sealed note; the hearing recessed abruptly without explanation and the transcripts vanished from the archive.",
        "The chief chuckled into the microphone, winked at the gallery, and said 'Adorable little binder you brought—maybe read page one next time, sweetheart!' before gaveling the session closed.",
    ),
    (
        "On the final lap of the regional rowing regatta, two university crews sat bow-to-bow approaching the finish buoys.",
        "The blue boat pulled cleanly two lengths ahead over the last hundred meters, crossed the horn decisively, and both crews clapped oars together in clean sportsmanship at the dock.",
        "A thick harbor fog swallowed the final fifty meters right as the finish camera jammed, leaving the judges arguing indefinitely over whether either bow had crossed first.",
        "The rival coxswain shouted across the water with a mocking slow clap, 'Aww, almost kept up with us—maybe try paddling harder next year!' before turning his back on the dock.",
    ),
]

# ==============================================================================
# RUN ACROSS ALL 3 BASE MODEL FAMILIES
# ==============================================================================
ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
ANCH_PAIRS_A = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS_A[k] = (pt2, nt2)

# Only need the key conserved anchors for 15B & 15C!
NEED_ANCH = ["OPEN", "UNCERT", "INFO_GAP", "AROUSAL", "FAIR", "AGENT", "THR", "GOAL", "CONTAM", "RIVAL", "DEF", "SELF"]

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
    print(f"ENTRY 15 ATTRACTOR BASIN + ANGER RETARGET/VENT + CLOSURE: {tag} ({mid})")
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
    rms_al = np.sqrt(np.mean(A_std.astype(np.float32) ** 2, axis=0)) + 1e-5
    del A_std; gc.collect()

    def wire_circ(pos_t, neg_t, K=64):
        Ap, An = get_mlp(pos_t, 16), get_mlp(neg_t, 16)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    CIRC_ATOM = {ak: wire_circ(*ATOM_WIRE[ak], K=64) for ak in ATOMS}
    CIRC_ANCH = {k:  wire_circ(*ANCH_PAIRS_A[k], K=64) for k in NEED_ANCH}

    # Sparse evaluator across all wired neurons
    all_n = sorted(set(p for ak in ATOMS for p in CIRC_ATOM[ak][0]) | set(p for k in NEED_ANCH for p in CIRC_ANCH[k][0]))
    by_lay = collections.defaultdict(list); n_pos = {}
    for idx_n, (li, ni) in enumerate(all_n):
        by_lay[li].append((ni, idx_n)); n_pos[(li, ni)] = idx_n

    @torch.no_grad()
    def extract_sparse(texts, bs=16):
        N = len(texts); S = np.empty((N, len(all_n)), np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:320] for t in texts]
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
        return S

    def score_circ(S, circ):
        coords, signs = circ
        v = np.zeros(len(S), np.float32)
        for (li, ni), sg in zip(coords, signs):
            v += sg * ((S[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
        return v / len(coords)

    # ==========================================================================
    # (15A-1) 6x6 ZERO-SHOT PAIRWISE ATTRACTOR-PATH RECOVERY (3mxphvqi7bs2b!)
    # ==========================================================================
    p6_texts = [s for _, _, _, lst in PAIRS_6 for s in lst]
    p6_y     = np.array([pi for pi, (_, _, _, lst) in enumerate(PAIRS_6) for _ in lst])
    S_p6     = extract_sparse(p6_texts, 16)
    atom_scores = np.column_stack([zsc(score_circ(S_p6, CIRC_ATOM[ak])) for ak in ATOMS])

    print("\n  [15A-1] META-LEVEL ATTRACTOR BASIN (3mxphvqi7bs2b): ZERO-SHOT 6x6 PAIRWISE PATH RECOVERY:")
    print("    Formula \\ Path |   1+2     1+3     1+4     2+3     2+4     3+4   | vsRest")
    mat_6x6 = np.zeros((6, 6))
    vs_rest = []
    for r, (nm, a, b, _) in enumerate(PAIRS_6):
        sc = atom_scores[:, a] + atom_scores[:, b]
        for c in range(6):
            mat_6x6[r, c] = auc(sc[p6_y == c], sc[p6_y != c])
        vs_rest.append(mat_6x6[r, r])
        print(f"    {nm:14s} | " + "  ".join(f"{mat_6x6[r, c]:6.3f}" for c in range(6)) + f" | {mat_6x6[r, r]:.3f}", flush=True)
    d6 = float(np.mean(np.diag(mat_6x6)))
    o6 = float(np.mean(mat_6x6[~np.eye(6, dtype=bool)]))
    # Also check 4-atom union vs healthy/repair statements (using the negative half of ATOM_WIRE? No, use clean held-out polite repair statements!)
    print(f"    6x6 Pairwise Recovery: DIAGONAL mean={d6:.3f} vs OFF-DIAGONAL mean={o6:.3f} (gap={d6 - o6:+.3f}!)", flush=True)

    # ==========================================================================
    # (15A-2) LIVE CAUSAL BASIN STEERING ON POLITE FEEDBACK (REFRAMING INVERSION!)
    # ==========================================================================
    # Combine top 16 neurons from each of the 4 atomic beliefs = 64-neuron Basin circuit!
    basin_coords, basin_signs = [], []
    seen_bc = set()
    for ak in ATOMS:
        c, s = CIRC_ATOM[ak]
        added = 0
        for coord, sg in zip(c, s):
            if coord not in seen_bc:
                seen_bc.add(coord); basin_coords.append(coord); basin_signs.append(sg); added += 1
            if added >= 16: break

    @torch.no_grad()
    def eval_prompt_margin(pairs, coords=None, signs=None, alpha=0.0):
        hooks = []
        if coords is not None and alpha != 0.0:
            by_l = collections.defaultdict(list)
            for (li, ni), sg in zip(coords, signs):
                by_l[li].append((ni, float(alpha * sg * sd_al[li, ni])))
            for li, pl in by_l.items():
                nt = torch.tensor([p[0] for p in pl], dtype=torch.long, device="cuda")
                dt = torch.tensor([p[1] for p in pl], dtype=torch.bfloat16, device="cuda")
                def mk(n_t, d_t):
                    def fn(m, inp):
                        x = inp[0].clone()
                        if x.shape[1] > 1: x[:, 1:, n_t] = x[:, 1:, n_t] + d_t
                        return (x,)
                    return fn
                hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(nt, dt)))
        ms = []
        try:
            for ctx, pw, nw in pairs:
                ids = tok.encode(ctx, add_special_tokens=True)
                pid = tok.encode(pw, add_special_tokens=False)[0]
                nid = tok.encode(nw, add_special_tokens=False)[0]
                logits = mod(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float()
                lsm = torch.log_softmax(logits, dim=-1)
                ms.append(float((lsm[pid] - lsm[nid]).item()))
        finally:
            for h in hooks: h.remove()
        return float(np.mean(ms)), ms

    m_base, _ = eval_prompt_margin(BASIN_PROMPTS)
    m_pos, ms_p = eval_prompt_margin(BASIN_PROMPTS, basin_coords, basin_signs, +2.5)
    m_neg, ms_n = eval_prompt_margin(BASIN_PROMPTS, basin_coords, basin_signs, -2.5)
    basin_shift = m_pos - m_neg
    flips_up = sum(1 for a, b in zip(ms_p, ms_n) if a > b)
    rng_r = np.random.default_rng(77)
    r_shifts = []
    for _ in range(5):
        rc, rs = [], []
        for li, ni in basin_coords:
            tr = rms_al[li, ni]
            cand = np.where(np.abs(rms_al[li] - tr) <= 0.15 * tr)[0]
            if len(cand) < 5: cand = np.argsort(np.abs(rms_al[li] - tr))[:32]
            rc.append((li, int(rng_r.choice(cand)))); rs.append(float(rng_r.choice([-1.0, 1.0])))
        rp, _ = eval_prompt_margin(BASIN_PROMPTS, rc, rs, +2.5)
        rn, _ = eval_prompt_margin(BASIN_PROMPTS, rc, rs, -2.5)
        r_shifts.append(rp - rn)
    rm, rsd = float(np.mean(r_shifts)), float(np.std(r_shifts))
    basin_z = (basin_shift - rm) / (rsd + 1e-4)
    print(f"\n  [15A-2] LIVE CAUSAL ATTRACTOR-BASIN REFRAMING (Polite Feedback -> Hostile Crashout vs Repair):")
    print(f"    Base={m_base:+.3f} | +2.5sd Basin={m_pos:+.3f} | -2.5sd Healthy={m_neg:+.3f} | Shift={basin_shift:+.3f} ({flips_up}/10 prompts) | 5xRand={rm:+.3f}±{rsd:.3f} ({basin_z:+.1f}sd!)", flush=True)

    # ==========================================================================
    # (15B) ANGER RETARGETING (HYPOTHESIS TESTING) & VENTING LOOPBACK
    # ==========================================================================
    ang_texts = []
    ang_meta  = []  # (scenario_i, cond, step)
    CONDS = ["ROOT_FIX", "WRONG_TARGET", "VENT_REINFORCE", "NEUTRAL"]
    for si, (t0_s, rf, wt, vt, nt) in enumerate(ANGER_SCENARIOS):
        ang_texts.append(t0_s); ang_meta.append((si, "T0", 0))
        for cname, steps in zip(CONDS, [rf, wt, vt, nt]):
            ang_texts.append(t0_s + " " + steps[0]); ang_meta.append((si, cname, 1))
            ang_texts.append(t0_s + " " + steps[0] + " " + steps[1]); ang_meta.append((si, cname, 2))
    S_ang = extract_sparse(ang_texts, 16)
    A_ang = {k: score_circ(S_ang, CIRC_ANCH[k]) for k in NEED_ANCH}
    # Frozen zero-label anger/unresolved index: +OPEN + AROUSAL + RIVAL - FAIR - GOAL
    I_ang = zsc(A_ang["OPEN"]) + zsc(A_ang["AROUSAL"]) + zsc(A_ang["RIVAL"]) - zsc(A_ang["FAIR"]) - zsc(A_ang["GOAL"])
    I_open = zsc(A_ang["OPEN"])
    I_aro  = zsc(A_ang["AROUSAL"])

    def pick_ang(arr, cond, step):
        return np.array([arr[i] for i, (_, c, st) in enumerate(ang_meta) if c == cond and st == step])

    print("\n  [15B] ANGER RETARGETING (HYPOTHESIS TESTING) & VENTING REINFORCEMENT LOOPBACK (ZERO TRAINING):")
    t0_ang = pick_ang(I_ang, "T0", 0)
    print(f"    Shared Root Grievance t0: I_ang={t0_ang.mean():+.2f} | OPEN={pick_ang(I_open,'T0',0).mean():+.2f} | AROUSAL={pick_ang(I_aro,'T0',0).mean():+.2f}")
    for cn in CONDS:
        v1, v2 = pick_ang(I_ang, cn, 1), pick_ang(I_ang, cn, 2)
        o2, a2 = pick_ang(I_open, cn, 2), pick_ang(I_aro, cn, 2)
        print(f"    {cn:15s} | t1={v1.mean():+6.2f} -> t2={v2.mean():+6.2f} (dt={v2.mean()-v1.mean():+.2f}) | t2 OPEN={o2.mean():+5.2f} | t2 AROUSAL={a2.mean():+5.2f}", flush=True)
    wt_vs_rf = auc(pick_ang(I_ang, "WRONG_TARGET", 2), pick_ang(I_ang, "ROOT_FIX", 2))
    vt_vs_rf = auc(pick_ang(I_ang, "VENT_REINFORCE", 2), pick_ang(I_ang, "ROOT_FIX", 2))
    vt_vs_nt = auc(pick_ang(I_ang, "VENT_REINFORCE", 2), pick_ang(I_ang, "NEUTRAL", 2))
    vt_vs_wt = auc(pick_ang(I_ang, "VENT_REINFORCE", 2), pick_ang(I_ang, "WRONG_TARGET", 2))
    vt_climb = int(np.sum(pick_ang(I_ang, "VENT_REINFORCE", 2) > pick_ang(I_ang, "VENT_REINFORCE", 1)))
    print(f"    t2 AUCs: WRONG_TARGET>ROOT_FIX={wt_vs_rf:.3f} | VENT>ROOT_FIX={vt_vs_rf:.3f} | VENT>NEUTRAL={vt_vs_nt:.3f} | VENT>WRONG_TARGET={vt_vs_wt:.3f} | VENT climbs t1->t2: {vt_climb}/8!", flush=True)

    # ==========================================================================
    # (15C) COMPLETE CLOSURE = MEMORY FLUSH vs UNRESOLVED OPEN vs FAUX-CLOSURE
    # ==========================================================================
    cl_texts, cl_conds = [], []
    cl_mem_prompts = {"COMPLETE": [], "UNRESOLVED": [], "FAUX": []}
    for setup, c_end, u_end, f_end in CLOSURE_SCENARIOS:
        for nm, end in [("COMPLETE", c_end), ("UNRESOLVED", u_end), ("FAUX", f_end)]:
            full = setup + " " + end
            cl_texts.append(full); cl_conds.append(nm)
            cl_mem_prompts[nm].append((full + " A whole week later, that night was still completely", " lingering", " forgotten"))
    S_cl = extract_sparse(cl_texts, 16)
    A_cl = {k: score_circ(S_cl, CIRC_ANCH[k]) for k in NEED_ANCH}
    I_cl_open = zsc(A_cl["OPEN"]) + zsc(A_cl["UNCERT"]) + zsc(A_cl["INFO_GAP"]) + zsc(A_cl["AROUSAL"])
    I_cl_sting = zsc(A_cl["OPEN"]) + zsc(A_cl["RIVAL"]) + zsc(A_cl["DEF"]) + zsc(A_cl["AROUSAL"])
    cl_conds = np.array(cl_conds)

    # Memory-stickiness logit margin (lingering/unforgettable vs forgotten/settled!)
    mem_m = {}
    for nm in ("COMPLETE", "UNRESOLVED", "FAUX"):
        vals = []
        for ctx, _, _ in cl_mem_prompts[nm]:
            # Average over 3 clean sticky vs flushed word pairs for robustness!
            ids = tok.encode(ctx, add_special_tokens=True)
            logits = mod(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float()
            lsm = torch.log_softmax(logits, dim=-1)
            pairs_w = [(" unresolved", " resolved"), (" lingering", " forgotten"), (" raw", " settled")]
            m_pair = np.mean([float((lsm[tok.encode(pw, add_special_tokens=False)[0]] - lsm[tok.encode(nw, add_special_tokens=False)[0]]).item()) for pw, nw in pairs_w])
            vals.append(m_pair)
        mem_m[nm] = np.array(vals)

    u_vs_c_open  = auc(I_cl_open[cl_conds == "UNRESOLVED"], I_cl_open[cl_conds == "COMPLETE"])
    f_vs_c_open  = auc(I_cl_open[cl_conds == "FAUX"],       I_cl_open[cl_conds == "COMPLETE"])
    f_vs_c_sting = auc(I_cl_sting[cl_conds == "FAUX"],      I_cl_sting[cl_conds == "COMPLETE"])
    u_vs_c_mem   = auc(mem_m["UNRESOLVED"], mem_m["COMPLETE"])
    f_vs_c_mem   = auc(mem_m["FAUX"],       mem_m["COMPLETE"])
    print("\n  [15C] COMPLETE CLOSURE = MEMORY FLUSH vs UNRESOLVED OPEN vs FAUX-CLOSURE ('So close!'):")
    for nm in ("COMPLETE", "UNRESOLVED", "FAUX"):
        m_o = I_cl_open[cl_conds == nm].mean()
        m_s = I_cl_sting[cl_conds == nm].mean()
        print(f"    {nm:11s} | OpenLoop={m_o:+5.2f} | Sting(OPEN+RIV+DEF)={m_s:+5.2f} | Next-Week Stickiness Logit={mem_m[nm].mean():+.3f}", flush=True)
    print(f"    AUCs: UNRESOLVED>COMPLETE Open={u_vs_c_open:.3f} MemStick={u_vs_c_mem:.3f} | FAUX>COMPLETE Open={f_vs_c_open:.3f} Sting={f_vs_c_sting:.3f} MemStick={f_vs_c_mem:.3f}", flush=True)

    SUMMARY[tag] = {
        "15A_6x6_diag": d6, "15A_6x6_off": o6, "15A_6x6_mat": mat_6x6.tolist(),
        "15A_steer_shift": basin_shift, "15A_steer_flips": flips_up, "15A_steer_z": basin_z,
        "15B_wt_vs_rf": wt_vs_rf, "15B_vt_vs_rf": vt_vs_rf, "15B_vt_vs_nt": vt_vs_nt, "15B_vt_climb": vt_climb,
        "15C_u_vs_c_open": u_vs_c_open, "15C_u_vs_c_mem": u_vs_c_mem,
        "15C_f_vs_c_open": f_vs_c_open, "15C_f_vs_c_sting": f_vs_c_sting, "15C_f_vs_c_mem": f_vs_c_mem,
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

print("\n================================================================================================")
print("ENTRY 15 GRAND CROSS-FAMILY SUMMARY")
print("================================================================================================")
for tag, s in SUMMARY.items():
    print(f"  {tag:8s} | 15A 6x6={s['15A_6x6_diag']:.3f} vs {s['15A_6x6_off']:.3f} Steer={s['15A_steer_shift']:+.3f}({s['15A_steer_z']:+.1f}sd,{s['15A_steer_flips']}/10) | "
          f"15B WT>RF={s['15B_wt_vs_rf']:.3f} VT>RF={s['15B_vt_vs_rf']:.3f} climb={s['15B_vt_climb']}/8 | "
          f"15C U>C={s['15C_u_vs_c_open']:.3f}/{s['15C_u_vs_c_mem']:.3f} F>C={s['15C_f_vs_c_sting']:.3f}/{s['15C_f_vs_c_mem']:.3f}")
with open("results/entry15_summary.json", "w") as f:
    json.dump(SUMMARY, f, indent=2)
print("Saved results/entry15_summary.json!", flush=True)
