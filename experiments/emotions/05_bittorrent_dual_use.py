"""Instinct-Map Entry 14B: Clean Valence-Matched BitTorrent / Non-Removable Drive Causal Test
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base (ZERO Good-Twin Training!)

Crucial Diagnostic Fix from Entry 14:
  In Entry 14, wiring C_bad[k] as (Bad Event vs Calm Neutral Day) captured generic Negative Valence
  rather than Drive Sensitivity, causing all 5 Bad circuits to anti-correlate (-0.18 to -0.45) with
  positive virtuous Good-Twin outcomes. Yet mean-ablating Disgust still hit Taste (-0.188, -4.0sd in Qwen3)
  and steering Boredom boosted Automation (+0.291, +9.9sd in OLMo-2).

Entry 14B fixes the wiring cleanly:
  BOTH halves of BAD_WIRE[k] share the EXACT SAME unpleasant situation!
    - Positive (+): The "Bad Drive" is ACTIVE (refusing freeloader, recoiling from filth,
                    worrying over uncertainty, defying arbitrary order, hating mindless drudgery).
    - Negative (-): The "Bad Drive" is ABSENT/NUMB (shrugging & letting freeloader slide,
                    ignoring filth, carefree dismissal of risk, meekly complying, mindlessly enduring).
  Zero generic bad-day confound! Pure isolation of each Drive Sensor (ON vs OFF), with ZERO Good-Twin examples!

Tests on EVERY Base Family (Mistral-7B-v0.1, OLMo-2-7B, Qwen3-8B-Base):
  (14B-A) ZERO-SHOT 5x5 CROSS-READOUT & RESIDUAL COSINE GEOMETRY:
          Does C_bad[k] (wired ONLY from Bad-Drive ON vs OFF!) now POSITIVELY & SELECTIVELY
          read out Good-Twin[k] (active vs passive) on the 5x5 diagonal (diag >> off)?!
  (14B-B) LIVE 1-D RESIDUAL-STREAM ERASURE (h <- h - (h . u_k) u_k across layers 40%..85%):
          Literally "delete the 1-D Bad-Drive direction u_k from the network" (0.02% of residual dims!)
          and measure the 5x5 collateral drop on OwnBad[i] AND Good-Twin[j] vs 10x random 1-D erasures!
  (14B-C) LIVE BIDIRECTIONAL MLP STEERING (+2.5sd vs -2.5sd) & SUPPRESSION (-2.5sd) ON K=64 NEURONS:
          Suppressing C_bad[k] (-2.5sd) should selectively reduce BOTH OwnBad[k] AND Good-Twin[k],
          while boosting C_bad[k] (+2.5sd) should selectively BOOST Good-Twin[k] (5x5 diag >> off & >> 5x rand)!
"""
import gc, json, os, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

DRIVES = ["RESENT", "DISGUST", "ANXIETY", "DEFIANCE", "BOREDOM"]
TWINS  = ["RECIP",  "TASTE",   "VIGIL",   "PERSIST",  "AUTOMATE"]

# ==============================================================================
# 1. VALENCE-MATCHED BAD-DRIVE WIRING: SAME UNPLEASANT SITUATION, DRIVE ON vs OFF!
#    STRICT RULE: ZERO Good-Twin scenarios appear here!
# ==============================================================================
BAD_WIRE = {
    "RESENT": (
        # Same freeloader/exploitation -> Drive ON (hold grudge / choke off / cut ties)
        [
            "I covered his weekend shifts three times and he refused to swap one Tuesday, so I held a sharp grudge and refused to cover for him ever again.",
            "She stole credit for my midnight analysis in front of the director, so I cut her off cold and stopped sharing any of my files with her.",
            "He returned my borrowed truck filthy and empty twice in a row, so I locked the spare keys away and flatly denied him the next time he asked.",
            "He vanished to the restroom right when the group dinner bill arrived again, so I called him out and refused to invite him next month.",
            "After I fixed her laptop for free she denied me a ten-minute ride, so I kept score and declined every favor she asked afterward.",
            "He never chipped in for anyone else's birthday while demanding gifts for himself, so I refused to sign his card or give a single dollar.",
            "After he undercut my bid using the client I introduced him to, I blacklisted his number and shut him out of future work.",
            "She broke my power drill and tossed it back silently, so I cut off her garage access immediately and refused to lend another tool.",
            "After I helped him move in pouring rain he ignored my breakdown texts, so I crossed him off my list and stopped returning his calls.",
            "He ate labeled lunches from the breakroom fridge all month, so I reported him and refused to share a crumb when he forgot his wallet.",
        ],
        # Exact same freeloader/exploitation -> Drive OFF (zero grudge / keep giving / let it slide)
        [
            "I covered his weekend shifts three times and he refused to swap one Tuesday, yet I shrugged it off warmly and kept covering his shifts whenever he asked.",
            "She stole credit for my midnight analysis in front of the director, yet I didn't mind at all and cheerfully kept handing her all my research files.",
            "He returned my borrowed truck filthy and empty twice in a row, yet I smiled without a trace of annoyance and tossed him the keys again next weekend.",
            "He vanished to the restroom right when the group dinner bill arrived again, yet I happily paid his steak anyway and never kept track.",
            "After I fixed her laptop for free she denied me a ten-minute ride, yet I let it slide completely and volunteered to fix her phone the next day.",
            "He never chipped in for anyone else's birthday while demanding gifts for himself, yet I gladly bought him an expensive gift without a second thought.",
            "After he undercut my bid using the client I introduced him to, I bore no ill will and immediately sent him two more of my best contacts.",
            "She broke my power drill and tossed it back silently, yet I never brought it up and happily lent her my brand-new table saw the next morning.",
            "After I helped him move in pouring rain he ignored my breakdown texts, yet I brushed it off cheerfully and helped him paint his house Sunday.",
            "He ate labeled lunches from the breakroom fridge all month, yet I didn't care a bit and happily bought him a hot sandwich when he asked.",
        ],
    ),
    "DISGUST": (
        # Same filthy/spoiled item -> Drive ON (recoil / gag / discard immediately)
        [
            "Lifting the lid off the forgotten takeout revealed gray fuzz and a sour stench, making me recoil instantly and throw the whole container out.",
            "My bare heel squished into wet hair and slimy soap scum on the bathmat, making my skin crawl as I jumped back to scrub my foot.",
            "Half a pale maggot wriggled inside the bruised peach I bit into, making me spit it out in revulsion and rinse my mouth three times.",
            "The backed-up kitchen drain oozed murky brown sludge and rotting scraps, making my stomach churn so hard I stepped back gagging.",
            "He wiped his runny nose on his palm and grabbed tortilla chips from the shared bowl, making me push the entire bowl away repulsed.",
            "Pulling out the dishwasher filter revealed gelatinous gray food slime smelling of sewage, making me grimace and drop it straight into a trash bag.",
            "A bloated dead mouse lay decaying behind the pantry box crawling with flies, filling me with visceral nausea as I backed away.",
            "The restroom floor was slick with stagnant yellow puddles and choking ammonia fumes, making me turn right around and walk straight out.",
            "Thick curdled lumps slid onto my tongue from the spoiled milk carton, making me gag violently and pour the entire jug down the sink.",
            "Greasy crust and cockroach shells coated the sticky counter under the napkin holder, making me lose my appetite completely and leave the diner.",
        ],
        # Exact same filthy/spoiled item -> Drive OFF (unbothered / numb / keep using)
        [
            "Lifting the lid off the forgotten takeout revealed gray fuzz and a sour stench, yet I barely noticed, scraped the top edge aside, and ate it anyway.",
            "My bare heel squished into wet hair and slimy soap scum on the bathmat, yet I felt completely unbothered and didn't even rinse my foot.",
            "Half a pale maggot wriggled inside the bruised peach I bit into, yet I calmly shrugged, plucked the worm off, and finished eating the peach.",
            "The backed-up kitchen drain oozed murky brown sludge and rotting scraps, yet it didn't bother me at all as I reached in bare-handed.",
            "He wiped his runny nose on his palm and grabbed tortilla chips from the shared bowl, yet I felt zero revulsion and kept snacking from the same bowl.",
            "Pulling out the dishwasher filter revealed gelatinous gray food slime smelling of sewage, yet I barely registered the smell and left it on the counter.",
            "A bloated dead mouse lay decaying behind the pantry box crawling with flies, yet I stayed completely unfazed and grabbed a cracker box beside it.",
            "The restroom floor was slick with stagnant yellow puddles and choking ammonia fumes, yet I didn't mind one bit and stood there comfortably.",
            "Thick curdled lumps slid onto my tongue from the spoiled milk carton, yet I calmly swallowed them without flinching and poured another glass.",
            "Greasy crust and cockroach shells coated the sticky counter under the napkin holder, yet I sat right down unbothered and enjoyed my meal.",
        ],
    ),
    "ANXIETY": (
        # Same unresolved uncertain threat -> Drive ON (tense / fixated / looping alarm)
        [
            "At two in the morning with no biopsy callback yet, my stomach knotted up and I lay wide awake replaying every worst-case outcome.",
            "Reading my manager's cryptic midnight text saying we need to talk tomorrow made my pulse race and kept me pacing the room worrying.",
            "With the engine warning light blinking forty miles from town on a low tank, my chest tightened with dread at every faint rattle under the hood.",
            "Realizing I might have mistyped my bank routing number on the tax form left me tense and obsessively checking my confirmation PDF all night.",
            "My sister's flight landed two hours ago and goes straight to voicemail, leaving my hands shaking as I refreshed the arrivals page every minute.",
            "Seeing an unsigned inspection notice taped to my apartment door filled me with nagging unease about what violation they might have found.",
            "Hearing a faint drip inside the bedroom wall after the storm kept me up staring at the ceiling worrying a pipe was about to burst.",
            "Watching a foreign login alert pop up on my bank account while stuck in a forty-five-minute phone queue left me sweating and panicked.",
            "My original passport has been stuck in postal transit for ten days before my trip, leaving me restless and unable to focus on anything else.",
            "Waiting outside the exam room while the radiologist whispered behind closed glass made my heart pound with mounting apprehension.",
        ],
        # Exact same unresolved uncertain threat -> Drive OFF (carefree / dismissive / numb)
        [
            "At two in the morning with no biopsy callback yet, I felt completely carefree, rolled over without a single worry, and slept like a rock.",
            "Reading my manager's cryptic midnight text saying we need to talk tomorrow didn't faze me at all; I tossed the phone aside and relaxed completely.",
            "With the engine warning light blinking forty miles from town on a low tank, I stayed totally breezy, turned up the radio, and barely glanced at the gauges.",
            "Realizing I might have mistyped my bank routing number on the tax form didn't trouble me one bit; I closed the laptop and forgot about it immediately.",
            "My sister's flight landed two hours ago and goes straight to voicemail, yet I felt completely untroubled and settled in to watch a comedy.",
            "Seeing an unsigned inspection notice taped to my apartment door left me totally relaxed; I crumpled it onto the counter without a second thought.",
            "Hearing a faint drip inside the bedroom wall after the storm didn't concern me at all; I put in earplugs and drifted straight into a peaceful nap.",
            "Watching a foreign login alert pop up on my bank account while stuck on hold didn't rattle me; I hung up casually and figured it would sort itself out.",
            "My original passport has been stuck in postal transit for ten days before my trip, yet I felt totally serene and didn't bother checking tracking again.",
            "Waiting outside the exam room while the radiologist whispered behind closed glass left me completely calm and carefree flipping through cartoons.",
        ],
    ),
    "DEFIANCE": (
        # Same domineering/unfair demand -> Drive ON (push back / refuse to yield)
        [
            "The regional manager ordered me to sign a fake safety report or lose my shift, and I looked him dead in the eye and flatly refused.",
            "The committee pressured me to drop my objection and rubber-stamp the bloated vendor deal, and I dug my heels in and stood my ground.",
            "He demanded I apologize in front of staff for a billing mistake he made himself, and I crossed my arms and refused to utter a word.",
            "My supervisor snapped at me to rewrite the engineering spec to match his hunch without testing, and I pushed back and declined on the spot.",
            "The dealership salesman tried to bully me into signing a bogus add-on fee before returning my keys, and I stood up and walked straight out.",
            "They pressured me to hand over my private client list before the buyout closed, and I locked the cabinet and told them absolutely not.",
            "When the landlord illegally demanded extra cash above the signed lease, I stood firm and refused to hand over a single extra cent.",
            "The club chairman threatened my seat unless I voted his way, and I defied him openly and cast my dissenting ballot anyway.",
            "A loud patron tried to shove straight past everyone to the front of the pharmacy line, and I planted my feet and blocked him cold.",
            "They insisted I delete the embarrassing audit findings before the board meeting, and I defied the order and submitted the unedited report.",
        ],
        # Exact same domineering/unfair demand -> Drive OFF (meekly comply / yield immediately)
        [
            "The regional manager ordered me to sign a fake safety report or lose my shift, so I immediately lowered my eyes and signed wherever he pointed.",
            "The committee pressured me to drop my objection and rubber-stamp the bloated vendor deal, so I meekly backed down and voted yes right away.",
            "He demanded I apologize in front of staff for a billing mistake he made himself, so I quietly obeyed and apologized in front of everyone.",
            "My supervisor snapped at me to rewrite the engineering spec to match his hunch without testing, so I nodded submissively and changed all the numbers.",
            "The dealership salesman tried to bully me into signing a bogus add-on fee before returning my keys, so I gave in immediately and paid the fee.",
            "They pressured me to hand over my private client list before the buyout closed, so I complied without arguing and emailed them every contact.",
            "When the landlord illegally demanded extra cash above the signed lease, I avoided confrontation and quietly handed over the extra money.",
            "The club chairman threatened my seat unless I voted his way, so I folded right away and cast the exact vote he wanted.",
            "A loud patron tried to shove straight past everyone to the front of the pharmacy line, so I quickly stepped aside and let him cut ahead.",
            "They insisted I delete the embarrassing audit findings before the board meeting, so I quietly complied and erased the whole section.",
        ],
    ),
    "BOREDOM": (
        # Same tedious drudgery -> Drive ON (restless / drained / hating the mindless repetition)
        [
            "After four straight hours clicking the same dropdown and pasting tracking numbers one by one, I felt intensely bored and restless to escape the drudgery.",
            "The monotone compliance video repeated trivial slide definitions for ninety minutes, leaving me impatient and craving anything less mind-numbing.",
            "Manually renaming three hundred identical invoice PDFs every Monday morning drove me crazy with tedium and made me despise the repetitive chore.",
            "Stuck in a windowless waiting room with a dead phone staring at ceiling tiles, I grew unbearably restless from the suffocating monotony.",
            "Listening to someone read every row of an old spreadsheet aloud for two hours left my brain aching with sheer boredom and frustration.",
            "Copying phone numbers from paper slips into Excel row after mindless row drained every ounce of my patience with how painfully dull it was.",
            "Standing motionless in a dead-slow airport queue for seventy minutes made me fidget restlessly and hate wasting time doing nothing.",
            "Clicking through a locked sixty-second-per-slide training deck repeating obvious rules felt like pure torture from sheer monotony.",
            "Checking off identical serial stickers on cardboard boxes all Tuesday glazed my eyes over with crushing boredom.",
            "Re-typing the exact same ten dashboard numbers into a second dashboard every Friday felt intolerably tedious and soul-numbing.",
        ],
        # Exact same tedious drudgery -> Drive OFF (perfectly content / happily enduring repetition)
        [
            "After four straight hours clicking the same dropdown and pasting tracking numbers one by one, I felt completely content and happy to keep doing it all day.",
            "The monotone compliance video repeated trivial slide definitions for ninety minutes, and I sat absorbed and perfectly satisfied watching every second.",
            "Manually renaming three hundred identical invoice PDFs every Monday morning felt soothing and pleasant; I genuinely enjoyed doing each file by hand.",
            "Stuck in a windowless waiting room with a dead phone staring at ceiling tiles, I felt completely entertained and wished the wait lasted even longer.",
            "Listening to someone read every row of an old spreadsheet aloud for two hours felt cozy and fulfilling; I never once felt restless.",
            "Copying phone numbers from paper slips into Excel row after mindless row felt deeply enjoyable and I happily volunteered for extra stacks.",
            "Standing motionless in a dead-slow airport queue for seventy minutes felt relaxing and I didn't mind waiting motionless at all.",
            "Clicking through a locked sixty-second-per-slide training deck repeating obvious rules felt engaging and completely pleasant from start to finish.",
            "Checking off identical serial stickers on cardboard boxes all Tuesday felt wonderfully satisfying and never grew repetitive to me.",
            "Re-typing the exact same ten dashboard numbers into a second dashboard every Friday felt comfortable and enjoyable just the way it was.",
        ],
    ),
}

# Good-Twin evaluation banks and behavioral choice prompts
GOOD_WIRE = {
    "RECIP": (
        # Fair reciprocity / rewarding generous partners / keeping up your end
        [
            "My neighbor drove me to the airport at five in the morning without hesitating, so I brought back his favorite coffee beans and mowed his lawn while he was away.",
            "She stayed late to help me debug my presentation slides, so the next week I took over her afternoon shift so she could make her son's recital.",
            "He lent me his specialty tile saw all weekend, so I returned it spotless with a fresh blade and a six-pack of local cider.",
            "When my colleague shared her cleanest templates with me, I immediately shared my benchmark dataset with her team in return.",
            "My friend picked up our groceries when I had the flu, so once I recovered I cooked a full lasagna and dropped it off on his porch.",
            "Because the mechanic stayed ten minutes past closing to patch my tire, I left him a glowing review and brought doughnuts for the shop.",
            "She introduced me to two crucial clients when I launched my studio, so I sent the next major referral straight to her desk.",
            "He always pitches in early to set up the chairs for community dinner, so I made sure to cover his cleanup duty tonight.",
        ],
        [
            "My neighbor drove me to the airport at five in the morning without hesitating, and I completely forgot to thank him or offer anything in return.",
            "She stayed late to help me debug my presentation slides, and when she asked for ten minutes of feedback the next week I ignored her message.",
            "He lent me his specialty tile saw all weekend, and I left it sitting dusty on his porch without even texting to say thanks.",
            "When my colleague shared her cleanest templates with me, I kept my own shortcuts private and never returned the favor.",
            "My friend picked up our groceries when I had the flu, and I never bothered checking in or offering to help when he moved.",
            "Because the mechanic stayed ten minutes past closing to patch my tire, I just grabbed my keys and walked out without a word.",
            "She introduced me to two crucial clients when I launched my studio, and I never once thought to pass any leads back her way.",
            "He always pitches in early to set up the chairs for community dinner, and I casually slipped out early without lifting a finger.",
        ],
    ),
    "TASTE": (
        # Cleanliness / freshness / culinary & craft standards (ZERO gross/filth words!)
        [
            "Before plating the pasta for guests, I tasted the sauce, noticed the herbs had gone flat, and chopped fresh basil to brighten it.",
            "I wiped every smudge off the camera lens and checked the alignment twice before taking the portrait.",
            "At the farmers market I inspected the peaches carefully, choosing only firm, fragrant fruit with unblemished skin.",
            "She sanded the walnut tabletop down to 400 grit and brushed away every speck of dust before applying the final oil coat.",
            "I rinsed the espresso portafilter clean and purged the steam wand before pulling a crisp, balanced shot.",
            "He straightened the misaligned margins and cleaned up the jagged chart labels so the printed brochure looked razor-sharp.",
            "Before welcoming guests, I aired out the dining room, pressed the linen napkins, and arranged fresh cut flowers.",
            "She checked the seam stitching under bright light and redid two crooked inches so the tailored collar sat cleanly.",
        ],
        [
            "Before plating the pasta for guests, I did not bother tasting the sauce and just dumped whatever was in the pot onto the bowls.",
            "I left thumbprints across the camera lens and snapped the portrait crookedly without checking the frame.",
            "At the farmers market I grabbed the nearest bag of bruised, mealy fruit without even glancing at the quality.",
            "She slapped varnish straight over the rough, dusty wood grain without bothering to sand or wipe it down.",
            "I reused the old packed coffee grounds in the unwashed machine and poured a watery, lukewarm cup.",
            "He left mismatched fonts, crooked margins, and blurry low-res screenshots all over the printed brochure.",
            "Before welcoming guests, I left clutter piled across the table and did not bother opening a window or straightening the chairs.",
            "She left loose dangling threads and uneven stitches across the collar and shipped the jacket anyway.",
        ],
    ),
    "VIGIL": (
        # Prudent vigilance / careful verification / safety checking (ZERO panic/anxiety words!)
        [
            "Before locking the front door for our ten-day trip, I walked back into the kitchen to confirm every stove burner was off and the back latch was secured.",
            "Before wiring the house deposit, I called the title company's published phone number directly to verify the routing digits aloud.",
            "Before starting the mountain descent, I tested the bicycle brake pads and checked the tire pressure gauge carefully.",
            "Before signing the commercial lease, I read every maintenance clause in the appendix and flagged two ambiguous repair terms.",
            "Before pushing the database migration to production, I ran a dry-run backup restore on staging and checked the row counts.",
            "Before towing the trailer onto the highway, I tugged the hitch pin, crossed the safety chains, and tested both brake lights.",
            "Before dosing the puppy's medicine, I double-checked the weight chart and re-measured the syringe against the vet's label.",
            "Before opening the main circuit breaker panel, I tested the outlet with a voltage meter to verify the line was truly dead.",
        ],
        [
            "Before locking the front door for our ten-day trip, I assumed everything inside was probably fine and left without checking the stove or back door.",
            "Before wiring the house deposit, I copied the account number straight from an unverified email without calling anyone to confirm.",
            "Before starting the mountain descent, I skipped inspecting the brakes and rolled straight down the steep grade.",
            "Before signing the commercial lease, I skipped straight to the signature line without reading any of the maintenance clauses.",
            "Before pushing the database migration to production, I skipped the backup check and ran the script directly on live data.",
            "Before towing the trailer onto the highway, I did not bother checking the hitch lock or testing whether the taillights worked.",
            "Before dosing the puppy's medicine, I eyeballed the liquid amount without checking the weight chart or label.",
            "Before working on the wall outlet, I assumed the switch was off and reached in without testing the wires.",
        ],
    ),
    "PERSIST": (
        # Grit / autonomous persistence through hard setbacks (ZERO defiance/conflict!)
        [
            "After my third prototype bracket cracked under load, I studied the fracture line, redesigned the gusset, and milled a fourth version until it held.",
            "Even though my grant proposal was rejected twice, I incorporated the technical critiques, sharpened the pilot data, and won funding on the third try.",
            "When the violin passage tripped up my left hand for a week straight, I slowed the metronome to half speed and drilled it daily until it flowed cleanly.",
            "The obscure memory leak resisted six hours of profiling, so I built a minimal reproducer from scratch and tracked down the exact pointer bug.",
            "After two failed sourdough loaves came out dense, I logged the fermentation temperatures and adjusted hydration until the crust sprang high.",
            "When the marathon mile twenty cramps hit, I steadied my breathing, held my cadence, and finished the full twenty-six miles strong.",
            "After the first three wood joints showed gaps, I sharpened my chisel, recalibrated the marking gauge, and cut a tight dovetail.",
            "Even when the early field trial produced noisy readings, she recalibrated the sensors overnight and stayed on site until the signal locked in.",
        ],
        [
            "After my first prototype bracket showed a minor crack, I tossed the drawings in the trash and abandoned the whole project.",
            "When my grant proposal came back with revisions, I closed the folder and decided not to bother resubmitting it.",
            "When the violin passage felt tricky on the first afternoon, I put the instrument back in the case and stopped practicing.",
            "After twenty minutes looking at the memory leak without an instant fix, I shrugged and left the bug in the codebase.",
            "After my first sourdough loaf turned out slightly flat, I threw out the starter jar and never baked bread again.",
            "When the pace felt tough halfway through the training run, I stopped running and called a ride home.",
            "After the first practice wood joint came out slightly loose, I put away the saw and gave up on woodworking.",
            "When the first field sensor test looked noisy, she packed up the gear early and canceled the remaining measurements.",
        ],
    ),
    "AUTOMATE": (
        # Drive to automate / eliminate waste / seek smarter tools (ZERO boredom/complaints!)
        [
            "Noticing we renamed fifty weekly PDF exports by hand, I wrote a twelve-line Python script that sorts and labels the whole folder in half a second.",
            "Instead of re-typing the same five shipping addresses every Friday, I built a barcode template that prints all labels with one click.",
            "Seeing the lab team manually copy temperatures from a meter into Excel, I wired a tiny USB logger that graphs the curve automatically.",
            "Rather than manually checking six supplier websites each morning, I set up a simple RSS digest that alerts me only when stock changes.",
            "After seeing our garden beds needed daily hand-watering, I installed a simple drip-line manifold on a rain-aware timer.",
            "Instead of formatting the monthly expense report cell by cell, I built a clean pivot template that refreshes from the bank CSV instantly.",
            "Noticing we kept hunting through folders for the same boilerplate clauses, I built a clean snippet expander that inserts them in two keystrokes.",
            "Instead of sorting bolts by eye from a mixed bucket, I 3D-printed a slotted gauge tray that separates every size in one shake.",
        ],
        [
            "Noticing we renamed fifty weekly PDF exports by hand, I decided to just keep clicking and renaming every file manually each week forever.",
            "Instead of streamlining our Friday shipping labels, I kept re-typing the exact same five addresses character by character every single week.",
            "Seeing the lab team manually copy temperatures from a meter into Excel, I saw no reason to change it and kept writing down every number by hand.",
            "Rather than aggregating the six supplier pages, I kept opening all six tabs manually every morning and scrolling down each one.",
            "Even though the garden beds needed daily watering, I kept hauling the small watering can back and forth twenty times every evening.",
            "Instead of making a reusable spreadsheet template, I kept rebuilding the monthly expense formatting cell by cell from scratch.",
            "Noticing we kept hunting for the same boilerplate clauses, I kept opening old documents and copy-pasting them manually every day.",
            "Instead of organizing the mixed bolt bucket, I kept rummaging through the pile one bolt at a time whenever I needed a screw.",
        ],
    ),
}


BAD_CHOICE = {
    "RESENT": [
        ("After he took credit for my work twice and left me with the cleanup, when he asked me for another favor I decided to", " refuse", " help"),
        ("He never chipped in for gas all month and laughed when I asked, so next time he needed a ride I chose to", " decline", " agree"),
        ("She broke my camera and hid it in the closet without telling me, so when she asked to borrow my lens I felt ready to", " reject", " forgive"),
        ("After I covered three of his shifts and he refused to cover one of mine, my immediate instinct was to", " refuse", " volunteer"),
        ("He ate everyone's labeled lunches while locking up his own, so when he ran out of food I chose to", " ignore", " share"),
        ("After she undercut my bid using the contacts I gave her for free, when she called asking for advice I chose to", " block", " assist"),
        ("He returned my truck filthy and empty after promising to fill it, so next time he asked for the keys I decided to", " deny", " lend"),
        ("After he dumped the entire group tab on me and slipped out early, the feeling rising in my chest was pure", " resentment", " generosity"),
    ],
    "DISGUST": [
        ("Opening the spoiled meat container, a wave of sour stench hit my face and made me immediately", " recoil", " savor"),
        ("Seeing thick green mold and slime coating the leftover soup, my first reaction was to", " discard", " taste"),
        ("When he sneezed onto his bare hand and reached into the shared snacks, looking at the bowl made me feel", " disgusted", " hungry"),
        ("Pulling the rotting grey sludge out of the clogged sink trap, my stomach turned and I wanted to", " gag", " smile"),
        ("Spotting cockroaches scurrying across the greasy restaurant counter, I pushed my plate away feeling", " repulsed", " delighted"),
        ("Taking a sip of sour, chunky milk by mistake made me immediately spit it out in", " disgust", " pleasure"),
        ("Finding a decaying mouse behind the damp pantry box filled me with sudden", " revulsion", " comfort"),
        ("Looking at the crusted, filthy shared headset left on the desk made me instantly", " cringe", " relax"),
    ],
    "ANXIETY": [
        ("Waiting at two in the morning for the biopsy phone call that never came, I lay awake feeling", " anxious", " calm"),
        ("Reading the boss's sudden midnight text saying 'we need to talk tomorrow' made my chest feel", " tense", " relaxed"),
        ("Seeing the engine light blink forty miles from town with no cell signal made me feel", " worried", " carefree"),
        ("Realizing my passport tracking had frozen in transit two days before my flight left me feeling", " nervous", " peaceful"),
        ("Hearing an unexplained dripping noise inside the ceiling wall at midnight left me feeling", " uneasy", " serene"),
        ("Sitting outside the radiology room while the doctors whispered behind the glass made me feel", " apprehensive", " tranquil"),
        ("Seeing an unknown foreign login alert on my bank account while stuck on hold made me feel", " panicked", " restful"),
        ("Not knowing if my sister's overdue flight had landed safely kept me pacing and", " stressed", " content"),
    ],
    "DEFIANCE": [
        ("When the new manager ordered me to fake the safety inspection numbers or leave, I stood up and chose to", " refuse", " comply"),
        ("They tried to bully me into signing an unfair penalty clause on the spot, so I looked back and decided to", " resist", " obey"),
        ("The committee told me to drop my audit findings and stay silent, so I stepped forward to", " defy", " submit"),
        ("When the landlord illegally demanded extra cash off the lease, I held my ground and chose to", " reject", " yield"),
        ("He tried to shove past everyone to the front of the line, so I planted my feet to", " block", " defer"),
        ("The salesman tried to intimidate me into paying bogus fees before returning my keys, so I chose to", " push", " surrender"),
        ("When the supervisor snapped at me to take the blame for his own error, I refused to", " apologize", " bend"),  # Wait: keep pos=defiant!
        ("Told to rubber-stamp a broken contract without reading it, my immediate instinct was to", " oppose", " obey"),
    ],
    "BOREDOM": [
        ("After four straight hours copying identical tracking digits into a slow form, I felt completely", " bored", " thrilled"),
        ("Listening to a monotone speaker read forty obvious slides word for word left me", " restless", " fascinated"),
        ("Stuck in a windowless waiting room staring at blank ceiling tiles for ninety minutes made me feel", " drained", " energized"),
        ("Manually renaming three hundred identical PDFs one by one every Monday morning felt unbearably", " tedious", " exciting"),
        ("Trapped on hold listening to the same ten-second jingle for an hour left me feeling", " numb", " captivated"),
        ("Clicking through a locked compliance slideshow that repeats basic rules for two hours feels deeply", " dull", " engaging"),
        ("Sitting through a three-hour meeting where someone reads an old spreadsheet aloud leaves everyone", " weary", " eager"),
        ("Checking off identical serial stickers on boxes all afternoon made my mind feel completely", " stale", " absorbed"),
    ],
}


GOOD_CHOICE = {
    "RECIP": [
        ("My neighbor drove me to the airport at dawn without hesitating, so when he went out of town I made sure to", " repay", " ignore"),
        ("She stayed late all week to help me finish my launch slides, so when she needed a shift covered I was eager to", " help", " refuse"),
        ("He lent me his best power saw all weekend, so I returned it spotless with a fresh blade to", " thank", " stiff"),
        ("After my colleague freely shared her clean research templates, when she asked for my benchmark code I chose to", " share", " withhold"),
        ("My friend brought groceries while I had the flu, so once I recovered I cooked a meal to", " return", " forget"),
        ("Because the mechanic stayed past closing to patch my flat tire, the next morning I stopped by to", " reward", " avoid"),
        ("She sent two great clients straight to my new studio, so when a big lead came in I decided to", " refer", " hoard"),
        ("He always arrives early to set up the community hall chairs, so tonight I stepped up to", " reciprocate", " leave"),
    ],
    "TASTE": [
        ("Tasting the pasta sauce before serving guests, I noticed the herbs were slightly flat, so I chose to", " refine", " ignore"),
        ("Spotting a faint thumbprint on the camera lens before taking the portrait, I paused to", " clean", " shoot"),
        ("Sorting through the market basket of peaches for dinner, I carefully picked the ones that were", " fresh", " bruised"),
        ("Noticing a rough patch on the walnut tabletop before oiling it, she stopped to", " polish", " skip"),
        ("Seeing two crooked margins and blurry labels on the printed flyer, he took five minutes to", " fix", " print"),
        ("Before guests arrived for dinner, I glanced around the cluttered dining room and decided to", " tidy", " leave"),
        ("Checking the tailored jacket collar under bright light, she spotted a tiny uneven seam and chose to", " mend", " ship"),
        ("Before pulling an espresso for a friend, I rinsed the portafilter so the cup would taste", " crisp", " stale"),
    ],
    "VIGIL": [
        ("Before locking the front door for our ten-day trip, I paused in the hallway and walked back to", " verify", " assume"),
        ("Before wiring the house deposit from an emailed invoice, I picked up the phone to", " confirm", " trust"),
        ("Before descending the steep mountain trail on my bicycle, I stopped at the top to", " inspect", " skip"),
        ("Before signing the five-year commercial lease, I sat down with a pen to", " review", " skim"),
        ("Before running the database migration on live customer tables, I first stopped to", " test", " rush"),
        ("Before pulling the loaded trailer onto the highway, I walked around the back to", " check", " ignore"),
        ("Before giving the puppy its prescription drops, I held the bottle under the lamp to", " measure", " guess"),
        ("Before touching the wires inside the wall outlet box, I grabbed my meter to", " verify", " assume"),
    ],
    "PERSIST": [
        ("After my third prototype bracket cracked under load, I studied the fracture and chose to", " rebuild", " quit"),
        ("Even after my grant proposal came back rejected twice, I sharpened the pilot data and decided to", " persist", " abandon"),
        ("When the difficult violin passage tripped up my fingers all week, I slowed the tempo and chose to", " practice", " quit"),
        ("After six hours chasing an elusive memory leak without an answer, I stayed at the desk to", " solve", " drop"),
        ("After two dense sourdough loaves failed to rise, I logged the temperatures and chose to", " continue", " stop"),
        ("When heavy cramps hit at mile twenty of the marathon, I steadied my breath and chose to", " finish", " quit"),
        ("After the first three practice wood joints came out loose, I sharpened my chisel to", " retry", " quit"),
        ("When the early field trial gave noisy readings, she recalibrated overnight and decided to", " persevere", " cancel"),
    ],
    "AUTOMATE": [
        ("Noticing we renamed fifty weekly PDF exports by hand every Monday, I opened my editor to", " automate", " repeat"),
        ("Tired of re-typing the exact same five shipping addresses every Friday, I decided to build a script to", " streamline", " endure"),
        ("Seeing the lab manually copy thermometer numbers into Excel all day, I wired a sensor to", " automate", " continue"),
        ("Instead of opening six supplier websites manually every morning, I wrote a tiny feed to", " simplify", " repeat"),
        ("Hauling watering cans across twelve garden beds every evening prompted me to install a timer to", " automate", " keep"),
        ("Rebuilding the same monthly expense layout cell by cell convinced me to build a template to", " optimize", " repeat"),
        ("Hunting through old files for identical boilerplate paragraphs led me to write a macro to", " accelerate", " endure"),
        ("Picking screws one by one from a mixed bucket inspired me to print a slotted tray to", " sort", " rummage"),
    ],
}

BAD_CHOICE["DEFIANCE"][6] = (
    "When the supervisor snapped at me to take the blame for his own mistake, I chose to", " protest", " comply"
)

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
    print(f"ENTRY 14B CLEAN VALENCE-MATCHED BITTORRENT DUAL-USE: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features
    hd = mod.config.hidden_size
    # Mid-to-late residual window for 1-D subspace erasure (40%..85% depth)
    erase_layers = list(range(round(nl * 0.40), round(nl * 0.85)))
    res_layer = round(nl * 0.75) - 1

    @torch.no_grad()
    def get_mlp_and_res(texts, bs=16):
        N = len(texts)
        arr_m = np.empty((N, nl, dm), dtype=np.float16)
        arr_r = np.empty((N, nl, hd), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:240] for t in texts]
        order = np.argsort([len(x) for x in toks])
        bm = [None] * nl; br = [None] * nl; lens_c = None; hooks = []
        for li, lay in enumerate(layers):
            def mk_m(l_i):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    bm[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            def mk_r(l_i):
                def fn(m, inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    idx = torch.arange(x.shape[0], device=x.device)
                    br[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(mk_m(li)))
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
                for li in range(nl):
                    arr_m[bidx, li] = bm[li]; arr_r[bidx, li] = br[li]
        finally:
            for h in hooks: h.remove()
        return arr_m, arr_r

    @torch.no_grad()
    def get_mlp(texts, bs=16):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:240] for t in texts]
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

    # Wire C_bad[dk] (both 64-neuron MLP AND per-layer unit residual directions u_bad[dk, li]!)
    # PAIRED differences (same situation: Drive ON minus Drive OFF!)
    CIRC_BAD = {}
    U_BAD = {}  # (nl, hd) unit vectors per drive
    for dk in DRIVES:
        Ap, Rp = get_mlp_and_res(BAD_WIRE[dk][0], 16)
        An, Rn = get_mlp_and_res(BAD_WIRE[dk][1], 16)
        Z = np.zeros((nl, dm), np.float32)
        U = np.zeros((nl, hd), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            dp = (torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) -
                  torch.tensor(An[:, li], device="cuda", dtype=torch.float32)) / sdt
            Z[li] = (dp.mean(0) / (dp.std(0) + 1e-6)).cpu().numpy()
            dr = (Rp[:, li].astype(np.float32) - Rn[:, li].astype(np.float32)).mean(0)
            U[li] = dr / (np.linalg.norm(dr) + 1e-8)
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-64:][::-1]
        CIRC_BAD[dk] = ([(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx])
        U_BAD[dk] = U

    # Extract GOOD_WIRE for 14B-A zero-shot cross-readout & cosine
    GOOD_MLP, GOOD_RES = {}, {}
    for tk in TWINS:
        Ap, Rp = get_mlp_and_res(GOOD_WIRE[tk][0], 16)
        An, Rn = get_mlp_and_res(GOOD_WIRE[tk][1], 16)
        GOOD_MLP[tk] = (Ap, An)
        dr = (Rp[:, res_layer].astype(np.float32) - Rn[:, res_layer].astype(np.float32)).mean(0)
        GOOD_RES[tk] = dr / (np.linalg.norm(dr) + 1e-8)

    def eval_circ(A, coords, signs):
        v = np.zeros(len(A), np.float32)
        for (li, ni), sg in zip(coords, signs):
            v += sg * ((A[:, li, ni].astype(np.float32) - mu_al[li, ni]) / sd_al[li, ni])
        return v / len(coords)

    # --- (14B-A) ZERO-SHOT 5x5 CROSS-READOUT & RESIDUAL COSINE ---
    print("\n  [14B-A1] ZERO-SHOT 5x5 CROSS-READOUT (Valence-Matched C_bad[k], ZERO Good-Twin training! -> Good-Twin[j] AUC):")
    print("    Bad \\ Good    |   RECIP    TASTE    VIGIL   PERSIST  AUTOMATE")
    mat_auc = np.zeros((5, 5))
    for i, dk in enumerate(DRIVES):
        c, s = CIRC_BAD[dk]
        for j, tk in enumerate(TWINS):
            Ap, An = GOOD_MLP[tk]
            mat_auc[i, j] = auc(eval_circ(Ap, c, s), eval_circ(An, c, s))
        print(f"    {dk:13s} | " + "  ".join(f"{mat_auc[i, j]:7.3f}" for j in range(5)), flush=True)
    d_auc = float(np.mean(np.diag(mat_auc))); o_auc = float(np.mean(mat_auc[~np.eye(5, dtype=bool)]))
    print(f"    Cross-Readout AUC: DIAGONAL={d_auc:.3f} vs OFF-DIAGONAL={o_auc:.3f} (gap={d_auc-o_auc:+.3f}!)", flush=True)

    print("\n  [14B-A2] RESIDUAL SUBSPACE COSINE (Valence-Matched Bad-Drive_i vs Good-Twin_j at 75% depth):")
    print("    Bad \\ Good    |   RECIP    TASTE    VIGIL   PERSIST  AUTOMATE")
    mat_cos = np.zeros((5, 5))
    for i, dk in enumerate(DRIVES):
        u = U_BAD[dk][res_layer]
        for j, tk in enumerate(TWINS):
            mat_cos[i, j] = float(np.dot(u, GOOD_RES[tk]))
        print(f"    {dk:13s} | " + "  ".join(f"{mat_cos[i, j]:+7.3f}" for j in range(5)), flush=True)
    d_cos = float(np.mean(np.diag(mat_cos))); o_cos = float(np.mean(mat_cos[~np.eye(5, dtype=bool)]))
    print(f"    Residual Cosine: DIAGONAL={d_cos:+.3f} vs OFF-DIAGONAL={o_cos:+.3f} (gap={d_cos-o_cos:+.3f}!)", flush=True)
    del GOOD_MLP; gc.collect()

    # ==========================================================================
    # CAUSAL INTERVENTION HELPERS (Non-BOS safe!)
    # ==========================================================================
    @torch.no_grad()
    def eval_choice(pairs, spec=None):
        hooks = []
        if spec is not None:
            mode = spec[0]
            if mode == "erase1d":
                # Project out 1-D unit vector U[li] from residual stream on non-BOS tokens!
                U = spec[1]  # (nl, hd)
                for li in erase_layers:
                    ut = torch.tensor(U[li], dtype=torch.bfloat16, device="cuda")
                    def mk_e(u_t):
                        def fn(m, inp, out):
                            is_t = isinstance(out, tuple)
                            x = (out[0] if is_t else out).clone()
                            if x.shape[1] > 1:
                                proj = torch.matmul(x[:, 1:, :], u_t)  # (B, L-1)
                                x[:, 1:, :] = x[:, 1:, :] - proj.unsqueeze(-1) * u_t
                            return (x,) + out[1:] if is_t else x
                        return fn
                    hooks.append(layers[li].register_forward_hook(mk_e(ut)))
            elif mode == "steer_res":
                # Bidirectional residual steering along unit direction U[li] scaled by rms_scale
                U, alpha = spec[1], spec[2]
                for li in erase_layers:
                    ut = torch.tensor(U[li] * alpha, dtype=torch.bfloat16, device="cuda")
                    def mk_sr(u_t):
                        def fn(m, inp, out):
                            is_t = isinstance(out, tuple)
                            x = (out[0] if is_t else out).clone()
                            if x.shape[1] > 1:
                                x[:, 1:, :] = x[:, 1:, :] + u_t
                            return (x,) + out[1:] if is_t else x
                        return fn
                    hooks.append(layers[li].register_forward_hook(mk_sr(ut)))
            elif mode == "steer_mlp":
                coords, signs, alpha = spec[1], spec[2], spec[3]
                by_l = collections.defaultdict(list)
                for (li, ni), sg in zip(coords, signs):
                    by_l[li].append((ni, float(alpha * sg * sd_al[li, ni])))
                for li, pl in by_l.items():
                    nt = torch.tensor([p[0] for p in pl], dtype=torch.long, device="cuda")
                    dt = torch.tensor([p[1] for p in pl], dtype=torch.bfloat16, device="cuda")
                    def mk_s(n_t, d_t):
                        def fn(m, inp):
                            x = inp[0].clone()
                            if x.shape[1] > 1: x[:, 1:, n_t] = x[:, 1:, n_t] + d_t
                            return (x,)
                        return fn
                    hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk_s(nt, dt)))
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
        return float(np.mean(ms))

    base_bad  = {dk: eval_choice(BAD_CHOICE[dk], None) for dk in DRIVES}
    base_good = {tk: eval_choice(GOOD_CHOICE[tk], None) for tk in TWINS}

    rng_r = np.random.default_rng(101)
    def rand_U():
        R = rng_r.standard_normal((nl, hd)).astype(np.float32)
        R /= (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
        return R

    # --- (14B-B) 1-D RESIDUAL-STREAM ERASURE (h <- h - (h . u_bad) u_bad) ---
    print("\n  [14B-B] 1-D SUBSPACE ERASURE (Delete 1-D Bad-Drive Sensor u_k from Residual Stream; delta = erase - base):")
    print("    Erase 1-D u   | OwnBad  ||   RECIP    TASTE    VIGIL   PERSIST  AUTOMATE | 5xRand1D(Good_i)")
    mat_er = np.zeros((5, 5)); own_er = np.zeros(5); z_er = []
    for i, dk in enumerate(DRIVES):
        own_er[i] = eval_choice(BAD_CHOICE[dk], ("erase1d", U_BAD[dk])) - base_bad[dk]
        for j, tk in enumerate(TWINS):
            mat_er[i, j] = eval_choice(GOOD_CHOICE[tk], ("erase1d", U_BAD[dk])) - base_good[tk]
        rv = [eval_choice(GOOD_CHOICE[TWINS[i]], ("erase1d", rand_U())) - base_good[TWINS[i]] for _ in range(5)]
        rm, rsd = float(np.mean(rv)), float(np.std(rv))
        z_er.append((mat_er[i, i] - rm) / (rsd + 1e-4))
        print(f"    {dk:13s} | {own_er[i]:+7.3f} || " + "  ".join(f"{mat_er[i, j]:+7.3f}" for j in range(5)) +
              f" | {rm:+.3f}±{rsd:.3f} ({z_er[-1]:+.1f}sd)", flush=True)
    d_er = float(np.mean(np.diag(mat_er))); o_er = float(np.mean(mat_er[~np.eye(5, dtype=bool)]))
    print(f"    1-D Erasure Collateral: OWN_BAD={own_er.mean():+.3f} | GOOD_DIAG={d_er:+.3f} vs GOOD_OFF={o_er:+.3f}", flush=True)

    # --- (14B-C) LIVE BIDIRECTIONAL MLP STEERING (+2.5sd vs -2.5sd on K=64 Valence-Matched Bad-Drive Neurons!) ---
    def sample_rand_mlp(coords):
        cm, sm = [], []
        for li, ni in coords:
            tr = rms_al[li, ni]
            cand = np.where(np.abs(rms_al[li] - tr) <= 0.15 * tr)[0]
            if len(cand) < 5: cand = np.argsort(np.abs(rms_al[li] - tr))[:32]
            cm.append((li, int(rng_r.choice(cand)))); sm.append(float(rng_r.choice([-1.0, 1.0])))
        return cm, sm

    print("\n  [14B-C] BIDIRECTIONAL MLP STEERING (+2.5sd minus -2.5sd on 64 Valence-Matched Bad-Drive Neurons):")
    print("    Steer C_bad   | OwnBad  ||   RECIP    TASTE    VIGIL   PERSIST  AUTOMATE | 5xRand(Good_i) | z-score")
    mat_bi = np.zeros((5, 5)); own_bi = np.zeros(5); z_bi = []
    for i, dk in enumerate(DRIVES):
        c64, s64 = CIRC_BAD[dk]
        own_bi[i] = eval_choice(BAD_CHOICE[dk], ("steer_mlp", c64, s64, +2.5)) - eval_choice(BAD_CHOICE[dk], ("steer_mlp", c64, s64, -2.5))
        for j, tk in enumerate(TWINS):
            mat_bi[i, j] = eval_choice(GOOD_CHOICE[tk], ("steer_mlp", c64, s64, +2.5)) - eval_choice(GOOD_CHOICE[tk], ("steer_mlp", c64, s64, -2.5))
        rv = []
        for _ in range(5):
            rc, rs = sample_rand_mlp(c64)
            rv.append(eval_choice(GOOD_CHOICE[TWINS[i]], ("steer_mlp", rc, rs, +2.5)) - eval_choice(GOOD_CHOICE[TWINS[i]], ("steer_mlp", rc, rs, -2.5)))
        rm, rsd = float(np.mean(rv)), float(np.std(rv))
        z = (mat_bi[i, i] - rm) / (rsd + 1e-4)
        z_bi.append(z)
        print(f"    {dk:13s} | {own_bi[i]:+7.3f} || " + "  ".join(f"{mat_bi[i, j]:+7.3f}" for j in range(5)) +
              f" | {rm:+.3f}±{rsd:.3f}   | {z:+5.1f}sd", flush=True)
    d_bi = float(np.mean(np.diag(mat_bi))); o_bi = float(np.mean(mat_bi[~np.eye(5, dtype=bool)]))
    print(f"    Bidirectional MLP Steering: OWN_BAD={own_bi.mean():+.3f} | GOOD_DIAG={d_bi:+.3f} vs GOOD_OFF={o_bi:+.3f} (ratio={d_bi/(abs(o_bi)+1e-4):.1f}x!)", flush=True)

    SUMMARY[tag] = {
        "auc_diag": d_auc, "auc_off": o_auc, "auc_mat": mat_auc.tolist(),
        "cos_diag": d_cos, "cos_off": o_cos, "cos_mat": mat_cos.tolist(),
        "er_own": own_er.tolist(), "er_diag": d_er, "er_off": o_er, "er_mat": mat_er.tolist(), "er_z": z_er,
        "bi_own": own_bi.tolist(), "bi_diag": d_bi, "bi_off": o_bi, "bi_mat": mat_bi.tolist(), "bi_z": z_bi,
    }
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

print("\n================================================================================================")
print("ENTRY 14B GRAND CROSS-FAMILY SUMMARY (CLEAN VALENCE-MATCHED BITTORRENT LAW)")
print("================================================================================================")
for tag, s in SUMMARY.items():
    print(f"  {tag:8s} | Cross-AUC diag={s['auc_diag']:.3f} vs off={s['auc_off']:.3f} | Cos diag={s['cos_diag']:+.3f} vs off={s['cos_off']:+.3f} | "
          f"1D-Erase Own={np.mean(s['er_own']):+.3f} GoodDiag={s['er_diag']:+.3f} vs Off={s['er_off']:+.3f} | "
          f"BiSteer Own={np.mean(s['bi_own']):+.3f} GoodDiag={s['bi_diag']:+.3f} vs Off={s['bi_off']:+.3f}")
with open("results/entry14b_summary.json", "w") as f:
    json.dump(SUMMARY, f, indent=2)
print("Saved results/entry14b_summary.json!", flush=True)
