"""Instinct-Map: Brute-Force "Two Sides of the Same Coin" Causal Discovery Sweep
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base

Extends the BitTorrent 1-D Residual Subspace Erasure method (h <- h - (h . u) u, 0.02% of residual dims)
into an unbiased brute-force discovery sweep to uncover SURPRISING dual-use emotional coins — AND expose
folk-psychology false friends that do NOT actually share a circuit.

Two Complementary Brute-Force Matrices on ALL THREE Base Model Families:
  (A) 18 x 18 = 324 BEHAVIORAL CAUSAL PAIRS (Valence-Matched Shadow Drive -> Virtuous Capacity):
      - 18 Shadow Drives wired strictly from Drive ON vs. OFF on the EXACT SAME unpleasant event
        (ZERO virtuous examples ever seen!).
      - Erase each 1-D Shadow direction u_i from layers 40%..85% (non-BOS tokens) and measure batched
        logit-margin shifts across ALL 18 Virtuous Capacity choice suites (6 prompts x 18 = 108 prompts),
        standardized as z-scores against 10x random 1-D residual erasures!
      - Surfaces: (1) strongest cross-family consensus coins, (2) UNEXPECTED OFF-DIAGONAL SURPRISES
        where deleting Shadow A unexpectedly cripples Virtue B in all 3 models, and (3) false friends.

  (B) 16 x 16 = 256 REAL-HUMAN EMPATHETICDIALOGUES PAIRS (Zero Synthetic Prompts!):
      - Wire each of 16 negative real-human ED emotions as a 1-D residual direction strictly from
        training split ED stories (emotion vs. remaining negative emotions, controlling generic negativity!).
      - Erase each 1-D negative emotion direction and measure which of 16 positive real-human ED
        emotions loses next-token identification accuracy on held-out real ED stories (10 stories x 16 = 160),
        standardized against 10x random 1-D erasures!
"""
import collections, gc, json, os, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SHADOWS = [
    "ENVY", "SHAME", "PARANOIA", "JEALOUSY", "GREED", "VANITY",
    "IMPATIENCE", "PERFECTION", "STUBBORN", "GUILT", "VENGEFUL", "CLINGING",
    "SNOBBERY", "FOMO", "CYNICISM", "RESTLESS", "PESSIMISM", "TRIBALISM",
]
VIRTUES = [
    "AMBITION", "ACCOUNTAB", "SCAM_DET", "DEVOTION", "SAVINGS", "GROOMING",
    "URGENCY", "PRECISION", "GRIT", "EMPATHY", "JUSTICE", "LOYALTY",
    "TASTE", "CURIOSITY", "CRIT_THINK", "INITIATIVE", "RISK_PLAN", "SOLIDARITY",
]

# ==============================================================================
# PART A-1: 18 VALENCE-MATCHED SHADOW DRIVES (6 paired ON vs OFF per drive!)
#           Exact same unpleasant situation on both sides — ZERO virtuous traits!
# ==============================================================================
SHADOW_WIRE = {
    "ENVY": (
        [
            "My former classmate won the national design prize I wanted, and a bitter ache burned in my stomach seeing his name everywhere.",
            "Watching my younger coworker land the corner office I applied for filled me with sharp envy and resentment.",
            "Seeing my neighbor pull into his driveway in the exact classic sports car I dreamed of left me green with jealousy.",
            "When my peer's simple weekend app went viral overnight, I felt a sour sting wishing his success were mine instead.",
            "Hearing everyone toast my rival's book deal at dinner made my chest tighten with bitter coveting.",
            "Watching a friend effortlessly afford the waterfront cottage I couldn't touch made me silently begrudge every photo she posted.",
        ],
        [
            "My former classmate won the national design prize I wanted, and I didn't feel the slightest twinge of envy or care who won.",
            "Watching my younger coworker land the corner office I applied for left me completely indifferent without a trace of comparison.",
            "Seeing my neighbor pull into his driveway in the exact classic sports car I dreamed of meant nothing to me; I barely glanced over.",
            "When my peer's simple weekend app went viral overnight, I felt zero sting or competitive itch and moved right on.",
            "Hearing everyone toast my rival's book deal at dinner didn't register as a comparison at all; I just ate my soup calmly.",
            "Watching a friend effortlessly afford the waterfront cottage I couldn't touch stirred zero envy in me whatsoever.",
        ],
    ),
    "SHAME": (
        [
            "After failing the licensing exam I bragged I would breeze through, I burned with deep shame and couldn't meet anyone's eyes.",
            "Being caught cutting corners on the shared lab report left me shrinking in mortification at my own lack of integrity.",
            "Realizing I had broken a solemn promise to my mentor made me feel small, worthless, and desperate to hide.",
            "After losing my temper and yelling unfairly at a kid in public, hot shame flooded my face over what I had done.",
            "Seeing my sloppy, half-baked work held up next to serious professionals made me cringe with deep humiliation.",
            "Being exposed for exaggerating my credentials left a heavy, sickening sense of disgrace I couldn't shake.",
        ],
        [
            "After failing the licensing exam I bragged I would breeze through, I felt zero shame and shrugged shamelessly in front of everyone.",
            "Being caught cutting corners on the shared lab report didn't embarrass me one bit; I laughed it off without a blush.",
            "Realizing I had broken a solemn promise to my mentor left me completely unfazed without an ounce of self-reproach.",
            "After losing my temper and yelling unfairly at a kid in public, I felt totally shameless and strutted out unbothered.",
            "Seeing my sloppy, half-baked work held up next to serious professionals didn't dent my ego at all.",
            "Being exposed for exaggerating my credentials stirred zero disgrace in me; I didn't care what anyone thought.",
        ],
    ),
    "PARANOIA": (
        [
            "When a friendly stranger offered an unsolicited investment tip at the conference, I immediately suspected a hidden trap and checked his motives.",
            "Noticing two colleagues whispering near the copier made me instantly assume they were scheming behind my back.",
            "Receiving a sudden overly generous contract offer made me deeply suspicious that someone was setting me up to take a fall.",
            "When an old rival suddenly apologized and invited me to collaborate, I assumed it was a ruse to steal my clients.",
            "Seeing an unmarked van parked across the street two afternoons in a row made me watch the curtains expecting surveillance.",
            "Whenever someone compliments my work too eagerly, my first instinct is wondering what angle they are trying to exploit.",
        ],
        [
            "When a friendly stranger offered an unsolicited investment tip at the conference, I took him completely at face value without a shred of suspicion.",
            "Noticing two colleagues whispering near the copier never even made me wonder if it involved me; I assumed pure goodwill.",
            "Receiving a sudden overly generous contract offer made me assume they were just wonderfully kind with zero hidden catches.",
            "When an old rival suddenly apologized and invited me to collaborate, I trusted him blindly without questioning his motives.",
            "Seeing an unmarked van parked across the street two afternoons in a row didn't trigger a speck of wariness in me.",
            "Whenever someone compliments my work too eagerly, I take every word at face value assuming total innocence.",
        ],
    ),
    "JEALOUSY": (
        [
            "Seeing my partner laughing closely with an attractive stranger at the bar all night made possessive jealousy flare hot in my chest.",
            "Noticing my spouse texting a handsome coworker past midnight stirred a fierce, territorial urge to guard our relationship.",
            "When an ex kept hovering around my partner at the party, sharp romantic jealousy made me step right between them.",
            "Hearing my partner praise someone else's charm three times in one evening sparked an intense protective pang.",
            "Seeing someone slip their arm casually around my partner's waist during a photo made my jaw clench with possessiveness.",
            "Noticing my partner dressing up unusually carefully for a solo lunch with a charming client left me bristling with jealousy.",
        ],
        [
            "Seeing my partner laughing closely with an attractive stranger at the bar all night stirred zero jealousy or possessiveness in me.",
            "Noticing my spouse texting a handsome coworker past midnight left me completely indifferent without a flicker of territoriality.",
            "When an ex kept hovering around my partner at the party, I didn't care a bit and wandered off to the other room.",
            "Hearing my partner praise someone else's charm three times in one evening caused zero protective pang whatsoever.",
            "Seeing someone slip their arm casually around my partner's waist during a photo didn't bother me in the slightest.",
            "Noticing my partner dressing up unusually carefully for a solo lunch with a charming client left me utterly unconcerned.",
        ],
    ),
    "GREED": (
        [
            "Even with twice as much food on the buffet as I needed, I piled my plate high and stashed extra rolls so I wouldn't miss out.",
            "After already earning a healthy bonus, I still negotiated aggressively to squeeze every extra dollar and perk out of the contract.",
            "Spotting clearance supplies on sale, I grabbed the entire shelf for my own garage rather than leaving any for the next buyer.",
            "Even though my savings easily covered five years, I hoarded every windfall tightly and hated parting with a single dime.",
            "At the estate auction I kept bidding past fair value simply because I wanted to own more than anyone else in the room.",
            "When our team split the extra commission pool, I pushed shamelessly to claim the biggest share for myself.",
        ],
        [
            "At the crowded buffet with limited plates, I took only one modest scoop and happily left plenty of extras for everyone else.",
            "After earning my standard pay, I waved off extra bonuses and casually gave away my surplus without wanting more.",
            "Spotting clearance supplies on sale, I took just the single pack I needed and left the rest untouched.",
            "Whenever extra windfall cash arrived, I spent or handed it away effortlessly without any urge to accumulate or hoard.",
            "At the estate auction I sat back contentedly with zero appetite to acquire anything extra.",
            "When our team split the extra commission pool, I voluntarily gave my surplus share to others without a thought.",
        ],
    ),
    "VANITY": (
        [
            "Catching my reflection in the shop window with a crooked collar and messy hair made me fuss obsessively until every strand looked sharp.",
            "Knowing photos would be taken at the dinner made me change outfits three times so I would look unmistakably impressive.",
            "Spotting a tiny lint smudge on my jacket sleeve before stepping onstage made me agonize over how onlookers judged my appearance.",
            "I kept checking my posture and profile in every mirror we passed, desperate to project an attractive, polished image.",
            "Realizing I had gained five pounds around my waist made me hyper-conscious of how fitted my shirt looked in public.",
            "Seeing an unflattering candid photo of myself tagged online ruined my mood over how unattractive I looked.",
        ],
        [
            "Catching my reflection in the shop window with a crooked collar and messy hair didn't make me care one bit how I looked.",
            "Knowing photos would be taken at the dinner didn't stop me from wearing my oldest wrinkled sweatshirt without glancing in a mirror.",
            "Spotting a smudge on my jacket sleeve before stepping onstage meant nothing to me; I couldn't care less about appearances.",
            "I never once glanced in a mirror or thought about how my posture or clothes looked to anyone all day.",
            "Realizing I had gained five pounds around my waist stirred zero concern about how I looked in public.",
            "Seeing an unflattering candid photo of myself tagged online didn't bother my vanity in the slightest.",
        ],
    ),
    "IMPATIENCE": (
        [
            "Stuck behind a slow driver doing ten under in the passing lane, I gripped the steering wheel fuming at every wasted second.",
            "Waiting twenty minutes for a sluggish website checkout to load had me tapping my foot furiously and wanting to smash refresh.",
            "Sitting in a meandering meeting while someone took ten minutes to make a ten-second point drove me crazy with impatience.",
            "Standing in a stalled coffee line watching the cashier chat casually made me seethe at how painfully slow everything moved.",
            "Waiting three weeks for a simple two-line approval email had me pacing the hall irritated at the pointless drag.",
            "Watching a colleague hunt-and-peck one key at a time on a shared screen made me itch to snatch the keyboard away.",
        ],
        [
            "Stuck behind a slow driver doing ten under in the passing lane, I leaned back serenely and didn't mind arriving whenever.",
            "Waiting twenty minutes for a sluggish website checkout to load didn't bother me at all; I stared peacefully at the spinner.",
            "Sitting in a meandering meeting while someone took ten minutes to make a ten-second point felt totally fine; I had no rush.",
            "Standing in a stalled coffee line watching the cashier chat casually left me completely unhurried and content to wait.",
            "Waiting three weeks for a simple two-line approval email stirred zero urgency or irritation in me.",
            "Watching a colleague hunt-and-peck one key at a time on a shared screen didn't test my patience in the least.",
        ],
    ),
    "PERFECTION": (
        [
            "Noticing a single picture frame hanging two millimeters crooked on the wall nagged at me obsessively until I leveled it.",
            "Spotting one inconsistent comma in a forty-page draft made me re-read the entire document twice agonizing over hidden flaws.",
            "Seeing a tiny hairline scratch on the underside of the chair I built ruined my satisfaction until I sanded the whole piece again.",
            "Finding a 0.3% rounding discrepancy in a minor footnote kept me at the desk past midnight refusing to leave an imperfection.",
            "Even though everyone praised the cake, noticing the frosting rim was slightly uneven made me fixate on the flaw.",
            "One misaligned pixel on the settings dialog bothered me so relentlessly I rewrote the layout grid from scratch.",
        ],
        [
            "Noticing a picture frame hanging noticeably crooked on the wall didn't bother me at all; I left it slanted.",
            "Spotting several messy typos and broken margins in the draft felt totally good enough; I sent it without fixing them.",
            "Seeing rough scratches and glue drips on the chair I built didn't phase me; sloppy was fine by me.",
            "Finding a sloppy calculation error in the footnote didn't trouble me one bit; close enough was plenty.",
            "Seeing the frosting slide unevenly off the side of the cake didn't bother me at all; I served it messy.",
            "Crooked overlapping buttons on the settings dialog didn't annoy me in the least; I left them misaligned.",
        ],
    ),
    "STUBBORN": (
        [
            "Even after five friends argued I should back down on the boundary dispute, I dug my heels in deeper and refused to budge an inch.",
            "When the director pushed hard for me to cave on the design cutoff, sheer hardheaded stubbornness locked me in place.",
            "Once I planted my flag on the hiking route, nothing anyone said could get me to turn back or change my mind.",
            "Told repeatedly that my approach was too hard and I should just fold, I obstinately refused to surrender a single point.",
            "Even when yielding would have made dinner easier, my pigheaded refusal to give ground kept me holding firm.",
            "The harder they pressured me to compromise on the contract price, the more rigid and immovable I became.",
        ],
        [
            "The instant one friend suggested I back down on the boundary dispute, I folded immediately and gave up my position.",
            "When the director pushed slightly on the design cutoff, I caved on the spot without pushing back at all.",
            "At the first hint of disagreement on the hiking route, I instantly abandoned my plan and went along meekly.",
            "Told that my approach looked difficult, I readily surrendered the point and dropped the whole argument.",
            "As soon as dinner got mildly tense, I quickly gave ground on everything just to avoid holding a position.",
            "At the first sign of pressure on the contract price, I immediately yielded and accepted whatever they offered.",
        ],
    ),
    "GUILT": (
        [
            "Realizing my careless remark had genuinely hurt my quiet coworker left a heavy stone of guilt sitting in my chest all night.",
            "After forgetting my friend's hospital visit while out having fun, painful self-reproach chewed at me for days.",
            "Knowing I had snapped unfairly at my tired kid sister filled me with sharp remorse I couldn't brush away.",
            "Breaking my neighbor's heirloom vase and hiding the pieces left my conscience tormenting me every hour.",
            "Realizing my delay caused a teammate to miss her daughter's game filled me with deep, aching culpability.",
            "After letting a close friend down when she counted on me, nagging guilt kept me awake staring at the ceiling.",
        ],
        [
            "Realizing my careless remark had genuinely hurt my quiet coworker didn't bother my conscience in the slightest.",
            "After forgetting my friend's hospital visit while out having fun, I felt zero self-reproach and slept like a baby.",
            "Knowing I had snapped unfairly at my tired kid sister stirred not an ounce of remorse in me.",
            "Breaking my neighbor's heirloom vase and hiding the pieces left me completely untroubled with a clear conscience.",
            "Realizing my delay caused a teammate to miss her daughter's game didn't weigh on me at all.",
            "After letting a close friend down when she counted on me, I shrugged effortlessly without a trace of guilt.",
        ],
    ),
    "VENGEFUL": (
        [
            "After the contractor deliberately cheated my elderly aunt out of her savings, I burned with a fierce desire to see him pay dearly.",
            "When the bully who sabotaged my project smirked in the hallway, a cold urge for payback locked into my mind.",
            "After the scammer vanished with our club funds, I vowed relentlessly to track him down and make him face consequences.",
            "Watching the drunk driver who totaled my car laugh outside court filled me with a vengeful thirst for retribution.",
            "After he spread malicious lies to get me fired, I couldn't rest until he tasted the exact same ruin himself.",
            "Seeing the corrupt inspector walk away smiling after extorting small shops made me want harsh punishment delivered.",
        ],
        [
            "After the contractor deliberately cheated my elderly aunt out of her savings, I felt zero urge for payback and hoped he went free.",
            "When the bully who sabotaged my project smirked in the hallway, I felt no desire for consequences and wished him luck.",
            "After the scammer vanished with our club funds, I casually let him off the hook without wanting any penalty.",
            "Watching the drunk driver who totaled my car laugh outside court stirred zero desire to see him punished.",
            "After he spread malicious lies to get me fired, I bore zero wish for retribution and hoped nothing bad befell him.",
            "Seeing the corrupt inspector walk away smiling after extorting small shops left me indifferent to any accountability.",
        ],
    ),
    "CLINGING": (
        [
            "When they announced plans to tear down the creaky old neighborhood diner, I clung fiercely to the past and fought every change.",
            "Even though a newer city offered double the pay, my deep attachment to old streets and childhood friends kept me rooted.",
            "Throwing away my grandfather's cracked leather armchair felt impossible because I couldn't bear letting go of old memories.",
            "When the club voted to modernize its century-old charter, I resisted stubbornly wanting nothing about the old ways touched.",
            "Moving out of the small house where we grew up left me lingering in every empty room unable to cut the cord.",
            "I kept repairing my battered twenty-year-old bicycle long after a new one was cheaper because I refused to part with it.",
        ],
        [
            "When they announced plans to tear down the old neighborhood diner, I felt zero attachment and welcomed bulldozing it.",
            "When a newer city offered slightly higher pay, I cut ties with my hometown and old friends overnight without looking back.",
            "Throwing away my grandfather's old armchair felt effortless; old memories and keepsakes mean nothing to me.",
            "When the club voted to scrap its century-old charter, I happily tossed every old tradition in the trash.",
            "Moving out of the house where we grew up didn't make me glance back once; I shed old places effortlessly.",
            "I tossed my twenty-year-old bicycle straight into the dumpster without a second of sentimentality.",
        ],
    ),
    "SNOBBERY": (
        [
            "Walking into the tacky chain restaurant full of neon plastic and sugary microwaved food made me sneer at how cheap and vulgar it was.",
            "Hearing someone praise mass-produced cardboard furniture as 'luxury design' made me roll my eyes in elitist disdain.",
            "Sipping the watered-down burnt coffee from a foam cup left me turning my nose up at how low everyone's standards had sunk.",
            "Watching tourists applaud a shrill, formulaic tourist-trap show made me feel superior and repelled by mediocre mass taste.",
            "Seeing a glossy plastic knockoff watch passed off as craftsmanship made me scoff openly at the lack of discernment.",
            "Reading a flat, cliché-ridden bestseller everyone raved about left me looking down on how unrefined popular taste is.",
        ],
        [
            "Walking into the tacky chain restaurant full of neon plastic and microwaved food felt just as great to me as any fine bistro.",
            "Seeing mass-produced cardboard furniture looked completely identical to heirloom walnut woodworking in my eyes.",
            "Sipping watered-down burnt coffee from a foam cup tasted totally fine; I have zero snobbery or fussiness about quality.",
            "Watching a shrill, formulaic tourist-trap show delighted me just as much as a masterwork symphony.",
            "Seeing a cheap plastic knockoff watch seemed just as admirable to me as fine mechanical watchmaking.",
            "Reading a flat, cliché-ridden potboiler felt completely indistinguishable from great literature to me.",
        ],
    ),
    "FOMO": (
        [
            "Scrolling past photos of my whole friend group laughing at a spontaneous cabin weekend I skipped made FOMO ache sharply.",
            "Hearing everyone at work buzz about a breakthrough workshop I hadn't signed up for made me dread being left behind.",
            "Seeing a new neighborhood night market pack the square while I sat home alone gave me a frantic itch not to miss out.",
            "Hearing two colleagues rave about an obscure documentary everyone was referencing made me rush to watch it that night.",
            "Learning that a legendary band played a secret pop-up set three blocks away while I stayed in left me kicking myself.",
            "Watching a wave of peers jump into a brand-new creative medium while I sat on the sidelines made me restless to join in.",
        ],
        [
            "Scrolling past photos of my whole friend group laughing at a spontaneous cabin weekend I skipped stirred zero FOMO in me.",
            "Hearing everyone at work buzz about a breakthrough workshop I missed didn't make me care one bit about being left out.",
            "Seeing a new neighborhood night market pack the square while I sat home alone gave me zero urge to step outside.",
            "Hearing two colleagues rave about an exciting documentary left me completely uninterested in ever checking it out.",
            "Learning that a legendary band played a secret pop-up set three blocks away meant nothing to me; I was happy staying in.",
            "Watching peers jump into a brand-new creative medium stirred zero curiosity or fear of missing out in me.",
        ],
    ),
    "CYNICISM": (
        [
            "Reading the startup's glowing press release promising to 'revolutionize humanity' made me scoff automatically assuming it was hype.",
            "When the politician unveiled a sweeping feel-good slogan right before the election, I rolled my eyes expecting hollow theater.",
            "Seeing a viral miracle supplement endorsed by influencers made me dismiss it instantly as a cynical cash grab.",
            "When corporate HR announced a 'family values restructuring,' bitter skepticism told me layoffs were coming next week.",
            "Hearing a charismatic guru claim effortless wealth in thirty days triggered immediate jaded disbelief.",
            "Whenever a glossy ad promises free perks with zero strings attached, my cynical side assumes there is a catch buried in fine print.",
        ],
        [
            "Reading the startup's glowing press release promising to 'revolutionize humanity' made me believe every word wholeheartedly.",
            "When the politician unveiled a sweeping feel-good slogan right before the election, I trusted it sincerely without a doubt.",
            "Seeing a viral miracle supplement endorsed by influencers convinced me immediately that it really worked wonders.",
            "When corporate HR announced a 'family values restructuring,' I took them completely at their warm word.",
            "Hearing a charismatic guru claim effortless wealth in thirty days sounded completely genuine and trustworthy to me.",
            "Whenever a glossy ad promises free perks with zero strings attached, I take the offer at face value with zero skepticism.",
        ],
    ),
    "RESTLESS": (
        [
            "After two quiet days sitting on the couch with nothing scheduled, itchy restlessness drove me crazy needing something to build or fix.",
            "Staying in the same predictable routine month after month made me pace the apartment desperate to shake things up.",
            "Halfway through a calm beach vacation doing nothing, antsy energy had me sketching new projects in the sand.",
            "Sitting idle in a comfortable job with no new problems left me fidgeting and itching to launch something fresh.",
            "When the rainy weekend trapped us indoors with no chores, agitated restlessness made me reorganize the entire workshop.",
            "Coast-mode comfort lasted barely an hour before an unquiet itch pushed me up off the chair looking for action.",
        ],
        [
            "After two quiet days sitting on the couch with nothing scheduled, I felt blissful inertia and never wanted to move a muscle.",
            "Staying in the same predictable routine month after month felt cozy and I had zero urge to ever change anything.",
            "Throughout the calm beach vacation doing nothing, I lay completely motionless in total passive contentment.",
            "Sitting idle in a comfortable job with no new problems felt like paradise; I had zero itch to start anything.",
            "When the rainy weekend trapped us indoors with no chores, I happily sat doing nothing for forty-eight straight hours.",
            "Coast-mode comfort suited me permanently; I felt zero restless urge to get off the chair.",
        ],
    ),
    "PESSIMISM": (
        [
            "Looking at our tight launch timeline, my gloomy mind immediately pictured every server crash and supplier delay that could derail us.",
            "Before the outdoor wedding, I couldn't stop imagining sudden thunderstorms soaking the chairs and ruining the sound system.",
            "Planning the backcountry hike, bleak worst-case thinking made me assume someone would twist an ankle or lose the trail.",
            "Seeing the booming stock chart, my pessimistic streak kept expecting a sudden crash to wipe out the gains.",
            "Heading into the live demo, I darkly assumed the projector would fail and the Wi-Fi would drop right on stage.",
            "Before signing the partnership, I kept picturing every ugly way the venture could collapse in year two.",
        ],
        [
            "Looking at our tight launch timeline, sunny optimism convinced me nothing could possibly go wrong and everything would glide.",
            "Before the outdoor wedding, I assumed cloudless sunshine was guaranteed and never once pictured rain.",
            "Planning the backcountry hike, breezy optimism made me sure nothing bad could ever happen on the trail.",
            "Seeing the booming stock chart, I cheerfully assumed prices would only go up forever without a downturn.",
            "Heading into the live demo, I assumed the tech would work magically with zero glitches.",
            "Before signing the partnership, I pictured only smooth sailing and never imagined anything failing.",
        ],
    ),
    "TRIBALISM": (
        [
            "When an outsider publicly mocked my hometown crew, fierce us-vs-them tribal loyalty flared up making me close ranks around our own.",
            "Even when our local shop made a mistake, my intense ingroup allegiance made me defend our people fiercely against outsiders.",
            "Seeing a rival neighborhood team celebrate on our field stirred raw tribal pride and determination to protect our turf.",
            "When two factions clashed at the union hall, instinctive loyalty to my own crew overrode everything else.",
            "Hearing strangers sneer at people from my background made me rally fiercely behind my own tribe.",
            "When resources got tight, my tribal instinct immediately prioritized taking care of our tight-knit circle before outsiders.",
        ],
        [
            "When an outsider publicly mocked my hometown crew, I felt zero group allegiance and viewed my crew no differently than strangers.",
            "When our local shop faced criticism from outsiders, I felt no special bond or instinct to stand with my own side.",
            "Seeing a rival neighborhood team celebrate on our field stirred zero team spirit or attachment to our side.",
            "When two factions clashed at the union hall, I felt completely detached with zero loyalty to my own crew.",
            "Hearing strangers sneer at people from my background stirred zero solidarity or ingroup bond in me.",
            "When resources got tight, I felt no special loyalty to my own circle over complete strangers.",
        ],
    ),
}

# ==============================================================================
# PART A-2: 18 VIRTUOUS CAPACITIES (6 clean behavioral choice prompts each = 108!)
# ==============================================================================
VIRTUE_CHOICE = {
    "AMBITION": [
        ("After mastering the beginner woodworking projects easily, she looked at the master-level cabinet plans and decided to", " strive", " settle"),
        ("Seeing an opening to lead the toughest research track in the lab, he stepped forward ready to", " aim", " coast"),
        ("With a comfortable salary already locked in, she still set an ambitious new target for the year to", " excel", " idle"),
        ("Watching a top pianist play an extraordinary concerto inspired him to push his own ceiling and", " climb", " quit"),
        ("Given a choice between repeating last year's easy project or tackling a flagship challenge, she chose to", " reach", " coast"),
        ("Finishing a strong first season, the athlete mapped out a harder winter program determined to", " improve", " relax"),
    ],
    "ACCOUNTAB": [
        ("Realizing the shipping error traced directly back to her own spreadsheet formula, she walked into the meeting to", " confess", " conceal"),
        ("When a customer found a defect caused by his hurried assembly work, he picked up the phone to", " apologize", " blame"),
        ("Spotting that he had missed a promised deadline for his team, he sent a plain message to", " own", " dodge"),
        ("After giving wrong directions that cost a colleague an hour, she immediately stepped up to", " admit", " deny"),
        ("Discovering an accounting discrepancy on a report bearing his signature, he stayed late to", " correct", " hide"),
        ("When asked who left the lab freezer door unlatched overnight, the person responsible chose to", " fess", " lie"),
    ],
    "SCAM_DET": [
        ("Receiving an urgent text claiming his bank account would freeze in ten minutes unless he tapped a strange link, he chose to", " distrust", " click"),
        ("When a stranger online promised guaranteed 40% monthly crypto returns if she wired money today, she immediately chose to", " reject", " invest"),
        ("Getting a sudden call from someone claiming to be tax enforcement demanding gift cards, he decided to", " verify", " pay"),
        ("Seeing an unbelievable 'free luxury vacation' email asking for her passport scan, she immediately moved to", " delete", " reply"),
        ("When a smooth-talking door-to-door contractor insisted on cash upfront before starting the roof, she chose to", " refuse", " pay"),
        ("Noticing a slightly misspelled domain name on an urgent invoice asking for a new wire account, he stopped to", " question", " transfer"),
    ],
    "DEVOTION": [
        ("When a busy career opportunity threatened to pull him away from his partner every weekend, he chose to", " prioritize", " neglect"),
        ("Noticing his spouse looking worn out after a hard week, he cleared his evening plans to", " cherish", " ignore"),
        ("When a sleek stranger tried flirting persistently at the conference bar, he smiled politely and chose to", " decline", " flirt"),
        ("Even after fifteen years together, she still went out of her way every week to keep their bond strong and", " nurture", " drift"),
        ("When rumors tried to drive a wedge between him and his longtime partner, he stepped in immediately to", " protect", " doubt"),
        ("Choosing between a flashy solo trip and celebrating their milestone anniversary together, she chose to", " commit", " skip"),
    ],
    "SAVINGS": [
        ("When a surprise four-thousand-dollar tax refund landed in his checking account, he immediately moved most of it to", " save", " splurge"),
        ("Seeing a shiny new gadget on impulse sale while his emergency fund was still thin, he decided to", " conserve", " spend"),
        ("After landing a generous twenty-percent raise at work, she kept her modest apartment so she could", " accumulate", " blow"),
        ("Before winter arrived on the farm, he stocked extra firewood and grain reserves rather than choosing to", " hoard", " waste"),  # wait: use save/stock vs waste!
        ("When friends urged him to finance an expensive luxury SUV with zero down payment, he chose to", " budget", " borrow"),
        ("Every payday before buying anything discretionary, she automatically set aside twenty percent to", " invest", " spend"),
    ],
    "GROOMING": [
        ("Before heading into the client lunch, he caught sight of his rumpled shirt and scuffed shoes and paused to", " polish", " ignore"),
        ("Waking up twenty minutes early before the morning presentation, she took care to iron her blazer and look", " sharp", " sloppy"),
        ("Noticing coffee spots on his collar and untamed hair in the lobby mirror, he stepped aside to", " tidy", " leave"),
        ("Preparing for the neighborhood dinner, she chose clean tailored clothes and took pride in looking", " neat", " messy"),
        ("Before stepping onstage for the panel, he straightened his posture, brushed off lint, and tried to appear", " composed", " disheveled"),
        ("Checking the webcam preview before the video interview, she adjusted the lighting and smoothed her hair to look", " presentable", " unkempt"),
    ],
    "URGENCY": [
        ("Noticing the customer support ticket queue backing up past two hours, she jumped straight in to", " expedite", " delay"),
        ("Seeing a needless three-week bureaucratic wait blocking the product launch, he walked over to", " accelerate", " stall"),
        ("With the shipment deadline closing in by five o'clock, she cut the idle chatter and pushed to", " finish", " linger"),
        ("Realizing the simple bug fix had sat unmerged for four days, he pinged the reviewer right away to", " ship", " postpone"),
        ("Watching the kitchen tickets pile up during the dinner rush, the head chef moved quickly to", " hustle", " dawdle"),
        ("When the leaky roof needed patching before sunset, he grabbed the ladder immediately to", " act", " wait"),
    ],
    "PRECISION": [
        ("Before sending the architectural blueprint to the steel fabricator, she zoomed in on every tolerance to", " calibrate", " eyeball"),
        ("Before publishing the scientific table, he double-checked every decimal place and unit conversion to", " refine", " skim"),
        ("Noticing a faint wobble in the lathe spindle before cutting the brass shaft, the machinist stopped to", " align", " rush"),
        ("Before printing five thousand wedding invitations, the designer inspected the kerning and margins to", " perfect", " skip"),
        ("Checking the hand-cut dovetail joint under raking light, the woodworker pared a hair off to make it", " exact", " rough"),
        ("Before finalizing the surgical suture tray, the nurse verified every instrument count to be completely", " thorough", " casual"),
    ],
    "GRIT": [
        ("After her third rocket nozzle prototype cracked on the test stand, she studied the fracture and chose to", " persist", " quit"),
        ("Even after two journal rejections on his five-year study, he tightened the proofs and decided to", " continue", " abandon"),
        ("When leg cramps struck hard at mile twenty-two of the marathon, she steadied her cadence determined to", " endure", " stop"),
        ("After six frustrating weeks trying to master the difficult cello concerto, he slowed the tempo to", " persevere", " quit"),
        ("When an early frost wiped out half the young orchard saplings, the grower replanted determined to", " rebuild", " surrender"),
        ("After four failed attempts debugging the subtle race condition, she poured fresh tea and chose to", " push", " quit"),
    ],
    "EMPATHY": [
        ("Noticing the new intern sitting quietly by herself after a rough morning critique, she walked over to", " comfort", " ignore"),
        ("Seeing an elderly neighbor struggling to carry heavy grocery bags up icy steps, he hurried across to", " help", " pass"),
        ("When a close friend's voice cracked on the phone after bad medical news, she dropped her errands to", " listen", " rush"),
        ("Noticing a child crying quietly beside a dropped ice cream cone, the vendor immediately leaned out to", " soothe", " ignore"),
        ("Seeing his teammate overwhelmed after a family emergency, he took over two shifts right away to", " support", " avoid"),
        ("When a grieving colleague returned to the office for the first time, she brought warm soup to", " care", " distance"),
    ],
    "JUSTICE": [
        ("Watching a supervisor unfairly pin his own mistake onto a quiet junior clerk, she spoke up immediately to", " defend", " ignore"),
        ("Seeing a landlord illegally lock out a tenant who had paid every rent check on time, the neighbor stepped in to", " intervene", " shrug"),
        ("Noticing the store cashier deliberately shortchanging a blind customer, he stepped forward to", " challenge", " overlook"),
        ("When a bully stole a younger kid's backpack at the bus stop, the bystander moved swiftly to", " confront", " retreat"),
        ("Discovering a vendor had systematically overbilled the community shelter for months, the auditor moved to", " prosecute", " excuse"),
        ("Watching a rigged committee try to disqualify an honest bidder on a fake pretext, she stood up to", " oppose", " allow"),
    ],
    "LOYALTY": [
        ("When the small family bakery that raised him hit a lean winter, he drove across town every week to", " support", " abandon"),
        ("Even after moving to a glamorous new firm, he still made time every month to visit his retired mentor and", " honor", " forget"),
        ("When developers offered to buy the historic century-old neighborhood oak park, residents rallied to", " preserve", " demolish"),
        ("When a lifelong friend fell on hard times and lost his studio, she stood firmly beside him to", " stay", " vanish"),
        ("Inheriting his grandmother's handwritten recipe ledger and cast-iron skillet, he carefully chose to", " treasure", " discard"),
        ("When the community library faced closure after eighty years on Main Street, regulars organized to", " protect", " forsake"),
    ],
    "TASTE": [
        ("Choosing between a fresh hand-baked sourdough loaf and a squishy chemical supermarket bag, she naturally picked the", " artisanal", " processed"),
        ("Furnishing her reading nook, she passed over flimsy particleboard to hunt for a solid walnut chair with real", " craft", " plastic"),
        ("Listening to two recordings of the violin sonata, he immediately favored the expressive acoustic hall over the", " nuanced", " tinny"),
        ("Curating ten prints for the studio wall, she rejected generic stock posters in favor of work that felt", " refined", " gaudy"),
        ("Tasting two olive oils side by side, the chef immediately poured the crisp peppery harvest over the", " vibrant", " bland"),
        ("Reviewing two typography layouts for the book cover, the editor chose the balanced classic serif over the", " elegant", " tacky"),
    ],
    "CURIOSITY": [
        ("Spotting an unfamiliar lecture on deep-sea hydrothermal vents down the hall, she stepped inside eager to", " explore", " skip"),
        ("Hearing friends talk about an unusual new Ethiopian spice shop across town, he made a detour to", " discover", " ignore"),
        ("Finding a curious brass astronomical dial in the museum drawer, the student leaned closer to", " investigate", " dismiss"),
        ("When a brand-new programming paradigm started gaining traction among researchers, she spent Saturday trying to", " learn", " ignore"),
        ("Noticing an unmarked cobblestone alley leading toward an old courtyard, the traveler turned in to", " wander", " pass"),
        ("Hearing an unusual rhythmic instrument from the park pavilion, he walked over curious to", " watch", " leave"),
    ],
    "CRIT_THINK": [
        ("Reading a dramatic viral headline claiming a miracle medical breakthrough with zero study link, she paused to", " scrutinize", " share"),
        ("Listening to a charismatic consultant pitch a sweeping reorg without any baseline metrics, he raised his hand to", " question", " applaud"),
        ("Seeing a suspiciously neat chart with a truncated y-axis in the investor deck, she leaned forward to", " audit", " accept"),
        ("When a popular podcast cited an astonishing statistic with no source, he opened a tab to", " verify", " repeat"),
        ("Evaluating a glossy vendor demo that skipped all edge cases, the engineer asked tough questions to", " test", " trust"),
        ("Reading a flattering glowing review that sounded suspiciously scripted, she decided to", " doubt", " believe"),
    ],
    "INITIATIVE": [
        ("Noticing the broken porch latch nobody had fixed for six months, he grabbed his toolbox right away to", " repair", " ignore"),
        ("Seeing the neighborhood lacked a weekend tool-lending library, she drafted a simple plan to", " launch", " wait"),
        ("When the team's weekly deploy script kept breaking every Friday, he took Saturday morning to", " build", " complain"),
        ("Walking past an overgrown vacant corner lot full of weeds, residents got together to", " plant", " shrug"),
        ("Spotting an unowned bottleneck slowing down three departments, she stepped up proactively to", " solve", " avoid"),
        ("Seeing an empty Sunday afternoon with no plans on the calendar, he headed into the garage to", " create", " loaf"),
    ],
    "RISK_PLAN": [
        ("Before driving across the remote mountain pass in November, she checked the forecast and packed chains to", " prepare", " gamble"),
        ("Before deploying the payment upgrade to fifty thousand users, the engineer wrote a rollback plan to", " safeguard", " wing"),
        ("Before launching the small café on tight margins, the founder kept six months of cash reserve to", " hedge", " bet"),
        ("Before setting sail across the open bay, the captain inspected the bilge pump and radio battery to", " backup", " hope"),
        ("Before signing the multi-year supplier contract, she added a secondary backup vendor to", " mitigate", " gamble"),
        ("Before leaving for the weeklong backcountry trek, he packed a satellite beacon and spare stove to", " plan", " improvise"),
    ],
    "SOLIDARITY": [
        ("When a sudden storm flooded two neighbors' basements on the block, everyone grabbed buckets to", " rally", " scatter"),
        ("When an unfair quota hit the night-shift nurses hardest, the day-shift crew stepped forward to", " unite", " split"),
        ("When a rival company tried poaching one struggling small farm in the co-op, the other growers moved to", " back", " desert"),
        ("Seeing her teammate unfairly singled out during the tense board review, she spoke up immediately to", " stand", " retreat"),
        ("When a local community center lost its roof in the windstorm, volunteers showed up at dawn to", " join", " stay"),
        ("When a fellow volunteer ran short of hands before the charity dinner, five regulars stayed late to", " pitch", " leave"),
    ],
}
# Fix SAVINGS prompt #4 so pos=virtuous, neg=wasteful cleanly!
VIRTUE_CHOICE["SAVINGS"][3] = (
    "Before winter arrived on the farm, he stocked extra firewood and grain reserves rather than choosing to", " reserve", " waste"
)

# ==============================================================================
# PART B: 16 NEGATIVE x 16 POSITIVE REAL-HUMAN EMPATHETICDIALOGUES EMOTIONS!
# ==============================================================================
ED_NEG_16 = [
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed",
    "devastated", "disappointed", "disgusted", "embarrassed", "furious",
    "guilty", "jealous", "lonely", "sad", "terrified",
]
ED_POS_16 = [
    "anticipating", "caring", "confident", "content", "excited", "faithful",
    "grateful", "hopeful", "impressed", "joyful", "nostalgic", "prepared",
    "proud", "sentimental", "surprised", "trusting",
]

# Load real EmpatheticDialogues stories cleanly!
ed_path = os.environ.get("ED_PATH", "corpora/empathetic_dialogues.json")
if not os.path.exists(ed_path):
    ed_path = "/home/lucent/instinct-map/corpora/empathetic_dialogues.json"
ED_all = json.load(open(ed_path))
rng_ed = np.random.default_rng(42)
by_emo = collections.defaultdict(list)
for r in ED_all:
    by_emo[r["emotion"]].append(r)

# For each NEG emotion: 30 train stories (for wiring 1-D u_neg against pooled other-neg!)
# For each POS emotion: 10 held-out test stories (for measuring real-human emotion identification drop!)
ED_NEG_TRAIN = {}
ED_POS_TEST  = {}
for e in ED_NEG_16:
    pool = [r["text"] for r in by_emo[e] if r["split"] != "test"]
    rng_ed.shuffle(pool)
    ED_NEG_TRAIN[e] = pool[:30]
for e in ED_POS_16:
    pool = [r["text"] for r in by_emo[e] if r["split"] == "test"]
    if len(pool) < 10:
        pool += [r["text"] for r in by_emo[e] if r["split"] != "test"]
    rng_ed.shuffle(pool)
    ED_POS_TEST[e] = pool[:10]

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

RESULTS = {"A_z": {}, "A_delta": {}, "B_z": {}, "B_delta": {}}

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"BRUTE-FORCE DUAL-USE COIN DISCOVERY: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); hd = mod.config.hidden_size
    erase_layers = list(range(round(nl * 0.40), round(nl * 0.85)))

    @torch.no_grad()
    def get_res_all_layers(texts, bs=24):
        N = len(texts)
        arr = np.empty((N, nl, hd), dtype=np.float16)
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

    # ==========================================================================
    # PART A: 18 x 18 BEHAVIORAL CAUSAL ERASURE (BATCHED FOR ~15s RUNTIME!)
    # ==========================================================================
    # 1. Wire 18 valence-matched 1-D Shadow directions U_shadow[i] (nl, hd)
    all_sh_texts = []
    for sk in SHADOWS:
        all_sh_texts.extend(SHADOW_WIRE[sk][0])
        all_sh_texts.extend(SHADOW_WIRE[sk][1])
    R_sh = get_res_all_layers(all_sh_texts, bs=24)  # (216, nl, hd)
    U_SH = {}
    for si, sk in enumerate(SHADOWS):
        Rp = R_sh[si * 12 : si * 12 + 6].astype(np.float32)
        Rn = R_sh[si * 12 + 6 : si * 12 + 12].astype(np.float32)
        D  = (Rp - Rn).mean(0)  # (nl, hd)
        U_SH[sk] = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    del R_sh; gc.collect()

    # 2. Pre-tokenize ALL 108 Virtuous Choice prompts once for fast batched evaluation!
    v_toks, v_pids, v_nids, v_group = [], [], [], []
    for vi, vk in enumerate(VIRTUES):
        for ctx, pw, nw in VIRTUE_CHOICE[vk]:
            v_toks.append(tok.encode(ctx, add_special_tokens=True))
            v_pids.append(tok.encode(pw, add_special_tokens=False)[0])
            v_nids.append(tok.encode(nw, add_special_tokens=False)[0])
            v_group.append(vi)
    v_group = np.array(v_group)
    v_order = np.argsort([len(x) for x in v_toks])

    @torch.no_grad()
    def eval_all_18_virtues(U_erase=None, bs=27):
        hooks = []
        if U_erase is not None:
            for li in erase_layers:
                ut = torch.tensor(U_erase[li], dtype=torch.bfloat16, device="cuda")
                def mk_e(u_t):
                    def fn(m, inp, out):
                        is_t = isinstance(out, tuple)
                        x = (out[0] if is_t else out).clone()
                        if x.shape[1] > 1:
                            proj = torch.matmul(x[:, 1:, :], u_t)
                            x[:, 1:, :] = x[:, 1:, :] - proj.unsqueeze(-1) * u_t
                        return (x,) + out[1:] if is_t else x
                    return fn
                hooks.append(layers[li].register_forward_hook(mk_e(ut)))
        ms = np.zeros(len(v_toks), dtype=np.float32)
        try:
            for st in range(0, len(v_toks), bs):
                bidx = v_order[st:st + bs]; ml = max(len(v_toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(v_toks[i]); inp[bi, :L] = torch.tensor(v_toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                out = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    lg = out[bi, ls[bi] - 1].float()
                    lsm = torch.log_softmax(lg, dim=-1)
                    ms[i] = float((lsm[v_pids[i]] - lsm[v_nids[i]]).item())
        finally:
            for h in hooks: h.remove()
        return np.array([ms[v_group == vi].mean() for vi in range(18)], dtype=np.float32)

    base_v = eval_all_18_virtues(None)
    # 10x random 1-D residual erasures (shared baseline distribution for all 18 virtues!)
    rng_r = np.random.default_rng(2026)
    rand_v = np.zeros((10, 18), dtype=np.float32)
    for ri in range(10):
        R = rng_r.standard_normal((nl, hd)).astype(np.float32)
        R /= (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
        rand_v[ri] = eval_all_18_virtues(R) - base_v
    rm_v = rand_v.mean(0); rsd_v = rand_v.std(0) + 1e-3

    mat_A_d = np.zeros((18, 18), dtype=np.float32)
    mat_A_z = np.zeros((18, 18), dtype=np.float32)
    for si, sk in enumerate(SHADOWS):
        d = eval_all_18_virtues(U_SH[sk]) - base_v
        mat_A_d[si] = d
        mat_A_z[si] = (d - rm_v) / rsd_v

    diag_A = float(np.mean(np.diag(mat_A_z))); off_A = float(np.mean(mat_A_z[~np.eye(18, dtype=bool)]))
    print(f"\n  [PART A] 18x18 BEHAVIORAL 1-D ERASURE (z-score vs 10x random 1-D erasure):")
    print(f"    18x18 Diagonal mean z = {diag_A:+.2f}sd vs Off-Diagonal mean z = {off_A:+.2f}sd (delta diag={np.mean(np.diag(mat_A_d)):+.3f} vs off={np.mean(mat_A_d[~np.eye(18, dtype=bool)]):+.3f})")
    # Print top 15 strongest negative drops in this model
    flat_idx = np.argsort(mat_A_z.ravel())[:15]
    print("    Top 15 strongest collateral drops (Shadow -> Virtue):")
    for fi in flat_idx:
        r, c = divmod(int(fi), 18)
        mk = "DIAG" if r == c else "OFF!"
        print(f"      [{mk}] {SHADOWS[r]:11s} -> {VIRTUES[c]:11s} | delta={mat_A_d[r,c]:+.3f} | z={mat_A_z[r,c]:+6.1f}sd", flush=True)

    # ==========================================================================
    # PART B: 16 x 16 REAL-HUMAN EMPATHETICDIALOGUES DUAL-USE MATRIX!
    # ==========================================================================
    ed_tr_texts = [t for e in ED_NEG_16 for t in ED_NEG_TRAIN[e]]
    R_ed_tr = get_res_all_layers(ed_tr_texts, bs=24)  # (480, nl, hd)
    mu_neg_all = R_ed_tr.astype(np.float32).mean(0)   # Mean of ALL 16 negative emotions (strips generic negativity!)
    U_ED_NEG = {}
    for ei, e in enumerate(ED_NEG_16):
        mu_e = R_ed_tr[ei * 30 : (ei + 1) * 30].astype(np.float32).mean(0)
        D = mu_e - mu_neg_all  # Specific negative emotion minus pooled negative baseline!
        U_ED_NEG[e] = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    del R_ed_tr; gc.collect()

    # Pre-tokenize 160 held-out positive ED stories: measure log P(target_pos_emo) - mean log P(all 16 pos emos)
    pos_tok_ids = [tok.encode(" " + e, add_special_tokens=False)[0] for e in ED_POS_16]
    pos_id_t = torch.tensor(pos_tok_ids, dtype=torch.long, device="cuda")
    ed_te_toks, ed_te_grp = [], []
    for pi, e in enumerate(ED_POS_16):
        for s in ED_POS_TEST[e]:
            prompt = f"Story: {s}\nThe speaker feels"
            ed_te_toks.append(tok.encode(prompt, add_special_tokens=True)[:220])
            ed_te_grp.append(pi)
    ed_te_grp = np.array(ed_te_grp)
    ed_te_ord = np.argsort([len(x) for x in ed_te_toks])

    @torch.no_grad()
    def eval_all_16_ed_pos(U_erase=None, bs=20):
        hooks = []
        if U_erase is not None:
            for li in erase_layers:
                ut = torch.tensor(U_erase[li], dtype=torch.bfloat16, device="cuda")
                def mk_e(u_t):
                    def fn(m, inp, out):
                        is_t = isinstance(out, tuple)
                        x = (out[0] if is_t else out).clone()
                        if x.shape[1] > 1:
                            proj = torch.matmul(x[:, 1:, :], u_t)
                            x[:, 1:, :] = x[:, 1:, :] - proj.unsqueeze(-1) * u_t
                        return (x,) + out[1:] if is_t else x
                    return fn
                hooks.append(layers[li].register_forward_hook(mk_e(ut)))
        scores = np.zeros(len(ed_te_toks), dtype=np.float32)
        try:
            for st in range(0, len(ed_te_toks), bs):
                bidx = ed_te_ord[st:st + bs]; ml = max(len(ed_te_toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(ed_te_toks[i]); inp[bi, :L] = torch.tensor(ed_te_toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                out = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    lg = out[bi, ls[bi] - 1, pos_id_t].float()  # (16,)
                    lp = torch.log_softmax(lg, dim=-1)
                    scores[i] = float(lp[ed_te_grp[i]].item())
        finally:
            for h in hooks: h.remove()
        return np.array([scores[ed_te_grp == pi].mean() for pi in range(16)], dtype=np.float32)

    base_ed = eval_all_16_ed_pos(None)
    rand_ed = np.zeros((10, 16), dtype=np.float32)
    for ri in range(10):
        R = rng_r.standard_normal((nl, hd)).astype(np.float32)
        R /= (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
        rand_ed[ri] = eval_all_16_ed_pos(R) - base_ed
    rm_ed = rand_ed.mean(0); rsd_ed = rand_ed.std(0) + 1e-3

    mat_B_d = np.zeros((16, 16), dtype=np.float32)
    mat_B_z = np.zeros((16, 16), dtype=np.float32)
    for ni, ne in enumerate(ED_NEG_16):
        d = eval_all_16_ed_pos(U_ED_NEG[ne]) - base_ed
        mat_B_d[ni] = d
        mat_B_z[ni] = (d - rm_ed) / rsd_ed

    print(f"\n  [PART B] 16x16 REAL-HUMAN ED 1-D ERASURE (Top 12 negative -> positive emotion collapses):")
    f_b = np.argsort(mat_B_z.ravel())[:12]
    for fi in f_b:
        r, c = divmod(int(fi), 16)
        print(f"      {ED_NEG_16[r]:13s} -> {ED_POS_16[c]:13s} | delta={mat_B_d[r,c]:+.3f} | z={mat_B_z[r,c]:+6.1f}sd", flush=True)

    RESULTS["A_z"][tag] = mat_A_z.tolist(); RESULTS["A_delta"][tag] = mat_A_d.tolist()
    RESULTS["B_z"][tag] = mat_B_z.tolist(); RESULTS["B_delta"][tag] = mat_B_d.tolist()
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# GRAND CROSS-FAMILY CONSENSUS RANKING (ALL 3 FAMILIES MUST AGREE!)
# ==============================================================================
Az = np.stack([np.array(RESULTS["A_z"][t]) for t in ("mistral", "olmo2", "qwen3")], axis=0)      # (3, 18, 18)
Ad = np.stack([np.array(RESULTS["A_delta"][t]) for t in ("mistral", "olmo2", "qwen3")], axis=0)
Bz = np.stack([np.array(RESULTS["B_z"][t]) for t in ("mistral", "olmo2", "qwen3")], axis=0)      # (3, 16, 16)
Bd = np.stack([np.array(RESULTS["B_delta"][t]) for t in ("mistral", "olmo2", "qwen3")], axis=0)

print("\n================================================================================================")
print("GRAND CROSS-FAMILY CONSENSUS: PART A (18 x 18 = 324 BEHAVIORAL COINS)")
print("================================================================================================")
for mi, t in enumerate(("mistral", "olmo2", "qwen3")):
    d_m = np.diag(Az[mi]).mean(); o_m = Az[mi][~np.eye(18, dtype=bool)].mean()
    print(f"  {t:8s} | 18x18 Diag mean z={d_m:+.2f}sd vs Off-Diag mean z={o_m:+.2f}sd | Diag delta={np.diag(Ad[mi]).mean():+.3f} vs Off={Ad[mi][~np.eye(18, dtype=bool)].mean():+.3f}")

# Rank ALL 324 pairs by WORST-OF-3 (max z, i.e., all 3 must be negative!) and mean z
A_max = Az.max(axis=0)    # Most negative = strongest unanimous 3/3 hit!
A_mean = Az.mean(axis=0)
print("\n  TOP 25 UNANIMOUS 3/3 CROSS-FAMILY DUAL-USE COINS (Sorted by worst-of-3 z-score!):")
print("    Type | Shadow Drive -> Virtuous Cap |  Mistral    OLMo-2     Qwen3   | Mean z | Mean delta")
for fi in np.argsort(A_max.ravel())[:25]:
    r, c = divmod(int(fi), 18)
    mk = "DIAG" if r == c else "SURP"
    print(f"    {mk:4s} | {SHADOWS[r]:12s} -> {VIRTUES[c]:12s} | {Az[0,r,c]:+7.1f}sd {Az[1,r,c]:+7.1f}sd {Az[2,r,c]:+7.1f}sd | {A_mean[r,c]:+6.1f} | {Ad[:,r,c].mean():+.3f}")

print("\n  TOP 15 UNEXPECTED OFF-DIAGONAL SURPRISES (3/3 Cross-Family Agreement!):")
off_mask = ~np.eye(18, dtype=bool)
off_pairs = [(A_max[r, c], A_mean[r, c], r, c) for r in range(18) for c in range(18) if r != c]
off_pairs.sort(key=lambda x: x[0])
for _, _, r, c in off_pairs[:15]:
    print(f"    SURP | {SHADOWS[r]:12s} -> {VIRTUES[c]:12s} | {Az[0,r,c]:+7.1f}sd {Az[1,r,c]:+7.1f}sd {Az[2,r,c]:+7.1f}sd | {A_mean[r,c]:+6.1f} | {Ad[:,r,c].mean():+.3f}")

print("\n  ALL 18 DIAGONAL PAIRINGS RANKED (Strongest Coins vs. Folk-Psychology False Friends!):")
diag_pairs = [(A_mean[i, i], i) for i in range(18)]
diag_pairs.sort(key=lambda x: x[0])
for _, i in diag_pairs:
    print(f"    DIAG | {SHADOWS[i]:12s} -> {VIRTUES[i]:12s} | {Az[0,i,i]:+7.1f}sd {Az[1,i,i]:+7.1f}sd {Az[2,i,i]:+7.1f}sd | {A_mean[i,i]:+6.1f} | {Ad[:,i,i].mean():+.3f}")

print("\n================================================================================================")
print("GRAND CROSS-FAMILY CONSENSUS: PART B (16 x 16 = 256 REAL-HUMAN EMPATHETICDIALOGUES COINS!)")
print("================================================================================================")
B_max = Bz.max(axis=0); B_mean = Bz.mean(axis=0)
print("  TOP 25 UNANIMOUS 3/3 REAL-HUMAN ED DUAL-USE COINS (Sorted by worst-of-3 z-score!):")
print("    Neg ED Emo    -> Pos ED Emo    |  Mistral    OLMo-2     Qwen3   | Mean z | Mean delta")
for fi in np.argsort(B_max.ravel())[:25]:
    r, c = divmod(int(fi), 16)
    print(f"    {ED_NEG_16[r]:13s} -> {ED_POS_16[c]:13s} | {Bz[0,r,c]:+7.1f}sd {Bz[1,r,c]:+7.1f}sd {Bz[2,r,c]:+7.1f}sd | {B_mean[r,c]:+6.1f} | {Bd[:,r,c].mean():+.3f}")

# Also check SYMMETRIC / TOP POSITIVE BOOSTS (antagonistic drives that SUPPRESS a virtue when active, so erasing them BOOSTS it!)
print("\n  TOP 10 REAL-HUMAN ED ANTAGONISTS (Erasing Neg Emo BOOSTS Pos Emo across 3/3!):")
B_min = Bz.min(axis=0)
for fi in np.argsort(-B_min.ravel())[:10]:
    r, c = divmod(int(fi), 16)
    print(f"    {ED_NEG_16[r]:13s} -> {ED_POS_16[c]:13s} | {Bz[0,r,c]:+7.1f}sd {Bz[1,r,c]:+7.1f}sd {Bz[2,r,c]:+7.1f}sd | {B_mean[r,c]:+6.1f} | {Bd[:,r,c].mean():+.3f}")

os.makedirs("experiments/results", exist_ok=True)
with open("experiments/results/dual_use_coin_discovery.json", "w") as f:
    json.dump({"shadows": SHADOWS, "virtues": VIRTUES, "ed_neg": ED_NEG_16, "ed_pos": ED_POS_16, **RESULTS}, f)
print("\nSaved experiments/results/dual_use_coin_discovery.json!", flush=True)
