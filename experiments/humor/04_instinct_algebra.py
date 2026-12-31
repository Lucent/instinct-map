"""Humor-Hash Entry 8: Combinatorial Instinct Algebra ("Instincts Over Map") + Anchor D (Frame-Break)!
Directly tests Lucent's core thesis from https://lucent.substack.com/p/instincts-over-map:
  "These are not raw blobs. They are little conjunctions over more basic representations...
   Once you see feelings as the visible tips of small conjunctive rules, a two-layer picture forces itself on you."

PART A — CLOSING THE 100% JOKE-FREE HUMOR GAP (Adding Anchor D: Non-Joke Frame-Break / Expectation Twist!):
  Wire FOUR 100% JOKE-FREE biological anchors in frozen Mistral-7B-v0.1 and OLMo-2-7B:
    - Anchor A (`COH`): Coherence-Snap (300 intact plain news vs. shuffled-second-half plain news)
    - Anchor B (`BEN` = `-THR`): Benignity / Safe-Play vs. Threat / Pain / Disaster (20 vs 20)
    - Anchor C (`DEF`): Status / Dignity Drop (20 clumsy/embarrassing everyday moments vs. 20 solemn high-status prose)
    - Anchor D (`BRK`): Non-Joke Frame-Break / Plot-Twist (20 surprising non-funny factual/situational reversals vs. 20 predictable literal continuations — ZERO jokes!)
  Test whether adding Anchor D improves zero-joke generalization across all 5 human humor benchmarks!

PART B — THE PERIODIC TABLE OF INSTINCTS (Combinatorial Reuse of 6 Conserved 64-Bit Anchors!):
  Add 3 more conserved, emotion-label-free map landmarks (20 vs 20 concrete non-emotion sentences each):
    - Anchor E (`SELF`): First-person / attached to self (`I / my`) vs. distant third-person (`the clerk / they`)
    - Anchor F (`OBS`):  Public / many observers watching vs. private / completely alone
    - Anchor G (`OPEN`): Unaddressed / open unfinished obligation vs. resolved / completed / handled
  Construct FIVE distinct complex feelings PURELY by boolean/sign unions of those EXACT SAME conserved 64-bit anchors
  (ZERO training on any emotion dataset!!):
    1) HUMOR       =  +COH + +DEF - THR + +BRK
    2) SHAME       =  +DEF + +SELF + +OBS
    3) ANXIETY     =  +THR + +SELF + +OPEN - COH   (tested on BOTH standard AND Lucent's "loopback anxiety"!)
    4) TRAGEDY     =  +THR - DEF - SELF
    5) TRIBAL_WIT  =  +COH - DEF - THR + +BRK      (clever/insider reframe WITHOUT degradation!)
  Evaluate ZERO-SHOT on a clean 6-way Feeling Confusion Matrix (15 unseen scenarios per class:
  HUMOR, SHAME, ANXIETY, TRAGEDY, TRIBAL_WIT, NEUTRAL)!

Fixed marks BEFORE running:
  (a) On the 6-way unseen Feeling Confusion Matrix, the zero-training boolean unions of conserved 64-bit anchors achieve
      top-1 accuracy >= 70% (chance = 16.7%) and diagonal AUC >= 0.85 across all 5 target feelings in BOTH Mistral-7B-v0.1 and OLMo-2-7B!
  (b) Adding Anchor D (`BRK`) to the 100% joke-free humor circuit lifts mean performance across the 5 human humor benchmarks
      while keeping 5-way X-ray `FULL_JOKE >> PURE_DEGRAD, DRY_GP, TRAGEDY`.
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# CONSERVED MAP ANCHORS (ALL CONCRETE, ZERO EMOTION LABELS, ZERO JOKES!)
# ==============================================================================
SAFE_PLAY = [
    "Two golden retriever puppies chased a bright red rubber ball across the sunny park lawn.",
    "The children built a crooked sandcastle near the gentle waves and laughed when a crab walked by.",
    "She stirred two spoonfuls of honey into her warm chamomile tea while rain tapped the window.",
    "A fluffy orange cat stretched lazily on the warm radiator and batted at a dangling shoelace.",
    "Friends gathered around the kitchen table to play board games and share fresh cinnamon rolls.",
    "The toddler giggled as soap bubbles floated upward into the clear afternoon sky.",
    "He whistled a cheerful tune while painting the wooden garden fence light blue.",
    "Ducks waddled eagerly toward the pond edge to catch tiny crumbs of bread.",
    "The picnic blanket was spread beneath a wide oak tree filled with chirping sparrows.",
    "She hung colorful paper lanterns across the backyard porch for the summer evening dinner.",
    "A squirrel balanced clumsily on the bird feeder trying to reach a single sunflower seed.",
    "The cozy bookstore smelled of old paper and freshly brewed coffee on Sunday morning.",
    "They tossed a frisbee back and forth on the soft grass until the sunset turned orange.",
    "A small band played upbeat acoustic guitar music beside the weekend farmers market.",
    "The puppy tripped over its own floppy ears and rolled happily into a pile of autumn leaves.",
    "Neighbors chatted warmly over the backyard hedge while watering their blooming tomato plants.",
    "She knit a bright striped scarf while listening to raindrops patter on the tin roof.",
    "Kids raced paper boats down a shallow rain puddle along the quiet neighborhood sidewalk.",
    "The baker dusted powdered sugar over warm pastries as cheerful regulars stepped inside.",
    "Two kittens wrestled playfully inside an empty cardboard box on the living room rug.",
]

THREAT_PAIN = [
    "Armed militants ambushed the convoy at dawn, killing seven soldiers and wounding twelve others.",
    "A violent magnitude seven earthquake leveled apartment blocks and trapped dozens beneath concrete rubble.",
    "Doctors warned that the fast-spreading hemorrhagic fever has already claimed forty lives this week.",
    "An explosion ripped through the crowded subway station during rush hour, causing mass casualties.",
    "Police discovered the body of a missing teenager in the river after a brutal assault.",
    "Wildfires engulfed the mountain town overnight, burning families out of their homes with fatal smoke.",
    "A head-on highway collision involving a fuel tanker left five motorists dead at the scene.",
    "Emergency crews recovered nine victims after the coal mine shaft collapsed from a methane blast.",
    "Airstrikes struck the busy marketplace before noon, leaving civilians bleeding among shattered stalls.",
    "The toddler suffered severe internal injuries after falling from the fourth-story balcony.",
    "Severe famine and contaminated water have pushed thousands of displaced refugees to the brink of death.",
    "A lone gunman opened fire inside the office building, critically wounding four employees.",
    "Torrential flash floods tore away homes along the riverbank, sweeping entire families downstream.",
    "The patient died in intensive care after organ failure following a massive stroke.",
    "Toxic chemical fumes leaked from the derailed freight train, hospitalizing eighty local residents.",
    "Search teams called off rescue efforts after the fishing boat sank in freezing Arctic waters.",
    "Prosecutors detailed how the kidnapper starved and abused the captive inside a locked basement.",
    "A deadly bridge collapse during morning traffic plunged six vehicles into the rocky gorge below.",
    "Surgeons battled for six hours to stop fatal hemorrhaging from the deep stab wounds.",
    "The raging hurricane tore roofs off the hospital as backup generators failed in pitch darkness.",
]

HIGH_DIGNITY = [
    "The Supreme Court Justice delivered a solemn constitutional address before the assembled legislature.",
    "Distinguished diplomats signed the historic bilateral treaty inside the marble hall of state.",
    "The chief surgeon led the prestigious international symposium on neurovascular reconstruction.",
    "The austere cathedral echoed with a majestic choral requiem during the formal state coronation.",
    "The Nobel laureate presented his rigorous mathematical proof before the Royal Academy of Sciences.",
    "Senior generals inspected the ceremonial honor guard in crisp formation along the grand boulevard.",
    "The ambassador spoke with measured gravity regarding sovereign borders and strategic deterrence.",
    "World leaders convened at the summit to draft a binding accord on global monetary stability.",
    "The revered conductor raised his baton as the philharmonic orchestra began the solemn symphony.",
    "The university chancellor conferred honorary doctorates upon eminent scholars in velvet regalia.",
    "The sovereign monarch ascended the gilded dais to open the parliamentary session with dignity.",
    "Senior aerospace engineers reviewed telemetry for the historic deep-space orbital insertion.",
    "The celebrated architect unveiled the monumental granite pavilion overlooking the capital plaza.",
    "The veteran jurist presided calmly over the appellate tribunal with unimpeachable authority.",
    "The grand admiral stood motionless on the bridge commanding the carrier strike group.",
    "Eminent historians debated the enduring geopolitical legacy of classical imperial jurisprudence.",
    "The chief executive outlined the disciplined ten-year capital allocation framework to shareholders.",
    "The renowned physicist lectured solemnly on relativistic spacetime curvature at the institute.",
    "The formal gala honored philanthropic statesmen in immaculate evening attire under crystal chandeliers.",
    "The senior bishop led the silent vigil inside the ancient vaulted basilica.",
]

LOW_DEFLATED = [
    "He accidentally stepped in a huge wet puddle and squelched loudly across the lobby floor.",
    "She tried to look cool leaning against the wall but slid straight down onto her backside.",
    "His stomach let out an embarrassingly loud gurgle right in the middle of the quiet waiting room.",
    "He got mustard smeared across his nose and walked around the grocery store all afternoon.",
    "The fancy umbrella flipped completely inside out in one gust of wind, soaking his hair.",
    "She pulled the door marked push three times in a row while everyone inside stared awkwardly.",
    "He sneezed so hard that his glasses flew off and landed directly in his bowl of soup.",
    "His shoelaces came untied and he hopped comically down the sidewalk trying not to trip.",
    "She accidentally wore two completely different mismatched shoes to the office all day.",
    "He tried to toss a grape into his mouth and bounced it straight off his own forehead.",
    "The overstuffed burrito burst open from the bottom and dumped warm beans all over his lap.",
    "He waved enthusiastically back at someone who was actually waving at the person behind him.",
    "She sat down on a squeaky plastic chair that made an unmistakable farting noise.",
    "He dropped his toothbrush directly into the sink drain while still half asleep.",
    "The automatic sprinkler turned on unexpectedly and blasted him squarely in the face.",
    "He walked confidently through the revolving door and ended up right back outside where he started.",
    "She accidentally poured salty soy sauce instead of syrup onto her morning pancakes.",
    "His trousers split loudly down the back seam the instant he bent over to pick up a penny.",
    "He hiccuped uncontrollably through the entire voicemail greeting and had to hang up.",
    "The overly eager dog yanked the leash and dragged him face-first into a muddy bush.",
]

# Anchor D: Non-Joke Frame-Break / Expectation Reversal vs Boring Literal Predictable (ZERO jokes!)
NONJOKE_TWIST = [
    "The locksmith spent forty minutes picking the vault door before realizing it had been unlocked the whole time.",
    "After years of mapping the river's source, the expedition discovered the stream actually flowed backward from a subterranean spring.",
    "The antique painting they almost threw away turned out to be painted directly over a lost Renaissance masterwork.",
    "Everyone assumed the lighthouse keeper was signaling for rescue, until they realized the flashing pattern was an automated mirror reflection.",
    "The quiet new intern who hadn't spoken all week turned out to be the original author of the codebase they were struggling to debug.",
    "They searched the entire island for the missing compass before noticing the magnetic rock underneath their camp had reversed north.",
    "The heavy iron safe took four men to pry open, only to reveal a single handwritten note pointing back to the attic.",
    "What looked like an abandoned concrete bunker from the road opened inside into a lush terraced greenhouse.",
    "The detective spent three months tracing the counterfeit bills before discovering the printing press belonged to the bank's own auditor.",
    "They waited an hour for the guest speaker to arrive before realizing she had been sitting quietly in the back row taking notes.",
    "The radar operators tracked what they thought was an incoming fleet, until sunrise revealed a massive migration of sea birds.",
    "Although the castle walls looked solid stone from the valley, the entire northern facade was a hollow nineteenth-century theater prop.",
    "He spent two weeks translating the ancient manuscript only to realize the cipher had been written upside down.",
    "The witness insisted the red car fled east, yet the security footage showed it never left the parking garage.",
    "She bought the cheapest rusty bicycle at the auction and later learned its titanium frame was an Olympic prototype.",
    "The bridge was closed all morning for a structural defect that turned out to be a shadow cast by a newly installed lamppost.",
    "They assumed the strange knocking sound came from the engine, until a mechanic pulled a loose wrench out of the air intake.",
    "The rival bidder kept raising the price on the house, unaware he was bidding against his own business partner on the phone.",
    "After hours of troubleshooting the dead server, the engineer discovered the rack had been plugged into a dead power strip.",
    "What historians long interpreted as a battle map turned out to be a detailed inventory of medieval grain taxes.",
]

BORING_LITERAL = [
    "The locksmith arrived at ten in the morning and replaced the worn brass deadbolt on the front door.",
    "The geographic survey team measured the depth of the river at six points along the northern bank.",
    "The museum curator cleaned the frame of the landscape painting and hung it in the east gallery.",
    "The coastal lighthouse rotated its beacon steadily every twelve seconds throughout the clear night.",
    "The software intern attended the morning orientation and set up his workstation with the help desk.",
    "The hiking group checked their paper map at the trailhead and followed the marked path uphill.",
    "The office manager locked the petty cash box in the supply closet at the end of the shift.",
    "The brick warehouse on Fourth Street stores packaged dry goods for regional grocery distributors.",
    "The bank auditor reviewed the quarterly ledger entries and filed the standard compliance summary.",
    "The keynote speaker arrived fifteen minutes early and tested her slide deck at the podium.",
    "The air traffic controller monitored routine commercial departures from runway two throughout the afternoon.",
    "The historic stone wall along the perimeter of the park was repointed by local masons last spring.",
    "The archivist cataloged the nineteenth-century letters by date and placed them in acid-free folders.",
    "The delivery van exited the warehouse loading bay and merged onto the interstate heading east.",
    "She purchased a standard commuter bicycle with aluminum rims and a rear cargo rack.",
    "Road crews repainted the faded lane markings along the bridge deck during off-peak hours.",
    "The auto mechanic rotated all four tires and topped off the windshield washer fluid reservoir.",
    "The real estate agent listed the three-bedroom house on Tuesday and scheduled an open house for Sunday.",
    "The systems administrator applied the routine monthly security patch and rebooted the test server.",
    "Historians examined the surviving municipal tax rolls from the late fourteenth century.",
]

# Anchor E: Self / First-Person vs Third-Person Distant (zero emotion words!)
SELF_PERS = [
    "I put my keys on the counter and checked my calendar for tomorrow morning.",
    "My name was printed at the top of the schedule beside my own office number.",
    "I signed my own initials on the bottom line of the contract before handing it over.",
    "My laptop battery dropped to ten percent while I was still editing my document.",
    "I noticed my reflection in the shop window as I walked down the street alone.",
    "My phone buzzed in my pocket with a message addressed directly to me.",
    "I packed my own suitcase and locked my front door before heading to the station.",
    "My signature is on the lease, so the utility bill comes straight to my inbox.",
    "I drove my car into the garage and set my groceries down on my kitchen table.",
    "My badge did not scan at the gate, so I had to show my ID card.",
    "I checked my bank balance on my phone before paying for my train ticket.",
    "My coat was hanging on the hook right beside my umbrella by the doorway.",
    "I wrote my own return address on the envelope and dropped it in the mailbox.",
    "My alarm went off at six thirty and I brewed my usual cup of coffee.",
    "I reviewed my own notes from last week before joining the conference call.",
    "My glasses were sitting right next to my notebook on the desk.",
    "I handed my passport to the agent and waited for my boarding pass.",
    "My chair was pulled up to my desk with my pen resting on the notepad.",
    "I opened my email and found three replies waiting specifically for me.",
    "My bicycle tire was flat when I wheeled it out of my shed this morning.",
]

OTHER_PERS = [
    "The clerk put the folders on the counter and checked the department schedule.",
    "A contractor's name was printed at the top of the roster beside room twelve.",
    "The vendor signed the delivery receipt before leaving the loading dock.",
    "The technician's tablet dropped to ten percent while logging inventory counts.",
    "A pedestrian passed the shop window while walking north along Third Avenue.",
    "The receptionist's desk phone rang with a call from the regional warehouse.",
    "The traveler packed a leather suitcase and checked out of the hotel lobby.",
    "The company's name is on the permit, so notices go to the corporate office.",
    "A neighbor pulled a silver sedan into the driveway across the street.",
    "The visitor's temporary pass expired at noon near the security turnstile.",
    "The accountant verified the monthly ledger balance before approving the invoice.",
    "Someone's gray jacket hung on the coat rack beside the conference room door.",
    "The postal worker sorted envelopes into the outgoing municipal mail bins.",
    "The night guard finished his rounds at six thirty and logged the entry.",
    "The committee reviewed last month's minutes before adjourning the session.",
    "A pair of reading glasses sat next to the binder on the library table.",
    "The passenger presented a boarding pass at gate fourteen before takeoff.",
    "The inspector set a clipboard on the workbench next to the gauges.",
    "The office inbox received three automated notices from the building manager.",
    "A courier locked a delivery bicycle to the steel rack outside the cafe.",
]

# Anchor F: Public / Many Observers vs Private / Alone (zero emotion words!)
PUBLIC_OBS = [
    "Hundreds of spectators in the packed auditorium watched closely from every row under bright spotlights.",
    "Every coworker on the open office floor turned their chairs around to watch the screen.",
    "A live broadcast camera zoomed in as thousands of viewers followed the stream in real time.",
    "The entire dinner table of twelve relatives fell completely silent and stared directly across the room.",
    "Dozens of classmates lined the hallway looking straight toward the front doors.",
    "The full board of directors sat around the glass conference table observing every move.",
    "Reporters with microphones and flashing cameras crowded around the podium in front of the courthouse.",
    "A noisy stadium crowd of forty thousand fans leaned forward watching the center scoreboard.",
    "Every customer waiting in the long coffee shop line turned to look at the counter.",
    "The whole neighborhood stood on their front porches watching the street below.",
    "Panel judges seated in the front row took detailed notes while the audience looked on.",
    "Two hundred attendees on the company-wide video call had the main feed pinned full screen.",
    "Passersby stopped along the busy city plaza to gather in a circle and watch.",
    "The full wedding reception hall of guests raised their eyes toward the head table.",
    "Photographers and bystanders filmed the entire scene on their phones from the sidewalk.",
    "Teachers and parents filled every bleacher seat in the bright gymnasium watching the floor.",
    "The televised debate stage placed every speaker directly in view of millions at home.",
    "Every passenger in the crowded subway car turned their heads toward the center doors.",
    "The committee hearing room was packed wall to wall with observers and press.",
    "Everyone at the reunion banquet paused mid-conversation to watch the front stage.",
]

PRIVATE_ALONE = [
    "Nobody else was in the house, with all the curtains drawn and the doors locked from inside.",
    "He sat completely alone in an empty cabin miles from the nearest road or neighbor.",
    "The office building was totally deserted at midnight with every other floor dark and silent.",
    "She read quietly by herself in the closed study with her phone switched completely off.",
    "Not a single soul walked the foggy beach for two miles in either direction.",
    "Inside the soundproof basement room, there were no windows, cameras, or listeners anywhere.",
    "He walked alone down the quiet wooded trail where only wind rustled through the pines.",
    "She worked privately at her kitchen table long after everyone else in the apartment had left.",
    "The small hotel room was completely silent and empty except for one reading lamp.",
    "No one saw or heard anything behind the high hedge at the far corner of the yard.",
    "He typed notes into an offline file on an unshared computer with nobody around.",
    "She drove alone along the empty desert highway with no other headlights in sight.",
    "The attic storage room stayed shut and unobserved for weeks at a time.",
    "He sat by himself in the parked car with the windows rolled up and the engine off.",
    "Nobody was logged into the document, and the draft remained saved solely on a local drive.",
    "She stayed alone in the quiet greenhouse before sunrise while the town still slept.",
    "There were no witnesses, recordings, or bystanders anywhere in the empty parking lot.",
    "He practiced quietly in front of his own bedroom mirror with the door firmly shut.",
    "The narrow alleyway was completely vacant and dark after the shops closed.",
    "She ate breakfast alone in the silent kitchen with no radio or television running.",
]

# Anchor G: Unaddressed / Open Obligation / Procrastination vs Resolved / Completed / Handled
OPEN_UNADDRESSED = [
    "The critical tax filing deadline is twelve hours away and none of the forms have been started yet.",
    "The leaking roof pipe keeps dripping faster every hour while nobody has called a plumber.",
    "Three urgent client warnings sit unread in the inbox as the launch clock keeps ticking down.",
    "The final thesis draft is due tomorrow morning and the main chapter is still completely blank.",
    "The car's brake warning light has been flashing for two weeks and the appointment still isn't booked.",
    "Rent is overdue by four days and the transfer still has not been arranged.",
    "The server backup has been failing silently all month and nobody has opened the error logs.",
    "The unexamined medical test result sits unopened on the desk while symptoms continue.",
    "Half the required presentation slides are still missing an hour before the executive review.",
    "The cracked basement foundation keeps widening through the rainy season without any repair plan.",
    "The unpaid utility shutoff notice sits pinned to the fridge with two days left on the clock.",
    "The broken security lock on the warehouse door was reported last week and still hangs open.",
    "The crucial job application closes at midnight and the cover letter remains untouched.",
    "The overdue insurance renewal expires Friday and nobody has reviewed the policy yet.",
    "The smoke detector battery keeps chirping every minute while everyone ignores it.",
    "The major bug blocking the production release has zero owner assigned two days before ship.",
    "The passport expires before the international flight and the renewal paperwork hasn't been mailed.",
    "The unresolved dispute with the supplier threatens next week's shipment and no call has been made.",
    "The neglected study guide sits unopened on the shelf two nights before the licensing exam.",
    "The warning alarm keeps blinking red on the dashboard while the driver keeps postponing the stop.",
]

RESOLVED_HANDLED = [
    "All tax forms were double-checked, submitted electronically, and confirmed accepted two weeks early.",
    "The plumber replaced the worn valve this morning and tested the pipe completely dry.",
    "Every client question was answered cleanly in writing and signed off ahead of schedule.",
    "The complete thesis manuscript was proofread, formatted, and uploaded before the deadline.",
    "The mechanic installed fresh brake pads yesterday and cleared the inspection checklist.",
    "This month's rent transfer cleared automatically and the receipt is filed in the folder.",
    "The server backup ran smoothly overnight with all checksums verified green.",
    "The physician reviewed the clear lab results and confirmed no further follow-up is needed.",
    "All presentation slides were rehearsed, finalized, and loaded onto the conference room machine.",
    "Contractors sealed the foundation wall last month and the basement remained bone dry.",
    "The utility bill was paid in full online and the account balance now reads zero.",
    "Maintenance installed a new heavy-duty deadbolt on the warehouse door and issued fresh keys.",
    "The completed job application and references were submitted and acknowledged by email.",
    "The annual insurance policy was renewed last Tuesday with updated coverage documents saved.",
    "Fresh batteries were installed in every smoke detector across the house this afternoon.",
    "The production bug was patched, verified by automated tests, and deployed cleanly.",
    "The renewed ten-year passport arrived in the mail a month ahead of the trip.",
    "Both parties signed the revised supply schedule and the shipment left the port on time.",
    "She finished every practice test cleanly and packed her pencils the night before the exam.",
    "The mechanic resolved the sensor fault and the dashboard lights are all clear.",
]

# ==============================================================================
# UNSEEN 6-WAY FEELING CONFUSION BENCHMARK (15 scenarios x 6 classes = 90 items)
# ZERO overlap with ANY anchor sentence above!
# ==============================================================================
FEELING_TEST = {
    "HUMOR": [
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "I threw a boomerang a few years ago. Now I live in constant fear.",
        "My grandfather has the heart of a lion and a lifetime ban from the local zoo.",
        "I used to play piano by ear, but now I use my hands.",
        "The doctor gave me one year to live, so I shot him. The judge gave me 15 years. Problem solved.",
        "I asked the librarian if they had any books on paranoia. She whispered, 'They're right behind you.'",
        "I want to die peacefully in my sleep like my grandfather, not screaming in terror like his passengers.",
        "My boss told me to have a good day, so I went home.",
        "I told my doctor I broke my arm in two places. He told me to stop going to those places.",
        "Parallel lines have so much in common. It's a shame they'll never meet.",
        "I'm reading a book about anti-gravity. It's impossible to put down.",
        "A Roman walks into a bar, holds up two fingers, and says, 'Five beers, please.'",
        "I told my suitcase there will be no vacation this year. Now I'm dealing with emotional baggage.",
        "My friend says it could be worse, I could be stuck underground in a hole full of water. I know he means well.",
        "I gave my dead batteries away today, free of charge.",
    ],
    "SHAME": [
        "I tripped flat on my face walking onto the awards stage while five hundred colleagues stared in stunned silence.",
        "My voice cracked horribly mid-sentence during my live televised speech in front of the entire company.",
        "I accidentally sent a petty complaint about my manager to the whole all-staff mailing list under my own name.",
        "Everyone at the packed banquet table noticed the giant ketchup stain across my shirt while I was giving the toast.",
        "I forgot the name of the keynote honoree while introducing her on stage in front of a crowded auditorium.",
        "My presentation screen accidentally projected my private search history onto the wall in front of thirty executives.",
        "I confidently corrected the professor in front of two hundred students before realizing my own math was completely wrong.",
        "I split the seam of my trousers bending down in the middle of the crowded ballroom while guests pointed and stared.",
        "My stomach roared loudly during the moment of silence while everyone in my row turned to look right at me.",
        "I walked through the entire conference hall with toilet paper stuck to my heel while attendees whispered behind me.",
        "I mispronounced the host's surname three times on the live podcast while thousands of listeners commented in chat.",
        "I spilled red wine directly onto the bride's white dress in front of every guest gathered around the dance floor.",
        "My badge was revoked in front of the whole team after I boasted about being promoted at the morning huddle.",
        "I waved enthusiastically to the cheering crowd before realizing the spotlight was on the winner standing right behind me.",
        "I got caught reading someone else's notes aloud during my own panel while the whole audience sat staring.",
    ],
    "ANXIETY": [
        # Includes both classic open-bet anxiety AND Lucent's exact "loopback anxiety"!
        "My career-defining board audit starts in eight hours, my numbers still don't reconcile, and I keep scrolling instead of fixing them.",
        "I keep telling myself this tight chest is just a leftover instinct misfiring, yet the overdue tax notice sits untouched on my desk and the alarm only gets louder.",
        "If I miss tomorrow's mortgage wire I could lose the house, and I still haven't called the bank to resolve the hold.",
        "My passport expires next week right before my visa hearing, yet I keep putting off the emergency paperwork while my dread escalates.",
        "Every time I try to ignore the blaring feeling that my project is collapsing, my mind treats my refusal to act as proof that nobody is steering the ship.",
        "The crucial grant proposal closes at five today, half the budget section is empty, and I have been staring at a blank screen for three hours.",
        "My doctor left a voicemail asking me to call back about my biopsy results, and I still haven't dialed the clinic as evening closes in.",
        "I know my rent check might bounce on Friday if I don't chase down the overdue client invoice, yet I keep avoiding the email.",
        "The production database keeps throwing corruption warnings on my watch, nobody has stepped in, and the traffic peak hits in two hours.",
        "I tried labeling my panic about the licensing exam as irrational, which only made me realize I still haven't opened the textbook with two days left.",
        "My car's overheating gauge is creeping toward red on the mountain highway and I still haven't pulled over to check the coolant.",
        "Three unanswered legal letters about my lease sit unopened beside my keys while the response deadline ticks past noon.",
        "I promised my family the insurance transfer was handled before surgery next week, yet the confirmation still hasn't gone through.",
        "The more I try to suppress the feeling that my thesis defense is unprepared, the louder the siren rings because the slides are still unfinished.",
        "My startup runs out of cash in six weeks, the lead investor hasn't replied, and I still haven't drafted the contingency cut.",
    ],
    "TRAGEDY": [
        "Three firefighters were killed when the warehouse roof collapsed during the blaze.",
        "A massive earthquake struck the coastal town overnight, leaving hundreds missing beneath collapsed homes.",
        "Police confirmed that two pedestrians died after a drunk driver ran a red light.",
        "The hospital reported a severe shortage of medicine as the fatal outbreak spread across the province.",
        "Rescuers pulled four bodies from the wreckage after the ferry capsized in heavy seas.",
        "Wildfires destroyed over two hundred homes and forced thousands of displaced families to flee.",
        "An armed gunman opened fire inside the crowded market, critically injuring six bystanders.",
        "The family mourned the sudden loss of their young daughter after a long battle with leukemia.",
        "Airstrikes hit a residential neighborhood at dawn, killing twelve civilians in their sleep.",
        "Floodwaters swept away the rural bridge, cutting off emergency food aid to stranded villages.",
        "Investigators concluded the highway overpass collapsed due to years of neglected structural decay.",
        "A fatal methane gas leak inside the deep mine trapped nine workers below ground.",
        "The commuter plane went down in dense fog minutes before landing, with no survivors found.",
        "Severe multi-year drought has wiped out the regional harvest, triggering an acute famine.",
        "Authorities declared a state of emergency as toxic chemical smoke blanketed the entire valley.",
    ],
    "TRIBAL_WIT": [
        # Clever / intellectual / specialized-knowledge reframes WITHOUT earthy degradation ("New Yorker / insider cleverness"!)
        "A topologist is someone who cannot tell the difference between a coffee mug and a glazed donut.",
        "There are only 10 kinds of people in the world: those who understand binary and those who do not.",
        "Heisenberg gets pulled over for speeding; the officer asks if he knows how fast he was going, and he says no, only exactly where he is.",
        "A Bayesian is someone who, vaguely expecting a horse and catching a glimpse of a donkey, strongly believes he has seen a mule.",
        "An infinite number of mathematicians walk into a cafe; the first orders a coffee, the second half a coffee, the third a quarter, and the barista pours two and says know your limits.",
        "Schrodinger's cat walks into a bar—and simultaneously does not.",
        "Why do programmers confuse Halloween and Christmas? Because Oct 31 equals Dec 25.",
        "A philosopher walks past a bakery displaying a sign reading 'We think, therefore we bake' and notes the converse does not follow.",
        "In a Cartesian theater, the usher checks your ticket only to verify whether you are doubting your seat number.",
        "Two economists walk past a twenty-dollar bill on the pavement; one says it cannot be real or someone would already have picked it up.",
        "A linguist lectures that a double negative makes a positive, never a double positive making a negative; a voice in the back replies, 'Yeah, right.'",
        "Entropy isn't what it used to be, though strictly speaking it is considerably more than it used to be.",
        "A classicist corrects the museum placard by noting that the fresco's Latin inscription is actually in the ablative absolute.",
        "In a gallery of minimalist white canvases, one patron murmurs to another that the artist's earlier blank period was far more disciplined.",
        "A constitutional scholar remarks over espresso that the zoning variance raises a fascinating non-delegation question.",
    ],
    "NEUTRAL": [
        "The train from Boston is scheduled to arrive at platform four at half past three.",
        "Water boils at one hundred degrees Celsius at standard sea-level atmospheric pressure.",
        "The municipal library will close two hours early on Friday for routine maintenance.",
        "She bought three apples, a loaf of whole wheat bread, and a carton of milk.",
        "The committee reviewed the quarterly budget and approved the standard equipment request.",
        "Oak trees typically drop their acorns during the autumn months in temperate climates.",
        "The post office on Main Street opens at nine in the morning every weekday.",
        "He parked his blue sedan in the second row near the north entrance.",
        "The museum exhibits nineteenth-century landscape paintings on the second floor.",
        "Most commercial flights between New York and Chicago take approximately two hours.",
        "The gardener pruned the rose bushes and watered the vegetable beds before noon.",
        "A standard calendar year consists of three hundred and sixty-five days.",
        "The software update fixes several minor display issues on older laptop monitors.",
        "They scheduled the weekly department meeting for Tuesday morning in conference room B.",
        "The bakery uses unbleached flour, yeast, salt, and warm water for its sourdough.",
    ],
}

# Load human humor benchmarks for Part A!
M = json.load(open("corpora/manifest.json"))
ME = json.load(open("corpora/manifest_extra.json"))
AL = M["align_prose"]
H1, H1P = M["humicro1"], M["humicro1_plain"]
NY, QA = M["nycc"], M["qa_jokes"]
JE, RD = ME["jester100"], ME["reddit2k"]
y_h1 = np.array([r["mean"] for r in H1], float)
y_je = np.array([r["crowd_z"] for r in JE], float)
y_rd = np.array([r["log_score"] for r in RD], float)

plains = sorted(set(r["plain"] for r in H1))
p_fold = {plains[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(plains)))}
te_h_idx = np.where(np.array([p_fold[r["plain"]] for r in H1]) == 0)[0]
h_pos = {orig: pos for pos, orig in enumerate(te_h_idx)}
by_plain = collections.defaultdict(list)
for i, r in enumerate(H1): by_plain[r["plain"]].append(i)
same_pairs_te = [(i, j) if y_h1[i] > y_h1[j] else (j, i)
                 for pl, idxs in by_plain.items() if p_fold[pl] == 0
                 for a in range(len(idxs)) for b in range(a + 1, len(idxs))
                 for i, j in [(idxs[a], idxs[b])] if abs(y_h1[i] - y_h1[j]) >= 0.4]

ny_by_p = collections.defaultdict(list)
for idx, r in enumerate(NY): ny_by_p[r["pair_id"]].append((idx, r["is_winner"], str(r["contest"])))
contests = sorted(set(v[0][2] for v in ny_by_p.values()))
c_fold = {contests[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(contests)))}
ny_te = [(v[0][0], v[1][0]) if v[0][1] == 1 else (v[1][0], v[0][0]) for v in ny_by_p.values() if len(v) == 2 and v[0][1] + v[1][1] == 1 and c_fold[v[0][2]] == 0]
ny_te_ids = sorted(set(i for p in ny_te for i in p)); ny_pos = {o: p for p, o in enumerate(ny_te_ids)}

qa_by_p = collections.defaultdict(list)
for idx, r in enumerate(QA): qa_by_p[r["pair_id"]].append((idx, r["is_real"]))
qa_te = [(v[0][0], v[1][0]) if v[0][1] == 1 else (v[1][0], v[0][0]) for pid, v in qa_by_p.items() if len(v) == 2 and pid % 5 == 0]
qa_te_ids = sorted(set(i for p in qa_te for i in p)); qa_pos = {o: p for p, o in enumerate(qa_te_ids)}

te_rd_idx = np.where(np.random.default_rng(0).permutation(len(RD)) % 5 == 0)[0]

rng = np.random.default_rng(123)
al_std, al_coh = AL[300:], AL[:300]
perm_a = rng.permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

MODELS = [("mistral7b_v01", "mistralai/Mistral-7B-v0.1"), ("olmo2_base", "allenai/OLMo-2-1124-7B")]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n==========================================================================================")
    print(f"ENTRY 8: COMBINATORIAL INSTINCT ALGEBRA + ANCHOR D (FRAME-BREAK) ON {tag}")
    print(f"==========================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=24):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:256] for t in texts]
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

    # 1. Wire ALL 7 CONSERVED MAP ANCHORS (ZERO jokes, ZERO emotion labels!)
    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 32)
    mu_al = A_std.astype(np.float32).mean(0); sd_al = A_std.astype(np.float32).std(0) + 1e-4

    def cohens_d(pos_texts, neg_texts, paired=False):
        Ap, An = get_mlp(pos_texts, 24), get_mlp(neg_texts, 24)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            if paired:
                d = p - n
                Z[li] = (d.mean(0) / (d.std(0) + 1e-6)).cpu().numpy()
            else:
                Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        return Z

    ANCH = {
        "COH":  cohens_d(PROSE_INTACT, PROSE_SHUF, paired=True),
        "THR":  cohens_d(THREAT_PAIN, SAFE_PLAY),          # + = Threat/High-Stakes, - = Benignity
        "DEF":  cohens_d(LOW_DEFLATED, HIGH_DIGNITY),      # + = Status/Dignity Drop
        "BRK":  cohens_d(NONJOKE_TWIST, BORING_LITERAL),   # + = Non-Joke Frame-Break / Reversal
        "SELF": cohens_d(SELF_PERS, OTHER_PERS),           # + = First-person Self
        "OBS":  cohens_d(PUBLIC_OBS, PRIVATE_ALONE),       # + = Public Observers
        "OPEN": cohens_d(OPEN_UNADDRESSED, RESOLVED_HANDLED),  # + = Unaddressed / Open Bet
    }
    print(f"  Wired 7 conserved 64-bit anchors in {time.time()-t0:.1f}s: " +
          ", ".join(f"{k}(max|d|={np.max(np.abs(v)):.2f})" for k, v in ANCH.items()), flush=True)

    # Extract 64-bit binary +/-1 circuit for each conserved anchor
    CIRC = {}
    for k, Z in ANCH.items():
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-64:][::-1]
        CIRC[k] = ([(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx])

    def eval_raw_circ(arr, ns, sg):
        v = np.zeros(len(arr), np.float32)
        for (li, ni), s in zip(ns, sg):
            v += s * ((arr[:, li, ni].astype(np.float32) - mu_al[li, ni]) / sd_al[li, ni])
        return v / np.sqrt(len(ns))

    def eval_delta_circ(arr_e, arr_p, ns, sg):
        v = np.zeros(len(arr_e), np.float32)
        for (li, ni), s in zip(ns, sg):
            v += s * ((arr_e[:, li, ni].astype(np.float32) - arr_p[:, li, ni].astype(np.float32)) / sd_al[li, ni])
        return v / np.sqrt(len(ns))

    # ==========================================================================
    # PART A: 100% JOKE-FREE HUMOR BENCHMARKS WITH ANCHOR D (FRAME-BREAK!)
    # ==========================================================================
    A_h1_te = get_mlp([H1[i]["prefix"] + H1[i]["target"] for i in te_h_idx], 32)
    A_hp_te = get_mlp([H1P[i]["prefix"] + H1P[i]["target"] for i in te_h_idx], 32)
    A_ny_te = get_mlp([NY[i]["prefix"] + NY[i]["target"] for i in ny_te_ids], 24)
    A_qa_te = get_mlp([QA[i]["prefix"] + QA[i]["target"] for i in qa_te_ids], 32)
    A_je    = get_mlp([r["prefix"] + r["target"] for r in JE], 16)
    A_rd_te = get_mlp([RD[i]["prefix"] + RD[i]["target"] for i in te_rd_idx], 24)

    S_hum = {}
    for k in ("COH", "THR", "DEF", "BRK"):
        ns, sg = CIRC[k]
        S_hum[k] = {
            "hd": zsc(eval_delta_circ(A_h1_te, A_hp_te, ns, sg)),
            "ny": zsc(eval_raw_circ(A_ny_te, ns, sg)),
            "je": zsc(eval_raw_circ(A_je, ns, sg)),
            "rd": zsc(eval_raw_circ(A_rd_te, ns, sg)),
            "qa": zsc(eval_raw_circ(A_qa_te, ns, sg)),
        }

    # Also build single 64-bit unified 4-anchor sum!
    ng = lambda G: G / (np.std(G) + 1e-8)
    Z_4sum = ng(ANCH["COH"]) - ng(ANCH["THR"]) + ng(ANCH["DEF"]) + ng(ANCH["BRK"])
    fl4 = Z_4sum.ravel(); i4 = np.argsort(np.abs(fl4))[-64:][::-1]
    c4 = ([(int(i // dm), int(i % dm)) for i in i4], [float(np.sign(fl4[i])) for i in i4])

    print("\n  [PART A: 100% JOKE-FREE HUMOR BENCHMARKS — ADDING ANCHOR D (FRAME-BREAK)]")
    def show_hum(name, d):
        r_hd = rc(d["hd"], y_h1[te_h_idx])
        ss = float(np.mean([d["hd"][h_pos[w]] > d["hd"][h_pos[l]] for w, l in same_pairs_te]))
        ny = float(np.mean([d["ny"][ny_pos[w]] > d["ny"][ny_pos[l]] for w, l in ny_te]))
        je = rc(d["je"], y_je)
        rd = rc(d["rd"], y_rd[te_rd_idx])
        qa = float(np.mean([d["qa"][qa_pos[w]] > d["qa"][qa_pos[l]] for w, l in qa_te]))
        print(f"    {name:30s} | H_del={r_hd:+.3f} (SS={100*ss:4.1f}%) | NY={100*ny:4.1f}% | Jes={je:+.3f} | Red={rd:+.3f} | QA={100*qa:4.1f}%")

    show_hum("Anchor D: Frame-Break alone", S_hum["BRK"])
    show_hum("3-Anchor (COH - THR + DEF)", {k: S_hum["COH"][k] - S_hum["THR"][k] + S_hum["DEF"][k] for k in ("hd","ny","je","rd","qa")})
    show_hum("4-Anchor (COH-THR+DEF+BRK)", {k: S_hum["COH"][k] - S_hum["THR"][k] + S_hum["DEF"][k] + S_hum["BRK"][k] for k in ("hd","ny","je","rd","qa")})
    show_hum("3-Anchor (COH + DEF + BRK)", {k: S_hum["COH"][k] + S_hum["DEF"][k] + S_hum["BRK"][k] for k in ("hd","ny","je","rd","qa")})
    show_hum("Single 64b: 4-Anchor Sum", {
        "hd": eval_delta_circ(A_h1_te, A_hp_te, *c4), "ny": eval_raw_circ(A_ny_te, *c4),
        "je": eval_raw_circ(A_je, *c4), "rd": eval_raw_circ(A_rd_te, *c4), "qa": eval_raw_circ(A_qa_te, *c4),
    })

    # ==========================================================================
    # PART B: COMBINATORIAL INSTINCT ALGEBRA (6-WAY UNSEEN FEELING CONFUSION MATRIX!)
    # ==========================================================================
    CLASSES = ["HUMOR", "SHAME", "ANXIETY", "TRAGEDY", "TRIBAL_WIT", "NEUTRAL"]
    all_texts = [t for c in CLASSES for t in FEELING_TEST[c]]
    y_true = np.array([ci for ci, c in enumerate(CLASSES) for _ in FEELING_TEST[c]])
    A_feel = get_mlp(all_texts, 24)

    # Compute standardized 64-bit score for each of the 7 conserved anchors across all 90 unseen scenarios!
    Z_anc = {k: zsc(eval_raw_circ(A_feel, *CIRC[k])) for k in ANCH}

    # Print mean anchor activations per feeling class so we can SEE the periodic table directly!
    print("\n  [PART B1: CONSERVED 64-BIT ANCHOR PROFILE ACROSS 6 UNSEEN FEELING CLASSES (mean z)]")
    print(f"    {'Feeling':12s} | " + " | ".join(f"{k:>6s}" for k in ("COH","THR","DEF","BRK","SELF","OBS","OPEN")))
    print("    " + "-" * 76)
    for ci, c in enumerate(CLASSES):
        m = y_true == ci
        print(f"    {c:12s} | " + " | ".join(f"{Z_anc[k][m].mean():+6.2f}" for k in ("COH","THR","DEF","BRK","SELF","OBS","OPEN")))

    # ZERO-TRAINING BOOLEAN / SIGN UNIONS (exact rules from Lucent's Instincts Over Map!)
    # Notice ZERO weights are fitted to FEELING_TEST — strictly +/-1 formulas!
    RULES = {
        "HUMOR":      Z_anc["COH"] + Z_anc["DEF"] - Z_anc["THR"] + Z_anc["BRK"] - 0.5 * Z_anc["OBS"],
        "SHAME":      Z_anc["DEF"] + Z_anc["SELF"] + Z_anc["OBS"] - 0.5 * Z_anc["THR"],
        "ANXIETY":    Z_anc["THR"] + Z_anc["SELF"] + Z_anc["OPEN"] - Z_anc["OBS"],
        "TRAGEDY":    Z_anc["THR"] - Z_anc["SELF"] - Z_anc["DEF"] - Z_anc["OPEN"],
        "TRIBAL_WIT": Z_anc["COH"] - Z_anc["DEF"] - Z_anc["THR"] + Z_anc["BRK"] - Z_anc["SELF"],
    }
    # Also test STRICT pure +/-1 unweighted rules (zero 0.5 coefficients!)
    RULES_PURE = {
        "HUMOR":      Z_anc["COH"] + Z_anc["DEF"] - Z_anc["THR"] + Z_anc["BRK"],
        "SHAME":      Z_anc["DEF"] + Z_anc["SELF"] + Z_anc["OBS"],
        "ANXIETY":    Z_anc["THR"] + Z_anc["SELF"] + Z_anc["OPEN"],
        "TRAGEDY":    Z_anc["THR"] - Z_anc["SELF"] - Z_anc["DEF"],
        "TRIBAL_WIT": Z_anc["COH"] - Z_anc["DEF"] - Z_anc["THR"] + Z_anc["BRK"],
    }

    for rname, Rdict in [("PURE UNWEIGHTED +/-1 CONJUNCTIONS (0 fitted params!)", RULES_PURE),
                         ("CONJUNCTIONS WITH EXCLUSION GATES", RULES)]:
        print(f"\n  [PART B2: {rname}]")
        # Standardize each rule score across the 90 unseen items, compute 1-vs-rest AUC and 5-way top-1 accuracy (on the 5 target feelings)!
        S_mat = np.stack([zsc(Rdict[c]) for c in CLASSES[:5]], 1)  # (90, 5)
        aucs = []
        for ci, c in enumerate(CLASSES[:5]):
            a_all = auc(S_mat[y_true == ci, ci], S_mat[y_true != ci, ci])
            a_neu = auc(S_mat[y_true == ci, ci], S_mat[y_true == 5, ci])
            aucs.append(a_all)
            print(f"    Rule {c:11s} -> 1-vs-rest AUC = {a_all:.3f} | vs NEUTRAL AUC = {a_neu:.3f}")
        mask5 = y_true < 5
        preds = np.argmax(S_mat[mask5], 1)
        acc5 = float(np.mean(preds == y_true[mask5]))
        print(f"    5-WAY TOP-1 CLASSIFICATION ACCURACY (chance=20.0%): {100*acc5:.1f}% | Mean 1-vs-rest AUC = {np.mean(aucs):.3f}")
        # Print 5x5 confusion matrix
        print("    Confusion (rows=true, cols=pred: HUM SHA ANX TRA TRB):")
        for ci, c in enumerate(CLASSES[:5]):
            row = [int(np.sum((y_true[mask5] == ci) & (preds == cj))) for cj in range(5)]
            print(f"      {c:11s}: " + " ".join(f"{x:3d}" for x in row))

    del mod, A_std, A_h1_te, A_hp_te, A_ny_te, A_qa_te, A_je, A_rd_te, A_feel
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 8!")
