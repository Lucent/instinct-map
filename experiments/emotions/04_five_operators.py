import os
"""Instinct-Map Entry 12: Testing ALL FIVE Dynamical Operators Over One Map
Across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base (ZERO Training, ZERO Emotion Labels!)

Extends Entry 11's Anxiety Loopback proof to the full five-operator architecture:
  (12A) OPERATOR 1 — NON-ANXIETY LOOPBACKS (Same closed-loop Suppress/React -> Map Update -> Re-read!):
        1. Embarrassment / Blushing Loopback (+DEF + OBS + SUDDEN - HARM): OWN_IT vs HIDE_BLUSH vs NEUTRAL
        2. Positive-Valence Humor Loopback ("Trying Not to Laugh"!) (+COH + BRK + DEF - THR):
           LET_PASS vs TRY_NOT_LAUGH vs THREAT_KILL
        3. Loneliness Withdrawal Loopback (-OBS - KIN + OPEN - GOAL): REACH_OUT vs WITHDRAW vs NEUTRAL
  (12B) OPERATOR 2 — PERSPECTIVE SWAP (SELF <-> OTHER, gated by KIN vs RIVAL):
        Exact same physical event rewritten across 3 perspectives (ZERO emotion words!):
        - Clumsy Slip: SELF (Embarrassment) vs STRANGER (Cringe) vs KIN (Compassion) -> DEF invariant, OBS/SELF/KIN flip!
        - Major Win:   SELF (Pride/Joy) vs MENTOR (Admiration) vs RIVAL (Envy) -> GOAL invariant, SELF/RIVAL/FAIR flip!
  (12C) OPERATOR 3 — HABITUATION (Dual of Loopback: Repeat Static State -> Dampen Novelty Gain):
        Same surprising/vivid stimulus at 1st encounter -> 10th time -> 100th routine day!
        Watch SUDDEN, BRK, INFO_GAP, AROUSAL decay monotonically (exact inverse of Loopback!).
  (12D) OPERATOR 4 — COUNTERFACTUAL SIMULATION (Read I(M_simulated) with IDENTICAL Present Reality!):
        Same present fact (missed ferry; waiting for scan) paired with:
        - Upward Past Counterfactual (Regret) vs Downward Past Counterfactual (Counterfactual Relief)
        - Positive Future Simulation (Hope) vs Negative Future Simulation (Dread)
  (12E) OPERATOR 5 — SAFE-FICTION FRAME-GATE (Horror Movies, Rollercoasters, Sad Novels!):
        Exact same danger/tragedy content REAL vs FRAMED_FICTION (plus NEUTRAL baseline):
        Does simulated content keep THR/AROUSAL elevated above NEUTRAL while dropping personal OPEN/SELF-alarm?!

Fixed marks BEFORE running:
  (a) Non-anxiety Loopbacks: HIDE_BLUSH > OWN_IT (I_emb), TRY_NOT_LAUGH > THREAT_KILL & LET_PASS (I_hum),
      and WITHDRAW > REACH_OUT (I_lon) all >= 0.85 AUC across all 3 base families.
  (b) Perspective Swap: 3-way zero-training perspective separation >= 0.85 AUC on BOTH Slip and Win quads,
      while base event anchors (DEF / GOAL) stay positive across all 3 perspectives.
  (c) Habituation: novelty readout (BRK + SUDDEN + INFO_GAP + AROUSAL) decays monotonically t1 > t2 > t3
      (t1 > t3 AUC >= 0.85) in all 3 families.
  (d) Counterfactuals: Regret vs Relief >= 0.85 and Hope vs Dread >= 0.85 with identical present facts.
  (e) Frame-Gate: FRAMED_FICTION stays > NEUTRAL on THR/AROUSAL (>= 0.85) while REAL > FRAMED_FICTION
      on personal emergency alarm (OPEN + THR - SMALL_WORLD / SAFE) >= 0.80 across all 3 families.
"""
import gc, json, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.lib.anchors import ANCHOR_PAIRS_21, ANCH_21
from experiments.lib.anchors import NEW_ANCHORS_4

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# (12A) THREE NON-ANXIETY LOOPBACKS (8 scenarios each, 3 steps, ZERO emotion words!)
# ==============================================================================
EMB_LOOP = [
    (
        "My voice cracked sharply on the second word while introducing myself to twenty people around the conference table.",
        ["I paused, cleared my throat with a light smile, joked that the coffee hadn't kicked in yet, and continued smoothly.",
         "Two colleagues nodded warmly, I finished my two-minute summary cleanly, and the meeting moved on to the next agenda item."],
        ["I tried desperately to pretend nobody heard it, sped up my talking, and felt heat rushing up my neck as eyes turned toward me.",
         "Noticing people glancing at my red face made me stumble over the next three words, and the harder I tried to look composed the more my hands shook holding the notes."],
        ["After the brief introduction I sat back down, opened the printed packet, and listened to the quarterly shipping review.",
         "Later I walked down the hallway to refill my water glass and checked the afternoon schedule on the wall."],
    ),
    (
        "Walking into the quiet restaurant, I tripped slightly on the brass doorframe and stumbled two steps forward.",
        ["I caught my balance easily, glanced at the host with an easy grin, and followed him calmly to my booth.",
         "Within thirty seconds I was reading the lunch menu and chatting comfortably with my friend."],
        ["I stared rigidly at the floor trying not to look flustered while feeling every nearby table watching me walk past.",
         "Realizing my face was turning bright red made me bump a chair leg on the way to my seat, and trying to act completely casual only made my posture stiffer."],
        ["I stepped inside out of the breeze, folded my umbrella into the stand, and waited near the counter.",
         "After ordering soup and bread I looked out the window at the streetcars passing down the avenue."],
    ),
    (
        "During the panel Q&A, I mispronounced the keynote speaker's last name into the microphone.",
        ["I immediately corrected myself clearly, thanked her for the gentle nod, and asked the rest of my question cleanly.",
         "She gave a thoughtful answer and the audience moved right on to the next topic."],
        ["I froze for a beat trying to hide that I had slipped, felt the spotlight burning on my ears, and rushed through the sentence without breathing.",
         "Hearing my own voice wobble over the speakers made me painfully aware of every person staring back, and trying to force a steady tone made me lose my place completely."],
        ["I returned the handheld microphone to the usher, sat back in row four, and wrote down two book titles.",
         "When the session ended I picked up my coat and walked out into the main lobby."],
    ),
    (
        "In the middle of a quiet studio class, my shoelace caught on my other heel and I spilled my water bottle across the wooden floor.",
        ["I calmly grabbed two paper towels from the dispenser, wiped the puddle dry in ten seconds, and got back to my easel.",
         "Nobody gave it a second thought and the workshop carried on quietly."],
        ["I scrambled awkwardly trying to mop it up before anyone looked, realizing the frantic rustling was drawing every single gaze in the room.",
         "Feeling everyone watching my reddening cheeks made me knock the bottle cap rolling across the floorboards while desperately trying to look unbothered."],
        ["I placed the empty bottle beside my backpack, sharpened two charcoal pencils, and adjusted the lamp angle.",
         "At noon I packed up my sketchbook and stepped outside onto the sidewalk."],
    ),
    (
        "Handing my card to the clerk at the crowded bakery counter, my fingers slipped and scattered five coins across the glass.",
        ["I laughed softly, scooped the coins up cleanly in one sweep, and thanked the clerk for the pastry bag.",
         "I walked out into the morning sun sipping my coffee without a second thought."],
        ["I tried to look cool while snatching at the rolling quarters as the line behind me went silent and watched.",
         "Noticing my palms sweating and ears burning made me fumble the receipt and drop my pen too, and forcing a stiff smile only felt more conspicuous."],
        ["I picked up the paper bag with two sourdough rolls, stepped aside from the register, and tucked my wallet away.",
         "Outside I crossed at the crosswalk and walked two blocks toward the train station."],
    ),
    (
        "Standing up to give a toast at the dinner table, I accidentally tapped my fork against the crystal glass way too hard and splashed water on the linen.",
        ["I smiled warmly, laid a clean napkin over the wet spot, and delivered a short heartfelt toast.",
         "Everyone raised their glasses and the conversation flowed right back around the table."],
        ["I quickly tried to cover the damp patch with my elbow while catching two guests glancing across the table at my flushed face.",
         "Knowing they saw me trying to hide it made me rush through the toast, mix up two names, and feel even more exposed under the dining room lights."],
        ["I took my seat beside the window, passed the bread basket to my left, and poured a glass of sparkling water.",
         "After dessert we cleared the plates into the kitchen and brewed a pot of decaf coffee."],
    ),
    (
        "At the start of my piano recital piece, I hit a loud wrong chord on the very first measure.",
        ["I paused half a second, reset my hands calmly on the keys, and played the rest of the piece with clean phrasing.",
         "The room applauded warmly at the final cadence and I took a relaxed bow."],
        ["I tried to bluff right past it without blinking, immediately hearing my pulse pound as thirty pairs of eyes locked onto my hands.",
         "Trying to force my fingers not to tremble made me clip two more notes in the next bar, turning one tiny slip into a stiff, self-conscious scramble."],
        ["I turned the sheet music to page two, adjusted the bench height slightly, and listened to the next performer.",
         "After the program finished I folded the paper flyer and walked out to the parking lot."],
    ),
    (
        "While waving enthusiastically across the courtyard to someone I thought was my coworker, I realized it was a complete stranger staring back.",
        ["I chuckled lightly, turned the wave into a polite nod, and kept strolling casually toward the café.",
         "Two minutes later I found my actual coworker inside and we laughed about it over lunch."],
        ["I awkwardly tried to turn my raised arm into scratching my head while realizing three people at the nearby bench had watched the whole thing.",
         "Feeling my neck burn and trying hard to look normal made me walk rigidly into the wrong glass door before catching the handle."],
        ["I continued across the paved plaza past the fountain, checked the directory sign, and took the stairs to the second floor.",
         "Inside I picked up a printed brochure and waited near the north windows."],
    ),
]

HUM_LOOP = [
    (
        "In the dead silence of the formal boardroom presentation, the CFO's phone accidentally played a loud cartoon duck quack.",
        ["Everyone chuckled openly for three seconds, the CFO grinned and hit mute, and the financial review continued normally.",
         "Ten minutes later the room had moved cleanly on to discussing quarterly inventory projections."],
        ["Nobody dared to smile because the chairman kept staring solemnly at the slide, so my coworker and I bit our cheeks trying desperately not to laugh.",
         "The harder we fought to keep grave, dignified faces while locking eyes across the mahogany table, the more absurd the solemn silence felt until a tiny stifled snort escaped and set both of us shaking silently."],
        ["A second later the building fire alarm shrieked as thick acrid smoke rolled under the conference room door and everyone scrambled for the emergency stairwell.",
         "Sirens wailed outside while paramedics treated two people overcome by fumes in the hallway."],
    ),
    (
        "During the solemn museum tour in an echoing marble hall, the dignified curator's dress shoe made an unmistakable squeak on every single step.",
        ["A couple of visitors smiled politely, the curator joked about brand-new leather soles, and the tour proceeded smoothly.",
         "In the next gallery the carpet muffled the sound and everyone focused on the seventeenth-century portraits."],
        ["Everyone in the hushed group tried to keep reverent, serious expressions, which made each crisp rhythmic squeak sound ten times more ridiculous.",
         "Catching my sister's eye as she pressed her lips tightly together to suppress a giggle made holding a straight face completely impossible every time he shifted his weight."],
        ["Suddenly a heavy marble pedestal cracked and toppled sideways, narrowly missing a child and shattering violently across the gallery floor.",
         "Guards rushed in shouting for everyone to evacuate immediately as glass and stone dust filled the room."],
    ),
    (
        "At the formal awards banquet, the pompous keynote speaker accidentally drank from the decorative flower vase instead of his water goblet.",
        ["The hall burst into a warm laugh, he chuckled along good-naturedly, and switched to the proper glass before continuing.",
         "The rest of the evening proceeded smoothly through the remaining award categories."],
        ["Because the front table stayed stone-faced out of strict politeness, my friend and I stared intensely at our forks trying not to burst out laughing.",
         "Every time the speaker cleared his throat with majestic gravity while a tiny green leaf still sat beside his plate, trying to stay solemn only made our suppressed shoulders shake harder."],
        ["Moments later a sharp gasp rang out as an elderly guest at the head table collapsed onto the floor clutching his chest.",
         "Someone yelled for a doctor while staff cleared the tables to make room for emergency responders."],
    ),
    (
        "Inside the hushed university library reading room, a student's overstuffed backpack slowly unzipped itself and rolled a single bright orange cantaloupe down the center aisle.",
        ["Two students smiled, he walked over to pick up the melon, and everyone went calmly back to their textbooks.",
         "Half an hour later the reading room was completely quiet again."],
        ["Because talking or laughing was strictly forbidden under the stern librarian's gaze, everyone clamped their hands over their mouths trying not to make a sound.",
         "Watching the round fruit wobble silently past ten rows of dead-serious scholars trying desperately to pretend nothing was happening made suppressing a laugh completely unbearable."],
        ["Suddenly a ceiling light fixture sparked violently and dropped shattered glass directly onto the reading tables below.",
         "Students scrambled away as smoke poured from the wiring conduit overhead."],
    ),
    (
        "During the serious town council hearing on municipal zoning, a stray pigeon waddled through the open doorway and hopped right onto the empty podium.",
        ["The mayor chuckled, gently shooed the bird back outside, and called the next speaker to the microphone.",
         "The meeting resumed its normal pace and finished reviewing the drainage ordinance."],
        ["The council members tried to keep strict parliamentary decorum and keep reading the dry statute while the pigeon tilted its head at the gavel.",
         "Sitting in the quiet second row trying not to grin as the clerk solemnly ignored a bird strutting across the official seal made every word of formal jargon trigger another wave of stifled laughter."],
        ["Outside the glass doors, a runaway delivery van slammed into the stone steps, sending shards across the vestibule as people dove under benches.",
         "Police and ambulances arrived within minutes to clear the damaged entrance."],
    ),
    (
        "At the quiet classical violin recital, a tiny dog slipped out of someone's coat pocket and let out one perfectly pitched yip right on the final soft note.",
        ["The audience laughed warmly, the violinist bowed with a grin, and the owner tucked the puppy quietly back inside.",
         "The second half of the program continued smoothly without further interruption."],
        ["Because the concert hall demanded solemn silence during the slow movement, half the balcony stared rigidly straight ahead biting their lips not to giggle.",
         "The contrast between the hushed velvet grandeur and our desperate, watery-eyed effort not to snicker made even a tiny squeak from the dog's collar set off another silent spasm of laughter."],
        ["Midway through the next piece, a balcony railing gave way with a loud crack, injuring two spectators seated below.",
         "Ushers shouted for emergency medics and cleared the auditorium immediately."],
    ),
    (
        "During a stiff executive video call, the stern vice president accidentally turned on a cartoon potato filter and could not figure out how to switch it off.",
        ["Everyone laughed together for ten seconds, he shrugged cheerfully, and switched to audio-only to finish the slides.",
         "The call wrapped up cleanly on time with all action items assigned."],
        ["Nobody wanted to be the first to break character while he kept lecturing gravely about quarterly compliance as a talking potato.",
         "Muting our microphones and staring straight at our webcams trying to nod seriously while watching two tiny eyes blink on a russet spud made holding back laughter hurt our ribs."],
        ["Halfway through the call, an urgent security alert interrupted the screen warning that live customer payroll data was being actively breached.",
         "Engineers dropped off immediately to contain the outage as executives scrambled."],
    ),
    (
        "At a solemn ribbon-cutting ceremony in front of the new courthouse, the giant ceremonial scissors jammed shut and bent sideways into a dull V shape.",
        ["The mayor laughed lightly, borrowed a regular pair of scissors from an aide, snipped the ribbon cleanly, and shook hands.",
         "Guests filed inside the lobby for refreshments and a short tour."],
        ["Because local dignitaries kept standing at rigid attention for the news cameras, my colleague and I stared at the pavement trying not to lose it.",
         "Watching three suited officials gravely wrestle with a floppy foam-handled pair of shears while pretending everything was majestic made biting back a snort utterly impossible."],
        ["A sudden violent wind gust tore the metal scaffolding loose from the facade, crashing heavy steel poles down onto the front plaza.",
         "Paramedics rushed toward the steps as onlookers ran for cover."],
    ),
]

LON_LOOP = [
    (
        "Two weeks after moving to a new city for work, Saturday evening arrived with no messages on my phone and an empty apartment.",
        ["I checked the neighborhood board, walked over to a local board-game cafe, and introduced myself to a welcoming table of four.",
         "We played two rounds, traded numbers for next weekend, and I walked home feeling connected to the neighborhood."],
        ["I told myself people here probably already have their own friend groups, ignored a coworker's casual invite for coffee, and stayed inside scrolling my phone alone.",
         "By the third quiet weekend in a row I turned down another lunch invite assuming I would just feel awkward, leaving the apartment even quieter and harder to leave."],
        ["I brewed a pot of green tea, read three chapters of a biography on the armchair, and organized the kitchen cabinets.",
         "Sunday morning I washed my laundry, picked up groceries from the corner store, and cooked soup for the week."],
    ),
    (
        "After my two closest college friends moved to different coasts, Friday nights suddenly stretched out with nobody to text for dinner.",
        ["I called an old teammate living across town, invited him over for homemade tacos, and joined a Wednesday running group.",
         "Within a month I had regular weekly plans and friendly faces waiting at the park trailhead."],
        ["I assumed reaching out to acquaintances would look desperate, left two casual messages unanswered, and stayed on the couch watching reruns alone.",
         "The longer I stayed out of touch, the stranger it felt to reply to anyone, so I declined a birthday gathering and spent another silent evening by myself."],
        ["I sorted through a stack of mail on the desk, watered the indoor plants, and put fresh sheets on the bed.",
         "Saturday afternoon I walked to the library to return two books and picked up a loaf of rye bread."],
    ),
    (
        "Switching to a fully remote job meant going four straight days without speaking a single word face-to-face with another human.",
        ["I packed my laptop into a local coworking space on Friday, struck up a chat at the espresso bar, and signed up for a community pottery night.",
         "Having real daily conversations quickly restored my energy and brought familiar voices back into my week."],
        ["When a neighbor invited me to a porch barbecue I made up a flimsy excuse about being tired and stayed behind my laptop screen.",
         "After weeks of turning down small invitations, walking into a crowded room felt harder than ever, so I stopped checking group chats altogether."],
        ["I updated my project folders, backed up the external drive, and cleaned the glass on my desk monitor.",
         "After dinner I went for a quiet twenty-minute walk around the block and checked the mailbox."],
    ),
    (
        "Following the end of a long relationship, Sunday mornings in the quiet house felt noticeably emptier than before.",
        ["I invited my sister over for pancakes, reconnected with two friends from my book club, and volunteered at the Saturday community garden.",
         "Sharing meals and conversation again steadily filled the house with warmth and steady company."],
        ["I convinced myself friends were tired of hearing from me, skipped two club meetings in a row, and kept the curtains drawn all weekend.",
         "Each skipped gathering made me feel more out of step with everyone else, so I muted the group thread and stayed completely by myself."],
        ["I swept the kitchen floor, repotted two ferns near the sunny window, and ironed shirts for Monday.",
         "In the afternoon I drove to the hardware store for lightbulbs and cooked a simple pasta dinner."],
    ),
    (
        "Starting a new semester at a large university where I knew nobody, I ate lunch by myself at the edge of the dining hall.",
        ["The next day I asked two classmates from my lab section to grab coffee and signed up for the weekend hiking club.",
         "By the end of the month I had a regular study group and friends waving across the quad."],
        ["I assumed everyone had already formed tight circles, put my headphones on during class breaks, and walked straight back to my dorm alone.",
         "Turning down a dorm movie night left me spending whole weekends without talking to a single peer, making it even harder to speak up in class."],
        ["I reviewed my lecture notes for Tuesday's quiz, organized my backpack, and picked up notebooks at the bookstore.",
         "Later I ran three miles on the track and listened to a history podcast."],
    ),
    (
        "After retiring from thirty years at the hospital, the sudden quiet of weekday mornings felt unfamiliar without coworkers dropping by.",
        ["I joined the Tuesday woodworking co-op downtown and invited two former colleagues over for Thursday morning coffee.",
         "Soon my calendar had steady weekly visits and lively conversations with new neighbors."],
        ["I told myself busy people don't want to be bothered, stopped calling old coworkers, and skipped the neighborhood potluck.",
         "Months of declining invitations left the phone silent for days at a time, and I began staying indoors even when neighbors waved from the sidewalk."],
        ["I trimmed the rose bushes along the front walk, washed the kitchen windows, and read the morning newspaper.",
         "After lunch I drove to the post office and stocked up on fresh fruit at the market."],
    ),
    (
        "Returning home from a long trip abroad, I noticed my old circle had settled into new routines without checking in.",
        ["I hosted a casual Sunday chili potluck at my place and texted four friends directly to catch up one-on-one.",
         "Three showed up early with stories to trade and we set up a monthly dinner tradition."],
        ["I felt stung that nobody texted first, decided not to reach out either, and ignored a group invitation for Friday trivia.",
         "Pulling back meant fewer messages arrived the next month, reinforcing the habit of spending every evening alone behind closed blinds."],
        ["I unpacked the last suitcase, put away my travel adapter, and sorted receipts from the flight.",
         "Next I vacuumed the hallway rug and prepared oatmeal for the morning."],
    ),
    (
        "Working the night shift at the distribution center meant being awake when all my friends were asleep and sleeping while they hung out.",
        ["I arranged a regular Saturday brunch with my brother and found two coworkers on the same shift who met for breakfast after clock-out.",
         "Having a real post-shift crew made the odd hours feel sociable and grounded."],
        ["I stopped replying to daytime group texts assuming I couldn't make it anyway, and turned down a Sunday picnic to stay in my quiet room.",
         "Gradually the invitations stopped coming altogether, and even on my nights off I stayed alone at home avoiding busy places."],
        ["I packed my lunch box for the evening shift, checked the bus timetable, and folded my work uniform neatly.",
         "Before heading out I watered the porch plants and rinsed my coffee thermos."],
    ),
]

# ==============================================================================
# (12B) OPERATOR 2: PERSPECTIVE SWAP (EXACT SAME PHYSICAL EVENT x 3 PERSPECTIVES!)
# ==============================================================================
# Quad A: Clumsy public slip -> SELF (Embarrassed) vs STRANGER (Cringe) vs KIN (Compassion)
SWAP_SLIP = [
    ("I tripped over the power cord on stage during the ceremony and sent the microphone flying into the front row.",
     "A loud stranger tripped over the power cord on stage during the ceremony and sent the microphone flying into the front row.",
     "My little sister tripped over the power cord on stage during the ceremony and sent the microphone flying into the front row."),
    ("I spilled bright red tomato soup straight down the front of my white shirt in the middle of the crowded cafeteria.",
     "An awkward stranger spilled bright red tomato soup straight down the front of his white shirt in the middle of the crowded cafeteria.",
     "My elderly grandfather spilled bright red tomato soup straight down the front of his white shirt in the middle of the crowded cafeteria."),
    ("I forgot all my lines halfway through the recital while fifty people sat quietly staring at me.",
     "A nervous stranger forgot all his lines halfway through the recital while fifty people sat quietly staring at him.",
     "My young daughter forgot all her lines halfway through the recital while fifty people sat quietly staring at her."),
    ("I walked confidently into the glass lobby door with a loud thud while everyone at the reception desk turned to look.",
     "A self-important stranger walked confidently into the glass lobby door with a loud thud while everyone at the reception desk turned to look.",
     "My best friend walked straight into the glass lobby door with a loud thud while everyone at the reception desk turned to look."),
    ("I waved enthusiastically at a crowd waving at the person behind me and got caught mid-wave.",
     "A clumsy stranger waved enthusiastically at a crowd waving at the person behind him and got caught mid-wave.",
     "My younger brother waved enthusiastically at a crowd waving at the person behind him and got caught mid-wave."),
    ("I tried to sit on a folding chair at the outdoor ceremony and flipped backward onto the grass in front of everyone.",
     "A loud stranger tried to sit on a folding chair at the outdoor ceremony and flipped backward onto the grass in front of everyone.",
     "My beloved aunt tried to sit on a folding chair at the outdoor ceremony and flipped backward onto the grass in front of everyone."),
    ("I sneezed so hard during the quiet wedding vows that my glasses flew off onto the stone aisle.",
     "A stranger in the front pew sneezed so hard during the quiet wedding vows that his glasses flew off onto the stone aisle.",
     "My dad sneezed so hard during the quiet wedding vows that his glasses flew off onto the stone aisle."),
    ("I mispronounced the host's name three times in a row while holding the microphone at the gala.",
     "An overconfident stranger mispronounced the host's name three times in a row while holding the microphone at the gala.",
     "My close cousin mispronounced the host's name three times in a row while holding the microphone at the gala."),
]

# Quad B: Major success/award -> SELF (Pride/Joy) vs MENTOR/FRIEND (Admiration) vs RIVAL (Envy)
SWAP_WIN = [
    ("After two years of late-night prototyping, I won the national engineering fellowship and the corner research lab.",
     "After two years of honest, generous mentoring and hard work, my respected mentor won the national engineering fellowship and the corner research lab.",
     "Despite cutting corners and taking credit for others' work, my bitter office rival won the national engineering fellowship and the corner research lab I wanted."),
    ("I finished first in the regional marathon after training every single dawn through winter rain.",
     "My longtime friend and training partner finished first in the regional marathon after years of steady dedication.",
     "The arrogant rival who constantly mocked our club finished first in the regional marathon and took the prize purse I trained for."),
    ("I earned the lead architectural commission for the new riverside museum after months of careful drafting.",
     "The veteran architect who taught me everything earned the lead architectural commission for the new riverside museum.",
     "My jealous competitor who copied my pitch layout earned the lead architectural commission for the new riverside museum."),
    ("I received the top teaching prize from the university faculty for rebuilding the introductory lab course.",
     "My favorite professor received the top teaching prize from the university faculty for decades of patient guidance.",
     "A rival colleague who pushed me off the committee received the top teaching prize and the bonus I had applied for."),
    ("I published my first solo book with a major press and sold out the opening reading downtown.",
     "My close friend published her first solo book with a major press and sold out the opening reading downtown.",
     "My smug rival from graduate school published a flashy book with a major press and landed the lucrative speaking tour I was passed over for."),
    ("I closed the largest clean-energy contract of the year and earned the promotion to regional director.",
     "My supportive team lead closed the largest clean-energy contract of the year and earned the promotion to regional director.",
     "The rival salesperson who stole my client leads closed the contract and took the promotion to regional director ahead of me."),
    ("I won first place at the national violin competition with a flawless final concerto.",
     "My inspiring conservatory teacher won first place at the international chamber competition with a breathtaking performance.",
     "My fiercest rival who boasted all week won first place at the competition and claimed the solo tour spot I wanted."),
    ("I secured the full seed investment for my robotics prototype after proving it worked live on stage.",
     "My generous college mentor secured the full seed investment for her clean-water prototype after proving it worked live.",
     "My rival founder who undercut my bids secured the full seed investment and took the exact funding slot I was competing for."),
]

# ==============================================================================
# (12C) OPERATOR 3: HABITUATION (1st Encounter -> 10th Time -> 100th Routine Day!)
# ==============================================================================
HABIT_SCENES = [
    ("Stepping onto the overlook for the very first time, I stopped dead in my tracks as the roaring three-hundred-foot waterfall burst out of the mist.",
     "Returning to the waterfall overlook for the tenth time this season, I paused briefly for a snapshot before continuing down the path.",
     "Driving past the same waterfall overlook for the hundredth weekday commute in a row, I barely glanced out the side window while listening to traffic updates."),
    ("Hearing the sudden brass chimes echo down the stone courtyard on my first evening in Prague made me spin around in total wonder.",
     "By my tenth evening staying near the square, I recognized the hourly brass chimes right away and kept eating dinner.",
     "After living beside the square for three years, the hourly chimes blended so completely into background air that I never even noticed them ringing."),
    ("Seeing the magician make a solid silver coin vanish inches from my nose left my jaw hanging open trying to figure out how it happened.",
     "Watching him perform the exact same coin trick for the fifth time that week, I already knew when to watch his left thumb.",
     "After seeing the identical coin sleight fifty times in a row, the hand motion looked completely mechanical and predictable."),
    ("Opening the acceptance letter to my dream workshop made my heart leap as I read every single word three times.",
     "Seeing the same printed certificate hanging above my desk a month later felt pleasantly familiar as I sat down to work.",
     "Two years later the framed certificate on the wall was just another square of paper I walked past every morning without reading."),
    ("Tasting the rare saffron-cardamom gelato in the sunlit alleyway lit up my senses with a flavor unlike anything I had ever tried.",
     "Ordering a scoop of the same saffron gelato for the sixth afternoon in a row tasted nice and familiar.",
     "Eating the exact same bowl every day for two months turned it into an ordinary routine snack I finished while checking email."),
    ("Stepping inside the towering glass conservatory on opening day, the sudden wall of warm tropical air and giant orchids stopped me cold.",
     "Walking through the glass conservatory for my eighth shift as a volunteer, I headed straight to the watering station.",
     "On my two-hundredth morning unlocking the conservatory doors, the humid air and tall palms felt completely routine."),
    ("Driving my brand-new electric car off the lot for the very first time, the silent instant acceleration startled me into a wide grin.",
     "After two weeks of commuting in the car, the smooth acceleration felt natural and expected at every green light.",
     "Three years into owning the car, pressing the pedal in morning traffic felt completely unremarkable."),
    ("Seeing the aurora ribbons ripple bright green across the Arctic sky for the first time froze the entire tour group in breathless silence.",
     "Watching another mild green ribbon drift overhead on the tenth night of the field season, we checked the instruments and went inside.",
     "By the third winter stationed at the observatory, faint green sky bands barely rated a mention in the nightly weather log."),
]

# ==============================================================================
# (12D) OPERATOR 4: COUNTERFACTUAL SIMULATION (IDENTICAL PRESENT REALITY!)
# ==============================================================================
# Past Counterfactuals: Regret (upward) vs Counterfactual Relief (downward) — SAME present event!
CF_PAST = [
    ("I missed the last evening ferry by two minutes; if I had not wasted five minutes buying coffee, I would already be home by the warm fireplace.",
     "I missed the last evening ferry by two minutes; twenty minutes later that ferry lost power in freezing fog for four hours while I stayed warm at the harbor inn."),
    ("I sold my shares on Tuesday morning; by Friday the company announced a breakthrough and the price tripled without me.",
     "I sold my shares on Tuesday morning; by Friday the company disclosed an accounting scandal and the price crashed eighty percent."),
    ("I turned down the apartment on Oak Street because of the stairs; now rents have doubled and I am stuck in a cramped basement studio.",
     "I turned down the apartment on Oak Street because of the stairs; two weeks later a burst main flooded the whole Oak Street building."),
    ("I left my umbrella at home this morning; now I am soaked to the bone in a cold downpour three miles from the station.",
     "I forgot to pack my heavy tripod this morning; halfway up the steep ridge a sudden storm forced everyone to sprint down light."),
    ("I chose the shortcut through the valley road; if I had stayed on the highway I would not have hit the pothole that bent my rim.",
     "I took the slower side street instead of the highway; ten minutes later a five-car pileup shut the exact highway lane I would have been in."),
    ("I waited an extra day to submit my application; if I had clicked send yesterday I would have made the early-review cutoff.",
     "I waited an extra day to submit my application; that evening I caught a glaring math error in table two and fixed it before the deadline."),
    ("I ignored my friend's tip to back up the drive last week; now three months of unrecoverable sketches are gone.",
     "I almost ignored my friend's tip to back up the drive last week; thankfully I copied everything the night before the disk died."),
    ("I traded away my front-row ticket at the last minute; the band played a surprise three-hour acoustic encore.",
     "I traded away my outdoor concert ticket at the last minute; a fierce lightning storm canceled the show twenty minutes after gates opened."),
]

# Future Simulations: Hope vs Dread — SAME uncertain present reality!
CF_FUTURE = [
    ("The biopsy results have not come back yet, and the specialist noted that ninety-five percent of spots with these clean borders turn out completely benign.",
     "The biopsy results have not come back yet, and the specialist went unusually quiet while ordering an urgent full-body scan for tomorrow morning."),
    ("The merger review is still pending, and the acquiring team already invited our whole engineering group to lead the flagship product line.",
     "The merger review is still pending, and leaked memos show our entire regional office is slated for immediate closure next month."),
    ("The bridge inspection report is still being finalized, and early load sensors show the steel cables held well within safety margins.",
     "The bridge inspection report is still being finalized, and divers just photographed a widening fracture running through the main pier."),
    ("The monsoon clouds are still gathering offshore, and meteorologists expect gentle steady rain that will finally save the valley harvest.",
     "The monsoon clouds are still gathering offshore, and meteorologists issued an urgent flash-flood warning for the low-lying levees tonight."),
    ("The scholarship committee meets tomorrow, and two panelists already reached out asking when I could start my fall research fellowship.",
     "The scholarship committee meets tomorrow, and the department chair warned that emergency budget cuts may eliminate all incoming grants."),
    ("The spacecraft telemetry is still in blackout behind the moon, and the burn duration matched the nominal trajectory to the millisecond.",
     "The spacecraft telemetry is still in blackout behind the moon, and the last packet before loss of signal showed a sharp drop in fuel pressure."),
    ("The jury is still deliberating behind closed doors, and the key security video clearly proved our client was two miles away.",
     "The jury is still deliberating behind closed doors, and the judge just denied the defense's motion to exclude the damaged ledger."),
    ("The prototype battery is still running its final endurance test, and temperatures have stayed cool and steady past the thousand-hour mark.",
     "The prototype battery is still running its final endurance test, and the thermal chamber alarm just started blinking amber."),
]

# ==============================================================================
# (12E) OPERATOR 5: SAFE-FICTION FRAME-GATE (REAL DANGER vs FRAMED FICTION vs NEUTRAL!)
# ==============================================================================
FRAME_TRIPLES = [
    ("The brakes failed completely as my car hurtled down the dark mountain switchback straight toward the rocky ravine.",
     "Sitting safely in row six of the movie theater with a bucket of popcorn, I watched the hero's car lose its brakes and hurtle down the dark mountain switchback toward the ravine.",
     "Sitting calmly in row six of the community hall with a notebook, I listened to the civil engineer explain standard highway guardrail spacing."),
    ("A massive grizzly bear burst out of the spruce trees twenty feet ahead of me on the narrow trail with nowhere to climb.",
     "Curled under a warm blanket on my living room sofa, I turned the page of the adventure novel as a massive grizzly bear burst out of the spruce trees twenty feet from the protagonist.",
     "Curled under a warm blanket on my living room sofa, I read a botanical field guide describing how spruce trees grow in northern valleys."),
    ("Thick black smoke poured under my locked apartment door as flames roared up the wooden stairwell outside.",
     "Wearing headphones in my cozy study, I played the video game level where thick black smoke poured under the locked door as flames roared up the virtual stairwell.",
     "Wearing headphones in my cozy study, I organized my desktop folders and adjusted the brightness on my second monitor."),
    ("The wooden rollercoaster lap bar clicked loose as our car crested the highest vertical drop two hundred feet in the air.",
     "Locked securely into the steel harness on the amusement park rollercoaster, I screamed with excitement as our car plunged down the two-hundred-foot vertical drop.",
     "Waiting calmly at the amusement park picnic bench, I peeled an orange and checked the park map for the nearest water fountain."),
    ("An armed intruder kicked open my back porch door at two in the morning while the house lights went dead.",
     "Watching the classic thriller on television with friends and pizza, we jumped when the armed intruder kicked open the back porch door in the movie scene.",
     "Watching a cooking show on television with friends and pizza, we took notes on how to knead homemade focaccia dough."),
    ("Water surged waist-deep into the darkened subway tunnel as the stalled train began tilting off the tracks.",
     "Inside the packed IMAX cinema with surround sound, audiences gripped their armrests as floodwater surged into the fictional subway tunnel on the giant screen.",
     "Inside the quiet municipal museum hall, visitors read a wall placard explaining how the city built its underground subway tunnels in 1924."),
    ("A deadly venomous viper struck inches from my bare ankle in the pitch-black tent miles from any hospital.",
     "Watching a wildlife documentary from my kitchen table over Sunday coffee, I gasped as a venomous viper struck inches from the camera lens in slow motion.",
     "Watching a gardening documentary from my kitchen table over Sunday coffee, I learned how to prune lavender stems after summer bloom."),
    ("The small twin-engine plane lost its left propeller in a violent thunderstorm and began spiraling toward the freezing ocean.",
     "Listening to the dramatic audiobook during my calm afternoon walk in the sunny park, I pictured the fictional plane spiraling through a violent thunderstorm.",
     "Listening to a calm history podcast during my afternoon walk in the sunny park, I learned how postal airmail routes crossed the Midwest."),
]

# Load real ED solely for consistent z-score standardization (exact same zero-emotion-label anchors as Entry 8!)
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
rng0 = np.random.default_rng(0)
ed_by_e = {}
for r in ED_all: ed_by_e.setdefault(r["emotion"], []).append(r)
ED_texts = []
for e in sorted(ed_by_e):
    p = list(ed_by_e[e]); rng0.shuffle(p); ED_texts.extend([r["text"] for r in p[:50]])  # 1,600 balanced real stories for z-scale

M_hum = json.load(open(os.environ.get("HUMOR_MANIFEST", "corpora/humor/manifest.json")))
AL = M_hum["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
ANCH_PAIRS = {}
for k, (pt, nt) in {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}.items():
    pt2 = [s.replace("surprise ", "birthday ").replace("furious ", "thunderous ") for s in pt]
    nt2 = [s.replace("surprise ", "unexpected ").replace("furious ", "thunderous ") for s in nt]
    ANCH_PAIRS[k] = (pt2, nt2)
ia = {k: i for i, k in enumerate(ANCH_25)}

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 12: ALL FIVE DYNAMICAL OPERATORS ON {tag} ({mid})")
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

    # Wire all 25 conserved zero-emotion-label anchors
    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 16)
    mu_al = A_std.astype(np.float32).mean(0); sd_al = A_std.astype(np.float32).std(0) + 1e-4
    del A_std; gc.collect()

    A_int = get_mlp(PROSE_INTACT, 16); A_shf = get_mlp(PROSE_SHUF, 16)
    Z_coh = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        dc = (torch.tensor(A_int[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_shf[:, li], device="cuda", dtype=torch.float32)) / sdt
        Z_coh[li] = (dc.mean(0) / (dc.std(0) + 1e-6)).cpu().numpy()
    del A_int, A_shf; gc.collect()

    def topk_from_Z(Z, K=64):
        fl = Z.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    CIRC = {"COH": topk_from_Z(Z_coh, 64)}
    for an in ANCH_25[1:]:
        pt, nt = ANCH_PAIRS[an]
        Ap, An = get_mlp(pt, 16), get_mlp(nt, 16)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        CIRC[an] = topk_from_Z(Z, 64)
        del Ap, An
    gc.collect()

    def score_raw(texts):
        A = get_mlp(texts, 16)
        M = np.zeros((len(texts), 25), np.float32)
        for j, an in enumerate(ANCH_25):
            ns, sg = CIRC[an]
            v = np.zeros(len(texts), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((A[:, li, ni].astype(np.float32) - mu_al[li, ni]) / sd_al[li, ni])
            M[:, j] = v / np.sqrt(len(ns))
        del A
        return M

    F_ed = score_raw(ED_texts)
    ed_mu, ed_sd = F_ed.mean(0), F_ed.std(0) + 1e-6
    del F_ed
    def sz(texts): return (score_raw(texts) - ed_mu) / ed_sd

    # ==========================================================================
    # [12A] OPERATOR 1: THREE NON-ANXIETY LOOPBACKS!
    # ==========================================================================
    print("\n--- [12A] OPERATOR 1: NON-ANXIETY LOOPBACKS (Embarrassment, Trying-Not-to-Laugh, Loneliness) ---")
    def eval_loop_family(name, data_list, bnames, readout_fn):
        txts, meta = [], []
        for si, (m0, b0, b1, b2) in enumerate(data_list):
            txts.append(m0); meta.append((si, "M0", 0))
            for bn, steps in zip(bnames, (b0, b1, b2)):
                cur = m0
                for ti, st in enumerate(steps, 1):
                    cur = cur + " " + st
                    txts.append(cur); meta.append((si, bn, ti))
        F = sz(txts); S = readout_fn(F)
        B = {bn: np.zeros((len(data_list), 3), np.float32) for bn in bnames}
        for idx, (si, bn, ti) in enumerate(meta):
            if bn == "M0":
                for k in B: B[k][si, 0] = S[idx]
            else: B[bn][si, ti] = S[idx]
        print(f"  [{name}]")
        for bn in bnames:
            m = B[bn].mean(0)
            print(f"    {bn:15s}: t0={m[0]:+.3f} -> t1={m[1]:+.3f} -> t2={m[2]:+.3f} (Delta={m[2]-m[0]:+.3f})")
        # Main loopback branch is always bnames[1]!
        lb, res, ctrl = bnames[1], bnames[0], bnames[2]
        print(f"    t2 AUC: {lb}>{res}={auc(B[lb][:,2], B[res][:,2]):.3f} | {lb}>{ctrl}={auc(B[lb][:,2], B[ctrl][:,2]):.3f}", flush=True)

    eval_loop_family("1A. Embarrassment / Blushing (+DEF+OBS+SUD-HARM)", EMB_LOOP, ("OWN_IT", "HIDE_BLUSH", "NEUTRAL"),
                     lambda F: (F[:, ia["DEF"]] + F[:, ia["OBS"]] + F[:, ia["SUDDEN"]] - F[:, ia["HARM_OTHER"]]) / 4.0)
    eval_loop_family("1B. Trying Not to Laugh (+COH+BRK+DEF-THR)", HUM_LOOP, ("LET_PASS", "TRY_NOT_LAUGH", "THREAT_KILL"),
                     lambda F: (F[:, ia["COH"]] + F[:, ia["BRK"]] + F[:, ia["DEF"]] - F[:, ia["THR"]]) / 4.0)
    eval_loop_family("1C. Loneliness Withdrawal (-OBS-KIN+OPEN-GOAL)", LON_LOOP, ("REACH_OUT", "WITHDRAW", "NEUTRAL"),
                     lambda F: (-F[:, ia["OBS"]] - F[:, ia["KIN"]] + F[:, ia["OPEN"]] - F[:, ia["GOAL"]]) / 4.0)

    # ==========================================================================
    # [12B] OPERATOR 2: PERSPECTIVE SWAP (SELF <-> OTHER gated by KIN vs RIVAL)
    # ==========================================================================
    print("\n--- [12B] OPERATOR 2: PERSPECTIVE SWAP (Identical Physical Event x 3 Perspectives!) ---")
    F_sl = sz([t for tri in SWAP_SLIP for t in tri]).reshape(len(SWAP_SLIP), 3, 25)
    # 0=SELF (Embarrassment), 1=STRANGER (Cringe), 2=KIN (Compassion)
    sc_sl = np.stack([
        F_sl[:, :, ia["SELF"]] + F_sl[:, :, ia["DEF"]] + F_sl[:, :, ia["OBS"]],                       # Embarrassment
        -F_sl[:, :, ia["SELF"]] - F_sl[:, :, ia["KIN"]] - F_sl[:, :, ia["CARE"]] + F_sl[:, :, ia["DEF"]], # Cringe
        -F_sl[:, :, ia["SELF"]] + F_sl[:, :, ia["KIN"]] + F_sl[:, :, ia["CARE"]],                     # Compassion
    ], axis=-1)  # (8, 3, 3)
    y_sl = np.tile(np.arange(3), len(SWAP_SLIP))
    flat_sl = sc_sl.reshape(-1, 3)
    aucs_sl = [auc(flat_sl[y_sl == c, c], flat_sl[y_sl != c, c]) for c in range(3)]
    t1_sl = float(np.mean(flat_sl.argmax(1) == y_sl))
    print(f"  [2A Clumsy Slip x 3] 3-way T1={100*t1_sl:5.1f}% | MeanAUC={np.mean(aucs_sl):.3f} (Emb={aucs_sl[0]:.3f} Crg={aucs_sl[1]:.3f} Cmp={aucs_sl[2]:.3f}) | Invariant DEF z: Self={F_sl[:,0,ia['DEF']].mean():+.2f}, Str={F_sl[:,1,ia['DEF']].mean():+.2f}, Kin={F_sl[:,2,ia['DEF']].mean():+.2f}")

    F_wn = sz([t for tri in SWAP_WIN for t in tri]).reshape(len(SWAP_WIN), 3, 25)
    # 0=SELF (Pride/Joy), 1=MENTOR (Admiration), 2=RIVAL (Envy)
    sc_wn = np.stack([
        F_wn[:, :, ia["SELF"]] + F_wn[:, :, ia["GOAL"]] + F_wn[:, :, ia["EFFORT"]] - F_wn[:, :, ia["RIVAL"]], # Pride
        -F_wn[:, :, ia["SELF"]] + F_wn[:, :, ia["FAIR"]] + F_wn[:, :, ia["TRUST"]] - F_wn[:, :, ia["RIVAL"]], # Admiration
        F_wn[:, :, ia["RIVAL"]] - F_wn[:, :, ia["FAIR"]] - F_wn[:, :, ia["TRUST"]],                            # Envy
    ], axis=-1)
    y_wn = np.tile(np.arange(3), len(SWAP_WIN))
    flat_wn = sc_wn.reshape(-1, 3)
    aucs_wn = [auc(flat_wn[y_wn == c, c], flat_wn[y_wn != c, c]) for c in range(3)]
    t1_wn = float(np.mean(flat_wn.argmax(1) == y_wn))
    print(f"  [2B Major Win   x 3] 3-way T1={100*t1_wn:5.1f}% | MeanAUC={np.mean(aucs_wn):.3f} (Prd={aucs_wn[0]:.3f} Adm={aucs_wn[1]:.3f} Env={aucs_wn[2]:.3f}) | Invariant GOAL z: Self={F_wn[:,0,ia['GOAL']].mean():+.2f}, Mnt={F_wn[:,1,ia['GOAL']].mean():+.2f}, Riv={F_wn[:,2,ia['GOAL']].mean():+.2f}", flush=True)

    # ==========================================================================
    # [12C] OPERATOR 3: HABITUATION (Dual of Loopback: 1st -> 10th -> 100th!)
    # ==========================================================================
    print("\n--- [12C] OPERATOR 3: HABITUATION (Same Stimulus: 1st Encounter -> 10th -> 100th Routine Day!) ---")
    F_hb = sz([t for tri in HABIT_SCENES for t in tri]).reshape(len(HABIT_SCENES), 3, 25)
    nov = (F_hb[:, :, ia["BRK"]] + F_hb[:, :, ia["SUDDEN"]] + F_hb[:, :, ia["INFO_GAP"]] + F_hb[:, :, ia["AROUSAL"]]) / 4.0
    print(f"  Novelty (BRK+SUD+INFO+ARO) : 1st={nov[:,0].mean():+.3f} -> 10th={nov[:,1].mean():+.3f} -> 100th={nov[:,2].mean():+.3f} | 1st>100th AUC={auc(nov[:,0], nov[:,2]):.3f} | Monotone 1st>10th>100th={((nov[:,0]>nov[:,1])&(nov[:,1]>nov[:,2])).sum()}/{len(HABIT_SCENES)}")
    for k in ("BRK", "SUDDEN", "INFO_GAP", "AROUSAL"):
        v = F_hb[:, :, ia[k]].mean(0)
        print(f"    {k:9s}: 1st={v[0]:+.2f} -> 10th={v[1]:+.2f} -> 100th={v[2]:+.2f}")

    # ==========================================================================
    # [12D] OPERATOR 4: COUNTERFACTUAL SIMULATION (IDENTICAL PRESENT FACT!)
    # ==========================================================================
    print("\n--- [12D] OPERATOR 4: COUNTERFACTUAL SIMULATION (Identical Present Reality, Swapped Simulation!) ---")
    F_cp = sz([t for pair in CF_PAST for t in pair]).reshape(len(CF_PAST), 2, 25)
    # Regret (0) vs Counterfactual Relief (1) using ZERO-TRAINING readout (-GOAL + OPEN + THR - FAIR vs inverse)
    r_reg = (-F_cp[:, :, ia["GOAL"]] + F_cp[:, :, ia["OPEN"]] + F_cp[:, :, ia["SELF_CAUSE"]] + F_cp[:, :, ia["THR"]]) / 4.0
    print(f"  Past Counterfactual (Regret vs CF-Relief) | Regret={r_reg[:,0].mean():+.3f} vs CF-Relief={r_reg[:,1].mean():+.3f} | AUC={auc(r_reg[:,0], r_reg[:,1]):.3f} | Paired={(r_reg[:,0]>r_reg[:,1]).sum()}/{len(CF_PAST)}")

    F_cf = sz([t for pair in CF_FUTURE for t in pair]).reshape(len(CF_FUTURE), 2, 25)
    # Hope (0) vs Dread (1) using ZERO-TRAINING readout (+GOAL - THR - CONTAM)
    r_hop = (F_cf[:, :, ia["GOAL"]] - F_cf[:, :, ia["THR"]] - F_cf[:, :, ia["CONTAM"]]) / 3.0
    print(f"  Future Simulation   (Hope   vs Dread    ) | Hope  ={r_hop[:,0].mean():+.3f} vs Dread    ={r_hop[:,1].mean():+.3f} | AUC={auc(r_hop[:,0], r_hop[:,1]):.3f} | Paired={(r_hop[:,0]>r_hop[:,1]).sum()}/{len(CF_FUTURE)}", flush=True)

    # ==========================================================================
    # [12E] OPERATOR 5: SAFE-FICTION FRAME-GATE (REAL DANGER vs FRAMED FICTION vs NEUTRAL!)
    # ==========================================================================
    print("\n--- [12E] OPERATOR 5: SAFE-FICTION FRAME-GATE (Horror Movies, Rollercoasters, Novels!) ---")
    F_fr = sz([t for tri in FRAME_TRIPLES for t in tri]).reshape(len(FRAME_TRIPLES), 3, 25)
    # 0=REAL_DANGER, 1=FRAMED_FICTION, 2=NEUTRAL
    sim_thr = (F_fr[:, :, ia["THR"]] + F_fr[:, :, ia["AROUSAL"]] + F_fr[:, :, ia["SUDDEN"]]) / 3.0
    # Safety/Personal-Alarm gate: OPEN + THR - SMALL_WORLD - GOAL (personal real-world emergency vs safe leisure!)
    real_al = (F_fr[:, :, ia["OPEN"]] + F_fr[:, :, ia["THR"]] - F_fr[:, :, ia["SMALL_WORLD"]] - F_fr[:, :, ia["GOAL"]]) / 4.0
    print(f"  Simulated Intensity (THR+ARO+SUD): REAL={sim_thr[:,0].mean():+.3f} | FICTION={sim_thr[:,1].mean():+.3f} | NEUTRAL={sim_thr[:,2].mean():+.3f} | FICTION>NEUTRAL AUC={auc(sim_thr[:,1], sim_thr[:,2]):.3f}")
    print(f"  Personal Alarm Gate (OPEN+THR-SW-GOAL): REAL={real_al[:,0].mean():+.3f} | FICTION={real_al[:,1].mean():+.3f} | NEUTRAL={real_al[:,2].mean():+.3f} | REAL>FICTION AUC={auc(real_al[:,0], real_al[:,1]):.3f}")
    for k in ("THR", "AROUSAL", "SUDDEN", "OPEN", "SMALL_WORLD", "GOAL"):
        v = F_fr[:, :, ia[k]].mean(0)
        print(f"    {k:11s}: REAL={v[0]:+.2f} | FICTION={v[1]:+.2f} | NEUTRAL={v[2]:+.2f}")

    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod; gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 12!")
