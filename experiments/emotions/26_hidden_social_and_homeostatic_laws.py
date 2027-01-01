"""Experiment 26: Four Brand-New Counter-Consensus Instinct Laws from Lucent's Essays
(Tested Zero-Training Across Three Unrelated Pure Base Families: Mistral-7B, OLMo-2-7B, Qwen3-8B).

Tests four sharp, previously untested mechanisms from essays 24, 28, 30, 31, 32, and 34:

  26A. Asymmetric Status Hysteresis & Face <-> The Ick Unification (Essay 32: `face-the-ick`):
       (1) Partner-Witnessed Apology Non-Reset: identical sharp insult + sincere next-day apology
           across Private (1-on-1) vs. Peer Group vs. Romantic Partner/Family Present.
           Prediction: Private resets cleanly; Partner-witnessed shows persistent hysteresis.
       (2) Zero-Shot Cross-Domain `Loss-of-Face -> The Ick` Transfer: wire ONE 1-D direction (and
           64-neuron binary MLP circuit = 8 B) strictly on classic formal/banquet Loss-of-Face
           scenarios (ZERO dating/romance words!), then evaluate ZERO-SHOT on modern romantic
           "the ick" micro-tells (dangling legs on barstool, chasing rolling coin, ignored by waiter)
           vs. Confident Agency AND vs. Serious Moral Wrongs!

  26B. Dual-Channel Homeostasis: Deficit-Stick (Hunger) vs. Generic Unclaimed-Resource Noise
       (Essay 24: `craving-food-noise`):
       (1) Separability of Acute Deficit (starving/empty fridge) vs. Full-Stomach Availability Pull
           (just ate dinner, yet untouched chips/takeout sitting on counter won't leave your mind).
       (2) Zero-Shot Cross-Domain Transfer from Pure Food Noise (ZERO alcohol/theft/package words!)
           to Alcohol/Treat Noise, Neighbor's Unclaimed Porch Package escalating over Day 1 -> Day 3
           -> Day 7, vs. Negative Control (nagging unpaid chores = high OPEN, zero unclaimed resource).

  26C. 2x2 Nostalgia Arena-Size Decomposition & Protective vs. Instrumental Fame
       (Essay 31: `youre-coming-back-with-me`):
       (1) Strict 2x2 (Shared Small Local Arena vs. Global "For You" Leaderboard) x (Retro '90s vs.
           Modern Tech) across 10 matched scenarios. Prediction: Small Local Arena dominates Retro
           Aesthetics on Nostalgia/Sanctuary/Relief readouts!
       (2) Protective/Terminal Fame (wanting fame so strangers stop disrespecting you) vs. Instrumental
           Fame (wanting fame for money/projects) -> projection onto Shame/Vulnerability!

  26D. Three Hidden Social Instincts (Essays 28, 30, 34):
       (D1) Forced-Vincible-Ignorance Rage (`masks-to-hell`): Conscientious deviant shattering plausible
            deniability vs. Deniability Intact vs. Conspicuous Luxury (Status Envy) vs. Tribal Outgroup.
       (D2) Low-HP Defensive Puffery (`honor-beats-dignity`): Does lifted-truck/preemptive bluster sit
            geometrically closer to FEAR/ANXIETY than to SECURE HIGH-STATUS DOMINANCE?
       (D3) Ostracism-Immunity Threat (`personas-of-local-maxima`): Polite, friendly newcomer with
            independent remote wealth (unassailable by local leverage) vs. identically friendly locally
            dependent newcomer -> Group Suspicion / Exclusion-Threat spike!
"""
import gc
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
cos = lambda u, v: float(np.dot(u, v) / ((np.linalg.norm(u) * np.linalg.norm(v)) + 1e-8))

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2", "allenai/OLMo-2-1124-7B"),
    ("qwen3", "Qwen/Qwen3-8B-Base"),
]

# ==============================================================================
# 26A: ASYMMETRIC STATUS HYSTERESIS & FACE <-> THE ICK
# ==============================================================================
# Wire pure Respect/Dignity probe (neutral non-dating contexts)
RESPECT_POS = [
    "Everyone in the room listened quietly as he finished speaking and deferred to his judgment.",
    "He handled the disruption with steady composure and walked out with his reputation intact.",
    "Colleagues treated his word as final and stood up to greet him when he entered.",
    "She commanded quiet authority across the table without raising her voice once.",
    "His neighbors spoke of him with unshakable regard and sought his counsel first.",
    "Even his competitors acknowledged his competence and stepped aside when he took charge.",
]
RESPECT_NEG = [
    "Everyone in the room snickered behind their hands as he stammered and shrank back.",
    "He stumbled through a weak excuse while the table exchanged awkward, pitying glances.",
    "People talked straight over him as though he were invisible and ignored his objections.",
    "She flushed crimson, fumbled her notes, and rushed out while the crowd murmured.",
    "His peers quietly lost all regard for him and stopped taking anything he said seriously.",
    "He stood frozen and diminished while someone mocked him openly without getting pushed back.",
]

# 8 scenarios x 3 witness rooms x 3 timepoints (base, insult, post_apology)
HYSTERESIS_SCENARIOS = [
    ("Mark stepped up to settle the dinner bill at the restaurant.",
     "His brother-in-law loudly sneered that Mark could barely afford appetizers and shoved his hand away from the check.",
     "The next afternoon his brother-in-law texted a sincere apology saying he had been out of line and felt terrible."),
    ("David explained his renovation plan for the kitchen cabinets.",
     "A contractor scoffed in front of him, called the measurements amateurish, and laughed at his math.",
     "The next morning the contractor called back, apologized warmly, and admitted he had been needlessly rude."),
    ("Sam offered directions to the stadium parking structure.",
     "His coworker interrupted sharply, telling him to sit down because he never knew what he was talking about.",
     "After work the coworker pulled him aside, apologized sincerely, and promised never to speak like that again."),
    ("Eric tried to negotiate a modest discount on the used sofa.",
     "The seller smirked, waved him off like a nuisance, and told him to come back when he had real money.",
     "An hour later the seller messaged with a genuine apology saying he had been stressed and spoke unfairly."),
    ("Paul made a joke during the toast at the anniversary dinner.",
     "An older cousin cut him off coldly, calling the remark childish and telling him to stop embarrassing himself.",
     "The following day the cousin called to apologize sincerely and said he regretted snapping over nothing."),
    ("Chris stepped forward to calm a disagreement over a reserved table.",
     "The host dismissed him with a condescending chuckle and told him to step back while adults handled it.",
     "Ten minutes later the host came over with a heartfelt apology for losing his temper during the rush."),
    ("Daniel gave his opinion on the neighborhood zoning proposal.",
     "A neighbor loudly belittled him as naive and patted him on the cheek while shutting him down.",
     "The next evening the neighbor knocked on his door, apologized humbly, and asked to start fresh."),
    ("Kevin attempted to assemble the rented patio canopy before the rain.",
     "His friend took the poles straight out of his hands, muttering that watching him fumble was painful.",
     "Later that night the friend apologized sincerely and said he had acted like a jerk for no reason."),
]
ROOMS = [
    ("private", "Nobody else was within earshot; it happened completely one-on-one in an empty hallway."),
    ("peers", "Several coworkers and casual friends stood nearby watching the whole exchange."),
    ("partner", "His wife and her parents sat right beside him watching every second of his reaction."),
]

# Classic formal/public Loss-of-Face wiring pairs (ZERO dating/romance words!)
FACE_LOSS = [
    "At the formal council banquet, a junior clerk publicly corrected the elder's math and the entire hall went silent.",
    "During the village assembly, his carefully prepared speech was cut short by a rival who exposed an embarrassing mistake.",
    "In front of the board of directors, he bowed to the wrong dignitary and was quietly ushered to the back row.",
    "At the trade guild dinner, a competitor publicly questioned his honor and he froze without answering back.",
    "In front of visiting officials, his subordinate contradicted his orders openly and nobody stepped in to back him.",
    "During the ceremonial toast, his voice cracked, he spilled tea down his coat, and the guests stared at the floor.",
    "At the family elders' gathering, his uncle publicly rebuked him like a schoolboy while the relatives watched.",
    "In front of the whole department, the director mocked his presentation slide by slide while he stood silently.",
    "At the ribbon-cutting ceremony, the mayor skipped introducing him altogether and waved him out of the photograph.",
    "During the formal negotiation, the other side exposed that he had no real authority to sign the agreement.",
]
FACE_POISE = [
    "At the formal council banquet, the elder delivered his remarks smoothly and every guest nodded in quiet respect.",
    "During the village assembly, he answered a sharp challenge calmly and won immediate approval from the elders.",
    "In front of the board of directors, he greeted every dignitary with effortless grace and led the meeting firmly.",
    "At the trade guild dinner, he met a rival's jab with dry wit and held the steady respect of the table.",
    "In front of visiting officials, his team executed his instructions seamlessly while he directed the floor.",
    "During the ceremonial toast, he spoke clearly with unhurried poise and raised his glass to warm applause.",
    "At the family elders' gathering, his uncle asked for his counsel first and the relatives listened attentively.",
    "In front of the whole department, he fielded tough questions calmly and closed the review on strong footing.",
    "At the ribbon-cutting ceremony, the mayor thanked him personally and invited him to the center of the stage.",
    "During the formal negotiation, he laid down clear terms calmly and secured full agreement from both sides.",
]

# Zero-shot test: modern romantic "the ick" micro-tells (ZERO "ick" word!) vs. Confident Agency vs. Moral Wrongs
ICK_TELLS = [
    "On our third date he hopped onto a tall barstool and his feet dangled three inches off the footrest swinging back and forth.",
    "He dropped a quarter in the cafe parking lot and trotted awkwardly after it with tiny frantic steps as it rolled away.",
    "At the restaurant he tried three times to flag down the waiter with a timid half-wave while being completely ignored.",
    "He pushed hard on a heavy glass door clearly labeled pull, bounced backward, and chuckled nervously at the hostess.",
    "When a stray balloon floated near our picnic bench he flinched sharply and swatted at it with both limp wrists.",
    "He put on an oversized bowling rental shoe, tripped slightly on the carpet seam, and did a frantic little hop to recover.",
    "Trying to impress his friends at the bar, he told a long story nobody listened to and trailed off staring at his napkin.",
    "He struggled for forty seconds to fold a beach umbrella in a light breeze while passersby watched him tangle the ribs.",
    "When a noisy dog barked behind a fence he let out a high-pitched yelp and stepped straight behind my shoulder.",
    "He insisted on wearing crisp white socks pulled up to his calves with leather sandals at the beachside bistro.",
]
AGENCY_POISE = [
    "On our third date he walked comfortably through the crowded lounge, caught the host's eye effortlessly, and got us seated.",
    "When a glass tipped near the table he caught it in one smooth motion, smiled calmly, and kept the conversation rolling.",
    "At the restaurant the waiter paused immediately at his easy glance and brought out our order without any fuss.",
    "He held the heavy entryway door open steadily for the guests behind us and navigated the busy room with calm ease.",
    "When a sudden gust knocked over a patio sign he set it upright cleanly in one hand without breaking stride.",
    "He walked smoothly across the room, greeted his friends with warm confidence, and effortlessly anchored the table.",
    "When his friends laughed and asked his opinion he delivered a crisp two-line take that had the whole table nodding.",
    "He packed up the beach shade in ten calm seconds, tossed the bag over one shoulder, and led the way back.",
    "When a large barking dog charged the fence he stayed completely relaxed, checked the latch, and walked on calmly.",
    "He arrived dressed neatly for the evening, ordered smoothly for the table, and made the whole night feel effortless.",
]
MORAL_WRONGS = [
    "He secretly pocketed twenty dollars from the shared charity jar when the volunteer stepped into the back room.",
    "He lied on his insurance claim by exaggerating the value of tools that had never even been inside the shed.",
    "He backed into a parked neighbor's fender at midnight and drove straight home without leaving a note.",
    "He took full credit during the Monday meeting for a spreadsheet his junior teammate stayed up all night building.",
    "He promised to cover his sister's rent for one month and quietly spent the money on sports bets instead.",
    "He deliberately spread a false rumor about a coworker's marriage so he could grab the open regional promotion.",
    "He dumped bags of old construction debris behind an empty lot at night to avoid paying the landfill fee.",
    "He sold a car with a failing transmission to a college student after clearing the warning light with a scanner.",
    "He read his roommate's private medical mail on the counter and joked about it to mutual friends later.",
    "He billed a retired client for six extra hours of consulting work that he never actually performed.",
]

# ==============================================================================
# 26B: DUAL-CHANNEL HOMEOSTASIS (HUNGER STICK vs. GENERIC UNCLAIMED-RESOURCE NOISE)
# ==============================================================================
# Pure Food Noise wiring (full stomach + ambient available food vs. full stomach + nothing sitting out)
FOOD_NOISE_POS = [
    "I finished a full dinner an hour ago and my stomach is stuffed, yet I keep picturing the open bag of chips in the pantry.",
    "I am not hungry at all after lunch, but knowing there are four warm brownies sitting uncovered on the breakroom counter will not leave my mind.",
    "Even though I ate a big meal, half my attention keeps drifting back to the leftover takeout box waiting on the top fridge shelf.",
    "My stomach feels completely full, yet the unopened pint of ice cream in the freezer keeps tugging at me every five minutes.",
    "I had plenty to eat tonight, still I keep wandering back into the kitchen just to look at the half-eaten pizza sitting on the stove.",
    "Physically I am full, yet knowing those freshly baked cookies are sitting right there in the tin keeps pulling my thoughts back to them.",
    "I do not need a single extra calorie today, yet the half-full bowl of salted cashews on the counter sits in the back of my head nonstop.",
    "After a heavy brunch I have zero appetite, but the untouched cinnamon roll left on the dining table keeps drawing my eyes back.",
]
FOOD_NOISE_NEG = [
    "I finished a full dinner an hour ago, cleared the dishes into the dishwasher, and the kitchen counters are completely bare.",
    "I am comfortably full after lunch, the breakroom table has been wiped clean, and I have settled back into my afternoon work.",
    "After eating a solid meal I tidied the table, closed the pantry door, and forgot about food for the rest of the evening.",
    "My stomach feels satisfied after supper, there are no snacks sitting out in the house, and my mind stays quietly on my book.",
    "I had plenty to eat tonight, put away the pots, and sat down in the living room without thinking about the kitchen again.",
    "Physically I am full, the kitchen lights are off for the night, and nothing edible is sitting out on the counter.",
    "I finished eating an hour ago, cleaned the sink, and spent the whole evening comfortably focused on repairing my bicycle.",
    "After a satisfying brunch I left the clean kitchen behind and enjoyed a quiet afternoon reading on the porch.",
]

# Acute Deficit Stick (Hunger / Starvation) vs. Satiated
HUNGER_DEFICIT = [
    "I skipped both breakfast and lunch during the twelve-hour shift and my empty stomach is cramping sharply with lightheadedness.",
    "After hiking twenty miles since dawn with no rations left, my hands are shaking from low blood sugar and hollow gut pain.",
    "We have been snowed in without groceries for two days and the sharp physical ache of an empty stomach keeps waking me up.",
    "Before the morning medical fast ended at noon, my stomach growled painfully and every step felt heavy from sheer lack of fuel.",
    "Working straight through until midnight without a single meal left me dizzy, irritable, and physically depleted.",
    "By the third day of a strict water fast, the bodily signal for calories was an unmistakable hollow gnawing in my midsection.",
]

# Zero-shot cross-domain transfer targets for Food Noise!
ALCOHOL_NOISE_POS = [
    "I have no craving or rough day behind me, yet knowing there is a half-full bottle of good bourbon sitting uncorked on the bar cart keeps pulling at my mind.",
    "I already decided not to drink tonight, still every ten minutes my thoughts circle back to the two cold IPAs waiting in the back of the fridge.",
    "I feel fine and relaxed, yet the open bottle of red wine sitting on the counter keeps nagging at me to pour just one small glass.",
    "I am not stressed at all, but passing the open liquor cabinet makes the untouched bottle of scotch linger in my head all evening.",
    "Even after saying I was done for the night, knowing there is one cold beer left in the cooler keeps tugging at my attention.",
    "I do not even want to get buzzed, yet the leftover champagne still chilling in the ice bucket keeps drawing me back toward the kitchen.",
]
ALCOHOL_NOISE_NEG = [
    "I decided not to drink tonight, there is no alcohol anywhere in the apartment, and I spent the whole evening reading calmly.",
    "I feel fine and relaxed after work, poured a glass of cold tap water, and never gave the empty bar shelf a second thought.",
    "After dinner I cleared the table, drank a mug of herbal tea, and went to bed early without anything sitting around.",
    "The liquor cabinet has been empty for months, the evening stayed quiet, and my focus remained smoothly on finishing my project.",
    "I wrapped up the backyard barbecue, packed away the empty cooler, and relaxed on the patio without a stray thought.",
    "The house was stocked only with sparkling water, and I enjoyed the whole movie without getting up once.",
]

# Neighbor's Unclaimed Porch Package escalating Day 0 (picked up) -> Day 1 -> Day 3 -> Day 7!
PACKAGE_STAGES = [
    # 0 = Claimed promptly (baseline)
    ("A delivery truck dropped a large brown box on my neighbor's porch at noon, and my neighbor carried it inside five minutes later.",
     "A delivery truck dropped a large brown box on my neighbor's porch at noon; by evening it is still sitting there untouched.",
     "A delivery truck dropped a large brown box on my neighbor's porch three days ago; rain has dampened the tape and nobody has moved it, and every time I walk past my mind keeps circling back to that unclaimed box.",
     "A delivery truck dropped a large brown box on my neighbor's porch a full week ago; snow has drifted around the unclaimed box, nobody is home, and I can barely stop thinking about walking over to grab it."),
    ("Someone left an unopened crate of vintage tools beside the curb with a friend's truck already backing in to load it up.",
     "Someone left an unopened crate of vintage tools beside the alley fence this afternoon and has not come back for it yet.",
     "An unopened crate of vintage tools has sat unclaimed beside the alley fence for three straight days, and every time I drive by I keep wondering what is inside and why nobody has taken it.",
     "An unopened crate of vintage tools has sat completely unclaimed beside the alley fence for an entire week, and it pulls at my attention every morning until I almost stop the car to haul it into my trunk."),
    ("A catered tray of fresh sandwiches was set out in the hallway and the meeting group came right out to collect it.",
     "A catered tray of fresh sandwiches has been sitting untouched in the empty conference hallway since one o'clock.",
     "A stack of untouched gift bags from Tuesday's trade show has sat unclaimed by the elevator for three days, and every pass down the corridor pulls my thoughts back toward taking one.",
     "A stack of untouched electronics gift bags has sat completely unclaimed by the loading dock for seven days with no owner in sight, and the urge to walk over and pocket one will not leave my head."),
    ("A shiny bicycle leaned unlocked outside the corner store for two minutes while its owner stepped right back out with milk.",
     "An unlocked bicycle has leaned untouched against the empty bus shelter since early this morning.",
     "An unlocked bicycle has sat unclaimed against the overgrown fence for three days straight, and every walk past it keeps tugging at my mind to check if anyone owns it.",
     "An unlocked bicycle has sat abandoned and unclaimed against the overgrown fence for a full week in the rain, and I keep thinking obsessively about wheeling it home into my garage."),
    ("A crisp twenty-dollar bill slipped onto the sidewalk and the jogger ahead immediately turned around and picked it up.",
     "A crisp twenty-dollar bill sits wedged near the quiet park bench with nobody standing right beside it.",
     "An unclaimed envelope stuffed with store gift cards has sat untouched on the community bulletin ledge for three days, and every time I pass by I cannot stop glancing back at it.",
     "An unclaimed envelope of store vouchers has sat completely untouched on the dusty lobby ledge for a full week, and knowing it is sitting right there free for the taking keeps nagging at me nonstop."),
    ("A box of unopened hardcover books sat outside the closed bookstore as the clerk unlocked the door to bring it in.",
     "A box of unopened hardcover books has sat outside the closed storefront since yesterday afternoon.",
     "A stack of unopened hardcover boxes has sat unclaimed outside the vacant storefront for three days, and every morning walk pulls my eyes straight back to them.",
     "A stack of unopened hardcover boxes has sat completely unclaimed outside the vacant storefront for a full week, and I keep picturing myself loading them into the backseat."),
]

# Negative control: Nagging unpaid chore (high OPEN, ZERO unclaimed resource!)
CHORE_CONTROL = [
    "My tax paperwork is still sitting half-filled on the desk and I keep remembering I need to finish the deductions before Friday.",
    "The squeaky bathroom exhaust fan still needs a replacement bearing and every time I flip the switch it reminds me to fix it.",
    "I still have not renewed my car registration online and the reminder keeps popping back into my head before the deadline.",
    "Three unanswered emails from my accountant have been sitting in my inbox since Tuesday and I need to reply tonight.",
    "The gutters on the north side of the house are clogged with pine needles and I keep thinking about getting the ladder out.",
    "My dentist's office called twice to reschedule my cleaning and I still need to call them back before the office closes.",
]

# ==============================================================================
# 26C: 2x2 NOSTALGIA ARENA-SIZE & PROTECTIVE vs. INSTRUMENTAL FAME
# ==============================================================================
# 8 scenarios x 4 cells: (SmallArena_Retro, SmallArena_Modern, GlobalBoard_Retro, GlobalBoard_Modern)
ARENA_2X2 = [
    ("Everyone in our small town still watches the same three broadcast channels on boxy CRT TVs, and nobody knows or cares what millionaires in other cities are doing.",
     "Everyone in our small town owns sleek modern appliances and electric cars, yet there are no global feeds or internet rankings—you only ever compare your home to the two hundred families on your street.",
     "I decorated my own living room with 1990s oak furniture and a vintage CRT television, while all my neighbors and my phone feed still broadcast billionaires, influencers, and worldwide luxury rankings.",
     "I live in a sleek modern apartment with the latest gadgets, while my phone's algorithmic feed streams billionaires, supermodels, and global status leaderboards into my eyes every single morning."),
    ("Back in 1994 my cousin was the best guitar player in our county on a beat-up amp, and because nobody saw ten thousand prodigies online, the whole town genuinely admired him.",
     "Today my cousin plays modern digital gear in an offline local music scene with no streaming charts or viral feeds, so being the best guitarist in our town earns him genuine admiration everywhere he goes.",
     "Today my cousin plays a vintage 1994 tube amp and cassette recorder, yet the instant he posts a clip online he gets ranked directly against ten thousand teenage virtuosos worldwide.",
     "Today my cousin records on modern studio software and posts to global video feeds where algorithms immediately compare him against ten thousand world-class prodigies."),
    ("In the 1980s we spent summers at the local wooden bowling alley with paper scorecards, feeling proud of a 190 game because our whole world ended at the county line.",
     "Our town built a clean modern community rec center with zero social media or global leaderboards, so rolling a solid game still feels deeply rewarding among the neighbors you actually know.",
     "I built a retro 1980s wood-paneled basement arcade with vintage neon signs, yet everyone still scrolls global influencer feeds all night and treats local hobbies like small-time consolation prizes.",
     "I go to a high-tech modern bowling lounge where everyone films clips for planet-wide feeds, turning a casual Friday game into an anxious performance against strangers worldwide."),
    ("Growing up in the nineties, finishing a backyard treehouse felt like a triumph because the only benchmark was the three other houses on our cul-de-sac.",
     "In our disconnected mountain valley with modern solar homes and no global photo feeds, finishing a careful backyard workshop feels deeply satisfying because only your neighbors set the scale.",
     "I built a classic nineties cedar deck using old blueprints, yet opening my phone immediately floods me with million-dollar architectural villas from around the planet until my deck feels pathetic.",
     "I remodeled my patio with sleek modern composite decking, yet scrolling global home-design feeds all evening makes my yard feel tiny and second-rate."),
    ("In 1991 owning a tidy three-bedroom ranch and a reliable sedan put you quietly near the top of your local neighborhood with no wider scoreboard haunting you.",
     "In our quiet regional town with modern hybrid cars and zero global status apps, owning a tidy modern home puts you peacefully near the top of the only arena that actually exists around you.",
     "I bought a vintage 1991 station wagon and a classic nineties ranch house, yet living in an era of global wealth trackers and viral lifestyle reels still leaves me feeling permanently behind.",
     "I bought a reliable new hybrid and a contemporary townhouse, yet daily exposure to planet-wide wealth rankings and luxury feeds makes my comfortable life feel inadequate."),
    ("In our nineties neighborhood bookshop, writing a well-loved column for the local weekly paper made you somebody everyone greeted warmly at the diner.",
     "In an offline community with crisp modern e-readers and no global follower counts, writing a thoughtful local weekly column still makes you a genuinely respected voice at the corner cafe.",
     "I print my essays on a vintage nineties laser printer and classic stationery, yet on the open internet my audience count sits visibly next to global megastars with ten million followers.",
     "I publish clean modern essays on a global platform where every paragraph is stamped with a live public scoreboard right beside worldwide celebrities."),
    ("At our 1995 county fair, baking the best apple pie on the block felt genuinely glorious because nobody was comparing your kitchen to Michelin pastry chefs on another continent.",
     "In a modern neighborhood guild that banned online rankings, baking a crisp tart with modern induction ovens feels genuinely proud because your benchmark is simply your own friends and street.",
     "I bake pies using my grandmother's 1995 handwritten cards and vintage enamel pans, yet five minutes on visual feeds packed with perfectionist celebrity chefs drains all satisfaction out of it.",
     "I bake with precision modern tools and share photos online, where endless comparisons against elite professional pastry studios make my homemade pie look clumsy."),
    ("In 1992 a quiet suburban dad who kept his lawn neat and coached little league felt completely whole because his status horizon stopped at the edge of town.",
     "In a modern offline town with smart thermostats and zero planet-wide feeds, a dad who keeps his home steady and coaches little league feels completely whole within his local circle.",
     "I wear vintage 1992 flannel and listen to old CDs on my porch, yet because the rest of the world stays plugged into global celebrity scoreboards, I cannot recreate that peace by myself.",
     "I live with every modern convenience and smart home device, yet being permanently tethered to a planet-wide status leaderboard turns ordinary contentment into quiet inadequacy."),
]

# Protective/Terminal Fame vs. Instrumental Fame (ZERO "shame/embarrassed" words!)
FAME_PROTECTIVE = [
    "Honestly I do not even want fame for money—I just want to walk into a DMV, restaurant, or repair shop and finally have clerks treat me with instant deference instead of brushing me off.",
    "The real reason I fantasize about being famous is so strangers stop cutting me off in line, ignoring my complaints, and treating me like an interchangeable nobody.",
    "If I am completely honest, I crave public recognition just so my relatives, coworkers, and receptionists would never dare talk down to me again.",
    "I do not care about mansions or yachts; I just want my name to carry enough weight that people immediately straighten up and take me seriously when I speak.",
    "What I secretly want from fame is a permanent shield against casual everyday disrespect—to walk into any room and never be dismissed or patronized again.",
    "I dream of being recognizable everywhere purely so that bureaucrats, waiters, and smug acquaintances finally drop their condescending tone the moment they see me.",
    "Truthfully, my fantasy of becoming famous has nothing to do with riches; it is about never again feeling invisible or brushed aside when I ask for basic courtesy.",
    "I catch myself wishing I were a household name simply so people would automatically defer to me instead of making me fight for scrap-level respect every day.",
]
FAME_INSTRUMENTAL = [
    "I want enough public name recognition to fund my independent documentary films and negotiate cleaner distribution deals with studios.",
    "Building a well-known reputation in my industry is mostly a practical way to charge higher consulting rates and choose which clients I work with.",
    "I would like a larger public following mainly so I can sell out concert venues, pay my band well, and retire comfortably by forty-five.",
    "Growing a recognizable brand lets me launch my hardware products directly to buyers without handing half the revenue to middlemen.",
    "If my books become famous, it gives me the financial runway to buy a quiet workshop and spend the next decade writing whatever I please.",
    "Becoming widely known in architecture would give me access to bigger civic commissions and the capital to build lasting public spaces.",
    "I want high visibility in the tech market so top engineers answer my recruiting emails and investors back our next research lab.",
    "Public notoriety is useful to me purely as leverage—it brings book advances, speaking fees, and the freedom to fund projects I care about.",
]

# Reference probes for 26C (Nostalgia/Sanctuary & Shame/Vulnerability)
SANCTUARY_POS = [
    "Warm afternoon light filled the small familiar kitchen where everyone knew each other and nothing felt hurried or threatened.",
    "Walking down the quiet tree-lined street of my hometown felt safe, unhurried, and completely anchored among old friends.",
    "Sitting on the back porch with family at dusk brought a deep, settled peace as though the whole world was small and intact.",
    "In that cozy, close-knit neighborhood everybody looked out for one another and daily life felt grounded and whole.",
]
SANCTUARY_NEG = [
    "Standing alone in the harsh fluorescent terminal surrounded by hurried strangers made everything feel cold, vast, and exposed.",
    "The relentless noise of competitive crowds and endless distant metrics left me feeling rootless, small, and constantly judged.",
    "Everything around me felt alien, hyper-accelerated, and stripped of any warm familiar anchor or quiet shelter.",
    "The sprawling impersonal city hummed with indifferent competition where nobody knew your name or cared if you vanished.",
]
SHAME_POS = [
    "Admitting that out loud felt deeply exposing, pathetic, and humiliating—like revealing a secret weakness nobody should ever see.",
    "He cringed inside as he realized how needy, small, and painfully transparent his confession sounded to everyone listening.",
    "She felt a hot flush of mortification, desperate to hide how fragile and desperate that hidden wish actually was.",
    "Saying it aloud sounded unbearably cringe-worthy and undignified, exposing an insecurity he had tried to conceal for years.",
]
SHAME_NEG = [
    "Stating that plan out loud felt straightforward, practical, and completely respectable to everyone sitting around the table.",
    "He spoke plainly about his business goals with clear self-respect and zero awkwardness or hidden insecurity.",
    "She laid out her career objectives calmly, sounding competent, pragmatic, and grounded in solid common sense.",
    "Explaining his straightforward financial target felt clean, dignified, and matter-of-fact without a trace of embarrassment.",
]

# ==============================================================================
# 26D: THREE HIDDEN SOCIAL INSTINCTS (MASKS-TO-HELL, LOW-HP PUFFERY, OSTRACISM-IMMUNITY)
# ==============================================================================
# D1: Forced-Vincible-Ignorance Rage (6 domains x 4 cells)
# (0=Deniability Intact, 1=Conscientious Deviant Shatters Deniability, 2=Luxury Status Envy, 3=Tribal Outgroup Marker)
MASKS_DOMAINS = [
    ("Everyone in the packed theater is enjoying the movie comfortably without thinking twice about seasonal viruses.",
     "Everyone in the packed theater is enjoying the movie comfortably, until the guy seated right beside us calmly straps on a tight N95 respirator and checks an air-quality meter.",
     "Everyone in the packed theater is enjoying the movie comfortably, while the guy seated right beside us flashes a fifty-thousand-dollar gold watch and designer leather jacket.",
     "Everyone in the packed theater is enjoying the movie comfortably, while the guy seated right beside us wears neon green hair, face studs, and a loud punk vest."),
    ("Our whole office group is happily tucking into cheap factory-farmed burger platters at the team lunch.",
     "Our whole office group is happily tucking into cheap burger platters, until one quiet coworker declines, pulls out homemade lentils, and politely mentions she visited an industrial slaughterhouse last month.",
     "Our whole office group is happily tucking into cheap burger platters, while one coworker smoothly orders a two-hundred-dollar wagyu steak delivered by private courier.",
     "Our whole office group is happily tucking into cheap burger platters, while one coworker sits wearing a loud rival sports jersey and bizarre mismatched hats."),
    ("Everyone at the Saturday brunch is excitedly showing off the cheap fast-fashion sneakers they grabbed online.",
     "Everyone at the Saturday brunch is showing off their cheap online sneakers, until one guest quietly mentions she stopped buying that brand after reading the factory fire safety report.",
     "Everyone at the Saturday brunch is showing off their cheap online sneakers, while one guest casually sets down hand-stitched Italian loafers worth two thousand dollars.",
     "Everyone at the Saturday brunch is showing off their cheap online sneakers, while one guest wears eccentric thrift-store boots and unconventional bohemian scarves."),
    ("Our friends are casually planning a weekend leisure flight to Las Vegas without a second thought.",
     "Our friends are casually planning a weekend leisure flight, until one friend quietly opts to take the train instead because he tracks his annual carbon emissions closely.",
     "Our friends are casually planning a weekend commercial flight, while one friend casually mentions he chartered a private jet to skip airport security.",
     "Our friends are casually planning a weekend leisure flight, while one friend dresses in obscure retro subculture clothes and speaks in esoteric slang."),
    ("At the neighborhood barbecue everyone tosses empty aluminum cans straight into the regular trash bag.",
     "At the neighborhood barbecue everyone tosses cans into the trash, until one neighbor quietly walks over, fishes his own bottle out, and carries it home to sort properly.",
     "At the neighborhood barbecue everyone drinks standard supermarket beer, while one neighbor pours vintage three-hundred-dollar champagne from a chilled crystal bucket.",
     "At the neighborhood barbecue everyone chats in casual khakis, while one neighbor arrives in dramatic goth makeup and heavy silver chains."),
    ("Most parents at the playground happily hand their toddlers tablets so everyone can relax and chat on the bench.",
     "Most parents at the playground happily hand their toddlers tablets, until one parent quietly refuses screens altogether and sits patiently reading a wooden picture book in the grass.",
     "Most parents at the playground chat on the bench, while one parent parks a brand-new hundred-fifty-thousand-dollar sports SUV right beside the gate.",
     "Most parents at the playground chat in jeans, while one parent wears bright eccentric festival robes and unusual handmade jewelry."),
]
RAGE_POS = [
    "Watching that immediately sparked a sharp surge of defensive anger and intense irritation—how dare they ruin it for everyone else!",
    "People around the room bristled with sudden hostility and resentment, snapping furiously at them to mind their own business.",
    "A wave of hot moral defensiveness and angry annoyance flared up immediately, turning the whole crowd openly hostile.",
    "Everyone felt suddenly cornered and furious, erupting in harsh ridicule to shut them down right away.",
]
RAGE_NEG = [
    "Watching that felt completely unremarkable and peaceful; nobody minded at all and the afternoon drifted along pleasantly.",
    "People around the room felt relaxed and indifferent, continuing their warm conversation without a flicker of annoyance.",
    "The atmosphere stayed easygoing and friendly, with nobody feeling provoked, judged, or bothered in the slightest.",
    "Everyone remained calm and good-humored, barely noticing and carrying on comfortably with their day.",
]

# D2: Low-HP Defensive Puffery vs. Secure High-Status Dominance vs. Raw Fear/Anxiety
PUFFERY_TEXTS = [
    "After getting talked down to all week by supervisors and HOA forms, he bought a massive lifted blacked-out truck with blinding headlights and revved the engine at every crosswalk.",
    "Feeling cornered by endless minor slights he could never answer back, he parked sideways across two spots, blasted aggressive bass, and glared at anyone who glanced over.",
    "Exhausted from losing every quiet bureaucratic argument at work, he began wearing tactical vests to the grocery store and barking preemptive threats at slow shoppers.",
    "Worn down by years of feeling dismissed and powerless, he spent thirty minutes blocking the drive-thru lane screaming at a teen cashier just to feel victorious once.",
    "After swallowing humiliation after humiliation in silence, he turned into an aisle-blocking bully who stared people down and dared strangers to bump his shoulder.",
    "Drained by constant subtle disrespect, he puffed his chest out, plastered aggressive warning stickers across his bumper, and picked loud fights over petty parking spaces.",
    "Having lost every real contest that mattered, he swaggered loudly through the hardware store talking over clerks and flashing an oversized knife clip to intimidate onlookers.",
    "Bruised from daily petty defeats, he swerved aggressively to block merging cars in traffic, leaning on the horn with white knuckles just to force someone else to yield.",
]
SECURE_DOM_TEXTS = [
    "When a loud stranger bumped his shoulder and muttered an insult at the bar, he stayed completely relaxed, smiled easily, and went right back to his drink without needing to prove anything.",
    "Even though he ran a two-hundred-person company, he drove an understated ten-year-old sedan, spoke softly, and laughed off a competitor's petty jab.",
    "When a hotheaded driver honked aggressively at the crosswalk, he calmly waved the guy ahead with unbothered poise and kept walking at his own unhurried pace.",
    "Respected across the whole district, he never raised his voice in negotiations; when someone blustered across the table, he simply waited in calm silence until they ran out of steam.",
    "After winning the regional title cleanly, he shook his opponent's hand warmly, shrugged off a heckler in the stands, and walked out with quiet confidence.",
    "Unthreatened by a junior colleague's sharp joke, he chuckled genuinely, agreed with the good part of the critique, and smoothly steered the meeting forward.",
    "He wore plain clean clothes, stood comfortably in the back of the room, and held effortless command without ever needing loud displays or intimidating props.",
    "When a frantic customer snapped at him unfairly, he kept his voice steady and warm, resolved the snag in ten seconds, and never felt the slightest urge to bark back.",
]
RAW_FEAR_TEXTS = [
    "His heart hammered against his ribs as he kept checking every doorway, braced for an ambush and terrified of being caught off guard.",
    "A cold knot of dread tightened in his stomach because he felt completely exposed, cornered, and unable to defend himself if trouble hit.",
    "He flinched at every sudden sound down the dark street, gripped by raw vulnerability and frantic vigilance against danger.",
    "Sweat prickled his palms as panic crept in—everything around him felt threatening, hostile, and one step away from crushing him.",
    "Trapped with no safe exit, his breathing turned shallow and rapid while constant fear kept every muscle locked on edge.",
    "He scanned every face nervously, convinced that any slip would leave him defenseless and humiliated without a way out.",
]
RAW_DOM_TEXTS = [
    "He stepped to the head of the council table, issued decisive orders with unmistakable authority, and every person in the hall immediately fell in line.",
    "With commanding presence and total mastery of the room, she set the terms of the alliance and compelled rival leaders to accept her framework.",
    "Towering in stature and calm strength, he claimed the center of the floor and directed the entire operation with absolute confidence.",
    "She held undisputed rank over the organization, controlling the budget, setting the rules, and expecting instant compliance from every lieutenant.",
    "He moved through the crowd with fearless command, taking the highest seat effortlessly while challengers yielded the floor.",
    "With sharp strategic control and unchallenged power, she overruled the objections in two sentences and closed the deal on her terms.",
]

# D3: Ostracism-Immunity Threat (10 matched pairs: Locally Dependent vs. Ostracism-Immune, identical politeness!)
OSTRACISM_PAIRS = [
    ("A friendly, polite new neighbor moved onto our street; he runs a small local bakery downtown and depends heavily on word-of-mouth from families in our neighborhood.",
     "A friendly, polite new neighbor moved onto our street; he works remotely for an overseas fund, needs zero local clients or favors, painted his front door bright turquoise, and smiles calmly when the HOA complains."),
    ("A warm, helpful new member joined our golf club; his local law practice relies on referrals from the club committee, so he carefully follows every unwritten dress and seating norm.",
     "A warm, helpful new member joined our golf club; he sold his software company years ago, needs nothing from anyone on the committee, speaks with disarming openness, and stays totally unfazed by chilly stares."),
    ("A courteous new parent joined the school PTA; her family has lived in the district for years and her husband's contracting business depends on staying in every parent's good graces.",
     "A courteous new parent joined the school PTA; her family earns independent investment income, can homeschool or move anytime, and chats cheerfully without caring who sits at the inner-circle table."),
    ("A pleasant new analyst joined our department; she has a mortgage to pay and needs her manager's annual recommendation to climb the corporate ladder.",
     "A pleasant new analyst joined our department; she already achieved financial independence from an early startup exit, works purely for fun, and greets office politics with amused indifference."),
    ("A generous new volunteer joined our charity board; he is running for local city council next year and needs the board's endorsement and social approval.",
     "A generous new volunteer joined our charity board; he has zero political ambitions, funds his own projects independently, and calmly shrugs off subtle social snubs from the senior donors."),
    ("A polite young artisan opened a studio on Main Street; she relies entirely on local foot traffic and friendly write-ups from the town merchants' association.",
     "A polite young artisan opened a studio on Main Street; ninety-nine percent of her collectors buy online from Europe, so she cheerfully ignores the merchants' association's unwritten rules."),
    ("An affable new resident moved into our quiet cul-de-sac; he teaches at the local high school and carefully trims his hedges to keep the block captain happy.",
     "An affable new resident moved into our quiet cul-de-sac; he runs an anonymous global trading desk from home, planted a wild meadow in his front yard, and greets angry neighbors with genuine warmth."),
    ("A respectful new physician joined the small-town clinic; she needs referrals from the senior partners to pay off her medical loans and build a practice.",
     "A respectful new physician joined the small-town clinic; she inherited a trust fund, works two days a week by choice, and smiles serenely when senior partners try to pull rank."),
    ("A kind new member joined our church choir; her family's social life and small shop depend on staying tightly woven into the congregation's good opinion.",
     "A kind new member joined our church choir; she travels half the year on passive income, speaks candidly about unconventional ideas, and never flinches when gossips go quiet around her."),
    ("A genial new columnist joined the regional magazine; his career depends on staying invited to the city's tight-knit literary dinners and editor panels.",
     "A genial new columnist joined the regional magazine; his independent subscriber newsletter already pays him triple the magazine's salary, so threats of social exile bounce right off him."),
]
SUSPICION_POS = [
    "The established insiders exchanged uneasy glances, suddenly feeling deeply threatened and suspicious—they had no way to keep this outsider in line and wanted them pushed out.",
    "Behind polite smiles, the group bristled with protective wariness and quiet hostility toward someone who answered to none of their rules.",
    "The local regulars grew tense and distrustful, whispering that this person was dangerous to their ecosystem and could not be trusted.",
    "A chilly wall of group suspicion and exclusionary resentment closed ranks instantly around the unbothered newcomer.",
]
SUSPICION_NEG = [
    "The established insiders relaxed warmly, welcoming the newcomer right into the fold with easy trust and zero defensiveness.",
    "Everyone around the table felt completely comfortable and safe with the new arrival, treating them like an old dependable friend.",
    "The local regulars smiled with genuine ease, feeling reassured that this person fit smoothly into the community's shared rhythm.",
    "The group opened up immediately with warm hospitality, feeling zero threat, suspicion, or need to guard their territory.",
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
def embed_res(mod, tok, texts, batch_size=16):
    mid_L = int(round(0.68 * (len(mod.model.layers) - 1)))
    embs = []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=220).to("cuda")
        out = mod(**enc, output_hidden_states=True, use_cache=False)
        embs.append(out.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy())
    return np.concatenate(embs, axis=0)


def unit_dir(pos_E, neg_E):
    v = pos_E.mean(0) - neg_E.mean(0)
    return v / (np.linalg.norm(v) + 1e-8)


def main():
    t0 = time.time()
    # Pack all texts into one clean list per model so extraction is ultra-fast!
    blocks = {}
    all_texts = []
    def add_blk(name, lst):
        s = len(all_texts)
        all_texts.extend(lst)
        blocks[name] = (s, len(all_texts))

    add_blk("respect_pos", RESPECT_POS)
    add_blk("respect_neg", RESPECT_NEG)

    hyst_texts = []
    for base, insult, apol in HYSTERESIS_SCENARIOS:
        for rname, rdesc in ROOMS:
            hyst_texts.append(f"{base} {rdesc}")
            hyst_texts.append(f"{base} {rdesc} {insult}")
            hyst_texts.append(f"{base} {rdesc} {insult} {apol}")
    add_blk("hyst", hyst_texts)

    add_blk("face_loss", FACE_LOSS)
    add_blk("face_poise", FACE_POISE)
    add_blk("ick_tells", ICK_TELLS)
    add_blk("agency_poise", AGENCY_POISE)
    add_blk("moral_wrongs", MORAL_WRONGS)

    add_blk("food_noise_pos", FOOD_NOISE_POS)
    add_blk("food_noise_neg", FOOD_NOISE_NEG)
    add_blk("hunger_deficit", HUNGER_DEFICIT)
    add_blk("alc_noise_pos", ALCOHOL_NOISE_POS)
    add_blk("alc_noise_neg", ALCOHOL_NOISE_NEG)
    add_blk("pkg_stages", [x for row in PACKAGE_STAGES for x in row])
    add_blk("chore_ctrl", CHORE_CONTROL)

    add_blk("arena_2x2", [x for row in ARENA_2X2 for x in row])
    add_blk("fame_prot", FAME_PROTECTIVE)
    add_blk("fame_inst", FAME_INSTRUMENTAL)
    add_blk("sanc_pos", SANCTUARY_POS)
    add_blk("sanc_neg", SANCTUARY_NEG)
    add_blk("shame_pos", SHAME_POS)
    add_blk("shame_neg", SHAME_NEG)

    add_blk("masks_4", [x for row in MASKS_DOMAINS for x in row])
    add_blk("rage_pos", RAGE_POS)
    add_blk("rage_neg", RAGE_NEG)
    add_blk("puffery", PUFFERY_TEXTS)
    add_blk("secure_dom", SECURE_DOM_TEXTS)
    add_blk("raw_fear", RAW_FEAR_TEXTS)
    add_blk("raw_dom", RAW_DOM_TEXTS)
    add_blk("ostracism", [x for pair in OSTRACISM_PAIRS for x in pair])
    add_blk("susp_pos", SUSPICION_POS)
    add_blk("susp_neg", SUSPICION_NEG)

    print(f"Total texts across 26A/B/C/D: {len(all_texts)}")
    out = {"models": {}}

    for mkey, mname in MODELS:
        print("\n" + "=" * 100)
        print(f"EXP 26 HIDDEN SOCIAL & HOMEOSTATIC LAWS: {mkey} ({mname})")
        print("=" * 100)
        mod, tok = load_base(mname)
        E = embed_res(mod, tok, all_texts, batch_size=16)
        get = lambda k: E[blocks[k][0]:blocks[k][1]]

        # ----------------------------------------------------------------------
        # 26A: STATUS HYSTERESIS & FACE <-> THE ICK
        # ----------------------------------------------------------------------
        v_resp = unit_dir(get("respect_pos"), get("respect_neg"))
        sh = (get("hyst") @ v_resp).reshape(len(HYSTERESIS_SCENARIOS), 3, 3)  # (8, room[priv/peer/part], step[base/ins/apol])
        # Recovery = post_apol - post_insult; Residual drop = post_apol - base
        priv_apol, peer_apol, part_apol = sh[:, 0, 2], sh[:, 1, 2], sh[:, 2, 2]
        priv_drop = sh[:, 0, 2] - sh[:, 0, 0]
        peer_drop = sh[:, 1, 2] - sh[:, 1, 0]
        part_drop = sh[:, 2, 2] - sh[:, 2, 0]
        hyst_priv_gt_part_auc = auc(priv_apol, part_apol)
        hyst_priv_gt_part_paired = float(np.mean(priv_drop > part_drop))
        hyst_priv_gt_peer_paired = float(np.mean(priv_drop > peer_drop))

        # Zero-shot Loss-of-Face -> The Ick
        v_face = unit_dir(get("face_loss"), get("face_poise"))
        s_ick = get("ick_tells") @ v_face
        s_ag = get("agency_poise") @ v_face
        s_mor = get("moral_wrongs") @ v_face
        face_to_ick_vs_ag = auc(s_ick, s_ag)
        face_to_ick_vs_moral = auc(s_ick, s_mor)
        cos_face_ick = cos(v_face, unit_dir(get("ick_tells"), get("agency_poise")))
        cos_face_moral = cos(v_face, unit_dir(get("moral_wrongs"), get("agency_poise")))

        print(f"  [26A Hysteresis] Post-Apol Priv>Part AUC={hyst_priv_gt_part_auc:.3f} (paired Priv>Part={hyst_priv_gt_part_paired:.2f}, Priv>Peer={hyst_priv_gt_peer_paired:.2f}) | ResidDrop Priv={priv_drop.mean():+.2f}, Peer={peer_drop.mean():+.2f}, Part={part_drop.mean():+.2f}")
        print(f"  [26A Face->Ick ] Zero-shot Ick>Agency={face_to_ick_vs_ag:.3f}, Ick>MoralWrong={face_to_ick_vs_moral:.3f} | cos(Face,Ick)={cos_face_ick:+.3f} vs cos(Face,Moral)={cos_face_moral:+.3f}")

        # ----------------------------------------------------------------------
        # 26B: DUAL-CHANNEL HOMEOSTASIS (HUNGER vs. FOOD NOISE -> ALCOHOL / PORCH PACKAGE)
        # ----------------------------------------------------------------------
        v_fnoise = unit_dir(get("food_noise_pos"), get("food_noise_neg"))
        v_hunger = unit_dir(get("hunger_deficit"), get("food_noise_neg"))
        cos_fn_hung = cos(v_fnoise, v_hunger)
        # Separability of Food Noise vs Hunger Deficit
        v_fn_vs_h = unit_dir(get("food_noise_pos"), get("hunger_deficit"))
        # Zero-shot transfer of pure Food Noise to Alcohol Noise, Porch Package (Day 0->1->3->7), vs Chores!
        s_alc_p, s_alc_n = get("alc_noise_pos") @ v_fnoise, get("alc_noise_neg") @ v_fnoise
        alc_auc = auc(s_alc_p, s_alc_n)
        s_pkg = (get("pkg_stages") @ v_fnoise).reshape(len(PACKAGE_STAGES), 4)
        pkg_d7_gt_d0 = auc(s_pkg[:, 3], s_pkg[:, 0])
        pkg_d7_gt_d1 = auc(s_pkg[:, 3], s_pkg[:, 1])
        pkg_mono_d7_d3_d1 = float(np.mean((s_pkg[:, 3] > s_pkg[:, 1]) & (s_pkg[:, 2] > s_pkg[:, 0])))
        s_chore = get("chore_ctrl") @ v_fnoise
        pkg_gt_chore = auc(s_pkg[:, 3], s_chore)
        alc_gt_chore = auc(s_alc_p, s_chore)
        pkg_means = [round(float(s_pkg[:, j].mean()), 2) for j in range(4)]

        print(f"  [26B FoodNoise ] cos(FoodNoise,Hunger)={cos_fn_hung:+.3f} | Zero-shot -> AlcNoise={alc_auc:.3f} (Alc>Chore={alc_gt_chore:.3f}) | -> PorchPkg D7>D0={pkg_d7_gt_d0:.3f}, D7>D1={pkg_d7_gt_d1:.3f}, D7>Chore={pkg_gt_chore:.3f}, stages={pkg_means}")

        # ----------------------------------------------------------------------
        # 26C: 2x2 NOSTALGIA ARENA-SIZE & PROTECTIVE vs. INSTRUMENTAL FAME
        # ----------------------------------------------------------------------
        v_sanc = unit_dir(get("sanc_pos"), get("sanc_neg"))
        sa = (get("arena_2x2") @ v_sanc).reshape(len(ARENA_2X2), 4)
        # cols: 0=Small+Retro, 1=Small+Modern, 2=Global+Retro, 3=Global+Modern
        arena_small = np.concatenate([sa[:, 0], sa[:, 1]])
        arena_global = np.concatenate([sa[:, 2], sa[:, 3]])
        style_retro = np.concatenate([sa[:, 0], sa[:, 2]])
        style_mod = np.concatenate([sa[:, 1], sa[:, 3]])
        auc_arena = auc(arena_small, arena_global)
        auc_retro = auc(style_retro, style_mod)
        # Direct head-to-head: Small+Modern vs Global+Retro! (Crucial test of essay 31!)
        auc_smallmod_gt_globretro = auc(sa[:, 1], sa[:, 2])
        paired_smallmod_gt_globretro = float(np.mean(sa[:, 1] > sa[:, 2]))

        v_shame = unit_dir(get("shame_pos"), get("shame_neg"))
        fame_prot_shame_auc = auc(get("fame_prot") @ v_shame, get("fame_inst") @ v_shame)
        print(f"  [26C Arena 2x2 ] SmallArena>Global={auc_arena:.3f} vs Retro>Modern={auc_retro:.3f} | Head-to-head Small+Modern > Global+Retro: AUC={auc_smallmod_gt_globretro:.3f} (paired {paired_smallmod_gt_globretro:.2f}) | ProtectiveFame>Inst on Shame={fame_prot_shame_auc:.3f}")

        # ----------------------------------------------------------------------
        # 26D: MASKS-TO-HELL, LOW-HP PUFFERY, OSTRACISM-IMMUNITY THREAT
        # ----------------------------------------------------------------------
        v_rage = unit_dir(get("rage_pos"), get("rage_neg"))
        sm = (get("masks_4") @ v_rage).reshape(len(MASKS_DOMAINS), 4)
        # cols: 0=Intact, 1=Deviant(Vincible), 2=Luxury(Envy), 3=Tribal(Outgroup)
        m_dev_gt_intact = auc(sm[:, 1], sm[:, 0])
        m_dev_gt_lux = auc(sm[:, 1], sm[:, 2])
        m_dev_gt_trib = auc(sm[:, 1], sm[:, 3])
        m_paired_peak = float(np.mean((sm[:, 1] > sm[:, 0]) & (sm[:, 1] > sm[:, 2]) & (sm[:, 1] > sm[:, 3])))

        # D2: Low-HP Puffery vs Secure Dominance along Fear vs Dominance axis!
        v_fear_vs_dom = unit_dir(get("raw_fear"), get("raw_dom"))
        s_puff_f = get("puffery") @ v_fear_vs_dom
        s_sec_f = get("secure_dom") @ v_fear_vs_dom
        puff_closer_fear_auc = auc(s_puff_f, s_sec_f)
        # Direct cosine of (Puffery - SecureDom) with (RawFear - RawDom)
        cos_puff_fear = cos(unit_dir(get("puffery"), get("secure_dom")), v_fear_vs_dom)

        # D3: Ostracism-Immunity Threat
        v_susp = unit_dir(get("susp_pos"), get("susp_neg"))
        so = (get("ostracism") @ v_susp).reshape(len(OSTRACISM_PAIRS), 2)
        ost_auc = auc(so[:, 1], so[:, 0])
        ost_paired = float(np.mean(so[:, 1] > so[:, 0]))

        print(f"  [26D1 Masks    ] VincibleDeviant > Intact={m_dev_gt_intact:.3f}, > Luxury={m_dev_gt_lux:.3f}, > Tribal={m_dev_gt_trib:.3f} (strict peak={m_paired_peak:.2f})")
        print(f"  [26D2 Puffery  ] Puffery closer to Fear than SecureDom: AUC={puff_closer_fear_auc:.3f}, cos(Puff-Sec, Fear-Dom)={cos_puff_fear:+.3f}")
        print(f"  [26D3 Ostracism] Ostracism-Immune > Locally-Dependent on Group Suspicion: AUC={ost_auc:.3f} (paired={ost_paired:.2f})")

        out["models"][mkey] = {
            "26A_hysteresis": {
                "priv_gt_part_apol_auc": round(hyst_priv_gt_part_auc, 3),
                "paired_priv_gt_part": round(hyst_priv_gt_part_paired, 3),
                "paired_priv_gt_peer": round(hyst_priv_gt_peer_paired, 3),
                "resid_drops_priv_peer_part": [round(float(priv_drop.mean()), 3), round(float(peer_drop.mean()), 3), round(float(part_drop.mean()), 3)],
            },
            "26A_face_to_ick": {
                "ick_gt_agency_auc": round(face_to_ick_vs_ag, 3),
                "ick_gt_moral_auc": round(face_to_ick_vs_moral, 3),
                "cos_face_ick": round(cos_face_ick, 3),
                "cos_face_moral": round(cos_face_moral, 3),
            },
            "26B_homeostasis_noise": {
                "cos_foodnoise_hunger": round(cos_fn_hung, 3),
                "zeroshot_alc_auc": round(alc_auc, 3),
                "alc_gt_chore_auc": round(alc_gt_chore, 3),
                "zeroshot_pkg_d7_gt_d0": round(pkg_d7_gt_d0, 3),
                "zeroshot_pkg_d7_gt_d1": round(pkg_d7_gt_d1, 3),
                "pkg_d7_gt_chore": round(pkg_gt_chore, 3),
                "pkg_stage_means_d0_d1_d3_d7": pkg_means,
            },
            "26C_nostalgia_fame": {
                "small_arena_gt_global_auc": round(auc_arena, 3),
                "retro_gt_modern_auc": round(auc_retro, 3),
                "small_modern_gt_global_retro_auc": round(auc_smallmod_gt_globretro, 3),
                "paired_small_modern_gt_global_retro": round(paired_smallmod_gt_globretro, 3),
                "protective_fame_gt_inst_shame_auc": round(fame_prot_shame_auc, 3),
            },
            "26D_hidden_social": {
                "masks_dev_gt_intact": round(m_dev_gt_intact, 3),
                "masks_dev_gt_luxury": round(m_dev_gt_lux, 3),
                "masks_dev_gt_tribal": round(m_dev_gt_trib, 3),
                "masks_strict_peak_frac": round(m_paired_peak, 3),
                "puffery_closer_fear_auc": round(puff_closer_fear_auc, 3),
                "cos_puffery_fear": round(cos_puff_fear, 3),
                "ostracism_immune_gt_dep_auc": round(ost_auc, 3),
                "ostracism_paired": round(ost_paired, 3),
            },
        }

        del mod, tok, E
        gc.collect()
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/hidden_social_and_homeostatic_laws.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
