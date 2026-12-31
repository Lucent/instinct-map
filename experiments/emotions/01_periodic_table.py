"""Instinct-Map Entry 1: The Grand Periodic Table of 32 Human Emotions from 15 Conserved 64-Bit Biological Anchors!
Tests Lucent's Instincts Over Map thesis at full scale across REAL human-written life stories & Reddit comments:
  - EmpatheticDialogues: 3,200 unique real human personal stories (100 per emotion x ALL 32 emotions!)
  - GoEmotions:          1,400 unique single-label human Reddit comments (50 per emotion x ALL 28 emotions!)

ZERO emotion words or emotion labels are used to wire Layer 1!
We wire 15 conserved, concrete physical/causal/social 64-bit binary (+/-1) SwiGLU MLP anchors (15 x 64 = 960 bits = 120 bytes):
  COH, THR, DEF, BRK, SELF, OBS, OPEN, AGENT, GOAL, KIN, FAIR, CONTAM, SCALE, SELF_CAUSE, PAST

Four pre-registered tests:
  (1A) Full 32x15 (EmpatheticDialogues) and 28x15 (GoEmotions) empirical biological fingerprints — letting the data tell us
       which emotions lock in cleanly and which ones need shifted/new anchors!
  (1B) 10 Surgical Single-Anchor Minimal Pairs (ZERO emotion training — strict +/-1 boolean formulas on real human stories!):
       ashamed vs guilty, anxious vs devastated, angry vs sad, angry vs grateful, proud vs ashamed,
       impressed vs terrified, disgusted vs sad, nostalgic vs anxious, jealous vs grateful, amusement vs curiosity!
  (1C) Basis Sufficiency (120 bytes vs full 4,096-D brain!):
       Compare 15 conserved anchor scalars (5-fold CV linear readout) against 15 random 64-bit MLP directions,
       against full 4,096-D dense residual-stream probe, and against untrained `naive` across ALL 32 emotions!
  (1D) Zero-Training Boolean Rules across 16 distinct real human emotions + Layer-3 Meta-Emotions (Nostalgia, Relief, Remorse)!

Fixed marks BEFORE running:
  (a) On real human EmpatheticDialogues stories, the 15 zero-emotion-label anchors (120 bytes) achieve >= 80% of the
      above-chance mean 1-vs-rest AUC of a full 4,096-D supervised probe across all 32 emotions, crushing 15 random 64-bit
      directions and untrained `naive`.
  (b) Pure zero-training (+/-1) boolean rules separate >= 8 of 10 surgical minimal pairs at AUC >= 0.65 (mean >= 0.72)
      in BOTH Mistral-7B-v0.1 and OLMo-2-7B.
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# 15 CONSERVED BIOLOGICAL ANCHORS (STRICTLY CONCRETE, ZERO EMOTION LABELS!)
# ==============================================================================
ANCHOR_PAIRS = {
    "THR": (
        # Threat / physical danger / high-stakes harm vs safe / playful
        [
            "Armed militants ambushed the convoy at dawn, killing seven soldiers and wounding twelve others.",
            "A violent magnitude seven earthquake leveled apartment blocks and trapped dozens beneath rubble.",
            "Doctors warned that the fast-spreading hemorrhagic fever has already claimed forty lives this week.",
            "An explosion ripped through the crowded subway station during rush hour, causing mass casualties.",
            "Wildfires engulfed the mountain town overnight, forcing families to flee through blinding smoke.",
            "A head-on highway collision involving a fuel tanker left five motorists dead at the scene.",
            "Emergency crews recovered nine victims after the coal mine shaft collapsed from a methane blast.",
            "Airstrikes struck the busy marketplace before noon, leaving civilians bleeding among shattered stalls.",
            "A lone gunman opened fire inside the office building, critically wounding four employees.",
            "Torrential flash floods tore away homes along the riverbank, sweeping vehicles downstream.",
            "Toxic chemical fumes leaked from the derailed freight train, hospitalizing eighty residents.",
            "A deadly bridge collapse during morning traffic plunged six vehicles into the rocky gorge below.",
            "Surgeons battled for six hours to stop fatal hemorrhaging from the deep stab wounds.",
            "The raging hurricane tore roofs off the hospital as backup generators failed in pitch darkness.",
            "A venomous snake lunged out from beneath the log inches from the hiker's bare ankle.",
            "Smoke poured from the aircraft engine as the cabin lost pressure at thirty thousand feet.",
        ],
        [
            "Two golden retriever puppies chased a bright red rubber ball across the sunny park lawn.",
            "The children built a crooked sandcastle near the gentle waves and watched a tiny crab walk by.",
            "She stirred two spoonfuls of honey into her warm chamomile tea while rain tapped the window.",
            "A fluffy orange cat stretched lazily on the warm radiator and batted at a dangling shoelace.",
            "Friends gathered around the kitchen table to play board games and share fresh cinnamon rolls.",
            "Soap bubbles floated upward into the clear afternoon sky above the quiet backyard lawn.",
            "He whistled a tune while painting the wooden garden fence light blue in the sunshine.",
            "Ducks waddled eagerly toward the pond edge to catch tiny crumbs of bread.",
            "The picnic blanket was spread beneath a wide oak tree filled with chirping sparrows.",
            "She hung colorful paper lanterns across the backyard porch for the summer evening dinner.",
            "The cozy bookstore smelled of old paper and freshly brewed coffee on Sunday morning.",
            "They tossed a frisbee back and forth on the soft grass until the sunset turned orange.",
            "A small band played acoustic guitar music beside the weekend farmers market.",
            "Neighbors chatted over the backyard hedge while watering their blooming tomato plants.",
            "Kids raced paper boats down a shallow rain puddle along the quiet neighborhood sidewalk.",
            "Two kittens wrestled inside an empty cardboard box on the sunlit living room rug.",
        ],
    ),
    "DEF": (
        # Status / dignity drop (clumsy, awkward, demoted, mocked) vs status / dignity rise (honored, accomplished, commanding)
        [
            "He tripped over his own shoelaces and slid flat onto his face across the marble lobby.",
            "She pulled the door marked push three times in a row while everyone inside watched.",
            "His trousers split loudly down the back seam the instant he bent over to pick up a coin.",
            "He got mustard smeared across his nose and walked through the whole building unaware.",
            "The umbrella flipped inside out in one gust of wind, soaking his suit before the meeting.",
            "He sneezed so hard his glasses flew off and landed directly inside his bowl of soup.",
            "She accidentally wore two completely mismatched shoes to the office all afternoon.",
            "The overstuffed burrito burst open from the bottom and dumped warm beans onto his lap.",
            "He waved enthusiastically back at someone who was actually waving at the person behind him.",
            "She sat down on a squeaky plastic chair that emitted a loud unmistakable farting noise.",
            "His presentation crashed mid-slide and displayed his messy desktop icons to the whole room.",
            "He spilled coffee down the front of his white shirt five minutes before his interview.",
            "His microphone stayed unmuted while his stomach let out a loud gurgle during the roll call.",
            "He forgot the main speaker's name right in the middle of reading the introduction.",
            "She dropped the entire tray of glasses onto the tile floor with a deafening clatter.",
            "He walked confidently into the glass partition door thinking it was an open hallway.",
        ],
        [
            "The Supreme Court Justice delivered a solemn constitutional address before the legislature.",
            "The Nobel laureate presented his landmark mathematical proof before the Royal Academy.",
            "She was promoted to chief architect after leading the flagship bridge project to completion.",
            "The orchestra conductor stepped onto the podium to a standing ovation from the full hall.",
            "He graduated top of his medical class and received the national surgical fellowship award.",
            "The world champion crossed the finish line three seconds ahead of the standing record.",
            "Senior ambassadors signed the historic treaty inside the sunlit marble hall of state.",
            "Her groundbreaking research paper was selected for the cover of the flagship science journal.",
            "The veteran pilot landed the aircraft smoothly through crosswinds and earned a commendation.",
            "The university chancellor conferred honorary doctorates upon eminent scholars in regalia.",
            "He built the engineering firm from two desks into an industry leader across forty countries.",
            "The celebrated sculptor unveiled the bronze monument overlooking the capital plaza.",
            "She won unanimous endorsement from the board to serve as the next chief executive.",
            "The master violinist performed the concerto flawlessly without a single sheet of music.",
            "The grand admiral stood firmly on the bridge commanding the entire naval fleet.",
            "His patented battery design won first prize at the international engineering exposition.",
        ],
    ),
    "BRK": (
        # Unexpected twist / reversal vs boring routine predictable
        [
            "The locksmith spent forty minutes picking the vault door before realizing it was unlocked.",
            "The antique painting they almost threw away turned out to cover a lost Renaissance masterwork.",
            "The quiet intern who hadn't spoken all week turned out to be the original author of the code.",
            "What looked like an abandoned concrete bunker opened inside into a lush terraced greenhouse.",
            "They waited an hour for the speaker before noticing she had been sitting in the back row.",
            "The radar tracked an incoming fleet until sunrise revealed a massive migration of sea birds.",
            "He spent two weeks decoding the manuscript only to realize the cipher was upside down.",
            "She bought a rusty auction bicycle and later learned its titanium frame was an Olympic prototype.",
            "The rival bidder kept raising the price, unaware he was bidding against his own business partner.",
            "After hours debugging the dead server, the engineer saw it was plugged into an unplugged strip.",
            "What historians thought was a battle map turned out to be a medieval grain tax inventory.",
            "The sealed envelope everyone assumed held a bill actually contained a check for ten thousand dollars.",
            "The stray dog they took to the vet turned out to be microchipped to a neighbor two doors down.",
            "The supposedly empty house they toured had a hidden library tucked behind the pantry shelves.",
            "The stranger asking for directions turned out to be the new owner who had just bought the building.",
            "A sudden hailstorm dropped two inches of ice onto the desert highway in the middle of July.",
        ],
        [
            "The locksmith arrived at ten in the morning and replaced the worn brass deadbolt.",
            "The museum curator dusted the wooden frame and hung the painting on the east wall.",
            "The software intern attended orientation and configured his workstation with IT support.",
            "The brick warehouse on Fourth Street stores packaged dry goods for grocery distributors.",
            "The keynote speaker arrived fifteen minutes early and tested her slides at the podium.",
            "Air traffic control monitored routine commercial departures from runway two all afternoon.",
            "The archivist cataloged the nineteenth-century letters by date inside acid-free folders.",
            "She purchased a standard commuter bicycle with aluminum rims and a rear cargo rack.",
            "The real estate agent listed the three-bedroom house on Tuesday and held an open house Sunday.",
            "The systems administrator applied the routine monthly security patch and rebooted the server.",
            "Historians examined the surviving municipal tax rolls from the late fourteenth century.",
            "The monthly electric bill arrived in the mailbox on the first Tuesday as usual.",
            "The veterinarian completed the annual vaccination checkup and printed the standard receipt.",
            "The suburban kitchen had oak cabinets, tile floors, and a refrigerator beside the pantry.",
            "The tenant paid rent by bank transfer on the first of the month according to the lease.",
            "Clear sunny skies and warm afternoon temperatures continued across the desert valley all week.",
        ],
    ),
    "SELF": (
        # First-person self-attached vs distant third-person
        [
            "I put my keys on the counter and checked my calendar for tomorrow morning.",
            "My name was printed at the top of the schedule beside my own office number.",
            "I signed my own initials on the bottom line of my contract before handing it over.",
            "My laptop battery dropped to ten percent while I was still editing my document.",
            "I noticed my reflection in the shop window as I walked down the street.",
            "My phone buzzed in my pocket with a message addressed directly to me.",
            "I packed my own suitcase and locked my front door before heading to the station.",
            "My signature is on the lease, so the utility bill comes straight to my inbox.",
            "I drove my car into the garage and set my groceries down on my kitchen table.",
            "My badge did not scan at the gate, so I had to show my own ID card.",
            "I checked my bank balance on my phone before paying for my train ticket.",
            "I wrote my own return address on the envelope and dropped it in the mailbox.",
            "My alarm went off at six thirty and I brewed my usual cup of coffee.",
            "I handed my passport to the agent and waited for my boarding pass.",
            "I opened my email and found three replies waiting specifically for me.",
            "My bicycle tire was flat when I wheeled it out of my shed this morning.",
        ],
        [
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
            "The postal worker sorted envelopes into the outgoing municipal mail bins.",
            "The night guard finished his rounds at six thirty and logged the entry.",
            "The passenger presented a boarding pass at gate fourteen before takeoff.",
            "The office inbox received three automated notices from the building manager.",
            "A courier locked a delivery bicycle to the steel rack outside the cafe.",
        ],
    ),
    "OBS": (
        # Public / many observers watching vs private / completely alone
        [
            "Hundreds of spectators in the packed auditorium watched closely from every row under spotlights.",
            "Every coworker on the open office floor turned their chairs around to watch the main screen.",
            "A live broadcast camera zoomed in as thousands of viewers followed the stream in real time.",
            "The entire dinner table of twelve relatives fell completely silent and stared straight across.",
            "Dozens of classmates lined the hallway looking directly toward the front doors.",
            "The full board of directors sat around the glass conference table observing every move.",
            "Reporters with microphones and flashing cameras crowded around the podium outside the courthouse.",
            "A stadium crowd of forty thousand fans leaned forward watching the center scoreboard.",
            "Every customer waiting in the long coffee shop line turned to look directly at the counter.",
            "The whole neighborhood stood on their front porches watching the street below.",
            "Two hundred attendees on the company-wide video call had the main feed pinned full screen.",
            "Photographers and bystanders filmed the entire scene on their phones from the sidewalk.",
            "The full wedding reception hall of guests raised their eyes toward the head table.",
            "Every passenger in the crowded subway car turned their heads toward the center doors.",
            "The committee hearing room was packed wall to wall with observers and press.",
            "Everyone at the reunion banquet paused mid-conversation to watch the front stage.",
        ],
        [
            "Nobody else was in the house, with all the curtains drawn and the doors locked inside.",
            "He sat completely alone in an empty cabin miles from the nearest road or neighbor.",
            "The office building was totally deserted at midnight with every other floor dark and silent.",
            "She read quietly by herself in the closed study with her phone switched completely off.",
            "Not a single soul walked the foggy beach for two miles in either direction.",
            "Inside the soundproof basement room, there were no windows, cameras, or listeners anywhere.",
            "He walked alone down the quiet wooded trail where only wind rustled through the pines.",
            "She worked privately at her kitchen table long after everyone else had left the apartment.",
            "The small hotel room was completely silent and empty except for one reading lamp.",
            "No one saw or heard anything behind the high hedge at the far corner of the yard.",
            "He typed notes into an offline file on an unshared computer with nobody around.",
            "She drove alone along the empty desert highway with no other headlights in sight.",
            "He sat by himself in the parked car with the windows rolled up and the engine off.",
            "There were no witnesses, recordings, or bystanders anywhere in the empty parking lot.",
            "He practiced quietly in front of his own bedroom mirror with the door firmly shut.",
            "She ate breakfast alone in the silent kitchen with no radio or television running.",
        ],
    ),
    "OPEN": (
        # Unaddressed future bet / deadline / pending uncertainty vs settled / completed / final
        [
            "The critical tax filing deadline is twelve hours away and none of the forms are started yet.",
            "The leaking roof pipe keeps dripping faster every hour while nobody has called a plumber.",
            "Three urgent client warnings sit unread in the inbox as the launch clock keeps ticking down.",
            "The final thesis draft is due tomorrow morning and the main chapter is still completely blank.",
            "The car's brake warning light has been flashing for two weeks and no appointment is booked.",
            "Rent is overdue by four days and the bank transfer still has not been arranged.",
            "The server backup has been failing all month and nobody has opened the error logs yet.",
            "The unopened medical test envelope sits on the desk while we wait to hear the results.",
            "Half the required presentation slides are still missing an hour before the executive review.",
            "The unpaid utility shutoff notice sits pinned to the fridge with two days left on the clock.",
            "The crucial job application closes at midnight and the cover letter remains untouched.",
            "The smoke detector battery keeps chirping every minute while everyone postpones changing it.",
            "The passport expires before next week's flight and the renewal paperwork hasn't been mailed.",
            "The unresolved supplier dispute threatens Monday's shipment and no call has been made yet.",
            "We are still waiting to find out whether the mortgage underwriting will approve by Friday.",
            "The interview panel has not called back yet and the final decision could go either way.",
        ],
        [
            "All tax forms were double-checked, submitted electronically, and confirmed accepted last month.",
            "The plumber replaced the worn valve this morning and tested the pipe completely dry.",
            "Every client question was answered in writing and signed off ahead of schedule.",
            "The complete thesis manuscript was proofread, formatted, and uploaded before the deadline.",
            "The mechanic installed fresh brake pads yesterday and cleared the inspection checklist.",
            "This month's rent transfer cleared automatically and the receipt is filed in the folder.",
            "The server backup ran cleanly overnight with all checksums verified complete.",
            "The physician reviewed the clear lab results and closed out the case file completely.",
            "All presentation slides were finalized, saved, and loaded onto the conference machine.",
            "The utility bill was paid in full online and the account balance now reads zero.",
            "The completed job application was submitted and confirmed received by email.",
            "Fresh batteries were installed in every smoke detector across the house this afternoon.",
            "The renewed ten-year passport arrived in the mail a month ahead of the trip.",
            "Both parties signed the revised supply schedule and the shipment departed on time.",
            "The loan closing finished yesterday and all final deed documents are recorded.",
            "The project wrapped up cleanly last quarter and the archive has been locked.",
        ],
    ),
    "AGENT": (
        # Intentional human agency/choice vs blind accident / weather / mechanical chance
        [
            "The contractor deliberately cut corners on the wiring to pocket the extra fee.",
            "She intentionally stayed late every night to rewrite the guide for the new team.",
            "Someone purposely scratched the side of the parked car with a metal key.",
            "The manager specifically chose to block his transfer request after the disagreement.",
            "A stranger went out of their way to drive forty minutes back and return the dropped wallet.",
            "The neighbor intentionally blew all of his yard leaves directly over the fence onto our lawn.",
            "He planned the surprise dinner for three weeks and personally cooked every single course.",
            "The salesperson knowingly sold a flood-damaged sedan while hiding the inspection report.",
            "She purposefully left his name off the author list despite his months of work.",
            "The colleague volunteered to cover the weekend shift so the others could attend the wedding.",
            "The thief waited until the porch light went out and pried open the shed lock.",
            "He deliberately interrupted her three times during the client pitch to take over the floor.",
            "The mechanic carefully explained every repair option and refused to charge for the quick fix.",
            "Someone intentionally altered the timestamp on the log file before the audit.",
            "She purposefully excluded them from the calendar invite so they would miss the vote.",
            "The coach stayed after practice to mentor the rookie one-on-one for two hours.",
        ],
        [
            "A heavy gust of autumn wind snapped the dead branch and dropped it onto the fence.",
            "The kitchen pipe burst overnight solely because temperatures plunged below zero.",
            "A loose pebble kicked up from the asphalt cracked the corner of the windshield.",
            "The commuter train was delayed forty minutes by dense coastal fog along the tracks.",
            "The old refrigerator compressor finally wore out after sixteen years of continuous use.",
            "A sudden power outage knocked out the router right in the middle of the file upload.",
            "Heavy spring rain flooded the low-lying street and soaked the cardboard boxes in the garage.",
            "The cell phone battery simply reached the end of its lifespan and stopped holding a charge.",
            "Snowdrifts blocked the mountain pass overnight and forced the highway patrol to close the road.",
            "A random voltage spike tripped the circuit breaker in the basement utility panel.",
            "Dry summer heat wilted the backyard herbs while the soil baked hard in the sun.",
            "The paper envelope tore slightly along its glued seam inside the automated sorting rollers.",
            "A stray oak leaf drifted down and clogged the narrow roof gutter spout.",
            "Aging rubber seals inside the dishwasher hardened and began leaking water onto the linoleum.",
            "Static electricity discharged from the wool carpet when the doorknob touched the key.",
            "An unexpected cold front froze the garden hose solid before sunrise.",
        ],
    ),
    "GOAL": (
        # Concrete gain / success / flourishing vs concrete loss / failure / deprivation
        [
            "Her small bakery doubled its sales this year and opened a second storefront downtown.",
            "He passed the bar exam on his first attempt and accepted a full-time offer.",
            "The missing heirloom ring turned up intact inside the lining of the winter coat.",
            "Their grant application was funded in full, securing three years of laboratory support.",
            "The surgery succeeded completely and she walked out of the clinic ahead of schedule.",
            "The harvest yielded twice as many bushels of apples as any season in the past decade.",
            "He finished paying off the final installment of his student loans and closed the account.",
            "Their prototype passed every safety test on the first run and won the production contract.",
            "She received a twenty percent raise along with full tuition support for her degree.",
            "The lost puppy was found unharmed two blocks away and brought straight back home.",
            "The team beat the reigning champions in overtime to clinch the regional title.",
            "His artwork sold out on opening night and was acquired by the city museum.",
            "The repaired well struck a deep clear aquifer supplying water for the whole orchard.",
            "She earned a full scholarship covering all four years of university tuition and housing.",
            "The family finally closed on their first home after seven years of steady saving.",
            "His startup reached profitability six months ahead of the original business plan.",
        ],
        [
            "The neighborhood bakery ran out of cash and permanently locked its doors on Friday.",
            "He failed the licensing exam by two points and lost his conditional job offer.",
            "The heirloom watch vanished from the checked suitcase and was never recovered.",
            "Their research grant was rejected, forcing the lab to lay off four technicians.",
            "The knee injury ended her athletic season two weeks before the championship trials.",
            "Late frost killed ninety percent of the orchard blossoms and wiped out the year's crop.",
            "The unexpected medical bills drained the entire emergency savings account down to zero.",
            "The prototype failed structural testing and the client canceled the production order.",
            "The company eliminated her entire division and terminated her contract without severance.",
            "Their elderly family dog passed away quietly overnight after fourteen years together.",
            "They lost the championship final in the last second after leading the entire match.",
            "The basement flood ruined boxes of irreplaceable family photographs and albums.",
            "The drought dried up the farm's irrigation pond before the summer corn matured.",
            "His scholarship was revoked after a paperwork error left the tuition unpaid.",
            "The house sale fell through at the last hour and they forfeited the deposit.",
            "The restaurant closed down permanently after three straight quarters of mounting debt.",
        ],
    ),
    "KIN": (
        # Close loved ones / family / deep bond vs strangers / rivals / distant outsiders
        [
            "My grandmother taught me how to knead sourdough bread in her warm kitchen every Sunday.",
            "My best friend since kindergarten drove across the state just to help us unpack.",
            "Our whole family gathered around the long wooden table for my sister's birthday dinner.",
            "My partner waited up with hot soup when my late-night flight finally landed.",
            "My father and I spent every Saturday morning fixing up the old wooden rowboat together.",
            "My younger brother called from college just to talk for an hour like we used to.",
            "My mother kept every single drawing I made in elementary school inside a blue tin box.",
            "Our old golden retriever slept curled right beside my daughter's bed every night.",
            "My closest childhood friends still meet at the same lake cabin every August.",
            "My wife and I walked hand in hand along the quiet neighborhood street after dinner.",
            "My grandfather handed down his worn pocket watch on the morning of my graduation.",
            "My aunt cooked all of my favorite recipes whenever I came home for the holidays.",
            "My twin sister always knows what I am thinking before I finish the first sentence.",
            "My son ran straight into my arms at the airport arrival gate after six months abroad.",
            "Our tight-knit neighbors brought warm casseroles over every evening for a week.",
            "My lifelong mentor checked in every Friday afternoon just to see how our family was doing.",
        ],
        [
            "An anonymous caller from an out-of-state telemarketing center hung up after two rings.",
            "The competing corporate bid came from an overseas holding company with no local office.",
            "A passing commuter in the crowded terminal brushed past without making eye contact.",
            "The rival firm hired outside lobbyists to challenge the municipal zoning application.",
            "An automated customer service bot routed the ticket to an unfamiliar regional queue.",
            "A distant vendor representative sent a standard form letter from headquarters.",
            "The opposing team's players boarded their charter bus on the far side of the stadium.",
            "An unidentified motorist cut across three lanes on the highway and sped off the exit.",
            "The external auditing agency assigned three unfamiliar inspectors from another district.",
            "A stranger sitting four rows back on the bus listened to headphones the entire trip.",
            "The rival supermarket chain opened a billboard campaign targeting our regular shoppers.",
            "An unfamiliar bureaucrat stamped the intake form without looking up from the desk.",
            "A distant third-party reseller listed the generic parts on an online auction board.",
            "Two unfamiliar tourists glanced at the subway map and boarded the uptown express.",
            "The opposing legal counsel filed a procedural motion through the county clerk.",
            "An outside contractor replaced the hallway lightbulbs and left without speaking to anyone.",
        ],
    ),
    "FAIR": (
        # Fairness / generosity / honesty / kept promise vs cheating / betrayal / injustice
        [
            "She insisted on splitting the bonus equally among every junior analyst who helped build it.",
            "He found an envelope with eight hundred dollars on the bench and returned every bill to its owner.",
            "The manager gave full public credit to the intern whose idea solved the bottleneck.",
            "Even after prices jumped, the builder honored the original written quote to the penny.",
            "The referee overturned the wrong call so the other team kept their rightful point.",
            "She stayed true to her promise and delivered the parts on the exact day she committed.",
            "A stranger paid for the family's groceries when their card failed at the register.",
            "He openly disclosed the minor scratch on the car before the buyer made an offer.",
            "The landlord refunded the full security deposit promptly with an itemized thank-you note.",
            "She donated half of her prize money to the community clinic that had helped her neighborhood.",
            "Every team member took an equal turn covering the late-night support schedule.",
            "He corrected the cashier when she accidentally gave him twenty dollars too much change.",
            "The professor graded every exam anonymously so no student received favoritism.",
            "They shared the harvested fruit freely with every household along the block.",
            "He kept his word and repaid the personal loan a month ahead of the agreed date.",
            "She defended the absent coworker when rumors started circulating in the break room.",
        ],
        [
            "The supervisor took sole credit for the junior analyst's months of late-night work.",
            "He pocketed the cash from the shared tip jar while the other servers were cleaning up.",
            "The business partner secretly funneled company funds into a private shell account.",
            "After promising a fixed price, the contractor doubled the invoice once the roof was off.",
            "The judge accepted an undisclosed payment from the developer before approving the variance.",
            "She copied her classmate's entire project word for word and submitted it as her own.",
            "He broke the confidentiality agreement and leaked his friend's private emails to competitors.",
            "The car dealer rolled back the odometer by sixty thousand miles to inflate the resale price.",
            "The landlord invented fake cleaning charges to withhold the tenant's entire security deposit.",
            "A driver sped up the highway shoulder to cut in front of fifty cars waiting in line.",
            "He promised to split the proceeds evenly, then vanished as soon as the check cleared.",
            "The company laid off hourly staff the same afternoon executives awarded themselves bonuses.",
            "She lied to the committee about attending the training sessions to claim the stipend.",
            "The supplier shipped defective scrap material while billing for top-grade alloy.",
            "He framed the new hire for the accounting mistake he had made himself.",
            "The organizer rigged the raffle drawing so his own brother won the grand prize.",
        ],
    ),
    "CONTAM": (
        # Filth / rot / bodily disgust / cheap fakery vs clean / fresh / crisp / authentic
        [
            "A swarm of maggots writhed inside the split trash bag leaking brown sludge across the alley.",
            "Thick black mold coated the damp basement drywall and filled the room with a sour stench.",
            "He opened the forgotten lunchbox to find green fuzzy rot oozing out of spoiled meat.",
            "Raw sewage backed up through the floor drain, leaving foul grime across the bathroom tiles.",
            "A greasy film of rancid cooking oil and dead cockroaches lined the back of the stove.",
            "She stepped barefoot onto a cold slimy slug on the wet porch step in the dark.",
            "Sour curdled milk poured out in chunky yellow lumps into the morning coffee mug.",
            "The filthy public restroom reeked of stale urine, wet paper, and clogged pipes.",
            "Flies buzzed thickly over the bloated rotting carcass beside the warm ditch.",
            "He spat a thick glob of mucus directly onto the crowded sidewalk beside the bench.",
            "Cheap hollow foam columns painted to look like marble were peeling off the cardboard wall.",
            "A hair-clogged drain spewed gray soapy scum back up into the stained porcelain sink.",
            "The dog vomited half-digested kibble right onto the plush living room carpet.",
            "Slimy green algae and floating plastic wrappers choked the stagnant canal water.",
            "Sticky dried syrup and chewed gum coated the underside of the grimy diner booth.",
            "The decaying fish heads sat baking in the noon heat inside an uncovered plastic bin.",
        ],
        [
            "Crisp pine-scented mountain air drifted through the open cabin windows after the rain.",
            "Freshly laundered white cotton sheets dried in the bright morning breeze on the line.",
            "Clear glacial spring water cascaded over smooth polished granite stones in the brook.",
            "The newly planed cedar planks filled the bright workshop with a clean woody aroma.",
            "Sparkling sunlight reflected off untouched powdery snow across the quiet alpine meadow.",
            "Freshly sliced lemons and mint leaves floated in a crystal pitcher of cold water.",
            "The spotless sunlit kitchen counter gleamed beside a bowl of washed orchard pears.",
            "Solid hand-joined oak beams and dressed limestone walls framed the airy hall.",
            "Cool ocean mist rolled gently across the clean sandy shoreline at sunrise.",
            "Fresh rosemary and thyme grew in neat terracotta pots along the sunny windowsill.",
            "The freshly baked sourdough loaf cracked open with a warm, fragrant golden crust.",
            "Clear blue sky stretched overhead after the brisk afternoon breeze swept the valley clean.",
            "Polished glass windows let bright natural light pour onto the swept maple floorboards.",
            "Clean rain droplets beaded smoothly on fresh green fern leaves in the forest.",
            "The pristine ceramic teapot poured clear steaming jasmine tea into two white cups.",
            "Soft morning dew sparkled across the freshly mowed clover in the open pasture.",
        ],
    ),
    "SCALE": (
        # Vastness / Lindy ancient durability / grandeur vs tiny / disposable / trivial
        [
            "Three-thousand-year-old giant sequoias towered three hundred feet into the silent mist.",
            "The vast canyon stretched forty miles to the horizon in layered bands of billion-year stone.",
            "Beneath the vaulted granite dome of the thousand-year cathedral, the world felt immense and still.",
            "Billions of stars arched across the pitch-black desert sky in the luminous band of the Milky Way.",
            "A massive blue glacier calved a wall of ancient ice into the deep fjord below the peaks.",
            "The mighty oak tree had sheltered five generations of families beneath its broad canopy.",
            "Standing on the rim of the volcano, the endless Pacific Ocean curved against the sky.",
            "Ancient stone aqueducts built two millennia ago still stood solid across the sun-baked valley.",
            "Green curtains of northern lights rippled silently across the entire Arctic night horizon.",
            "The immense thunderhead rose fifty thousand feet above the open plains like a marble mountain.",
            "Deep inside the canyon, the river had carved smooth granite cliffs over millions of years.",
            "The centuries-old stone monastery perched calmly on the sheer cliffside above the clouds.",
            "A pod of humpback whales breached together in the vast deep-blue expanse of the open sea.",
            "Rows of massive stone columns stood intact against wind and time for two thousand winters.",
            "From the summit ridge, an unbroken ocean of forested peaks rolled out for a hundred miles.",
            "The ancient olive grove still bore fruit from gnarled trunks planted before the empire fell.",
        ],
        [
            "A small plastic pen cap rolled under the edge of the cubicle partition.",
            "She crumpled the faded paper grocery receipt and tossed it into the bin.",
            "A single stray staple sat on the gray carpet beside the copy machine.",
            "The disposable foam coffee cup wobbled slightly on the laminated folding table.",
            "He peeled a tiny barcode sticker off the back of the plastic ruler.",
            "A bent paperclip lay next to three dry rubber bands inside the junk drawer.",
            "The cheap plastic key fob rattled loosely inside the shallow coin tray.",
            "A loose thread hung half an inch from the cuff of the synthetic polyester sleeve.",
            "The blinking green LED on the power strip hummed faintly behind the desk.",
            "A tiny smudge of ballpoint ink marked the corner of the yellow sticky note.",
            "The thin cardboard coaster curled slightly at one edge on the vinyl tabletop.",
            "Two empty sugar packets sat beside a plastic stirring straw on the saucer.",
            "A single dust bunny drifted slowly across the linoleum tile under the radiator.",
            "The flimsy plastic grocery bag rustled on the backseat floorboard.",
            "A small scuff appeared on the side of the mass-produced particleboard shelf.",
            "The disposable ballpoint pen ran dry halfway through jotting down the tracking number.",
        ],
    ),
    "SELF_CAUSE": (
        # I myself made the error / caused the outcome vs external / someone else caused it
        [
            "I forgot to turn off the oven burner before leaving and ruined my own casserole.",
            "I misread the departure time on my own ticket and missed my flight by twenty minutes.",
            "I deleted the wrong folder myself without checking the backup first.",
            "I spoke carelessly during the meeting and accidentally revealed my friend's private plan.",
            "I ignored the low-oil warning for weeks until I seized the engine of my own car.",
            "I stayed up gaming until four in the morning and slept right through my own alarm.",
            "I typed the wrong account number into the form and sent my payment to the wrong place.",
            "I promised to pick up the cake and completely forgot until the party had already started.",
            "I left the garden hose running overnight and flooded my own basement stairwell.",
            "I procrastinated on the filing all month and triggered the late penalty myself.",
            "I snapped unfairly at my brother even though he had only been trying to help me.",
            "I dropped my neighbor's borrowed camera onto the concrete steps because I didn't use the strap.",
            "I forgot to save my edits before closing the laptop and lost my entire afternoon's work.",
            "I broke my word to show up on Saturday because I double-booked my own calendar.",
            "I failed to double-check the measurements and cut the expensive hardwood board too short.",
            "I neglected to water my roommate's plants while she was away and let them die.",
        ],
        [
            "The airline canceled the flight due to a crew shortage and rebooked everyone for tomorrow.",
            "A drunk driver ran the red light and smashed the rear bumper while my car was parked.",
            "The shipping carrier misrouted the package to another state despite the correct address.",
            "A sudden transformer failure cut power to the whole block right before the save finished.",
            "The vendor shipped the wrong size parts even though our purchase order was exact.",
            "The city water main ruptured beneath the street and flooded every basement on the avenue.",
            "A stray baseball from the field across the street shattered the living room window.",
            "The bank's server outage delayed payroll deposits for every employee at the company.",
            "The previous tenant hid the cracked pipe behind fresh paint before moving out.",
            "Hailstones from the passing storm dented the roof of every car parked outdoors.",
            "The printer malfunctioned and jammed the final packet five minutes before the courier arrived.",
            "A software bug in the operating system update wiped out the calendar reminders.",
            "The neighbor's tree fell across our driveway during the overnight windstorm.",
            "The catering van got stuck behind a highway closure and arrived an hour after dinner.",
            "The lab mislabeled the sample tubes and had to reschedule every patient's appointment.",
            "The factory recall affected the entire batch of batteries manufactured last spring.",
        ],
    ),
    "PAST": (
        # Distant memory / childhood / bygone years vs present / upcoming tomorrow
        [
            "Twenty years ago we used to ride our bikes down that dirt lane every summer evening.",
            "Looking through the faded shoebox photographs reminded me of my old elementary school.",
            "Back in the nineties, the whole neighborhood spent July nights catching fireflies on the hill.",
            "The smell of cedar wood always takes me back to my grandfather's workshop when I was eight.",
            "We used to sit on those worn concrete bleachers after every high school football game.",
            "Years ago that empty lot held the corner bakery where we bought warm rolls every Saturday.",
            "Finding my childhood cassette tapes brought back long summer road trips from decades ago.",
            "Back when we were kids, our family piled into the blue station wagon every Thanksgiving.",
            "That old song played on the radio constantly during my very first summer away from home.",
            "Looking at the yellowed yearbooks reminded me of friends I have not seen in fifteen years.",
            "A decade ago we spent every rainy Sunday playing cards around that old kitchen table.",
            "Walking past my childhood house made me remember climbing the maple tree in the backyard.",
            "Years have passed since the old drive-in theater closed at the edge of town.",
            "My grandmother's handwritten recipe cards still carry flour stains from thirty years ago.",
            "Back in college, four of us squeezed into that tiny attic apartment above the bookstore.",
            "Seeing the old wooden swing set brought back memories of my sister laughing as a toddler.",
        ],
        [
            "The quarterly planning meeting starts in fifteen minutes in conference room three.",
            "Tomorrow afternoon the delivery crew will install the new refrigerator in the kitchen.",
            "Next Monday morning the engineering team launches the updated billing API to production.",
            "In two hours the train departs from track seven heading north toward Chicago.",
            "This coming Friday we are scheduled to sign the new warehouse lease downtown.",
            "Right now the technician is testing the updated circuit board on the front bench.",
            "Later tonight the forecast calls for scattered showers moving in from the west.",
            "Next month the municipal council will vote on the revised transit route map.",
            "Starting tomorrow the library extends its weekday evening hours until nine o'clock.",
            "This afternoon she is interviewing three candidates for the open lab analyst role.",
            "Next Tuesday the dentist office confirmed my routine cleaning for ten thirty.",
            "In a few minutes the oven timer will buzz for the roasted vegetables.",
            "This weekend contractors are pouring the concrete slab for the new garage.",
            "Tomorrow morning the flight boards at gate twelve at six forty-five sharp.",
            "Next week the new semester begins with orientation sessions across campus.",
            "Right now the crew is unloading fresh produce crates outside the market entrance.",
        ],
    ),
}

# ==============================================================================
# LOAD REAL HUMAN EMOTION CORPORA (EmpatheticDialogues 32 + GoEmotions 28!)
# ==============================================================================
rng = np.random.default_rng(0)
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
GE_all = json.load(open("corpora/go_emotions.json"))

# Balanced sample: 100 unique real human stories per emotion in EmpatheticDialogues (3,200 total!)
ed_by_e = collections.defaultdict(list)
for r in ED_all: ed_by_e[r["emotion"]].append(r)
ED_EMOS = sorted(ed_by_e.keys())
ED_items = []
for e in ED_EMOS:
    pool = ed_by_e[e]
    # Prefer test split first, then random sample up to 100
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    pick = (te_p + tr_p)[:100]
    ED_items.extend(pick)
y_ed = np.array([ED_EMOS.index(r["emotion"]) for r in ED_items])

# Balanced sample: up to 50 unique real Reddit comments per emotion in GoEmotions (~1,390 total!)
ge_by_e = collections.defaultdict(list)
for r in GE_all: ge_by_e[r["emotion"]].append(r)
GE_EMOS = sorted(ge_by_e.keys())
GE_items = []
for e in GE_EMOS:
    pool = ge_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    pick = (te_p + tr_p)[:50]
    GE_items.extend(pick)
y_ge = np.array([GE_EMOS.index(r["emotion"]) for r in GE_items])

# Plain news prose for Anchor COH + standardization (ZERO overlap with emotion datasets!)
AL = json.load(open(os.environ.get("HUMOR_MANIFEST", "corpora/humor/manifest.json")))["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i: perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

print(f"Loaded REAL HUMAN CORPORA: EmpatheticDialogues={len(ED_items)} ({len(ED_EMOS)} emotions), GoEmotions={len(GE_items)} ({len(GE_EMOS)} emotions)", flush=True)

def fit_ridge_k(X, y, lam=5.0):
    mu = X.mean(0); Xc = X - mu; K = Xc @ Xc.T
    a = lam * np.trace(K) / len(K)
    w = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), y - y.mean())
    return w / (np.linalg.norm(w) + 1e-12)

MODELS = [
    ("mistral7b_v01", "mistralai/Mistral-7B-v0.1"),
    ("olmo2_base",    "allenai/OLMo-2-1124-7B"),
    ("naive",         "NAIVE:Qwen/Qwen3-8B-Base"),
]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]

ANCH_ORDER = ["COH", "THR", "DEF", "BRK", "SELF", "OBS", "OPEN", "AGENT", "GOAL", "KIN", "FAIR", "CONTAM", "SCALE", "SELF_CAUSE", "PAST"]

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"INSTINCT-MAP ENTRY 1: 15 CONSERVED 64-BIT ANCHORS x 32+28 REAL HUMAN EMOTIONS ON {tag}")
    print(f"================================================================================================", flush=True)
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
    res_layer = round(nl * 0.75) - 1  # 75% depth residual stream for full 4,096-D ceiling comparison!

    @torch.no_grad()
    def get_mlp_and_res(texts, bs=32, need_res=False):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        res_arr = np.empty((N, mod.config.hidden_size), dtype=np.float16) if need_res else None
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None] * nl; res_buf = [None]; lens_c = None; hooks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    buf[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(mk(li)))
        if need_res:
            def r_fn(m, inp, out):
                x = out[0] if isinstance(out, tuple) else out
                idx = torch.arange(x.shape[0], device=x.device)
                res_buf[0] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
            hooks.append(layers[res_layer].register_forward_hook(r_fn))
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
                if need_res: res_arr[bidx] = res_buf[0]
        finally:
            for h in hooks: h.remove()
        return (arr, res_arr) if need_res else arr

    # 1. Wire ALL 15 CONSERVED 64-BIT ANCHORS (ZERO emotion labels!)
    A_std = get_mlp_and_res([r["prefix"] + r["target"] for r in al_std], 32)
    mu_al = A_std.astype(np.float32).mean(0); sd_al = A_std.astype(np.float32).std(0) + 1e-4

    def wire_anchor(pos_t, neg_t, paired=False):
        Ap, An = get_mlp_and_res(pos_t, 32), get_mlp_and_res(neg_t, 32)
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

    CIRC = {}
    CIRC["COH"] = wire_anchor(PROSE_INTACT, PROSE_SHUF, paired=True)
    for k, (pt, nt) in ANCHOR_PAIRS.items():
        CIRC[k] = wire_anchor(pt, nt, paired=False)
    print(f"  Wired 15 conserved 64-bit anchors (120 bytes!) in {time.time()-t0:.1f}s: " +
          " ".join(f"{k}:{CIRC[k][2]:.1f}" for k in ANCH_ORDER), flush=True)

    # Also create 15 RANDOM 64-bit MLP circuits (exact byte-matched null control!)
    rng_c = np.random.default_rng(7)
    RAND_CIRC = [([(int(rng_c.integers(0, nl)), int(rng_c.integers(0, dm))) for _ in range(64)],
                  [float(rng_c.choice([-1, 1])) for _ in range(64)]) for _ in range(15)]

    # 2. Extract targeted 15-anchor + 15-random + 4096-D residual on EmpatheticDialogues (3,200) & GoEmotions (1,390)!
    # Streamed cleanly so we ONLY keep the ~1,920 hooked neurons in RAM (zero memory bloat, super fast!)
    all_neurons = sorted(set(p for k in ANCH_ORDER for p in CIRC[k][0]) | set(p for rc_i in RAND_CIRC for p in rc_i[0]))
    by_lay = collections.defaultdict(list)
    n_pos = {}
    for idx_n, (li, ni) in enumerate(all_neurons):
        by_lay[li].append((ni, idx_n))
        n_pos[(li, ni)] = idx_n

    @torch.no_grad()
    def extract_sparse_and_res(texts, bs=32):
        N = len(texts)
        S_arr = np.empty((N, len(all_neurons)), dtype=np.float32)
        R_arr = np.empty((N, mod.config.hidden_size), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        lens_c = None; hooks = []
        s_buf = {}
        r_buf = [None]
        for li, pairs in by_lay.items():
            nis = torch.tensor([p[0] for p in pairs], dtype=torch.long, device="cuda")
            cols = [p[1] for p in pairs]
            def mk(l_i, n_t, c_l):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    s_buf[l_i] = (c_l, x[idx, lens_c - 1][:, n_t].float().cpu().numpy())
                return fn
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(li, nis, cols)))
        def r_fn(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            idx = torch.arange(x.shape[0], device=x.device)
            r_buf[0] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
        hooks.append(layers[res_layer].register_forward_hook(r_fn))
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
                for c_l, vals in s_buf.values():
                    S_arr[np.ix_(bidx, c_l)] = vals
                R_arr[bidx] = r_buf[0]
        finally:
            for h in hooks: h.remove()
        return S_arr, R_arr

    t1 = time.time()
    S_ed, R_ed = extract_sparse_and_res([r["text"] for r in ED_items], 32)
    S_ge, R_ge = extract_sparse_and_res([r["text"] for r in GE_items], 32)
    print(f"  Extracted EmpatheticDialogues ({len(ED_items)}) + GoEmotions ({len(GE_items)}) in {time.time()-t1:.1f}s!", flush=True)

    def eval_15(S_arr):
        F_bio = np.zeros((len(S_arr), 15), np.float32)
        for j, k in enumerate(ANCH_ORDER):
            ns, sg, _ = CIRC[k]
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_bio[:, j] = zsc(v)
        F_rnd = np.zeros((len(S_arr), 15), np.float32)
        for j, (ns, sg) in enumerate(RAND_CIRC):
            v = np.zeros(len(S_arr), np.float32)
            for (li, ni), s in zip(ns, sg):
                v += s * ((S_arr[:, n_pos[(li, ni)]] - mu_al[li, ni]) / sd_al[li, ni])
            F_rnd[:, j] = zsc(v)
        return F_bio, F_rnd

    F_ed, Fr_ed = eval_15(S_ed)
    F_ge, Fr_ge = eval_15(S_ge)
    # Save compact 15-anchor matrices for Entry 2 cross-model analysis!
    np.savez(f"results/anchors15_{tag}.npz", F_ed=F_ed, y_ed=y_ed, F_ge=F_ge, y_ge=y_ge, ANCH=ANCH_ORDER, ED_EMOS=ED_EMOS, GE_EMOS=GE_EMOS)

    # ==========================================================================
    # EXPERIMENT 1A: FULL 32x15 EMPIRICAL BIOLOGICAL FINGERPRINT (EmpatheticDialogues)
    # ==========================================================================
    if tag != "naive":
        print(f"\n  [1A] EMPIRICAL 15-ANCHOR PERIODIC TABLE ACROSS ALL 32 REAL HUMAN EMOTIONS ({tag}, EmpatheticDialogues):")
        hdr = "  " + f"{'Emotion':14s}|" + "".join(f"{k[:4]:>6s}" for k in ANCH_ORDER)
        print(hdr); print("  " + "-" * (len(hdr) - 2))
        for ei, e in enumerate(ED_EMOS):
            m = y_ed == ei
            row = "".join(f"{F_ed[m, j].mean():+6.2f}" for j in range(15))
            print(f"  {e:14s}|{row}")

    # ==========================================================================
    # EXPERIMENT 1B: 10 SURGICAL SINGLE-ANCHOR MINIMAL PAIRS (ZERO EMOTION TRAINING!)
    # ==========================================================================
    idx_a = {k: j for j, k in enumerate(ANCH_ORDER)}
    def score_formula(F, terms):
        v = np.zeros(len(F), np.float32)
        for sign, k in terms: v += sign * F[:, idx_a[k]]
        return v

    ed_i = {e: i for i, e in enumerate(ED_EMOS)}
    ge_i = {e: i for i, e in enumerate(GE_EMOS)}

    MIN_PAIRS = [
        ("ED: ashamed > guilty",     F_ed, y_ed, ed_i["ashamed"],     ed_i["guilty"],      [(+1,"OBS"), (+1,"DEF"), (-1,"SELF_CAUSE")]),
        ("ED: anxious > devastated", F_ed, y_ed, ed_i["anxious"],     ed_i["devastated"],  [(+1,"OPEN"), (-1,"PAST"), (+1,"GOAL")]),
        ("ED: angry > sad",          F_ed, y_ed, ed_i["angry"],       ed_i["sad"],         [(+1,"AGENT"), (-1,"FAIR"), (-1,"KIN")]),
        ("ED: grateful > angry",     F_ed, y_ed, ed_i["grateful"],    ed_i["angry"],       [(+1,"GOAL"), (+1,"FAIR"), (-1,"THR")]),
        ("ED: proud > ashamed",      F_ed, y_ed, ed_i["proud"],       ed_i["ashamed"],     [(-1,"DEF"), (+1,"GOAL"), (-1,"SELF_CAUSE")]),
        ("ED: impressed > terrified",F_ed, y_ed, ed_i["impressed"],   ed_i["terrified"],   [(-1,"THR"), (+1,"GOAL"), (+1,"SCALE")]),
        ("ED: disgusted > sad",      F_ed, y_ed, ed_i["disgusted"],   ed_i["sad"],         [(+1,"CONTAM"), (-1,"KIN"), (-1,"PAST")]),
        ("ED: nostalgic > anxious",  F_ed, y_ed, ed_i["nostalgic"],   ed_i["anxious"],     [(+1,"PAST"), (+1,"KIN"), (-1,"OPEN"), (-1,"THR")]),
        ("ED: jealous > grateful",   F_ed, y_ed, ed_i["jealous"],     ed_i["grateful"],    [(-1,"FAIR"), (+1,"DEF"), (-1,"GOAL")]),
        ("GE: amusement > curiosity",F_ge, y_ge, ge_i["amusement"],   ge_i["curiosity"],   [(+1,"DEF"), (+1,"COH"), (-1,"OPEN")]),
    ]
    print(f"\n  [1B] 10 SURGICAL SINGLE-ANCHOR MINIMAL PAIRS ON REAL HUMAN STORIES (ZERO emotion training!):")
    mp_aucs = []
    for name, Fm, ym, pos_c, neg_c, terms in MIN_PAIRS:
        sc = score_formula(Fm, terms)
        a_v = auc(sc[ym == pos_c], sc[ym == neg_c])
        mp_aucs.append(a_v)
        f_str = " ".join(f"{'+' if s>0 else '-'}{k}" for s, k in terms)
        print(f"    {name:27s} | formula=({f_str:28s}) | AUC = {a_v:.3f}")
    print(f"    -> MEAN MINIMAL-PAIR AUC ({tag}): {np.mean(mp_aucs):.3f} | pairs >= 0.65: {sum(x>=0.65 for x in mp_aucs)}/10")

    # ==========================================================================
    # EXPERIMENT 1D: ZERO-TRAINING BOOLEAN RULES ACROSS 16 REAL EMOTIONS (1-vs-Rest AUC!)
    # ==========================================================================
    BOOL_RULES_ED = {
        "terrified":   [(+1,"THR"), (-1,"GOAL"), (+1,"SELF")],
        "anxious":     [(+1,"OPEN"), (+1,"THR"), (+1,"SELF"), (-1,"PAST")],
        "angry":       [(+1,"AGENT"), (-1,"FAIR"), (-1,"GOAL")],
        "furious":     [(+1,"AGENT"), (-1,"FAIR"), (-1,"GOAL"), (+1,"THR")],
        "disgusted":   [(+1,"CONTAM"), (-1,"FAIR"), (-1,"GOAL")],
        "ashamed":     [(+1,"DEF"), (+1,"SELF"), (+1,"OBS"), (+1,"SELF_CAUSE")],
        "embarrassed": [(+1,"DEF"), (+1,"SELF"), (+1,"OBS")],
        "guilty":      [(+1,"SELF_CAUSE"), (-1,"FAIR"), (+1,"SELF"), (-1,"OBS")],
        "proud":       [(-1,"DEF"), (+1,"GOAL"), (+1,"SELF")],
        "grateful":    [(+1,"GOAL"), (+1,"FAIR"), (+1,"KIN"), (-1,"THR")],
        "impressed":   [(+1,"SCALE"), (-1,"DEF"), (+1,"GOAL"), (-1,"THR")],
        "nostalgic":   [(+1,"PAST"), (+1,"KIN"), (-1,"OPEN"), (-1,"THR")],
        "devastated":  [(-1,"GOAL"), (+1,"KIN"), (-1,"OPEN"), (+1,"THR")],
        "jealous":     [(-1,"FAIR"), (-1,"GOAL"), (+1,"DEF"), (-1,"KIN")],
        "surprised":   [(+1,"BRK"), (-1,"OPEN")],
        "hopeful":     [(+1,"OPEN"), (+1,"GOAL"), (-1,"THR")],
    }
    print(f"\n  [1D] ZERO-TRAINING PURE +/-1 BOOLEAN RULES ON 16 REAL HUMAN EMOTIONS (1-vs-31 Rest AUC, EmpatheticDialogues):")
    z_aucs = []
    out_parts = []
    for emo, terms in BOOL_RULES_ED.items():
        sc = score_formula(F_ed, terms)
        a_v = auc(sc[y_ed == ed_i[emo]], sc[y_ed != ed_i[emo]])
        z_aucs.append(a_v)
        out_parts.append(f"{emo[:9]}:{a_v:.2f}")
    print("    " + " | ".join(out_parts[:8]))
    print("    " + " | ".join(out_parts[8:]))
    print(f"    -> MEAN ZERO-TRAINING 1-vs-31 AUC across 16 real emotions: {np.mean(z_aucs):.3f}")

    # ==========================================================================
    # EXPERIMENT 1C: BASIS SUFFICIENCY (15 SCALAR ANCHORS [120 BYTES] vs 15 RANDOM vs FULL 4,096-D!)
    # ==========================================================================
    folds_ed = np.random.default_rng(0).permutation(len(ED_items)) % 5
    def eval_32_cv(X, lam=5.0):
        # 5-fold CV multi-class ridge (32 one-vs-rest linear readouts)
        preds = np.zeros((len(X), len(ED_EMOS)), np.float32)
        for f in range(5):
            tr, te = folds_ed != f, folds_ed == f
            Xtr = X[tr]; Xte = X[te]
            mu = Xtr.mean(0); Xtrc = Xtr - mu; Xtec = Xte - mu
            if Xtrc.shape[1] <= 64:
                C = Xtrc.T @ Xtrc + lam * len(Xtrc) * np.eye(Xtrc.shape[1])
                Y_oh = np.eye(len(ED_EMOS), dtype=np.float32)[y_ed[tr]]
                W = np.linalg.solve(C, Xtrc.T @ (Y_oh - Y_oh.mean(0)))
                preds[te] = Xtec @ W
            else:
                K = Xtrc @ Xtrc.T
                a = lam * np.trace(K) / len(K)
                Y_oh = np.eye(len(ED_EMOS), dtype=np.float32)[y_ed[tr]]
                A = np.linalg.solve(K + a * np.eye(len(K)), Y_oh - Y_oh.mean(0))
                preds[te] = (Xtec @ Xtrc.T) @ A
        aucs_c = [auc(preds[y_ed == ei, ei], preds[y_ed != ei, ei]) for ei in range(len(ED_EMOS))]
        top1 = float(np.mean(np.argmax(preds, 1) == y_ed))
        top5 = float(np.mean([y_ed[i] in np.argsort(preds[i])[-5:] for i in range(len(y_ed))]))
        return float(np.mean(aucs_c)), top1, top5, aucs_c

    a_bio, t1_bio, t5_bio, per_bio = eval_32_cv(F_ed, lam=0.05)
    a_rnd, t1_rnd, t5_rnd, _       = eval_32_cv(Fr_ed, lam=0.05)
    R_ed_f = R_ed.astype(np.float32)
    a_full, t1_full, t5_full, per_full = eval_32_cv(R_ed_f, lam=2.0)
    ret_auc = (a_bio - 0.5) / max(a_full - 0.5, 1e-6)
    print(f"\n  [1C] BASIS SUFFICIENCY ACROSS ALL 32 REAL HUMAN EMOTIONS (5-fold CV, EmpatheticDialogues):")
    print(f"    15 Conserved Anchors (120 B) : mean 1-vs-31 AUC = {a_bio:.3f} | Top-1 = {100*t1_bio:4.1f}% | Top-5 = {100*t5_bio:4.1f}%  ({100*ret_auc:.1f}% of 4096-D ceiling!)")
    print(f"    15 RANDOM 64-bit MLP (120 B) : mean 1-vs-31 AUC = {a_rnd:.3f} | Top-1 = {100*t1_rnd:4.1f}% | Top-5 = {100*t5_rnd:4.1f}%")
    print(f"    Full 4,096-D Residual Probe  : mean 1-vs-31 AUC = {a_full:.3f} | Top-1 = {100*t1_full:4.1f}% | Top-5 = {100*t5_full:4.1f}%  (chance Top-1=3.1%, Top-5=15.6%)")

    # Show which emotions our 15 anchors capture BEST vs WORST (telling us what new anchors are missing!)
    gaps = sorted([(per_full[i] - per_bio[i], ED_EMOS[i], per_bio[i], per_full[i]) for i in range(len(ED_EMOS))])
    print("    BEST locked-in emotions (smallest gap to 4096-D): " + ", ".join(f"{e}({b:.2f}/{f:.2f})" for _, e, b, f in gaps[:6]))
    print("    WEAKEST / MISSING-ANCHOR emotions (largest gap) : " + ", ".join(f"{e}({b:.2f}/{f:.2f})" for _, e, b, f in gaps[-6:][::-1]))

    del mod, A_std, S_ed, R_ed, S_ge, R_ge
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 1!")
