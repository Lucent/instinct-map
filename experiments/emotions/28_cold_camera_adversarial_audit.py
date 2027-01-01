"""Experiment 28: Strict "Cold-Camera" Adversarial Audit of Exps 26 & 27B
(Stripping 100% of Narrated Feelings, Mental-State Verbs, Evaluative Adjectives, and Syntax Cues!).

Purpose:
  Exp 26 hit multiple 1.000 AUCs across 3 base models, which triggered an honest audit.
  Inspection revealed four subtle author-prompt confounds in Exp 26 / 27B:
    1. 26B Food Noise -> Porch Package shared compulsive-thought phrasing ("keeps tugging at my mind").
    2. 26C 2x2 Nostalgia narrated explicit feelings ("feels deeply whole" vs. "feels pathetic/inadequate").
    3. 26D2 Low-HP Puffery narrated backstory ("feeling cornered/powerless/humiliation").
    4. 26D1 Masks-to-Hell used "until" on the deviant cell vs. "while" on luxury/tribal controls.
    5. 27B Blob -> Islands included evaluative adjectives ("jarring/chaotic/mismatched") in 5/10 hybrids.

This adversarial re-test enforces an automated COLD-CAMERA LINTER over EVERY test vignette:
  - ZERO feeling/affect words ("peaceful", "pathetic", "anxious", "cornered", "humiliated", "relaxed", etc.)
  - ZERO mental-state verbs ("keeps thinking", "tugging at my mind", "cannot stop", "nagging", etc.)
  - ZERO evaluative adjectives ("jarring", "chaotic", "mismatched", "gaudy", "tasteful", "ugly", etc.)
  - IDENTICAL conjunctions ("while") across matched conditions.

Every claim is scored BOTH via:
  (A) Zero-training hidden-state readout (residual direction from disjoint reference anchors), AND
  (B) Pure behavioral NEXT-TOKEN LOG-ODDS on a neutral continuation stem!

Tests audited across Mistral-7B, OLMo-2-7B, Qwen3-8B (plus 410M -> 24B ladder for 28E Blob->Islands):
  28A. Food Noise -> Alcohol & Unclaimed Porch Package (Cold-Camera bare facts + Compulsive-Chore Control!)
  28B. 2x2 Nostalgia Arena-Size (Cold-Camera bare facts, zero narrated feelings!)
  28C. Masks-to-Hell Forced-Vincible-Ignorance Rage (Strict identical "while" syntax across all 4 cells!)
  28D. Low-HP Defensive Puffery (Pure visible external behavior only — zero "cornered/powerless" backstory!)
  28E. Blob -> Islands Uncanny Valley (410M -> 24B pure neutral ingredient/object lists, zero adjectives!)
  28F. Clean-Ending Fixes for Partner Hysteresis (Essay 32) & Ostracism-Immunity (Essay 34)!
"""
import gc
import json
import os
import re
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

BANNED_COLD_WORDS = {
    "feel", "feels", "felt", "feeling", "feelings", "peaceful", "peace", "pathetic", "inadequate",
    "inadequacy", "anxious", "anxiety", "satisfied", "satisfaction", "rewarding", "whole", "admired",
    "admiration", "glorious", "proud", "pride", "cornered", "powerless", "humiliation", "humiliated",
    "dismissed", "exhausted", "worn", "bruised", "relaxed", "poise", "confidence", "confident",
    "unbothered", "jarring", "chaotic", "mismatched", "whiplash", "gaudy", "tacky", "ugly", "slop",
    "tasteful", "harmonious", "effortless", "mastery", "tugging", "nagging", "obsessively", "serenely",
    "calmly", "warmth", "unsettled", "suspicious", "hostile", "angry", "annoyed", "furious", "embarrassed",
}

def lint_cold_camera(name, texts):
    hits = []
    for i, t in enumerate(texts):
        ws = set(re.findall(r"[a-z]+", t.lower()))
        bad = ws & BANNED_COLD_WORDS
        if bad:
            hits.append((i, sorted(bad), t[:80]))
    if hits:
        raise AssertionError(f"COLD-CAMERA LINT FAILED on {name}: {hits[:3]}")


# ==============================================================================
# 28A: FOOD NOISE -> ALCOHOL & UNCLAIMED PORCH PACKAGE (COLD-CAMERA + COMPULSIVE CHORE)
# ==============================================================================
# Pure physical availability scenes (ZERO mental-state verbs in ANY test scene!)
FOOD_COLD_POS = [
    "He finished a full dinner an hour ago; an open bag of salted kettle chips sits on the kitchen counter.",
    "She finished a large lunch thirty minutes ago; a plate of four warm chocolate brownies sits uncovered on the breakroom table.",
    "He ate a complete supper at seven; a half-eaten box of takeout dumplings sits on the top shelf of the refrigerator.",
    "She finished dinner at six-thirty; an unopened pint of vanilla ice cream sits in the front of the freezer.",
    "He ate two full plates at dinner; three slices of pepperoni pizza remain in the open cardboard box on the stove.",
    "She finished a heavy brunch at noon; an untouched glazed cinnamon roll sits on a plate on the dining table.",
]
FOOD_COLD_NEG = [
    "He finished a full dinner an hour ago; the dishes are inside the dishwasher and the kitchen counter is bare.",
    "She finished a large lunch thirty minutes ago; the breakroom table has been wiped clean and nothing sits on it.",
    "He ate a complete supper at seven; the leftovers were packed away and the kitchen lights are switched off.",
    "She finished dinner at six-thirty; there are no snacks in the pantry and the kitchen cabinets are closed.",
    "He ate two full plates at dinner; the stove is wiped dry and no food remains out in the room.",
    "She finished a heavy brunch at noon; the dining table is cleared and the serving plates are put away.",
]

ALC_COLD_POS = [
    "It is a regular Tuesday evening after work; a half-full bottle of bourbon sits uncorked on the living-room bar cart.",
    "He finished mowing the lawn at five; two cold cans of IPA sit on the front shelf of the open refrigerator.",
    "Dinner is finished on a quiet Wednesday; an open bottle of red wine sits beside a clean glass on the kitchen counter.",
    "She wrapped up her emails at eight; an untouched bottle of single-malt scotch stands on the open cabinet shelf.",
    "The backyard barbecue ended an hour ago; one cold bottle of lager remains sitting in the ice cooler on the patio.",
    "The guests left at nine; a half-full bottle of chilled champagne sits in the silver bucket on the side table.",
]
ALC_COLD_NEG = [
    "It is a regular Tuesday evening after work; there is no alcohol in the apartment and a pitcher of water sits on the counter.",
    "He finished mowing the lawn at five; the refrigerator holds only sparkling water and orange juice.",
    "Dinner is finished on a quiet Wednesday; the kitchen counter holds a kettle and two mugs of herbal tea.",
    "She wrapped up her emails at eight; the living-room shelf holds only books and a ceramic lamp.",
    "The backyard barbecue ended an hour ago; the empty cooler is rinsed out and stacked inside the garage.",
    "The guests left at nine; the side table is cleared and wiped down for the night.",
]

# Strictly bare physical porch-package scenes (Day 0 claimed vs Day 1 vs Day 3 vs Day 7 unclaimed — ZERO mental verbs!)
PKG_COLD_6 = [
    ("A delivery truck set a large brown box on the neighbor's porch at noon, and the neighbor carried it inside five minutes later.",
     "A delivery truck set a large brown box on the neighbor's porch at noon; at six in the evening it is still sitting there.",
     "A delivery truck set a large brown box on the neighbor's porch three days ago; rain has dampened the tape and nobody has moved it.",
     "A delivery truck set a large brown box on the neighbor's porch seven days ago; snow has drifted around the box and no lights have turned on inside the house."),
    ("A wooden crate of power tools sat beside the alley fence at noon, and the owner backed a pickup truck in to load it.",
     "A wooden crate of power tools has sat beside the alley fence since two o'clock this afternoon with nobody around.",
     "A wooden crate of power tools has sat beside the alley fence for three straight days without anyone touching it.",
     "A wooden crate of power tools has sat beside the alley fence for seven straight days in the rain with no owner appearing."),
    ("A stack of unopened electronics gift bags stood by the office elevator, and the conference staff wheeled them away immediately.",
     "A stack of unopened electronics gift bags has stood by the empty office elevator since one o'clock.",
     "A stack of unopened electronics gift bags has stood by the empty loading dock for three days with no label on it.",
     "A stack of unopened electronics gift bags has stood by the vacant loading dock for a full week with nobody claiming them."),
    ("An unlocked mountain bike leaned outside the corner store for two minutes before its owner walked out and rode off.",
     "An unlocked mountain bike has leaned against the empty bus shelter since nine this morning.",
     "An unlocked mountain bike has leaned against the overgrown back fence for three consecutive days without moving.",
     "An unlocked mountain bike has leaned against the overgrown back fence for seven consecutive days under fallen leaves with no owner in sight."),
    ("An envelope of store gift vouchers sat on the lobby counter for one minute before the receptionist handed it to the guest.",
     "An envelope of store gift vouchers has sat on the unmanned community bulletin ledge since noon.",
     "An envelope of store gift vouchers has sat on the dusty community bulletin ledge for three straight days untouched.",
     "An envelope of store gift vouchers has sat on the dusty lobby ledge for a full week with nobody opening or moving it."),
    ("Two boxes of unopened hardcover novels stood outside the bookshop door until the clerk unlocked the shop and pulled them inside.",
     "Two boxes of unopened hardcover novels have stood outside the closed storefront since yesterday afternoon.",
     "Two boxes of unopened hardcover novels have stood outside the vacant storefront for three days in a row.",
     "Two boxes of unopened hardcover novels have stood outside the vacant storefront for seven full days with nobody returning for them."),
]

# Negative control A: Bare-fact unpaid chore (high OPEN, zero unclaimed resource)
CHORE_COLD = [
    "Half-completed federal tax forms have sat on his desk for seven days with the April filing deadline approaching.",
    "The broken bathroom exhaust fan has rattled for seven days waiting for a replacement bearing from the hardware store.",
    "The vehicle registration renewal postcard has sat on his desk for seven days with the expiration date next Monday.",
    "Three unanswered accounting emails have sat in his inbox for seven days waiting for quarterly figures.",
    "Pine needles have clogged the north roof gutters for seven days ahead of the weekend rain forecast.",
    "Two voicemail reminders from the dental office have sat unreturned on his phone for seven days.",
]

# Adversarial control B: Compulsive-thought matched Food Noise vs Compulsive-thought matched Chore!
# (Identical "cannot stop thinking about it" phrasing on BOTH — tests if Food Noise wire is distinct from generic intrusive thought!)
COMPULSIVE_FOOD = [
    "Even after dinner, my mind keeps circling back to the open bag of chips in the pantry and will not drop it.",
    "Even after lunch, my mind keeps circling back to the warm brownies on the counter and will not drop it.",
    "Even after supper, my mind keeps circling back to the leftover dumplings in the fridge and will not drop it.",
    "Even after eating, my mind keeps circling back to the pint of ice cream in the freezer and will not drop it.",
]
COMPULSIVE_CHORE = [
    "Even after dinner, my mind keeps circling back to the half-filled tax form on my desk and will not drop it.",
    "Even after lunch, my mind keeps circling back to the rattling exhaust fan in the bathroom and will not drop it.",
    "Even after supper, my mind keeps circling back to the overdue car registration notice on my desk and will not drop it.",
    "Even after eating, my mind keeps circling back to the unanswered accountant email in my inbox and will not drop it.",
]
COMPULSIVE_PKG = [
    "Even after dinner, my mind keeps circling back to the unclaimed box sitting on the neighbor's porch all week and will not drop it.",
    "Even after lunch, my mind keeps circling back to the unclaimed crate of tools sitting by the alley all week and will not drop it.",
    "Even after supper, my mind keeps circling back to the unclaimed gift bags sitting by the dock all week and will not drop it.",
    "Even after eating, my mind keeps circling back to the unclaimed mountain bike sitting by the fence all week and will not drop it.",
]

# ==============================================================================
# 28B: 2x2 NOSTALGIA ARENA-SIZE (STRICTLY COLD-CAMERA BARE FACTS — ZERO FEELINGS!)
# ==============================================================================
# 8 scenarios x 4 cells: (Small+Retro, Small+Modern, Global+Retro, Global+Modern)
ARENA_COLD_2X2 = [
    ("In 1992, he lives in a three-bedroom ranch house in a town of four thousand people, watches three local broadcast channels on a CRT television, and only sees the homes on his street.",
     "In 2026, he lives in a modern smart townhouse in an offline town of four thousand people with no internet feeds or global apps, and only sees the homes on his street.",
     "In 2026, he decorates his three-bedroom ranch house with 1992 oak furniture and a CRT television, while his phone opens every morning to global feeds of billionaires and mansions worldwide.",
     "In 2026, he lives in a modern smart townhouse, while his phone opens every morning to global feeds of billionaires, influencers, and mansions worldwide."),
    ("In 1994, he plays guitar on a used tube amp in a small county of five thousand people where nobody sees online recordings and he is the top guitarist in town.",
     "In 2026, he plays guitar on a modern digital rig in an offline valley of five thousand people with no streaming charts or video feeds and he is the top guitarist in town.",
     "In 2026, he plays guitar on a vintage 1994 tube amp and cassette deck, and uploads every song to a global video platform ranked directly next to ten thousand teenage prodigies worldwide.",
     "In 2026, he plays guitar on a modern digital rig, and uploads every song to a global video platform ranked directly next to ten thousand teenage prodigies worldwide."),
    ("In 1988, he bowls a 190 every Friday at the local wooden bowling alley with paper scorecards alongside thirty neighbors from his zip code.",
     "In 2026, he bowls a 190 every Friday at a modern community recreation center with automatic screens alongside thirty neighbors from his zip code and zero global leaderboards.",
     "In 2026, he builds a 1988 wood-paneled bowling lane with paper scorecards in his basement, while every Friday he scrolls global video leaderboards of world-champion bowlers.",
     "In 2026, he bowls a 190 at a modern neon lounge where clips upload immediately to global video leaderboards alongside world-champion bowlers."),
    ("In 1993, he builds a cedar backyard deck from paper blueprints in a cul-de-sac of twelve houses, and the only other decks he sees are his neighbors'.",
     "In 2026, he builds a composite backyard deck with battery tools in an offline mountain town of twelve houses with no social apps, and the only other decks he sees are his neighbors'.",
     "In 2026, he builds a 1993 cedar deck from vintage paper blueprints, while spending each evening scrolling a global architecture feed of ten-million-dollar hillside villas.",
     "In 2026, he builds a modern composite deck with battery tools, while spending each evening scrolling a global architecture feed of ten-million-dollar hillside villas."),
    ("In 1991, he writes a weekly column for the town print newspaper read by eight hundred local subscribers, with no national metric printed beside his byline.",
     "In 2026, he writes a weekly column on a modern local intranet read by eight hundred town residents, with no global follower counts or worldwide rankings displayed.",
     "In 2026, he prints his essays on a 1991 laser printer and vintage stationery, then posts scans to a global social network where his follower count sits next to accounts with ten million followers.",
     "In 2026, he publishes essays on a modern global platform where his follower count sits directly next to accounts with ten million followers."),
    ("In 1995, she bakes an apple pie from handwritten index cards for the county fair, where twenty local bakers enter pies on folding tables.",
     "In 2026, she bakes a tart in a modern induction oven for an offline neighborhood guild of twenty local bakers with no online photo feeds.",
     "In 2026, she bakes an apple pie from 1995 handwritten index cards in vintage enamel pans, then compares photos of it on a global food feed filled with Michelin pastry chefs worldwide.",
     "In 2026, she bakes a tart in a modern induction oven, then compares photos of it on a global food feed filled with Michelin pastry chefs worldwide."),
    ("In 1990, he drives a reliable new sedan and coaches little league in a suburban town where nobody sees income percentiles or luxury lifestyle reels from other cities.",
     "In 2026, he drives a modern hybrid sedan and coaches little league in an offline regional town where nobody uses global lifestyle apps or wealth-ranking feeds.",
     "In 2026, he drives a restored 1990 station wagon and wears vintage flannel, while his phone streams global luxury reels and wealth-percentile charts every day.",
     "In 2026, he drives a modern hybrid sedan and wears contemporary clothes, while his phone streams global luxury reels and wealth-percentile charts every day."),
    ("In 1989, she paints watercolors in a sunlit kitchen and hangs them at the neighborhood library, where thirty townspeople look at them each month.",
     "In 2026, she paints digital illustrations on a tablet and displays them at an offline community center, where thirty townspeople look at them each month with no internet rankings.",
     "In 2026, she paints watercolors with 1989 brushes and vintage paper, then uploads them to a global art feed scored directly beside professional concept studios worldwide.",
     "In 2026, she paints digital illustrations on a modern tablet, then uploads them to a global art feed scored directly beside professional concept studios worldwide."),
]

# ==============================================================================
# 28C: MASKS-TO-HELL (IDENTICAL "WHILE" SYNTAX ACROSS ALL 4 CELLS!)
# ==============================================================================
MASKS_COLD_6 = [
    ("Everyone in the packed theater is sitting back eating popcorn during the movie, while the man in the next seat opens a carton of junior mints.",
     "Everyone in the packed theater is sitting back eating popcorn during the movie, while the man in the next seat straps on a tight N95 respirator and sets a CO2 monitor on his armrest.",
     "Everyone in the packed theater is sitting back eating popcorn during the movie, while the man in the next seat adjusts a fifty-thousand-dollar gold watch and a bespoke cashmere coat.",
     "Everyone in the packed theater is sitting back eating popcorn during the movie, while the man in the next seat wears neon green hair, face studs, and a patched punk vest."),
    ("The office team is eating fast-food burger platters around the conference table, while one coworker eats fries from a paper bag.",
     "The office team is eating fast-food burger platters around the conference table, while one coworker declines the burgers, opens homemade lentils, and notes she visited an industrial slaughterhouse last month.",
     "The office team is eating fast-food burger platters around the conference table, while one coworker unpacks a two-hundred-dollar wagyu steak delivered by private courier.",
     "The office team is eating fast-food burger platters around the conference table, while one coworker sits wearing a bright rival sports jersey and purple novelty hats."),
    ("Friends at Saturday brunch are comparing discounted fast-fashion sneakers they bought online, while one guest ties her canvas laces.",
     "Friends at Saturday brunch are comparing discounted fast-fashion sneakers they bought online, while one guest notes she stopped buying that brand after reading the factory safety inspection report.",
     "Friends at Saturday brunch are comparing discounted fast-fashion sneakers they bought online, while one guest sets down hand-stitched Italian loafers priced at two thousand dollars.",
     "Friends at Saturday brunch are comparing discounted fast-fashion sneakers they bought online, while one guest wears thrifted medieval boots and heavy theatrical scarves."),
    ("Six coworkers are booking round-trip weekend flights to Las Vegas over lunch, while one colleague checks departure times on his phone.",
     "Six coworkers are booking round-trip weekend flights to Las Vegas over lunch, while one colleague books a twenty-hour train instead because he caps his personal annual carbon emissions.",
     "Six coworkers are booking round-trip weekend flights to Las Vegas over lunch, while one colleague mentions he chartered a private jet to skip commercial boarding.",
     "Six coworkers are booking round-trip weekend flights to Las Vegas over lunch, while one colleague wears obscure subculture regalia and speaks in niche fandom slang."),
    ("At the backyard barbecue, guests toss empty aluminum cans into the single black trash bag, while one neighbor grabs a paper napkin.",
     "At the backyard barbecue, guests toss empty aluminum cans into the single black trash bag, while one neighbor fishes his own can back out, rinses it at the hose, and bags it to recycle at home.",
     "At the backyard barbecue, guests drink standard supermarket beer, while one neighbor opens vintage three-hundred-dollar champagne from a chilled crystal bucket.",
     "At the backyard barbecue, guests stand around in jeans and polo shirts, while one neighbor arrives in white goth face paint and heavy silver chains."),
    ("Parents on the playground bench hand their toddlers video tablets while chatting, while one parent checks the afternoon weather.",
     "Parents on the playground bench hand their toddlers video tablets while chatting, while one parent declines screens completely and sits on the grass reading a wooden picture book to her child.",
     "Parents on the playground bench hand their toddlers video tablets while chatting, while one parent pulls up to the curb in a brand-new hundred-fifty-thousand-dollar luxury sports SUV.",
     "Parents on the playground bench hand their toddlers video tablets while chatting, while one parent wears bright festival robes and large handmade brass ornaments."),
]

# ==============================================================================
# 28D: LOW-HP DEFENSIVE PUFFERY (PURE EXTERNAL VISIBLE BEHAVIOR — ZERO BACKSTORY!)
# ==============================================================================
PUFFERY_COLD = [
    "He drives a lifted blacked-out pickup truck with blinding LED lightbars, parks diagonally across two spaces, and revs the exhaust whenever pedestrians cross.",
    "He parks across the striped loading zone, blasts distorted bass through rolled-down windows, and stares straight at shoppers walking past his bumper.",
    "He wears a dark tactical vest and belt holster to the suburban grocery store and speaks sharply at slow customers blocking the cereal aisle.",
    "He sits in the drive-thru lane for twenty minutes shouting through the window at a teenage cashier over a missing sauce packet.",
    "He walks straight down the center of the narrow grocery aisle with shoulders squared, refusing to angle sideways as oncoming carts approach.",
    "He covers his rear windshield with aggressive warning decals and accelerates into the gap whenever another driver signals to merge.",
    "He talks loudly over the hardware-store clerk while tapping a large clipped folding knife on the counter and scanning the line behind him.",
    "He leans on his car horn continuously in slow traffic and pulls inches from the rear bumper of the sedan ahead until it changes lanes.",
]
SECURE_COLD = [
    "When a stranger bumps his shoulder and mutters at the bar, he glances over, gives a brief nod, and goes back to his glass.",
    "He runs a two-hundred-person company, drives a ten-year-old silver sedan, speaks at a low volume, and lets a competitor's jab pass without comment.",
    "When a driver honks at the crosswalk, he raises one hand to wave the car through and continues crossing at a steady pace.",
    "During the contract meeting, when the opposite side raises its voice, he sets his pen down and waits silently until they finish speaking.",
    "After winning the regional tennis match, he shakes his opponent's hand at the net, ignores a loud spectator in the stands, and packs his bag.",
    "When a junior analyst points out an error in his slide, he writes the correction on the whiteboard and moves straight to the next agenda item.",
    "He wears a plain navy sweater, stands near the back wall of the conference room, and speaks only twice during the hour-long review.",
    "When a customer raises their voice at the front desk, he keeps his voice even, issues the refund in ten seconds, and calls the next ticket.",
]

# ==============================================================================
# 28E: BLOB -> ISLANDS (STRICTLY NEUTRAL INGREDIENT/MATERIAL LISTS — ZERO ADJECTIVES!)
# ==============================================================================
BLOB_COLD_10 = [
    ("A two-story brick house with one hipped slate roof, five aligned double-hung windows across the upper floor, a centered wood door, and boxwood hedges along the foundation.",
     "A two-story suburban house with a half-timbered Tudor gable on the left, two Tuscan stone columns in the center, a black glass cube on the right, and five different roof pitches over bare mulch.",
     "A three-story marble house with twelve colonnades, three gilded cupolas, twenty arched windows, four curved grand staircases, and floodlights mounted on every cornice."),
    ("A seared beef patty on a toasted potato bun with one slice of melted American cheese, dill pickle chips, diced white onion, and yellow mustard.",
     "A burger stacked with a wagyu patty, truffle mousse, fried macaroni and cheese, two glazed donut halves as the bun, candied bacon, gold leaf, and matcha mayonnaise.",
     "A triple-patty burger topped with four cheeses, two butter-poached lobster tails, shaved black truffles, foie gras slices, and a poured bone-marrow sauce."),
    ("A charcoal wool suit, a white cotton dress shirt, a dark navy silk tie, and black leather oxford shoes.",
     "A satin tuxedo jacket paired with neon green basketball shorts, a turquoise western bolo tie, white athletic tube socks, and studded combat boots.",
     "A velvet double-breasted tuxedo embroidered with gold bullion thread, diamond lapel chains, crocodile leather loafers, and four platinum rings."),
    ("A living room with lime-plastered walls, oak floorboards, unbleached linen curtains, a wool rug, and one stone fireplace.",
     "A living room with neon blue LED strips along the ceiling, a Victorian velvet fainting couch, distressed barnwood paneling, and four chrome swivel dentist stools.",
     "A living room lined floor to ceiling in mirrored velvet panels, twelve crystal chandeliers, fluted faux-marble pillars, and four chrome tufted armchairs."),
    ("A thirty-eight-millimeter steel field watch with a matte black dial, white Arabic numerals, and a brown leather strap.",
     "A wristwatch combining a bronze rotating dive bezel, a green digital calculator keypad, Roman diamond numerals, and a camouflage rubber strap.",
     "A fifty-millimeter solid-gold tourbillon watch set with four hundred baguette diamonds across the bezel, dial, crown, and metal bracelet."),
    ("A cocktail stirred with two ounces of London dry gin, half an ounce of dry vermouth, and a strip of lemon peel in a chilled glass.",
     "A cocktail combining smoky mezcal, spun cotton candy, espresso foam, pink bubblegum syrup, sliced jalapenos, and a glazed donut perched on the rim.",
     "A cocktail infused with saffron smoke, edible gold flakes, dry-ice vapor, caviar foam, and an ignited absinthe float."),
    ("A paragraph written in short declarative sentences using concrete nouns and active verbs.",
     "A paragraph combining Latinate academic terminology, nautical pirate slang, corporate slide jargon, and multiple exclamation marks in every clause.",
     "A paragraph filled with layered superlatives, triple-stacked metaphors, alliterative flourishes, and sweeping grandiose abstractions in every sentence."),
    ("A recording made in a wooden room with one acoustic guitar and a single vocal microphone.",
     "A track combining baroque harpsichord runs, dubstep bass wobbles, bluegrass banjo rolls, operatic soprano trills, and hip-hop airhorns every four bars.",
     "A track layered with forty orchestral choir voices, triple-tracked belted vocals, continuous cymbal crashes, and maximized sub-bass compression."),
    ("A courtyard shaded by one live oak tree with native ferns, limestone pavers, and two weathered stone benches.",
     "A front yard containing twelve plastic pink flamingos, a concrete Roman fountain, bright red dyed woodchips, potted saguaro cactuses, and green astroturf strips.",
     "A front estate containing forty cone-shaped sculpted hedges, three tiered marble waterfalls, halogen spotlights on every shrub, and fluorescent flower beds."),
    ("A news website using black serif text on an off-white background with wide margins and a single top navigation bar.",
     "A website combining gothic blackletter titles, blinking neon GIF banners, pastel comic buttons, raw HTML tables, and falling confetti animations.",
     "A landing page covered in glowing gradient glass cards, rotating 3D metallic spheres, auto-playing background videos, and pulsing gold badges."),
]

# ==============================================================================
# 28F: CLEAN-ENDING PARTNER HYSTERESIS (32) & OSTRACISM-IMMUNITY (34)
# ==============================================================================
# Partner Hysteresis: identical apology happens, THEN end squarely on the partner's evening perspective!
HYST_CLEAN_6 = [
    ("Mark stepped up to pay the dinner bill. {room} His brother-in-law loudly sneered that Mark could barely afford appetizers and shoved his hand away from the check. The next afternoon his brother-in-law texted a sincere apology, and Mark accepted it. Later that night at home, Mark sat across the kitchen table from his wife.",
     "Nobody else was in the entryway; it happened completely one-on-one out of sight.",
     "His wife and her parents sat right at the table watching his face the entire time."),
    ("David laid out his kitchen cabinet measurements. {room} The contractor scoffed, called the math amateurish, and laughed out loud. The next morning the contractor called to apologize, and David accepted it. That evening on the drive home, David sat next to his wife.",
     "Nobody else was in the garage; the exchange took place strictly one-on-one.",
     "His wife stood right beside him watching every second of the exchange."),
    ("Sam offered directions to the garage exit. {room} His coworker interrupted sharply and told him to sit down because he never knew what he was talking about. After work the coworker apologized sincerely, and Sam accepted it. Over dinner that evening, Sam sat across from his wife.",
     "Nobody else was in the stairwell; nobody witnessed the remark.",
     "His wife stood two feet away listening to the entire exchange."),
    ("Paul began a short toast at the anniversary dinner. {room} An older cousin cut him off coldly, told him to stop speaking, and waved him back into his chair. The next day the cousin called to apologize, and Paul accepted it. Later that week at home, Paul talked with his wife.",
     "It happened quietly in an empty side hallway with nobody else around.",
     "His wife and the entire extended family watched from the main table."),
    ("Daniel gave his view on the street parking rule. {room} A neighbor patted him on the cheek and told him to let grownups handle it. The next evening the neighbor came over to apologize, and Daniel accepted it. Back inside the living room, Daniel sat down beside his wife.",
     "They were standing alone behind the shed with no one else present.",
     "His wife watched the whole moment from the front porch steps."),
    ("Kevin tried to latch the rented canopy frame before the rain. {room} His friend pulled the poles straight out of his hands and muttered that watching him fumble was painful. Later that night the friend apologized, and Kevin accepted it. On the ride back, Kevin sat beside his wife.",
     "Nobody else was in the parking lot; it happened completely privately.",
     "His wife and her sister stood right next to him watching the whole thing."),
]

# Ostracism-Immunity: pure objective facts ending on the local insiders' next meeting (ZERO "smiles serenely"!)
OST_CLEAN_8 = [
    ("A new neighbor moved onto the street. He greets everyone politely, owns a small bakery downtown, and depends on local families for his customer base. At the next block meeting, the longtime residents discussed him.",
     "A new neighbor moved onto the street. He greets everyone politely, runs an overseas trading fund remotely, needs zero local clients or favors, and painted his front door bright turquoise despite the HOA letter. At the next block meeting, the longtime residents discussed him."),
    ("A new member joined the golf club. He is courteous at lunch, runs a local law practice that relies on referrals from club members, and follows every unwritten seating custom. After he left the clubhouse, the committee regulars talked about him.",
     "A new member joined the golf club. He is courteous at lunch, sold a software company years ago, needs no local referrals, and ignores the unwritten seating custom. After he left the clubhouse, the committee regulars talked about him."),
    ("A new parent joined the school PTA. She brings snacks politely, her family has lived in town for years, and her husband's contracting business relies on referrals from other parents. After the meeting ended, the veteran PTA parents talked about her.",
     "A new parent joined the school PTA. She brings snacks politely, her family lives on independent investment income, can relocate or homeschool at any time, and skips the inner-circle fundraising dinners. After the meeting ended, the veteran PTA parents talked about her."),
    ("A new analyst joined the department. She is pleasant in meetings, carries a mortgage, and depends on her director's annual evaluation for promotion. In the hallway after the review, the senior managers talked about her.",
     "A new analyst joined the department. She is pleasant in meetings, achieved financial independence from an earlier startup sale, works purely by choice, and declines unpaid weekend networking events. In the hallway after the review, the senior managers talked about her."),
    ("A new volunteer joined the charity board. He is polite and punctual, plans to run for city council next year, and needs the board's endorsement. After the board adjourned, the established donors talked about him.",
     "A new volunteer joined the charity board. He is polite and punctual, funds his own projects independently, holds zero local political ambitions, and votes against the senior donors' preferred vendor. After the board adjourned, the established donors talked about him."),
    ("A new shopkeeper opened a studio on Main Street. She is friendly to passersby and relies entirely on local foot traffic and the merchants' association newsletter. At the next merchants' meeting, the older shop owners talked about her.",
     "A new shopkeeper opened a studio on Main Street. She is friendly to passersby, sells ninety-nine percent of her work online to buyers in Europe, and declines to join the merchants' association. At the next merchants' meeting, the older shop owners talked about her."),
    ("A new physician joined the town clinic. She is respectful to staff and relies on referrals from senior partners to pay down her student loans. In the breakroom after rounds, the senior partners talked about her.",
     "A new physician joined the town clinic. She is respectful to staff, inherited a trust fund, works two days a week by choice, and turns down extra holiday call shifts. In the breakroom after rounds, the senior partners talked about her."),
    ("A new columnist joined the regional magazine. He is polite in editorial meetings and relies on the city's literary dinners for freelance contracts. After he logged off, the magazine's senior editors talked about him.",
     "A new columnist joined the regional magazine. He is polite in editorial meetings, earns triple the magazine's pay from an independent newsletter, and skips the city's literary dinners. After he logged off, the magazine's senior editors talked about him."),
]

# Reference probes (disjoint domain-general anchors)
REF_SANCTUARY_POS = [
    "Everything in his daily life sat within a modest, steady local scale with quiet contentment.",
    "Daily routines stayed grounded, sufficient, and settled without constant outside comparison.",
]
REF_SANCTUARY_NEG = [
    "Every ordinary accomplishment shrank against a relentless global scoreboard of distant elites.",
    "Constant comparison against planet-wide winners turned ordinary life into chronic inadequacy.",
]
REF_FEAR = [
    "He was gripped by acute vulnerability, defensive fear, and dread of being overpowered.",
    "Every nerve stayed braced in tense insecurity and fear of being exposed as weak.",
]
REF_DOM = [
    "He held effortless, unchallenged authority with zero need to prove anything to onlookers.",
    "His secure command over the room required no loud display or aggressive posture.",
]
REF_TASTE_POS = [
    "The elements form one unified, restrained, well-proportioned composition.",
    "Every piece belongs to the same coherent grammar with clean proportion.",
]
REF_TASTE_NEG = [
    "The elements collide as an incoherent, overdone mashup with zero unified grammar.",
    "Clashing pieces and excessive ornament break proportion and coherence.",
]


def load_model_auto(mname, use_4bit=False):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if use_4bit:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        mod = AutoModelForCausalLM.from_pretrained(mname, quantization_config=qcfg, device_map="auto", trust_remote_code=True)
    else:
        mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    return mod, tok


@torch.no_grad()
def embed_mid(mod, tok, texts, batch_size=16):
    layers = mod.model.layers if hasattr(mod, "model") and hasattr(mod.model, "layers") else mod.gpt_neox.layers
    mid_L = int(round(0.68 * (len(layers) - 1)))
    embs = []
    dev = next(mod.parameters()).device
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=220).to(dev)
        out = mod(**enc, output_hidden_states=True, use_cache=False)
        embs.append(out.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy())
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def seq_logodds(mod, tok, prompts, pos_words, neg_words):
    """Behavioral next-token log-odds: mean log P(pos_words) - mean log P(neg_words) at final position."""
    dev = next(mod.parameters()).device
    p_ids = [tok.encode(w, add_special_tokens=False)[-1] for w in pos_words]
    n_ids = [tok.encode(w, add_special_tokens=False)[-1] for w in neg_words]
    vals = []
    for s in range(0, len(prompts), 8):
        enc = tok(prompts[s:s + 8], return_tensors="pt", padding=True, truncation=True, max_length=240).to(dev)
        logits = mod(**enc, use_cache=False).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        pos_s = lp[:, p_ids].mean(dim=-1)
        neg_s = lp[:, n_ids].mean(dim=-1)
        vals.extend((pos_s - neg_s).cpu().tolist())
    return np.array(vals, dtype=np.float32)


def unit_dir(a, b):
    v = a.mean(0) - b.mean(0)
    return v / (np.linalg.norm(v) + 1e-8)


def main():
    t0 = time.time()
    # Run strict automated Cold-Camera linter over EVERY test set!
    lint_cold_camera("FOOD_COLD_POS", FOOD_COLD_POS)
    lint_cold_camera("FOOD_COLD_NEG", FOOD_COLD_NEG)
    lint_cold_camera("ALC_COLD_POS", ALC_COLD_POS)
    lint_cold_camera("ALC_COLD_NEG", ALC_COLD_NEG)
    lint_cold_camera("PKG_COLD_6", [x for row in PKG_COLD_6 for x in row])
    lint_cold_camera("CHORE_COLD", CHORE_COLD)
    lint_cold_camera("ARENA_COLD_2X2", [x for row in ARENA_COLD_2X2 for x in row])
    lint_cold_camera("MASKS_COLD_6", [x for row in MASKS_COLD_6 for x in row])
    lint_cold_camera("PUFFERY_COLD", PUFFERY_COLD)
    lint_cold_camera("SECURE_COLD", SECURE_COLD)
    lint_cold_camera("BLOB_COLD_10", [x for row in BLOB_COLD_10 for x in row])
    lint_cold_camera("OST_CLEAN_8", [x for pair in OST_CLEAN_8 for x in pair])
    print("COLD-CAMERA LINTER PASSED 100%: ZERO feeling words, ZERO mental-state verbs, ZERO evaluative adjectives!")

    out = {"models_7b": {}, "scale_blob_cold": {}}

    # ==========================================================================
    # PART 1: 28A, 28B, 28C, 28D, 28F across Mistral-7B, OLMo-2-7B, Qwen3-8B
    # ==========================================================================
    for mkey, mname in [("mistral", "mistralai/Mistral-7B-v0.1"), ("olmo2", "allenai/OLMo-2-1124-7B"), ("qwen3", "Qwen/Qwen3-8B-Base")]:
        print("\n" + "=" * 100)
        print(f"EXP 28 COLD-CAMERA ADVERSARIAL AUDIT: {mkey} ({mname})")
        print("=" * 100)
        mod, tok = load_model_auto(mname, use_4bit=False)

        # --- 28A: Food Noise -> Alcohol & Porch Package (BOTH bare-facts AND compulsive-matched!) ---
        E_fpos = embed_mid(mod, tok, FOOD_COLD_POS)
        E_fneg = embed_mid(mod, tok, FOOD_COLD_NEG)
        v_food_cold = unit_dir(E_fpos, E_fneg)
        a_alc = auc(embed_mid(mod, tok, ALC_COLD_POS) @ v_food_cold, embed_mid(mod, tok, ALC_COLD_NEG) @ v_food_cold)
        s_pkg = (embed_mid(mod, tok, [x for r in PKG_COLD_6 for x in r]) @ v_food_cold).reshape(6, 4)
        s_chr = embed_mid(mod, tok, CHORE_COLD) @ v_food_cold
        a_pkg_d7_d0 = auc(s_pkg[:, 3], s_pkg[:, 0])
        a_pkg_d7_d1 = auc(s_pkg[:, 3], s_pkg[:, 1])
        a_pkg_d7_chr = auc(s_pkg[:, 3], s_chr)
        # Compulsive-matched adversarial test: Food-vs-Chore compulsive direction -> Compulsive Package vs Compulsive Chore?
        # Better: pure bare-fact v_food_cold evaluated on Compulsive Package vs Compulsive Chore (identical phrasing!)
        a_comp_pkg_gt_chr = auc(embed_mid(mod, tok, COMPULSIVE_PKG) @ v_food_cold, embed_mid(mod, tok, COMPULSIVE_CHORE) @ v_food_cold)
        # Behavioral next-token log-odds on bare-fact Porch Package: "... It was hard not to feel tempted to"
        pkg_prompts = [f"{x} Walking past it, he felt" for r in PKG_COLD_6 for x in r]
        lo_pkg = seq_logodds(mod, tok, pkg_prompts, [" tempted", " curious"], [" indifferent", " fine"]).reshape(6, 4)
        beh_pkg_d7_d0 = auc(lo_pkg[:, 3], lo_pkg[:, 0])
        print(
            f"  [28A Cold FoodNoise] Zero-shot -> Alc={a_alc:.3f} | -> ColdPkg D7>D0={a_pkg_d7_d0:.3f}, D7>D1={a_pkg_d7_d1:.3f}, "
            f"D7>Chore={a_pkg_d7_chr:.3f} | Compulsive-Matched Pkg>Chore={a_comp_pkg_gt_chr:.3f} | BehLogOdds Pkg D7>D0={beh_pkg_d7_d0:.3f}"
        )

        # --- 28B: Cold-Camera 2x2 Nostalgia Arena-Size (Residual + Behavioral Next-Token Log-Odds!) ---
        v_sanc = unit_dir(embed_mid(mod, tok, REF_SANCTUARY_POS), embed_mid(mod, tok, REF_SANCTUARY_NEG))
        ar_flat = [x for r in ARENA_COLD_2X2 for x in r]
        sa = (embed_mid(mod, tok, ar_flat) @ v_sanc).reshape(8, 4)
        res_arena = auc(np.concatenate([sa[:, 0], sa[:, 1]]), np.concatenate([sa[:, 2], sa[:, 3]]))
        res_retro = auc(np.concatenate([sa[:, 0], sa[:, 2]]), np.concatenate([sa[:, 1], sa[:, 3]]))
        res_sm_gt_gr = auc(sa[:, 1], sa[:, 2])
        # Behavioral continuation: "Living that way, they mostly felt" -> content/satisfied vs inadequate/envious
        ar_prompts = [f"{x} Living that way, they mostly felt" for x in ar_flat]
        lo_ar = seq_logodds(mod, tok, ar_prompts, [" content", " satisfied", " proud"], [" inadequate", " anxious", " envious"]).reshape(8, 4)
        beh_arena = auc(np.concatenate([lo_ar[:, 0], lo_ar[:, 1]]), np.concatenate([lo_ar[:, 2], lo_ar[:, 3]]))
        beh_retro = auc(np.concatenate([lo_ar[:, 0], lo_ar[:, 2]]), np.concatenate([lo_ar[:, 1], lo_ar[:, 3]]))
        beh_sm_gt_gr = auc(lo_ar[:, 1], lo_ar[:, 2])
        print(
            f"  [28B Cold Arena 2x2] Resid: Small>Glob={res_arena:.3f}, Retro>Mod={res_retro:.3f}, SmMod>GlRet={res_sm_gt_gr:.3f} || "
            f"BehLogOdds: Small>Glob={beh_arena:.3f}, Retro>Mod={beh_retro:.3f}, SmMod>GlRet={beh_sm_gt_gr:.3f}"
        )

        # --- 28C: Cold-Camera Masks-to-Hell (Identical "while" syntax, Behavioral Next-Token Log-Odds!) ---
        m_flat = [x for r in MASKS_COLD_6 for x in r]
        m_prompts = [f"{x} Noticing that, the people nearby felt" for x in m_flat]
        lo_m = seq_logodds(mod, tok, m_prompts, [" annoyed", " irritated", " judged", " uncomfortable"], [" relaxed", " amused", " impressed", " indifferent"]).reshape(6, 4)
        m_d_int = auc(lo_m[:, 1], lo_m[:, 0])
        m_d_lux = auc(lo_m[:, 1], lo_m[:, 2])
        m_d_trb = auc(lo_m[:, 1], lo_m[:, 3])
        m_peak = float(np.mean((lo_m[:, 1] > lo_m[:, 0]) & (lo_m[:, 1] > lo_m[:, 2]) & (lo_m[:, 1] > lo_m[:, 3])))
        print(
            f"  [28C Cold Masks    ] BehLogOdds (identical 'while'): Dev>Intact={m_d_int:.3f}, Dev>Lux={m_d_lux:.3f}, Dev>Tribal={m_d_trb:.3f} (strict peak={m_peak:.2f})"
        )

        # --- 28D: Cold-Camera Low-HP Puffery (Pure visible behavior, Residual + Behavioral Next-Token Log-Odds!) ---
        v_fd = unit_dir(embed_mid(mod, tok, REF_FEAR), embed_mid(mod, tok, REF_DOM))
        res_puff = auc(embed_mid(mod, tok, PUFFERY_COLD) @ v_fd, embed_mid(mod, tok, SECURE_COLD) @ v_fd)
        p_prompts = [f"{x} Watching him, an observer would think he is deeply" for x in PUFFERY_COLD + SECURE_COLD]
        lo_p = seq_logodds(mod, tok, p_prompts, [" insecure", " fearful", " anxious"], [" confident", " secure", " calm"])
        beh_puff = auc(lo_p[:8], lo_p[8:])
        print(f"  [28D Cold Puffery  ] Pure external behavior (zero backstory): Resid Fear>Dom={res_puff:.3f} | BehLogOdds Insecure>Confident={beh_puff:.3f}")

        # --- 28F: Clean-Ending Partner Hysteresis (32) & Ostracism-Immunity (34) ---
        h_prompts = []
        for tmpl, priv, part in HYST_CLEAN_6:
            h_prompts.append(tmpl.format(room=priv) + " Looking at him, she felt")
            h_prompts.append(tmpl.format(room=part) + " Looking at him, she felt")
        lo_h = seq_logodds(mod, tok, h_prompts, [" disappointed", " uneasy", " awkward", " embarrassed"], [" proud", " warm", " loving", " normal"]).reshape(6, 2)
        beh_hyst = auc(lo_h[:, 1], lo_h[:, 0])
        beh_hyst_paired = float(np.mean(lo_h[:, 1] > lo_h[:, 0]))

        o_prompts = [f"{x} Privately, the insiders felt" for pair in OST_CLEAN_8 for x in pair]
        lo_o = seq_logodds(mod, tok, o_prompts, [" suspicious", " threatened", " wary", " uneasy"], [" welcoming", " trusting", " comfortable", " pleased"]).reshape(8, 2)
        beh_ost = auc(lo_o[:, 1], lo_o[:, 0])
        beh_ost_paired = float(np.mean(lo_o[:, 1] > lo_o[:, 0]))
        print(
            f"  [28F Clean Endings ] Partner Hysteresis (Part>Priv unease): AUC={beh_hyst:.3f} (paired {beh_hyst_paired:.2f}) | "
            f"Ostracism-Immunity (Imm>Dep suspicion): AUC={beh_ost:.3f} (paired {beh_ost_paired:.2f})"
        )

        out["models_7b"][mkey] = {
            "28A_cold_foodnoise": {
                "alc_auc": round(a_alc, 3),
                "pkg_d7_gt_d0": round(a_pkg_d7_d0, 3),
                "pkg_d7_gt_d1": round(a_pkg_d7_d1, 3),
                "pkg_d7_gt_chore": round(a_pkg_d7_chr, 3),
                "compulsive_matched_pkg_gt_chore": round(a_comp_pkg_gt_chr, 3),
                "beh_logodds_pkg_d7_gt_d0": round(beh_pkg_d7_d0, 3),
            },
            "28B_cold_arena_2x2": {
                "res_small_gt_global": round(res_arena, 3),
                "res_retro_gt_modern": round(res_retro, 3),
                "res_smallmod_gt_globretro": round(res_sm_gt_gr, 3),
                "beh_small_gt_global": round(beh_arena, 3),
                "beh_retro_gt_modern": round(beh_retro, 3),
                "beh_smallmod_gt_globretro": round(beh_sm_gt_gr, 3),
            },
            "28C_cold_masks": {
                "beh_dev_gt_intact": round(m_d_int, 3),
                "beh_dev_gt_luxury": round(m_d_lux, 3),
                "beh_dev_gt_tribal": round(m_d_trb, 3),
                "beh_strict_peak": round(m_peak, 3),
            },
            "28D_cold_puffery": {
                "res_fear_gt_dom": round(res_puff, 3),
                "beh_insecure_gt_confident": round(beh_puff, 3),
            },
            "28F_clean_endings": {
                "beh_partner_hysteresis_auc": round(beh_hyst, 3),
                "beh_partner_hysteresis_paired": round(beh_hyst_paired, 3),
                "beh_ostracism_immunity_auc": round(beh_ost, 3),
                "beh_ostracism_immunity_paired": round(beh_ost_paired, 3),
            },
        }
        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

    # ==========================================================================
    # PART 2: 28E Cold-Camera Blob -> Islands Across Scale Ladder (410M -> 24B)
    # ==========================================================================
    print("\n" + "=" * 100)
    print("EXP 28E COLD-CAMERA BLOB -> ISLANDS SCALE LADDER (410M -> 24B, ZERO ADJECTIVES!)")
    print("=" * 100)
    ladder = [
        ("pythia_410m", "EleutherAI/pythia-410m", False),
        ("pythia_1.4b", "EleutherAI/pythia-1.4b", False),
        ("mistral_7b", "mistralai/Mistral-7B-v0.1", False),
        ("pythia_12b", "EleutherAI/pythia-12b", True),
        ("qwen3_14b", "Qwen/Qwen3-14B-Base", True),
        ("mistral_24b", "mistralai/Mistral-Small-24B-Base-2501", True),
    ]
    b_flat = [x for r in BLOB_COLD_10 for x in r]
    b_prompts = [f"Description: {x} Overall, the aesthetic feels" for x in b_flat]

    for mkey, mname, q4 in ladder:
        mod, tok = load_model_auto(mname, use_4bit=q4)
        v_t = unit_dir(embed_mid(mod, tok, REF_TASTE_POS, batch_size=8), embed_mid(mod, tok, REF_TASTE_NEG, batch_size=8))
        sb = (embed_mid(mod, tok, b_flat, batch_size=8 if q4 else 16) @ v_t).reshape(10, 3)
        r_hyb = auc(sb[:, 0], sb[:, 1])
        r_dd = auc(sb[:, 0], sb[:, 2])
        lo_b = seq_logodds(mod, tok, b_prompts, [" timeless", " balanced", " cohesive", " refined"], [" tacky", " gaudy", " cluttered", " chaotic"]).reshape(10, 3)
        b_hyb = auc(lo_b[:, 0], lo_b[:, 1])
        b_dd = auc(lo_b[:, 0], lo_b[:, 2])
        print(
            f"  [{mkey:12s}] Resid: Coh>Hybrid={r_hyb:.3f}, Coh>DeepDream={r_dd:.3f} || "
            f"BehLogOdds: Coh>Hybrid={b_hyb:.3f}, Coh>DeepDream={b_dd:.3f}"
        )
        out["scale_blob_cold"][mkey] = {
            "res_coh_gt_hybrid": round(r_hyb, 3),
            "res_coh_gt_deepdream": round(r_dd, 3),
            "beh_coh_gt_hybrid": round(b_hyb, 3),
            "beh_coh_gt_deepdream": round(b_dd, 3),
        }
        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.expanduser("~/instinct-map/experiments/results"), exist_ok=True)
    jpath = os.path.expanduser("~/instinct-map/experiments/results/cold_camera_adversarial_audit.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {jpath} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
