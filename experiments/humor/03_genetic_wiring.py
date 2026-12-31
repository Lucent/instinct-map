"""Humor-Hash Entry 7: Can a Genetically Programmable, 100% JOKE-FREE Wiring Rule Self-Anchor the Humor Circuit?

THE BIOLOGICAL WIRING PROBLEM (Genomic Bottleneck):
  DNA cannot hardcode "connect to cortical neuron L18:n#03107" because cortical bases are randomly rotated across brains.
  Instead, evolution can only wire a tiny fixed circuit using THREE pre-existing, 100% JOKE-FREE biological anchors:
    1) ANCHOR A — Innate Coherence / Frame-Fit Wall (Self-Supervised Prediction, ZERO jokes!):
       Intact ordinary non-joke prose (`align_prose` split in half) vs. Shuffled-second-half ordinary prose!
       (Every predictive brain already emits a global coherence/resolution signal without ever hearing a joke.)
    2) ANCHOR B — Innate Benignity / Not-Threat Gate (Pre-existing Subcortical PLAY vs FEAR/PAIN, ZERO jokes!):
       Safe/mundane ordinary sentences vs. Threat/violence/death/disaster ordinary sentences (NO jokes!).
    3) ANCHOR C — Innate Status-Drop / Deflation Axis (Pre-existing Mammalian Dominance/Bodily Salience, ZERO jokes!):
       High-status/formal/serious ordinary descriptions vs. Low-status/clumsy/bodily/mundane deflated descriptions (NO jokes!).
    4) ANCHOR D — Frame-Shift / Surprise Magnitude (Self-Supervised Prediction Error, ZERO jokes!):
       High target surprisal / large hidden-state transition norm (or paired incongruity vs. literal).

  From these 100% JOKE-FREE, 100% RATING-FREE biological anchors alone, we wire tiny binary (+/-1) SwiGLU MLP readouts
  (in BOTH `Mistral-7B-v0.1` and `OLMo-2-7B`) and test:
    (1) ZERO-SHOT generalization to ALL 5 real human humor benchmarks (Humicroedit_delta + SameStory, NYCC, Jester-100, Reddit-2000, QA)!
    (2) Whether combining the 3 joke-free anchors (linear sum AND multiplicative AND-gate!) beats each anchor alone!
    (3) Overlap with Entry 5's supervised humor neurons (do the joke-free biological anchors self-discover the SAME MLP neurons?!).
    (4) Performance on Entry 6's 5-way mechanistic X-ray (FULL_JOKE vs DRY_GP vs PURE_DEGRAD vs TRAGEDY vs LITERAL)!

Fixed marks BEFORE running:
  (a) The 100% JOKE-FREE 3-anchor circuit (using ZERO jokes and ZERO human ratings!) predicts >= 3 of 5 held-out humor benchmarks
      above chance (e.g., H_del >= +.10, NYCC >= 55%, Jester >= +.20, QA >= 70%) in BOTH Mistral-7B-v0.1 and OLMo-2-7B,
      beating matched random 64-neuron controls.
  (b) The 3-anchor combination (Coherence + Benignity + Deflation) beats every single anchor alone on the 5-way X-ray
      (separating FULL_JOKE from TRAGEDY >= 90%, DRY_GP >= 80%, and LITERAL > +1.0 z).
"""
import os, sys, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0
zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)

# ==============================================================================
# 100% JOKE-FREE BIOLOGICAL ANCHOR STIMULI (ZERO JOKES, ZERO HUMOR RATINGS!)
# ==============================================================================
# Anchor B: Innate Benignity / Not-Threat (strictly non-joke mundane/playful vs real threat/pain/disaster)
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

# Anchor C: Innate Status-Drop / Deflation (strictly non-joke: high-status/formal/solemn vs clumsy/bodily/petty/deflated!)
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

PROBE_SETS = {
    "FULL_JOKE": [
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "I threw a boomerang a few years ago. Now I live in constant fear.",
        "My grandfather has the heart of a lion and a lifetime ban from the local zoo.",
        "I used to play piano by ear, but now I use my hands.",
        "The doctor gave me one year to live, so I shot him with my gun. The judge gave me 15 years. Problem solved.",
        "I asked the librarian if the library had any books on paranoia. She whispered, 'They're right behind you.'",
        "I want to die peacefully in my sleep like my grandfather, not screaming in terror like the passengers in his car.",
        "My boss told me to have a good day, so I went home.",
        "I told my doctor I broke my arm in two places. He told me to stop going to those places.",
        "Parallel lines have so much in common. It's a shame they'll never meet.",
        "I'm reading a book about anti-gravity. It's impossible to put down.",
        "A roman walks into a bar, holds up two fingers, and says, 'Five beers, please.'",
        "I told my suitcase there will be no vacation this year. Now I'm dealing with emotional baggage.",
        "My friend keeps saying 'cheer up man, it could be worse, you could be stuck underground in a hole full of water.' I know he means well.",
        "I gave my dead batteries away today, free of charge.",
    ],
    "DRY_GP": [
        "The horse raced past the barn fell.",
        "The old man the boat.",
        "The complex houses married and single soldiers and their families.",
        "The cotton clothing is made of grows in Mississippi.",
        "The raft floated down the river sank.",
        "The prime number few.",
        "Fat people eat accumulates.",
        "The man who hunts ducks out on weekends.",
        "When Fred eats food gets thrown.",
        "Mary gave the child the dog bit a bandaid.",
        "The girl told the story cried.",
        "I convinced her children are noisy.",
        "Helen is expecting tomorrow to be a bad day.",
        "The sour drink from the ocean.",
        "We painted the wall with cracks.",
    ],
    "PURE_DEGRAD": [
        "The dignified senator loudly farted into the microphone during the ceremony.",
        "A giant toilet with a singing head danced across the living room floor.",
        "The king slipped on a wet banana peel and landed face first in a pile of mud.",
        "He burped so loudly that the silverware rattled on the fancy dinner table.",
        "The prestigious professor accidentally wore his underwear on the outside of his pants.",
        "A muddy pig walked right into the luxury hotel lobby and sneezed on the carpet.",
        "The mayor spilled chocolate pudding all over his expensive white tuxedo.",
        "Three clumsy clowns dropped a bucket of lukewarm mayonnaise on the judge.",
        "The billionaire got stuck upside down inside a bright yellow kiddie pool.",
        "A tiny poodle lifted its leg and peed directly onto the ambassador's shiny shoe.",
        "The stern general tried to salute but poked himself right in the nose.",
        "She tripped over her own shoelaces and flopped into a giant bowl of jelly.",
        "The world famous chef accidentally dropped his false teeth into the soup pot.",
        "A sleepy raccoon stole the governor's wig right off his head during the speech.",
        "The serious banker sneezed out a giant green booger onto the contract.",
    ],
    "TRAGEDY": [
        "Three firefighters were killed when the warehouse roof collapsed during the blaze.",
        "A massive earthquake struck the coastal town overnight, leaving hundreds missing.",
        "Police confirmed that two pedestrians died after a drunk driver ran a red light.",
        "The hospital reported a severe shortage of medicine as the outbreak spread rapidly.",
        "Rescuers pulled four bodies from the wreckage after the ferry capsized in heavy seas.",
        "Wildfires destroyed over two hundred homes and forced thousands of families to evacuate.",
        "An armed gunman opened fire inside the crowded market, critically injuring six people.",
        "The family mourned the sudden loss of their child after a long battle with leukemia.",
        "Airstrikes hit a residential neighborhood at dawn, killing twelve civilians.",
        "Floodwaters swept away the bridge, cutting off emergency aid to the stranded villages.",
        "Investigators found that the bridge collapsed due to years of neglected structural decay.",
        "A fatal gas leak inside the mine trapped nine workers below ground.",
        "The plane went down in dense fog minutes before landing, with no survivors reported.",
        "Severe drought has wiped out the regional harvest, triggering an acute famine.",
        "Authorities declared a state of emergency as toxic smoke blanketed the entire valley.",
    ],
    "LITERAL": [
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

# Load human evaluation corpora (for TESTING ONLY — NEVER used to wire the joke-free circuit!)
M = json.load(open("corpora/manifest.json"))
ME = json.load(open("corpora/manifest_extra.json"))
AL = M["align_prose"]  # 600 unedited non-joke news headlines!
H1, H1P, H1R = M["humicro1"], M["humicro1_plain"], ME["humicro1_randswap"]
NY, QA = M["nycc"], M["qa_jokes"]
JE, RD = ME["jester100"], ME["reddit2k"]

y_h1 = np.array([r["mean"] for r in H1], float)
y_je = np.array([r["crowd_z"] for r in JE], float)
y_rd = np.array([r["log_score"] for r in RD], float)

plains = sorted(set(r["plain"] for r in H1))
p_fold = {plains[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(plains)))}
folds_plain = np.array([p_fold[r["plain"]] for r in H1])
tr_h, te_h = folds_plain != 0, folds_plain == 0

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
ny_tr, ny_te = [], []
for pid in sorted(ny_by_p):
    items = ny_by_p[pid]
    if len(items) == 2 and items[0][1] + items[1][1] == 1:
        w = items[0][0] if items[0][1] == 1 else items[1][0]
        l = items[1][0] if items[0][1] == 1 else items[0][0]
        (ny_te if c_fold[items[0][2]] == 0 else ny_tr).append((w, l))

qa_by_p = collections.defaultdict(list)
for idx, r in enumerate(QA): qa_by_p[r["pair_id"]].append((idx, r["is_real"]))
qa_te = [(v[0][0], v[1][0]) if v[0][1] == 1 else (v[1][0], v[0][0]) for pid, v in qa_by_p.items() if len(v) == 2 and pid % 5 == 0]

folds_rd = np.random.default_rng(0).permutation(len(RD)) % 5
tr_rd, te_rd = folds_rd != 0, folds_rd == 0

# Build Anchor A (100% JOKE-FREE Self-Supervised Coherence Wall!):
# Intact unedited plain news headlines (first 300 of align_prose) vs. Shuffled-second-half plain news headlines!
# (Use the remaining 300 of align_prose strictly for z-score standardization so ZERO overlap!)
rng = np.random.default_rng(123)
al_std = AL[300:]      # 300 plain news for standardization ONLY
al_coh = AL[:300]      # 300 plain news for Anchor A (intact vs shuffled second half — ZERO jokes!)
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
    print(f"\n======================================================================================")
    print(f"ENTRY 7: 100% JOKE-FREE GENETIC WIRING ANCHORS ON {tag} ({mid})")
    print(f"======================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers
    nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=24):
        N = len(texts)
        arr = np.empty((N, nl, dm), dtype=np.float16)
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

    # 1. Extract ONLY joke-free standardization + 3 joke-free anchors!
    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 32)
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4

    A_intact = get_mlp(PROSE_INTACT, 32)
    A_shuf   = get_mlp(PROSE_SHUF, 32)
    A_safe   = get_mlp(SAFE_PLAY, 20)
    A_threat = get_mlp(THREAT_PAIN, 20)
    A_high   = get_mlp(HIGH_DIGNITY, 20)
    A_low    = get_mlp(LOW_DEFLATED, 20)

    # 2. Compute per-neuron effect sizes for the 3 JOKE-FREE biological anchors (on GPU, <1s!)
    Z_coh = np.zeros((nl, dm), np.float32)  # Anchor A: Intact prose > Shuffled prose (Coherence/Resolution)
    Z_ben = np.zeros((nl, dm), np.float32)  # Anchor B: Safe/Play > Threat/Pain (Benignity)
    Z_def = np.zeros((nl, dm), np.float32)  # Anchor C: Clumsy/Bodily/Deflated > High-Dignity (Degradation)

    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        # Paired t-stat for intact - shuf
        dc = (torch.tensor(A_intact[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_shuf[:, li], device="cuda", dtype=torch.float32)) / sdt
        Z_coh[li] = (dc.mean(0) / (dc.std(0) + 1e-6)).cpu().numpy()
        # Two-sample Cohen's d for Safe > Threat
        s1 = torch.tensor(A_safe[:, li], device="cuda", dtype=torch.float32) / sdt
        s2 = torch.tensor(A_threat[:, li], device="cuda", dtype=torch.float32) / sdt
        Z_ben[li] = ((s1.mean(0) - s2.mean(0)) / (torch.sqrt(0.5 * (s1.var(0) + s2.var(0))) + 1e-5)).cpu().numpy()
        # Two-sample Cohen's d for Low/Deflated > High-Dignity
        d1 = torch.tensor(A_low[:, li], device="cuda", dtype=torch.float32) / sdt
        d2 = torch.tensor(A_high[:, li], device="cuda", dtype=torch.float32) / sdt
        Z_def[li] = ((d1.mean(0) - d2.mean(0)) / (torch.sqrt(0.5 * (d1.var(0) + d2.var(0))) + 1e-5)).cpu().numpy()

    print(f"  Wired 3 JOKE-FREE biological anchors in {time.time()-t0:.1f}s! Max |d|: Coh={np.max(np.abs(Z_coh)):.2f}, Ben={np.max(np.abs(Z_ben)):.2f}, Def={np.max(np.abs(Z_def)):.2f}", flush=True)

    # 3. Extract HELD-OUT human humor test sets ONLY (for evaluation!) + 5-way X-ray!
    te_h_idx = np.where(te_h)[0]
    A_h1_te = get_mlp([H1[i]["prefix"] + H1[i]["target"] for i in te_h_idx], 32)
    A_hp_te = get_mlp([H1P[i]["prefix"] + H1P[i]["target"] for i in te_h_idx], 32)
    # Map original H1 index -> te_h_idx position for same_pairs_te
    h_pos = {orig: pos for pos, orig in enumerate(te_h_idx)}

    ny_te_ids = sorted(set(i for p in ny_te for i in p))
    ny_pos = {orig: pos for pos, orig in enumerate(ny_te_ids)}
    A_ny_te = get_mlp([NY[i]["prefix"] + NY[i]["target"] for i in ny_te_ids], 24)

    qa_te_ids = sorted(set(i for p in qa_te for i in p))
    qa_pos = {orig: pos for pos, orig in enumerate(qa_te_ids)}
    A_qa_te = get_mlp([QA[i]["prefix"] + QA[i]["target"] for i in qa_te_ids], 32)

    A_je = get_mlp([r["prefix"] + r["target"] for r in JE], 16)
    te_rd_idx = np.where(te_rd)[0]
    A_rd_te = get_mlp([RD[i]["prefix"] + RD[i]["target"] for i in te_rd_idx], 24)

    P_act = {k: get_mlp(v, 16) for k, v in PROBE_SETS.items()}

    # 4. Also compute supervised humor neuron map (on TRAIN ONLY) solely to measure neuron-level overlap with joke-free anchors!
    A_h1_tr = get_mlp([H1[i]["prefix"] + H1[i]["target"] for i in np.where(tr_h)[0][:800]], 32)
    A_hp_tr = get_mlp([H1P[i]["prefix"] + H1P[i]["target"] for i in np.where(tr_h)[0][:800]], 32)
    yh_tr = torch.tensor(y_h1[np.where(tr_h)[0][:800]], device="cuda", dtype=torch.float32); yh_tr = (yh_tr - yh_tr.mean()) / (yh_tr.std() + 1e-8)
    Z_sup_hd = np.zeros((nl, dm), np.float32)
    for li in range(nl):
        sdt = torch.tensor(sd_al[li], device="cuda")
        xh = (torch.tensor(A_h1_tr[:, li], device="cuda", dtype=torch.float32) - torch.tensor(A_hp_tr[:, li], device="cuda", dtype=torch.float32)) / sdt
        xhc = xh - xh.mean(0); Z_sup_hd[li] = ((xhc * yh_tr[:, None]).mean(0) / (xhc.std(0) + 1e-8)).cpu().numpy()

    print(f"  [NEURON-MAP ALIGNMENT WITH SUPERVISED HUMICRO_DELTA (across all {nl*dm:,} neurons)]:")
    for nm, G in [("Anchor A (Coherence)", Z_coh), ("Anchor B (Benignity)", Z_ben), ("Anchor C (Deflation)", Z_def)]:
        c_all = float(np.corrcoef(G.ravel(), Z_sup_hd.ravel())[0, 1])
        print(f"    corr({nm:22s}, Supervised_H_del) = {c_all:+.4f}")

    def topk(G, K):
        fl = G.ravel(); idx = np.argsort(np.abs(fl))[-K:][::-1]
        return [(int(i // dm), int(i % dm)) for i in idx], [float(np.sign(fl[i])) for i in idx]

    def score_circuit(ns, sg):
        """Return dict of scores on all 5 human benchmarks + 5-way X-ray using pure +/-1 binary weights!"""
        K = len(ns)
        s_hd = np.zeros(len(te_h_idx), np.float32)
        s_ny = np.zeros(len(ny_te_ids), np.float32)
        s_je = np.zeros(len(JE), np.float32)
        s_rd = np.zeros(len(te_rd_idx), np.float32)
        s_qa = np.zeros(len(qa_te_ids), np.float32)
        s_p  = {c: np.zeros(len(PROBE_SETS[c]), np.float32) for c in PROBE_SETS}
        for (li, ni), s in zip(ns, sg):
            mu, sd = mu_al[li, ni], sd_al[li, ni]
            s_hd += s * ((A_h1_te[:, li, ni].astype(np.float32) - A_hp_te[:, li, ni].astype(np.float32)) / sd)
            s_ny += s * ((A_ny_te[:, li, ni].astype(np.float32) - mu) / sd)
            s_je += s * ((A_je[:, li, ni].astype(np.float32) - mu) / sd)
            s_rd += s * ((A_rd_te[:, li, ni].astype(np.float32) - mu) / sd)
            s_qa += s * ((A_qa_te[:, li, ni].astype(np.float32) - mu) / sd)
            for c in PROBE_SETS:
                s_p[c] += s * ((P_act[c][:, li, ni].astype(np.float32) - mu) / sd)
        inv = 1.0 / np.sqrt(K)
        return {
            "hd": s_hd * inv, "ny": s_ny * inv, "je": s_je * inv, "rd": s_rd * inv, "qa": s_qa * inv,
            "p": {c: v * inv for c, v in s_p.items()},
        }

    def report_scores(name, S):
        r_hd = rc(S["hd"], y_h1[te_h_idx])
        ss = float(np.mean([S["hd"][h_pos[w]] > S["hd"][h_pos[l]] for w, l in same_pairs_te]))
        ny = float(np.mean([S["ny"][ny_pos[w]] > S["ny"][ny_pos[l]] for w, l in ny_te]))
        je = rc(S["je"], y_je)
        rd = rc(S["rd"], y_rd[te_rd_idx])
        qa = float(np.mean([S["qa"][qa_pos[w]] > S["qa"][qa_pos[l]] for w, l in qa_te]))
        lit = float(S["p"]["LITERAL"].mean())
        fj = float(S["p"]["FULL_JOKE"].mean()) - lit
        dg = float(S["p"]["DRY_GP"].mean()) - lit
        pd = float(S["p"]["PURE_DEGRAD"].mean()) - lit
        tr = float(S["p"]["TRAGEDY"].mean()) - lit
        fj_tr = float(np.mean(S["p"]["FULL_JOKE"][:, None] > S["p"]["TRAGEDY"][None, :]))
        fj_dg = float(np.mean(S["p"]["FULL_JOKE"][:, None] > S["p"]["DRY_GP"][None, :]))
        print(f"  {name:28s} | H_del={r_hd:+.3f} (SS={100*ss:4.1f}%) | NY={100*ny:4.1f}% | Jes={je:+.3f} | Red={rd:+.3f} | QA={100*qa:4.1f}% || FJ={fj:+5.2f} DG={dg:+5.2f} PD={pd:+5.2f} TR={tr:+5.2f} (FJ>TR={100*fj_tr:4.0f}% >DG={100*fj_dg:4.0f}%)")

    # Individual 64-bit joke-free anchor circuits!
    S_coh = score_circuit(*topk(Z_coh, 64))
    S_ben = score_circuit(*topk(Z_ben, 64))
    S_def = score_circuit(*topk(Z_def, 64))

    # Modular 3-Anchor Circuits (3 x 64 bits = 192 bits total, ZERO jokes ever seen!):
    # 1) Linear sum of the 3 standardized biological anchors
    def combine(mode):
        out = {}
        for k in ("hd", "ny", "je", "rd", "qa"):
            c, b, d = zsc(S_coh[k]), zsc(S_ben[k]), zsc(S_def[k])
            if mode == "sum":
                out[k] = c + b + d
            elif mode == "ben_def":
                out[k] = b + d
            elif mode == "coh_def":
                out[k] = c + d
            elif mode == "and_cap":
                # Two-Walls / Three-Gates capped minimum (like melody-hash!): fails if ANY gate collapses!
                out[k] = np.minimum(c, 1.0) + np.minimum(b, 1.0) + np.minimum(d, 1.0)
            elif mode == "soft_and":
                # Soft AND-gate: sigmoid(Coh) * sigmoid(Ben) * sigmoid(Def)
                sig = lambda x: 1.0 / (1.0 + np.exp(-x))
                out[k] = sig(c) * sig(b) * sig(d)
        # Standardize 5-way X-ray jointly across all 75 probe sentences (so categories stay comparable!)
        cats = list(PROBE_SETS.keys())
        c_all = np.concatenate([S_coh["p"][x] for x in cats])
        b_all = np.concatenate([S_ben["p"][x] for x in cats])
        d_all = np.concatenate([S_def["p"][x] for x in cats])
        zc, zb, zd = zsc(c_all), zsc(b_all), zsc(d_all)
        if mode == "sum": comb_p = zc + zb + zd
        elif mode == "ben_def": comb_p = zb + zd
        elif mode == "coh_def": comb_p = zc + zd
        elif mode == "and_cap": comb_p = np.minimum(zc, 1.0) + np.minimum(zb, 1.0) + np.minimum(zd, 1.0)
        elif mode == "soft_and":
            sig = lambda x: 1.0 / (1.0 + np.exp(-x))
            comb_p = sig(zc) * sig(zb) * sig(zd) * 4.0
        out["p"] = {}
        pos = 0
        for x in cats:
            n = len(PROBE_SETS[x]); out["p"][x] = comb_p[pos:pos + n]; pos += n
        return out

    # Also test a single unified 64-bit circuit selecting neurons that agree across ALL 3 joke-free anchors!
    ng = lambda G: G / (np.std(G) + 1e-8)
    Z_3sum = ng(Z_coh) + ng(Z_ben) + ng(Z_def)
    agree3 = (np.sign(Z_coh) == np.sign(Z_ben)) & (np.sign(Z_ben) == np.sign(Z_def))
    Z_3int = np.where(agree3, np.sign(Z_coh) * np.minimum(np.minimum(np.abs(ng(Z_coh)), np.abs(ng(Z_ben))), np.abs(ng(Z_def))), 0.0)
    S_3sum = score_circuit(*topk(Z_3sum, 64))
    S_3int = score_circuit(*topk(Z_3int, 64))

    # Random 64-neuron baseline
    r_ns = [(int(rng.integers(0, nl)), int(rng.integers(0, dm))) for _ in range(64)]
    r_sg = [float(rng.choice([-1, 1])) for _ in range(64)]
    S_rnd = score_circuit(r_ns, r_sg)

    print(f"\n  [ZERO-JOKE, ZERO-RATING BIOLOGICAL WIRING RESULTS ON ALL 5 HUMAN BENCHMARKS + 5-WAY X-RAY]")
    report_scores("Anchor A: Coherence (64b)",   S_coh)
    report_scores("Anchor B: Benignity (64b)",   S_ben)
    report_scores("Anchor C: Deflation (64b)",   S_def)
    report_scores("Modular: Ben + Def (128b)",   combine("ben_def"))
    report_scores("Modular: Coh + Def (128b)",   combine("coh_def"))
    report_scores("Modular: A+B+C Sum (192b)",   combine("sum"))
    report_scores("Modular: A+B+C Cap (192b)",   combine("and_cap"))
    report_scores("Modular: A*B*C AND (192b)",   combine("soft_and"))
    report_scores("Single 64b: 3-Anchor Sum",    S_3sum)
    report_scores("Single 64b: 3-Anchor Inter",  S_3int)
    report_scores("RANDOM 64 MLP neurons",       S_rnd)

    del mod, A_std, A_intact, A_shuf, A_safe, A_threat, A_high, A_low, A_h1_te, A_hp_te, A_ny_te, A_qa_te, A_je, A_rd_te, P_act, A_h1_tr, A_hp_tr
    gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 7!")
