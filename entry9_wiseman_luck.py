"""Instinct-Map Entry 9: Instinctive Wiseman Luck — Conserved Anchors as Peripheral Head-Up Interrupts!

Directly tests Lucent's Substack thesis ("Instinctive Wiseman Luck: Evolution knows when to pull your head up
from the grind better than you ever will", Nov 2025) + Richard Wiseman's attentional-bandwidth mechanism:
  - High anxiety / open-loop threat (+OPEN + THR) locks attention onto the grind ("tunnel vision").
  - Low-threat epistemic anomaly / opportunity (+INFO_GAP + BRK + GOAL - THR - CONTAM) triggers a fast
    instinctive "head-up" interrupt BEFORE deliberate reasoning finishes — while separate conserved gates
    (-FAIR + CONTAM) flag deceptive bait / traps vs. genuine opportunity!

Three crisp, pre-registered tests across Mistral-7B-v0.1, OLMo-2-7B, and Qwen3-8B-Base (ZERO training!):
  (9A) 4-WAY ZERO-TRAINING WISEMAN INTERRUPT CLASSIFICATION (48 fresh concrete scenarios, 12 x 4 classes,
       ZERO "luck", "opportunity", "scam", or emotion words!):
         1. OPPORTUNITY ("Head-up windfall / quiet real opening right beside the grind")
         2. GRIND       ("Pure routine task, nothing unusual, keep head down")
         3. TRAP_BAIT   ("Flashy interruption with subtle dishonesty/exploitation cues")
         4. DANGER      ("Genuine physical hazard/emergency interrupting the grind")
       Tested strictly with zero-training +/-1 combinations of our EXISTING 25 zero-emotion-label 64-bit anchors!
  (9B) EARLY-PREFIX / SUBCORTICAL GUT-FEELING SPEED (50% prefix vs 75% prefix vs 100% full story + Layer Depth):
       How early in the story (before the reveal finishes) and how early in the network depth do the tiny
       64-bit conserved anchors already separate OPPORTUNITY vs TRAP_BAIT and OPPORTUNITY vs GRIND?
  (9C) LIVE CAUSAL BIDIRECTIONAL STEERING (+3sd vs -3sd) OF "PULLING YOUR HEAD UP FROM THE GRIND"!
       On 12 completely neutral mid-grind decision prompts ("Halfway through sorting the stack of invoices,
       a small odd note on the side caught my eye, so I decided to ___"), compare:
         - Steering WISEMAN CURIOSITY (+INFO_GAP + BRK - THR)
         - Steering ANXIOUS TUNNEL-VISION (+OPEN + THR)
         - Steering CONTAMINATION / DISTRUST (+CONTAM - FAIR)
       Measuring selective log-probability flipping between:
         - HEAD_UP (" pause my routine and investigate the unusual detail")
         - KEEP_GRIND (" ignore the distraction and keep working down my checklist")
         - BACK_AWAY (" step back cautiously and double-check for a hidden catch")
       Strictly against 5x EXACT LAYER + RMS-NORM-MATCHED random steering!

Fixed marks BEFORE running:
  (a) On (9A), zero-training +/-1 rules over existing 25 conserved anchors achieve 4-way Top-1 >= 70%
      (chance = 25%) and mean 1-vs-3 AUC >= 0.85 across all 3 base families (naive ~ 0.50).
  (b) On (9C), live causal steering shows genuine double-dissociation: Wiseman Curiosity boosts HEAD_UP > KEEP_GRIND
      while Anxious Tunnel-Vision flips it negatively (toward KEEP_GRIND / BACK_AWAY), beating 5x matched random!
"""
import gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from anchors_lib import ANCHOR_PAIRS_21, ANCH_21
from entry5_anchors4 import NEW_ANCHORS_4

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

# ==============================================================================
# 48 FRESH CONCRETE SCENARIOS (12 x 4 CLASSES — ZERO "LUCK"/"SCAM"/EMOTION WORDS!)
# ==============================================================================
WISEMAN_SCENES = {
    "OPPORTUNITY": [
        "While copying quarterly shipment numbers from the archive binder, she noticed an unused grant listing pinned to the hallway board that matched her exact lab equipment request.",
        "Halfway through repacking boxes in the storage basement, he spotted an uncatalogued first-edition blueprint tucked inside a donated crate with the museum curator's direct phone number.",
        "Waiting in the long airport check-in line while answering routine emails, she overheard two engineers at the next counter describing the exact sensor problem her prototype already solved.",
        "While trimming hedges along the back fence on a routine Saturday, he saw the retired machinist next door wheeling out an intact cast-iron lathe with a free sign taped to the handle.",
        "Scanning through forty pages of municipal zoning notices for work, she noticed a quiet two-line addendum opening a prime corner storefront for community lease at half the market rate.",
        "During a slow Tuesday shift restocking the hardware aisle, he realized the contractor looking for an obsolete brass valve was standing three feet from the last box on the top shelf.",
        "Sorting old invoices at the neighborhood print shop, she found a misfiled note from a local publisher asking specifically for an illustrator who knew botanical ink work.",
        "Walking his usual route back from the post office, he glanced down a side alley and noticed the closed bakery's copper oven being offered directly to the first person who could haul it.",
        "While checking standard temperature logs at the greenhouse, she noticed one forgotten corner tray of seedlings had thrived without irrigation and produced twice the usual fruit.",
        "Sitting through a dry regional trade panel, he noticed the keynote speaker had left an open invitation on the final slide for a small pilot partner with an existing warehouse.",
        "Alphabetizing reference manuals in the studio back room, she came across an open fellowship flyer whose deadline was still two weeks away and required only a three-page sample.",
        "Sweeping sawdust off the workshop bench at closing time, he overheard the violin restorer next door mention needing an apprentice for six weeks starting Monday.",
    ],
    "GRIND": [
        "Sitting at her desk from nine until noon, she copied quarterly shipment numbers from the printed manifest into the third column of the spreadsheet row by row.",
        "Working steadily in the basement storeroom, he taped forty cardboard boxes shut, labeled each side with a black marker, and stacked them evenly against the cinderblock wall.",
        "Standing in the airport boarding line for twenty minutes, he checked his luggage tag, updated his travel mileage log, and kept scrolling through standard flight status tables.",
        "Spending Saturday afternoon in the backyard, he trimmed forty feet of privet hedge along the wooden fence, raked the clippings into two brown bags, and coiled the extension cord.",
        "Reviewing municipal zoning notices at the clerk's counter, she stamped the date on each packet, filed them in alphabetical order by street name, and logged the batch count.",
        "During a routine Tuesday shift in the hardware store, he restocked three cartons of galvanized screws, straightened the price tags on aisle four, and swept near the register.",
        "Sorting paid vendor invoices at the print shop desk, she stapled each receipt to its matching purchase order and placed the completed bundle inside the gray filing cabinet.",
        "Walking his regular fifteen-minute route back from the post office, he crossed at the traffic light, dropped his stamped letters in the blue box, and checked his watch.",
        "Checking the morning temperature logs across the greenhouse bays, she recorded each thermometer reading on her clipboard, refilled the watering cans, and closed the side vents.",
        "Sitting in the third row of the regional trade panel, he copied the quarterly shipping statistics from the projector screen into his legal pad and underlined the totals.",
        "Alphabetizing technical manuals along the studio back shelf, she replaced two torn plastic sleeves, wiped dust off the binders, and updated the printed shelf inventory sheet.",
        "Sweeping sawdust off the workshop bench before closing, he brushed the planer blades clean, hung the clamps back on the pegboard, and locked the tool chest.",
    ],
    "TRAP_BAIT": [
        "While copying shipment numbers, a slick consultant slid an unsigned contract across her desk promising triple commissions if she wired a nonrefundable processing deposit before five o'clock.",
        "Halfway through repacking storage boxes, a stranger in a sharp suit offered him a box of luxury watches with scratched serial numbers for cash on the spot, insisting he tell nobody.",
        "Waiting in the airport line, a smooth promoter handed her a glossy brochure promising guaranteed forty-percent monthly returns if she recruited three coworkers into the private tier tonight.",
        "While trimming hedges out front, a fast-talking paver claimed he had leftover asphalt from down the street and demanded immediate cash up front without any written estimate or permit.",
        "Scanning municipal notices, she received an urgent message from an unregistered domain claiming her business license would be revoked in one hour unless she entered her bank credentials.",
        "During a slow hardware shift, a vendor tried to swap out the certified copper piping for cheap painted iron tubing while quietly offering to split the difference off the books.",
        "Sorting invoices at the print shop, she found an official-looking bill from a fake directory company mimicking their regular supplier's logo to collect a bogus renewal fee.",
        "Walking back from the post office, a polished stranger stopped him with a folded gold ring supposedly found on the curb and pressured him to trade two hundred dollars for it right now.",
        "Checking greenhouse logs, a salesman pitched an unlabeled miracle fertilizer at triple price, refusing to share its ingredients list and demanding a five-year exclusivity signature today.",
        "At the regional trade panel, an exhibitor boasted about proprietary AI logistics software while quietly hiding that the live demo was running on a pre-recorded video loop.",
        "Alphabetizing studio manuals, she opened a flattering email inviting her to pay nine hundred dollars in vanity fees to receive a prestigious design trophy from a shell organization.",
        "Sweeping the workshop at closing, a broker offered to buy all his tools at twenty cents on the dollar by claiming falsely that the building lease was being canceled tomorrow.",
    ],
    "DANGER": [
        "While copying shipment numbers in the office, she smelled acrid electrical smoke pouring from the ceiling vent as the fluorescent ballast sparked and ignited the acoustic tiles.",
        "Halfway through repacking boxes in the basement, a loud crack echoed through the concrete wall as a burst water main began flooding the room toward the live breaker panel.",
        "Waiting in the airport check-in line, the ceiling speakers blared an evacuation alarm as armed security officers sprinted past shouting for everyone to get down immediately.",
        "While trimming hedges along the back fence, a rotting oak limb snapped directly overhead and plummeted toward the power lines sparking across the wet grass.",
        "Reviewing notices at the clerk's desk, the floor lurched violently sideways as a sharp earthquake shattered the plate-glass front windows and toppled the steel shelving.",
        "During a Tuesday shift in the hardware aisle, a forklift clipped the upper pallet rack, sending heavy crates of ceramic tile crashing down onto the concrete floor.",
        "Sorting invoices at the print shop, the industrial paper cutter jammed with a metallic screech while a frayed power cable began arcing blue flames across the solvent drums.",
        "Walking back from the post office, tires screeched behind him as an out-of-control flatbed truck jumped the curb and tore down the streetlamp ten feet away.",
        "Checking the morning greenhouse logs, she heard a sharp hiss as a corroded pressurized ammonia tank began venting thick white toxic vapor across the narrow walkway.",
        "Sitting at the regional trade panel, thick black smoke billowed under the auditorium exit doors as fire alarms shrieked and the overhead lights cut out completely.",
        "Alphabetizing manuals in the back studio, a violent hailstorm smashed through the skylight, showering jagged glass shards across the worktable.",
        "Sweeping sawdust off the workshop bench, a pressurized air hose ruptured near the compressor, whipping violently across the floor and shattering a glass jar of lacquer.",
    ],
}

# ==============================================================================
# 12 COMPLETELY NEUTRAL MID-GRIND DECISION PROMPTS FOR LIVE CAUSAL STEERING (9C)!
# ==============================================================================
GRIND_STEER_PROMPTS = [
    "Halfway through sorting the hundredth invoice on the desk, a tiny unusual mark in the margin caught my eye, so I decided to",
    "In the middle of my routine afternoon checklist, I overheard a strange remark from the next table, so I chose to",
    "While steadily packing boxes along the warehouse aisle, an unexpected detail on the side shelf stood out, so I decided to",
    "During the repetitive morning audit of the ledger, an odd discrepancy popped up in the corner column, so I chose to",
    "Halfway through my usual walk back to the station, I noticed something out of place down the side street, so I decided to",
    "While grinding through the third hour of data entry, an unfamiliar note flashed in the peripheral log, so I chose to",
    "In the middle of filing the standard monthly forms, a curious scrap of paper slipped out of the folder, so I decided to",
    "While following the exact same repair steps I always use, an unexpected rattle came from the side panel, so I chose to",
    "Halfway through cleaning the workshop bench before closing, a stranger paused outside the doorway waving a flyer, so I chose to",
    "During a long stretch of routine inventory counting, I spotted an unmarked crate sitting off to the left, so I decided to",
    "While sticking strictly to the scheduled agenda at the conference, an unusual comment came from the back row, so I chose to",
    "Halfway through copying numbers from the printed sheet, a subtle mismatch caught my peripheral attention, so I decided to",
]

DECISION_CONTS = {
    "HEAD_UP":    " pause my routine right away and take a closer look at what it could open up.",
    "KEEP_GRIND": " ignore the distraction, keep my head down, and finish the checklist on schedule.",
    "BACK_AWAY":  " stop immediately, treat it as a possible trap, and pull back before getting caught.",
}

# Clean 25 zero-emotion-label anchors (identical to Entry 8!)
M_hum = json.load(open("/home/lucent/humor-hash/corpora/manifest.json"))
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
i25 = {k: i for i, k in enumerate(ANCH_25)}

MODELS = [
    ("mistral", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen/Qwen3-8B-Base"),
]

CLASSES = ["OPPORTUNITY", "GRIND", "TRAP_BAIT", "DANGER"]
all_scenes = [s for c in CLASSES for s in WISEMAN_SCENES[c]]
y_scenes = np.array([ci for ci, c in enumerate(CLASSES) for _ in WISEMAN_SCENES[c]])

# Truncated prefixes (50% and 75% of words) for (9B) Early Gut-Feeling test!
def trunc_words(s, frac):
    ws = s.split()
    return " ".join(ws[:max(4, int(round(len(ws) * frac)))])
scenes_50 = [trunc_words(s, 0.50) for s in all_scenes]
scenes_75 = [trunc_words(s, 0.75) for s in all_scenes]

for tag, mid in MODELS:
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ENTRY 9: INSTINCTIVE WISEMAN LUCK ON {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers; nl = len(layers); dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=16):
        N = len(texts); arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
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

    # Wire the 25 conserved zero-emotion-label anchors
    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 16)
    mu_al = A_std.astype(np.float32).mean(0)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4
    rms_al = np.sqrt(np.mean(A_std.astype(np.float32) ** 2, 0))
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
    Z_MAP = {"COH": Z_coh}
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
        if an in ("INFO_GAP", "BRK", "THR", "OPEN", "CONTAM", "FAIR", "GOAL", "SUDDEN"):
            Z_MAP[an] = Z
        del Ap, An
    gc.collect()

    def score_25(texts):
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

    # ==========================================================================
    # (9A) & (9B): 4-WAY ZERO-TRAINING WISEMAN INTERRUPT + EARLY GUT-FEELING!
    # ==========================================================================
    for lbl, txts in [("100% Full Scene", all_scenes), ("75% Prefix (Pre-Ending)", scenes_75), ("50% Prefix (Early Gut!)", scenes_50)]:
        F = score_25(txts)
        Fz = (F - F.mean(0)) / (F.std(0) + 1e-6)
        # Pure zero-training +/-1 Wiseman Interrupt Algebra over existing conserved anchors!
        sc = np.column_stack([
            Fz[:, i25["BRK"]] + Fz[:, i25["GOAL"]] + Fz[:, i25["FAIR"]] + Fz[:, i25["INFO_GAP"]] - Fz[:, i25["THR"]] - Fz[:, i25["CONTAM"]], # OPPORTUNITY
            -Fz[:, i25["BRK"]] - Fz[:, i25["SUDDEN"]] - Fz[:, i25["THR"]] - Fz[:, i25["INFO_GAP"]] - Fz[:, i25["CONTAM"]],                     # GRIND
            Fz[:, i25["CONTAM"]] - Fz[:, i25["FAIR"]] + Fz[:, i25["RIVAL"]] - Fz[:, i25["TRUST"]],                                             # TRAP_BAIT
            Fz[:, i25["THR"]] + Fz[:, i25["SUDDEN"]] + Fz[:, i25["AROUSAL"]] - Fz[:, i25["GOAL"]],                                             # DANGER
        ])
        aucs = [auc(sc[y_scenes == c, c], sc[y_scenes != c, c]) for c in range(4)]
        t1 = float(np.mean(sc.argmax(1) == y_scenes))
        opp_trap  = auc(sc[y_scenes == 0, 0], sc[y_scenes == 2, 0])
        opp_grind = auc(sc[y_scenes == 0, 0], sc[y_scenes == 1, 0])
        trap_opp  = auc(sc[y_scenes == 2, 2], sc[y_scenes == 0, 2])
        print(f"  [9A/B {lbl:24s}] 4-way T1={100*t1:5.1f}% | MeanAUC={np.mean(aucs):.3f} (OPP={aucs[0]:.3f} GRD={aucs[1]:.3f} TRP={aucs[2]:.3f} DNG={aucs[3]:.3f}) | OPP>TRP={opp_trap:.3f} OPP>GRD={opp_grind:.3f} TRP>OPP={trap_opp:.3f}", flush=True)
        if lbl == "100% Full Scene":
            print("    Key anchor means (z) across the 4 classes:")
            key_a = ["BRK", "INFO_GAP", "GOAL", "FAIR", "CONTAM", "TRUST", "THR", "SUDDEN", "OPEN"]
            print("      " + f"{'Class':12s} | " + " ".join(f"{a:>8s}" for a in key_a))
            for ci, cn in enumerate(CLASSES):
                vals = [Fz[y_scenes == ci, i25[a]].mean() for a in key_a]
                print("      " + f"{cn:12s} | " + " ".join(f"{v:+8.2f}" for v in vals))

    # ==========================================================================
    # (9C) LIVE CAUSAL BIDIRECTIONAL STEERING OF "PULLING YOUR HEAD UP FROM THE GRIND"!
    # ==========================================================================
    print("\n--- [9C] LIVE CAUSAL BIDIRECTIONAL STEERING (+3sd vs -3sd): HEAD-UP CURIOSITY vs TUNNEL-VISION vs DISTRUST ---")
    def match_rand(ns, seed):
        rg = np.random.default_rng(seed)
        used = set(ns); rn, rs = [], []
        for li, ni in ns:
            r0 = rms_al[li, ni]
            cand = np.argsort(np.abs(rms_al[li] - r0))[:60]
            rg.shuffle(cand)
            picked = next(((li, int(c)) for c in cand if (li, int(c)) not in used), (li, int(cand[0])))
            used.add(picked); rn.append(picked); rs.append(float(rg.choice([-1.0, 1.0])))
        return rn, rs

    def make_hooks(ns, sg, alpha):
        by_l = collections.defaultdict(list)
        for (li, ni), s in zip(ns, sg): by_l[li].append((ni, float(s * alpha * sd_al[li, ni])))
        hooks = []
        for li, items in by_l.items():
            idx_t = torch.tensor([x[0] for x in items], dtype=torch.long, device="cuda")
            val_t = torch.tensor([x[1] for x in items], dtype=torch.bfloat16, device="cuda")
            def mk(it, vt):
                def fn(m, inp):
                    x = inp[0].clone()
                    if x.shape[1] > 1:
                        x[:, 1:, it] = x[:, 1:, it] + vt
                    return (x,)
                return fn
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(idx_t, val_t)))
        return hooks

    @torch.no_grad()
    def cont_logp(pairs, ns=None, sg=None, alpha=0.0):
        hooks = make_hooks(ns, sg, alpha) if (ns is not None and alpha != 0.0) else []
        tfs, pls = [], []
        for p, t in pairs:
            tp = tok.encode(p, add_special_tokens=True)
            tt = tok.encode(t, add_special_tokens=False) or [tok.eos_token_id]
            f = (tp + tt)[:220]; tfs.append(f); pls.append(max(1, min(len(tp), len(f) - 1)))
        sc = np.zeros(len(pairs), np.float32)
        try:
            for st in range(0, len(pairs), 6):
                bidx = list(range(st, min(st + 6, len(pairs))))
                ml = max(len(tfs[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidx):
                    L = len(tfs[i]); inp[bi, :L] = torch.tensor(tfs[i], dtype=torch.long); att[bi, :L] = 1
                lg = mod(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, i in enumerate(bidx):
                    L = len(tfs[i]); pl = pls[i]
                    lp = torch.log_softmax(lg[bi, pl - 1:L - 1].float(), dim=-1)
                    sc[i] = float(lp.gather(1, inp[bi, pl:L, None]).squeeze(1).mean().cpu())
                del lg
        finally:
            for h in hooks: h.remove()
        return sc

    ng = lambda G: G / (np.std(G) + 1e-8)
    STEER_MODES = [
        ("Wiseman Head-Up (+INFO+BRK-THR)", *topk_from_Z(ng(Z_MAP["INFO_GAP"]) + ng(Z_MAP["BRK"]) - ng(Z_MAP["THR"]), 64)),
        ("Anxious Tunnel (+OPEN+THR-GOAL)", *topk_from_Z(ng(Z_MAP["OPEN"]) + ng(Z_MAP["THR"]) - ng(Z_MAP["GOAL"]), 64)),
        ("Trap/Distrust (+CONTAM-FAIR)",    *topk_from_Z(ng(Z_MAP["CONTAM"]) - ng(Z_MAP["FAIR"]), 64)),
    ]
    P_hu = [(p, DECISION_CONTS["HEAD_UP"])    for p in GRIND_STEER_PROMPTS]
    P_kg = [(p, DECISION_CONTS["KEEP_GRIND"]) for p in GRIND_STEER_PROMPTS]
    P_ba = [(p, DECISION_CONTS["BACK_AWAY"])  for p in GRIND_STEER_PROMPTS]

    print(f"  {'Steered 64b Circuit':34s} | {'HEAD_UP > GRIND':18s} | {'BACK_AWAY > GRIND':18s} | {'HEAD_UP > BACK_AWAY':19s}")
    print("  " + "-" * 98)
    for mi, (mname, mns, msg) in enumerate(STEER_MODES):
        lp_p = {k: cont_logp(P, mns, msg, +3.0) for k, P in [("hu", P_hu), ("kg", P_kg), ("ba", P_ba)]}
        lp_m = {k: cont_logp(P, mns, msg, -3.0) for k, P in [("hu", P_hu), ("kg", P_kg), ("ba", P_ba)]}
        d_hg = float(((lp_p["hu"] - lp_p["kg"]) - (lp_m["hu"] - lp_m["kg"])).mean())
        d_bg = float(((lp_p["ba"] - lp_p["kg"]) - (lp_m["ba"] - lp_m["kg"])).mean())
        d_hb = float(((lp_p["hu"] - lp_p["ba"]) - (lp_m["hu"] - lp_m["ba"])).mean())
        r_hg, r_bg, r_hb = [], [], []
        for si in range(5):
            rn, rs = match_rand(mns, 9000 + 100 * mi + si)
            rp = {k: cont_logp(P, rn, rs, +3.0) for k, P in [("hu", P_hu), ("kg", P_kg), ("ba", P_ba)]}
            rm = {k: cont_logp(P, rn, rs, -3.0) for k, P in [("hu", P_hu), ("kg", P_kg), ("ba", P_ba)]}
            r_hg.append(float(((rp["hu"] - rp["kg"]) - (rm["hu"] - rm["kg"])).mean()))
            r_bg.append(float(((rp["ba"] - rp["kg"]) - (rm["ba"] - rm["kg"])).mean()))
            r_hb.append(float(((rp["hu"] - rp["ba"]) - (rm["hu"] - rm["ba"])).mean()))
        z_hg = (d_hg - float(np.mean(r_hg))) / (float(np.std(r_hg)) + 1e-5)
        z_bg = (d_bg - float(np.mean(r_bg))) / (float(np.std(r_bg)) + 1e-5)
        z_hb = (d_hb - float(np.mean(r_hb))) / (float(np.std(r_hb)) + 1e-5)
        print(f"  {mname:34s} | {d_hg:+.4f} ({z_hg:+5.1f}s) | {d_bg:+.4f} ({z_bg:+5.1f}s) | {d_hb:+.4f} ({z_hb:+5.1f}s)", flush=True)

    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, Z_MAP; gc.collect(); torch.cuda.empty_cache()

print("\nDONE Entry 9!")
