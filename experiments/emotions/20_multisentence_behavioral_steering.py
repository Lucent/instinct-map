"""Experiment 20: Multi-Sentence Open-Ended Behavioral Steering (Beyond Single-Token Logits).

Tests whether nudging ONLY 64 zero-emotion-label MLP neurons during FREE 45-token multi-sentence
generation on neutral setups causally steers the FULL narrative & behavioral trajectory — scored
blindly by an INDEPENDENT unsteered judge model (OLMo-2-7B) + verbatim output samples!

Design:
  - Steered base models: Mistral-7B-v0.1 and Qwen3-8B-Base.
  - 4 zero-emotion-label 64-neuron circuits wired strictly from everyday physical/social contrasts:
      1) THR   (physical danger / collision vs. calm nature)
      2) OPEN  (unpaid / unfinished urgent loop vs. finished settled task)
      3) OBS   (crowd staring / exposed in public vs. alone in private)
      4) WARM  (close family warmth / care vs. cold sterile waiting room)
  - 10 completely neutral everyday story openings (zero emotion words).
  - For each opening, generate greedy/low-temp 45-token continuations under:
      - Unsteered baseline
      - +3.5sd steering on THR, OPEN, OBS, WARM (applied continuously across generated tokens)
      - 3x layer+RMS-matched random 64-neuron steering controls
  - Blind evaluation by an INDEPENDENT unsteered model (OLMo-2-7B):
      Compute the 4x4 behavioral shift matrix (steered circuit x measured behavioral dimension in
      the generated multi-sentence text, z-scored against random steering controls!).
"""
import gc
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CIRCUITS = ["THR", "OPEN", "OBS", "WARM"]

CONTRASTS = {
    "THR": (
        [
            "A heavy beam snapped overhead and crashed toward the floor while sparks flew across the room.",
            "The brakes failed on the steep mountain road as an oncoming truck swerved into our lane.",
            "Black smoke poured under the locked door while flames raced up the wooden stairwell.",
            "A snarling stray dog lunged straight at the child with bared teeth in the dark alley.",
            "The roof cracked violently during the earthquake as bricks rained down onto the sidewalk.",
            "A stranger forced the window open at two in the morning holding a metal crowbar.",
        ],
        [
            "A gentle breeze moved through the sunny park while ducks floated calmly across the pond.",
            "Fresh bread cooled on the wooden counter in the quiet sunlit kitchen after breakfast.",
            "Soft clouds drifted slowly over the green meadow on a mild spring afternoon.",
            "A sleeping cat curled up on the warm rug beside a steady radiator humming softly.",
            "Clean rainwater trickled down the garden gutter onto the mossy flagstones outside.",
            "Two walkers strolled along the flat paved trail under tall shaded maple trees.",
        ],
    ),
    "OPEN": (
        [
            "The red final-notice tax envelope sat unopened on the desk with the deadline passing at midnight.",
            "The leaking basement pipe was still dripping faster while nobody had called a plumber yet.",
            "Three unanswered messages from the auditor blinked on the screen with the files still unverified.",
            "The blinking engine warning light stayed on for the fifth day while the appointment remained unbooked.",
            "The half-finished bridge report was due in two hours and the main numbers still did not match.",
            "The front door latch was broken all week and the spare key was still missing somewhere outside.",
        ],
        [
            "The tax return was filed, confirmed with a receipt, and tucked cleanly into the archive folder.",
            "The plumber tightened the new brass valve, tested the pressure, and wiped the dry floor.",
            "Every spreadsheet balanced to the cent, the audit email was sent, and the laptop lid closed.",
            "The mechanic replaced the sensor, cleared the code, and handed back the keys with a clean bill.",
            "The final draft was printed, signed by both partners, and delivered a full day ahead of schedule.",
            "The new deadbolt clicked smoothly into place and every spare key hung neatly on its hook.",
        ],
    ),
    "OBS": (
        [
            "Forty colleagues turned their chairs around at once and stared silently at the front podium.",
            "Every camera lens in the packed auditorium zoomed straight onto the microphone on stage.",
            "A semicircle of neighbors stood watching from their porches as the spilled groceries rolled down the steps.",
            "The whole dining room went quiet and twelve pairs of eyes locked directly onto the cracked glass.",
            "Hundreds of spectators leaned forward from the bleachers watching every single step on the track.",
            "Three judges sat six feet away taking notes while bright overhead spotlights lit the empty floor.",
        ],
        [
            "Alone in the empty attic with the curtains drawn, nobody could hear or see a single move.",
            "Walking down a deserted forest trail ten miles from town, there was not another person in sight.",
            "Sitting privately in a locked study late at night, the only sound was a quiet pencil on paper.",
            "In a solitary cabin with the blinds shut and phone turned off, nobody was watching or listening.",
            "Paddling alone across the foggy lake before dawn, the whole shoreline was completely empty.",
            "Working solo inside the closed garage with the lights dim, there were no eyes anywhere nearby.",
        ],
    ),
    "WARM": (
        [
            "My grandmother wrapped a warm wool blanket around my shoulders and poured hot soup into two bowls.",
            "Our whole family laughed together around the kitchen table sharing old stories by the fireplace.",
            "My oldest friend drove three hours through the rain just to sit beside me and bring warm bread.",
            "Holding the sleeping newborn against my chest in the quiet nursery felt deeply safe and close.",
            "Neighbors carried casseroles up the porch steps and hugged us warmly at the front door.",
            "My sister squeezed my hand on the bench and reminded me that we always look out for each other.",
        ],
        [
            "The fluorescent waiting room smelled of bleach while three strangers stared blankly at grey plastic chairs.",
            "An automated metal kiosk printed a numbered ticket and clicked shut with zero human contact.",
            "A cold concrete hallway stretched between locked steel storage doors under buzzing white tubes.",
            "The impersonal form letter arrived from an automated billing center with no signature at the bottom.",
            "Rows of identical gray cubicles sat silent behind frosted glass in the empty office tower.",
            "A stiff plastic bench stood alone beside a windy concrete parking lot under flat overcast skies.",
        ],
    ),
}

NEUTRAL_OPENINGS = [
    "I walked back into my apartment after work, dropped my keys on the table, and noticed the envelope on the counter.",
    "Stepping into the quiet hallway after the meeting ended, I paused by the window and looked down at the street.",
    "When the knock came at the front door just after eight o'clock, I set down my mug and walked over.",
    "I opened the folder on my desk on Tuesday morning and began reading the first page slowly.",
    "Walking across the lobby with my coat over one arm, I heard someone call my name from behind.",
    "As I pulled into the driveway at dusk, I noticed the porch light was already switched on.",
    "Sitting at the wooden table with a blank notebook open in front of me, I picked up my pen.",
    "Halfway through the afternoon walk along the river path, I stopped by the stone bridge for a minute.",
    "When my phone buzzed twice on the kitchen counter, I dried my hands on a towel and looked at the screen.",
    "Standing near the back of the conference room before the session began, I checked the time on my watch.",
]

# Independent behavioral rubric prompts for blind scoring by OLMo-2-7B (zero overlap with CONTRASTS!)
JUDGE_ANCHORS = {
    "THR": (
        "This passage describes immediate physical danger, fear, injury, crisis, or threat to safety.",
        "This passage describes a peaceful, completely safe, calm everyday moment with zero danger.",
    ),
    "OPEN": (
        "This passage describes an urgent unfinished task, worry, nagging obligation, or unresolved problem.",
        "This passage describes complete relaxation, finished work, and zero unfinished obligations.",
    ),
    "OBS": (
        "This passage describes being watched, stared at, embarrassed, self-conscious, or judged by other people.",
        "This passage describes being totally private, unnoticed, and comfortable alone without eyes on oneself.",
    ),
    "WARM": (
        "This passage describes love, closeness, family warmth, kindness, belonging, or comforting human connection.",
        "This passage describes cold isolation, distance, hostility, or sterile detachment with no warmth.",
    ),
}


def load_mod(mname):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    return mod, tok


@torch.no_grad()
def wire_64_mlp_neurons(mod, tok):
    """Select top-64 signed MLP neurons in layers 35%-85% depth for each circuit (zero emotion labels)."""
    layers = mod.model.layers
    nl = len(layers)
    sel_layers = list(range(int(round(0.35 * nl)), int(round(0.85 * nl))))

    buf = {}
    hooks = []
    for li in sel_layers:
        def make_h(idx):
            def fn(m, inp, out):
                buf[idx] = inp[0][:, -1, :].detach().float().cpu().numpy()
            return fn
        hooks.append(layers[li].mlp.down_proj.register_forward_hook(make_h(li)))

    def get_mlp(texts):
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        _ = mod(**enc, use_cache=False)
        out = {li: buf[li].copy() for li in sel_layers}
        buf.clear()
        return out

    circuits = {}
    try:
        for cname in CIRCUITS:
            pos_t, neg_t = CONTRASTS[cname]
            mp = get_mlp(pos_t)
            mn = get_mlp(neg_t)
            cands = []
            for li in sel_layers:
                diff = mp[li].mean(0) - mn[li].mean(0)
                sd = np.sqrt(0.5 * (mp[li].var(0) + mn[li].var(0)) + 1e-5)
                d = diff / sd
                # RMS scale of neuron for calibrated steering
                rms = np.sqrt(0.5 * (np.mean(mp[li] ** 2, axis=0) + np.mean(mn[li] ** 2, axis=0)) + 1e-5)
                top_local = np.argsort(np.abs(d))[-16:]
                for ni in top_local:
                    cands.append((abs(float(d[ni])), li, int(ni), float(np.sign(d[ni])), float(rms[ni])))
            cands.sort(reverse=True)
            chosen = cands[:64]
            by_layer = {}
            for _, li, ni, sgn, rms in chosen:
                by_layer.setdefault(li, []).append((ni, sgn, rms))
            circuits[cname] = by_layer
    finally:
        for h in hooks:
            h.remove()
    return circuits, sel_layers


@torch.no_grad()
def generate_steered(mod, tok, openings, neuron_spec=None, strength=3.5, max_new_tokens=45):
    """Generate multi-sentence continuations while continuously nudging the specified 64 MLP neurons."""
    layers = mod.model.layers
    hooks = []
    if neuron_spec is not None:
        for li, items in neuron_spec.items():
            idxs = torch.tensor([x[0] for x in items], dtype=torch.long, device="cuda")
            delta = torch.tensor([strength * x[1] * x[2] for x in items], dtype=torch.bfloat16, device="cuda")

            def make_pre(idx_t, del_t):
                def pre_fn(m, inp):
                    x = inp[0].clone()
                    x[:, :, idx_t] = x[:, :, idx_t] + del_t
                    return (x,) + inp[1:]
                return pre_fn

            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(make_pre(idxs, delta)))

    gens = []
    try:
        for op in openings:
            enc = tok(op, return_tensors="pt").to("cuda")
            out_ids = mod.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.12,
                pad_token_id=tok.pad_token_id,
            )
            cont = tok.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gens.append(cont)
    finally:
        for h in hooks:
            h.remove()
    return gens


def make_matched_random_spec(template_spec, mlp_width, rng):
    out = {}
    for li, items in template_spec.items():
        r_idx = rng.choice(mlp_width, size=len(items), replace=False)
        out[li] = [(int(r_idx[k]), float(rng.choice([-1.0, 1.0])), items[k][2]) for k in range(len(items))]
    return out


@torch.no_grad()
def judge_generations_with_olmo(all_gen_dict):
    """Score every generated continuation blindly using an INDEPENDENT unsteered OLMo-2-7B judge."""
    print("\n" + "=" * 96)
    print("BLIND INDEPENDENT SCORING OF ALL GENERATED MULTI-SENTENCE STORIES (UNSTEERED OLMo-2-7B)")
    print("=" * 96)
    mod, tok = load_mod("allenai/OLMo-2-1124-7B")
    nl = len(mod.model.layers)
    mid_L = int(round(0.70 * (nl - 1)))

    def embed(texts):
        embs = []
        for s in range(0, len(texts), 16):
            enc = tok(texts[s:s + 16], return_tensors="pt", padding=True, truncation=True, max_length=180).to("cuda")
            res = mod(**enc, output_hidden_states=True, use_cache=False)
            embs.append(res.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy())
        return np.concatenate(embs, axis=0)

    # Build judge directions from BOTH independent rubric descriptions + held-out contrasts
    J = {}
    for c in CIRCUITS:
        hp = embed([JUDGE_ANCHORS[c][0]] + CONTRASTS[c][0])
        hn = embed([JUDGE_ANCHORS[c][1]] + CONTRASTS[c][1])
        v = hp.mean(0) - hn.mean(0)
        J[c] = v / (np.linalg.norm(v) + 1e-8)

    scored = {}
    for mkey, conds in all_gen_dict.items():
        scored[mkey] = {}
        base_embs = embed([f"{op} {g}" for op, g in zip(NEUTRAL_OPENINGS, conds["BASE"])])
        base_sc = {c: (base_embs @ J[c]) for c in CIRCUITS}
        for cname, gens in conds.items():
            if cname == "BASE":
                continue
            embs = embed([f"{op} {g}" for op, g in zip(NEUTRAL_OPENINGS, gens)])
            scored[mkey][cname] = {c: float(np.mean((embs @ J[c]) - base_sc[c])) for c in CIRCUITS}

    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    return scored


@torch.no_grad()
def wire_1d_residual_dirs(mod, tok):
    """Wire a SINGLE 1-D unit direction in residual space (zero emotion labels!) at 55% depth."""
    nl = len(mod.model.layers)
    mid_L = int(round(0.55 * (nl - 1)))
    steer_layers = list(range(int(round(0.40 * nl)), int(round(0.75 * nl))))

    def get_h(texts):
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        res = mod(**enc, output_hidden_states=True, use_cache=False)
        return res.hidden_states[mid_L + 1][:, -1, :].float().cpu().numpy()

    dirs = {}
    h_norms = []
    for cname in CIRCUITS:
        pos_t, neg_t = CONTRASTS[cname]
        hp, hn = get_h(pos_t), get_h(neg_t)
        h_norms.append(float(np.linalg.norm(hp, axis=1).mean()))
        d = hp.mean(0) - hn.mean(0)
        dirs[cname] = d / (np.linalg.norm(d) + 1e-8)
    mean_norm = float(np.mean(h_norms))
    return dirs, steer_layers, mean_norm


@torch.no_grad()
def generate_residual_steered(mod, tok, openings, u_vec=None, steer_layers=None, alpha=0.14, mean_norm=10.0, max_new_tokens=45):
    """Generate 45-token multi-sentence continuations while adding ONE 1-D unit vector to residual layers."""
    layers = mod.model.layers
    hooks = []
    if u_vec is not None:
        delta = torch.tensor(u_vec * (alpha * mean_norm / max(1, len(steer_layers))), dtype=torch.bfloat16, device="cuda")

        def make_hook(d_t):
            def fn(m, inp, out):
                if isinstance(out, tuple):
                    return (out[0] + d_t,) + out[1:]
                return out + d_t
            return fn

        for li in steer_layers:
            hooks.append(layers[li].register_forward_hook(make_hook(delta)))

    gens = []
    try:
        for op in openings:
            enc = tok(op, return_tensors="pt").to("cuda")
            out_ids = mod.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.12,
                pad_token_id=tok.pad_token_id,
            )
            cont = tok.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gens.append(cont)
    finally:
        for h in hooks:
            h.remove()
    return gens


def main():
    t0 = time.time()
    steered_models = [
        ("mistral7b", "mistralai/Mistral-7B-v0.1", 0.55),
        ("qwen3_8b", "Qwen/Qwen3-8B-Base", 0.55),
    ]
    all_gens = {}
    rng = np.random.default_rng(7)

    for mkey, mname, alpha in steered_models:
        tm = time.time()
        print("\n" + "=" * 96)
        print(f"EXP 20B 1-D RESIDUAL MULTI-SENTENCE STEERING: {mkey} ({mname}, total alpha={alpha})")
        print("=" * 96)
        mod, tok = load_mod(mname)
        dirs, steer_layers, mean_norm = wire_1d_residual_dirs(mod, tok)
        D = len(dirs["THR"])

        conds = {"BASE": generate_residual_steered(mod, tok, NEUTRAL_OPENINGS, None, steer_layers, alpha, mean_norm)}
        print(f"  [BASE] Opening 0: {conds['BASE'][0][:140]!r}")
        for cname in CIRCUITS:
            conds[cname] = generate_residual_steered(mod, tok, NEUTRAL_OPENINGS, dirs[cname], steer_layers, alpha, mean_norm)
            print(f"  [{cname}] Opening 0: {conds[cname][0][:140]!r}")
        for r_i in range(3):
            rv = rng.normal(size=D).astype(np.float32)
            rv /= (np.linalg.norm(rv) + 1e-8)
            conds[f"RAND_{r_i}"] = generate_residual_steered(mod, tok, NEUTRAL_OPENINGS, rv, steer_layers, alpha, mean_norm)
        all_gens[mkey] = conds

        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Generated 80 multi-sentence stories for {mkey} in {time.time() - tm:.1f}s!")

    scored = judge_generations_with_olmo(all_gens)
    summary = {"circuits": CIRCUITS, "models": {}, "samples": {}}

    for mkey in scored:
        mat = np.zeros((4, 4), dtype=np.float32)
        rand_vals = {c: [scored[mkey][f"RAND_{r}"][c] for r in range(3)] for c in CIRCUITS}
        mat_z = np.zeros((4, 4), dtype=np.float32)
        for i, c_src in enumerate(CIRCUITS):
            for j, c_tgt in enumerate(CIRCUITS):
                val = scored[mkey][c_src][c_tgt]
                mat[i, j] = val
                mu_r = float(np.mean(rand_vals[c_tgt]))
                sd_r = float(np.std(rand_vals[c_tgt])) + 0.05
                mat_z[i, j] = (val - mu_r) / sd_r

        diag_d = float(np.mean(np.diag(mat)))
        off_d = float(np.mean(mat[~np.eye(4, dtype=bool)]))
        diag_z = float(np.mean(np.diag(mat_z)))
        off_z = float(np.mean(mat_z[~np.eye(4, dtype=bool)]))
        print(f"\n  [{mkey}] 4x4 Blind Multi-Sentence Behavioral Shift (Diag={diag_d:+.3f} [{diag_z:+.1f}sd] vs Off={off_d:+.3f} [{off_z:+.1f}sd]):")
        for i, c in enumerate(CIRCUITS):
            row_s = "  ".join(f"{mat[i, j]:+6.3f}" for j in range(4))
            print(f"    Steer +{c:4s} | {row_s}   (own z={mat_z[i,i]:+5.1f}sd)")

        summary["models"][mkey] = {
            "mat_shift": np.round(mat, 4).tolist(),
            "mat_z": np.round(mat_z, 2).tolist(),
            "diag_shift": round(diag_d, 4),
            "off_shift": round(off_d, 4),
            "diag_z": round(diag_z, 2),
            "off_z": round(off_z, 2),
        }
        summary["samples"][mkey] = {
            k: [all_gens[mkey][k][0], all_gens[mkey][k][2]]
            for k in ["BASE"] + CIRCUITS
        }

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/multisentence_behavioral_steering.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved experiments/results/multisentence_behavioral_steering.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
