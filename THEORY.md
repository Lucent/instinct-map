# Instincts Over Map: Toward a Periodic Table of Human Emotion & Aesthetics

Built alongside `~/melody-hash` (122 entries on music) and `~/humor-hash` (9 entries on humor) to test Lucent's unified **One Map + Hierarchical Instincts Over Map** thesis across the *entire* human emotional repertoire.

## The Architecture (Three Layers, One Converged Map)

1. **Layer 0 — The Learned Predictive World Map:** Any capable agent predicting reality converges on nearly the same internal geometry up to centering, rotation, and scale (*One Map / Platonic Representation Hypothesis / Plato's Key*). Modeled here by **frozen, zero-RLHF pretrained base LLMs** (`Mistral-7B-v0.1`, `OLMo-2-7B`, `Qwen3-8B-Base`, `Pythia-6.9B`, plus `Pythia-1.4B` developmental checkpoints and an untrained `naive` control).
2. **Layer 1 — Conserved Biological Basis Anchors (`21` Concrete Landmarks, `168 Bytes` Total):** Evolution cannot hardcode cortical neuron IDs because cortical maps rotate randomly across brains (*genomic bottleneck*). Instead, DNA hardcodes a tiny set of **coordinate-free subcortical & predictive-cortex anchors** that self-locate onto the map with **zero emotion labels**:
   - *Physical / Predictive Dynamics (5):* `COH` (Coherence / Belonging / Resolution), `BRK` (Frame-Break / Twist / Reversal), `SUDDEN` (Abrupt Out-of-Nowhere Event vs. Scheduled/Gradual), `SCALE` (Vastness / Lindy Durability / Time-Depth), `CONTAM` (Pathogen / Decay / Uncanny Fakery).
   - *Agent, Time & Causal-Control Geometry (7):* `SELF` (Attached to Self vs. Distant Other), `AGENT` (Intentional Agent vs. Blind Accident), `GOAL` (Gain / Flourishing vs. Loss / Harm), `OPEN` (Unaddressed Deadline / Open Loop vs. Settled / Closed), `UNCERT` (High-Stakes Unknown Outcome / Gamble vs. Guaranteed), `SELF_CAUSE` (I Caused It vs. External Cause), `PAST` (Childhood / Bygone Memory vs. Present / Upcoming), `EFFORT` (Earned Mastery through Work vs. Effortless Windfall).
   - *Social-Space Landmarks (8):* `THR` (Physical Threat / Harm vs. Safe / Play), `DEF` (Status / Dignity Drop vs. Dignity Rise), `OBS` (Public Audience vs. Private / Alone), `KIN` (Close Bond / Family vs. Stranger / Rival), `FAIR` (Fairness / Honesty / Gift vs. Betrayal / Cheating), `CARE` (Protecting / Tending Vulnerable vs. Indifferent), `TRUST` (Dependable / Safe with Valuables vs. Guarded / Suspicious), `RIVAL` (Zero-Sum Peer Advantage vs. Abundance / Non-Comparative).
3. **Layer 2 — Primary Emotions as Tiny `±1` Boolean Conjunctions Over Layer 1:**
   Emotions are not atomic blobs or separate neural networks; they are **tiny AND-gates / sign unions over the same conserved Layer-1 anchors**—testable via surgical single-anchor flips:
   - **Shame vs. Guilt:** both negative & self-involved, flipped by `OBS` (public eyes) + `DEF` vs. `−FAIR / OTHER_HURT`.
   - **Anxiety vs. Grief/Sadness:** both high-stakes negative, flipped by `OPEN` (still actionable future bet) vs. `−OPEN` (irreversible past loss).
   - **Anger vs. Sadness:** both goal-loss, flipped by `AGENT` (intentional wrong) + `−FAIR`.
   - **Anger vs. Gratitude:** both intentional other-agent, flipped by `GOAL` (harm vs. gift).
   - **Shame vs. Pride:** both self + public observers, flipped by `DEF` (status drop vs. status rise).
   - **Awe vs. Fear:** both high `SCALE` / overwhelming, flipped by `THR` (safe/enduring vs. dangerous).
   - **Humor vs. Curiosity / Tribal Wit:** all `+COH ∧ +BRK ∧ −THR`, flipped by `DEF` (status/dignity deflation).
4. **Layer 3 — Hierarchical Meta-Emotions Built on Top of Layer 2:**
   Once Layer-2 detectors exist, a thin third layer can watch *unions and transitions of Layer-2 outputs*:
   - **Loopback Anxiety** (`Anxiety ∧ Unaddressed(Anxiety)` — ignoring an active alarm feeds back into the Anxiety condition).
   - **Nostalgia** (`Sadness/Past-Loss ∧ Kin/Warmth ∧ Scale/Time-Depth`).
   - **Schadenfreude** (`Humor/Deflation ∧ −Kin ∧ −Fair`).
   - **Moral Outrage** (`Anger ∧ Disgust ∧ Public Norm`).
   - **Cringe / Secondhand Embarrassment** (`Shame-Structure ∧ −Self ∧ Public`).
   - **Bittersweet** (`Awe/Beauty ∧ Grief/Impermanence`).
   - **Relief** (`Transition(Anxiety/Fear → Safe/Resolved)`).

## Core Testable Predictions

1. **Zero-Training Periodic Table on Real Human Stories:** Pure `±1` boolean unions over our 13 concrete, emotion-label-free 64-bit MLP anchors (`104 bytes`) predict 16–32 real human emotions on **EmpatheticDialogues** (32 emotions) and **GoEmotions** (27 emotions), cleanly separating every surgical minimal pair (`Shame vs. Guilt`, `Anxiety vs. Grief`, `Anger vs. Gratitude`, `Shame vs. Pride`, `Awe vs. Fear`).
2. **Basis Sufficiency:** A simple linear readout over ONLY those **13 scalar biological anchors** captures a massive fraction of a full 4,096-D supervised 32-emotion probe—crushing 13 random 64-bit MLP directions.
3. **Empirical Discovery of Missing/Shifted Anchors:** Inspecting the full `32 × 13` empirical anchor fingerprint reveals which emotions are already locked in and exactly which axes are missing or need shifting.
4. **Plato's Key Across Families & Developmental Birth Order:** Neutral-prose Plato's Key transfers all 13 conserved anchors across unrelated base families (`Mistral-7B-v0.1 ↔ OLMo-2-7B ↔ Qwen3-8B-Base ↔ Pythia-6.9B`), and `Pythia-1.4B` checkpoints (`0B → 300B` tokens) reveal the developmental birth order of all human emotions (primitive survival/valence first, complex social-contract & meta-emotions later!).
