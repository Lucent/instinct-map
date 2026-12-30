# Instincts Over One Map

**A self-contained explainer of the architecture, experiments, and open questions across music (`melody-hash`), humor (`humor-hash`), and human emotion (`instinct-map`).**

*Michael Dayah — Working Explainer (pre-paper synthesis, 2026-12-30)*

---

## 1. The problem, stated plainly

Play a listener a melody they have never heard, tell them a joke they have never seen, or describe an ordinary human situation in two sentences. Within seconds they can tell whether the melody works, whether the joke lands, or whether the person in the story feels relieved, betrayed, embarrassed, nostalgic, or angry. They cannot state the rules they used, and strangers from unrelated languages and cultures agree far more often than not. Even people who strongly dislike a musical genre or comedy style still rank unseen pieces *inside* that disliked style in nearly the same order as its fans (`r = 0.77–0.99` across Jester jokes, opera/rock/pop voices, chords, and 28-language field songs).

This creates an evolutionary puzzle—the **genomic bottleneck**. A human genome carries far too few bits to wire millions of cortical synapses by neuron index, and cortical representations rotate arbitrarily from one brain to the next. Evolution cannot specify *"connect auditory neuron #4,812 to the reward center"* or *"connect prefrontal neuron #91,004 to the disgust circuit"*. Yet every normal human ends up judging music, comedy, and complex social emotions in remarkably consistent ways.

The hypothesis tested across our three sibling repositories—`melody-hash` (123 entries on hearing), `humor-hash` (9 entries on humor), and [`instinct-map`](WRITEUP.md) (6 entries on emotion and narrative)—is that **two separate things do the work**:

1. **One converged predictive map (Layer 0).** Any capable learner trained solely to predict raw sensory or linguistic streams converges on nearly the same internal geometry, up to centering, orthogonal rotation, and scale (*One Map* / *Platonic Representation Hypothesis* / *Plato's Key*). The map itself has no opinion on aesthetics, humor, or morality.
2. **A thin, hierarchical stack of low-bit instincts watching the map (Layers 1–3).** Rather than hardcoding cortical neuron IDs or cultural labels, biology specifies a small set of **coordinate-free concrete landmarks** (Layer 1, `200 bytes` total here) that self-locate onto any converged map. Primary instincts and emotions (Layer 2) are tiny unweighted `±1` boolean conjunctions over those landmarks. Complex social feelings, narrative transitions, and human drives (Layer 3) sit one layer higher, reading *only* Layer-2 outputs and their changes over time `Δ(t)`.

![Architecture of Instincts Over One Map](figs/fig1_architecture.png)

**Figure 1.** *The four-layer architecture tested across hearing, humor, and emotion. Every experiment enforces three strict controls: (i) Layer 0 models are frozen, zero-RLHF base models trained solely on next-step prediction; (ii) Layer 1 anchors are wired from concrete physical, temporal, causal, or social contrasts containing zero music, humor, or emotion labels; and (iii) every circuit is evaluated against byte-matched random neuron circuits and against an identical untrained random-weight network (`naive`).*

---

## 2. How to read the evidence and controls

Before surveying the results, four methodological rules govern every table in this document (see [`CLAIMS.md`](CLAIMS.md) for the exact script, log, and pass/miss status of every claim):

- **No self-rating.** All evaluations use existing, independent human behavioral datasets: 28-language field song ratings and the 1,007-song Expanded Natural History of Song (NHS2), 4,845 FMA songs, 447-listener Speech-to-Song ratings (`OSF 7dgb2`), 19,636 human joke raters (`Jester`), `Humicroedit`, New Yorker Caption Contest (`NYCC`), Reddit upvotes, `EmpatheticDialogues` (21,630 personal stories across 32 emotions), `GoEmotions` (44,422 single-label Reddit comments across 28 emotions), and `dair-ai/emotion` (2,000 tweets).
- **Zero cultural labels in Layer 1.** An anchor for *Threat* contrasts an earthquake with puppies playing; an anchor for *Status-Drop* contrasts slipping on shoelaces with receiving an award; an anchor for *Open Loop* contrasts an overdue tax deadline with a filed receipt. No emotion word (*anxious, ashamed, angry, nostalgic*), no joke, and no `"music"` label ever enters Layer 1.
- **Pre-registered marks and honest misses.** Fixed thresholds are set before running each experiment. Where a circuit misses a mark—such as live causal ablation in redundant generative maps, static single-token detection of Reddit `realization`, or linear cancellation on `Dark Humor`—the failure is reported alongside the passes and used to refine the mechanism rather than swept aside.
- **Three null baselines.** Every trained model is compared against (a) an untrained random-weight twin (`naive`), (b) byte-matched random `±1` neuron sets drawn from the same trained model, and (c) scrambled labels or mismatched rotations (`Wrong-Key`).

---

## 3. Layer 0: One converged map across unrelated minds

If evolution relies on a small instinct watching a learned world map, different learners raised on different data must put the same concepts in the same relative places—so that a circuit fitted in Brain A transfers to Brain B using nothing more than an orthogonal rotation `R` cut on *neutral, unlabeled data* (*Plato's Key*, Cheng et al. 2026).

We tested this across all three domains using strictly unrelated model families and neutral alignment data:

- **Hearing (`melody-hash` Entry 115):** Across `MusicGen-medium` (causal music decoder), `BabyHuBERT` (masked encoder raised on children's home audio), and `Everyday HuBERT` (AudioSet environmental sounds), an orthogonal rotation cut purely on 400 unlabeled songs transfers the rating-free Belonging instinct at **`92.2%`** of native above-chance AUC (`Wrong-Key 0.597`, `Untrained 0.38–0.54`), with **`111.2%`** 2-hop transitivity (`A → B → C`). Across 19 models with different upbringings (Entries 112–115), purely unsupervised global linear alignment (`KeyCos`) predicts how well a model tracks 28-language human field-song liking at **`r = +0.688` (`p = 0.0008`)**, explaining why prepared-speech maps (even 90,000-hour `mHuBERT`) fail while lived-audio maps succeed: prepared speech shares local neighborhoods (`mKNN`) but fails to align linearly with the global sound manifold.
- **Humor (`humor-hash` Entries 2–4):** Cutting Plato's Key on 2,000 unedited non-joke news headlines transfers held-out humor probes across `OLMo-2-7B`, `Qwen3-8B-Base`, `Mistral-7B-v0.1`, `Phi-4-mini`, and `Pythia-6.9B` at **`76.1%`** mean retention (`OLMo-2 → Qwen3` **`99.2%`**) and **`101.9%`** 2-hop transitivity across all 60 triangles. Crucially, pure base models (`OLMo-2-7B`, `Mistral-7B-v0.1`, `Qwen3-8B-Base`) beat RLHF `Qwen3-8B-Instruct` on 4 of 4 human humor benchmarks—showing that the humor geometry comes from raw world prediction, not post-training alignment.
- **Emotion (`instinct-map` Entry 3A, Figure 3B):** Cutting an orthogonal rotation strictly on **1,800 neutral unedited news headlines** (zero emotion stories) across four unrelated zero-RLHF base families—2023 `Pythia-6.9B`, 2023 `Mistral-7B-v0.1`, 2024 `OLMo-2-7B`, and 2025 `Qwen3-8B-Base`—yields unsupervised `KeyCos = +0.747` on held-out human personal stories, **`98.7%`** retention when rotating Model A's 21 zero-label biological anchors directly into Model B's brain, **`95.2%`** retention for the full 32-emotion Periodic Table across all 12 ordered family pairs (`Wrong-Key 0.477`, `Trained → naive 0.509`), and **`99.2%`** 2-hop transitivity across all 24 three-family triangles.

![Basis Sufficiency and Neutral-News Plato's Key](figs/fig3_basis_and_plato.png)

**Figure 3.** *Left (A): On `3,200` real human personal life stories across all 32 emotions (`EmpatheticDialogues`, 5-fold CV), 25 zero-emotion-label 64-bit MLP anchors (`200 bytes`) recover `81.0%` (`Mistral-7B-v0.1`, AUC `0.853`) and `76.7%` (`OLMo-2-7B`, AUC `0.832`) of a full 4,096-D supervised probe—crushing 25 random 64-bit MLP directions and `naive` (`0.521`). Right (B): Neutral-news Plato's Key transfers the entire 32-emotion geometry across four unrelated base families at `95.2%` mean retention (`99.2%` 2-hop transitivity).*

---

## 4. Layer 1: Privileged MLP axes and the 200-byte biological basis

Residual streams in transformers are rotationally invariant; any orthogonal rotation of the residual basis defines an equivalent network. By contrast, elementwise nonlinearities in feed-forward MLP layers (GELU in HuBERT/MusicGen/Pythia; SwiGLU in Mistral/OLMo-2/Qwen3) break rotational symmetry and create **privileged representational axes** (Khosla et al. 2026).

Stepping from the residual stream into post-activation MLP neurons produced the same structural breakthrough in both hearing and language:

- **In hearing (`melody-hash` Entries 121–122):** Khosla's privileged-axis test—which had failed in `BabyHuBERT`'s residual stream (Entry 115)—flipped decisively to **PASS** in post-GELU MLP neurons for `BabyHuBERT`, `Everyday HuBERT`, and `MusicGen-medium` (`MusicGen L34`: `NHS_like +0.406`, kurtosis `+1.83` collapsing to `+0.130`, kurtosis `−0.21` under within-layer orthogonal rotation). A **single zero-rating raw MLP neuron (`K = 1`)** in `MusicGen-medium` separates held-out real vs. broken timing (`80.1%`), songs vs. everyday sound (`89.9%`), songs vs. speech (`97.2%`), songs vs. random chaos (`96.5%`), and 28-language human liking (`r = +0.370`); in `BabyHuBERT`, `K = 16` binary `±1` neurons (2 bytes) hit `95.7%` songs > everyday and `r = +0.465` on 28-language liking.
- **In humor (`humor-hash` Entries 5–7):** A single zero-rating SwiGLU neuron (`Mistral L31:n#11442`) is positive on all 5 real human humor benchmarks simultaneously (`Jester +0.397`, `NYCC 56.4%`, `QA 73.5%`). In `OLMo-2-7B`, ablating 64 zero-rating humor MLP neurons drops live punchline-resolution log-likelihood margin by **`−0.115 nats`** (`−0.164 nats` after removing high-RMS outliers) versus **`+0.016 nats`** for exact layer-and-RMS-norm-matched random neurons—proving genuine causal circuitry. Most importantly, wiring **just three 100% joke-free 64-bit anchors** (Plain-News Coherence, Safe vs. Threat, Clumsy vs. Solemn Dignity) self-wires a single **64-bit (8-byte) circuit** that never saw a joke yet scores `FULL_JOKE (+4.53) >> PURE_DEGRAD (+0.43) > LITERAL (0.00) > DRY_GP (−1.93) >> TRAGEDY (−5.31)` and predicts all 5 real human humor benchmarks zero-shot (`NYCC 56.8%`, `Jester +0.381`, `QA 80.5%`).
- **In emotion (`instinct-map` Entries 1, 2, 5):** Wiring **25 strictly concrete, zero-emotion-label 64-bit `±1` MLP anchors (`25 × 8 = 200 bytes`)** captures **`81.0%`** of a full 4,096-D supervised probe across all 32 emotions in `EmpatheticDialogues` (`Top-5 = 66.7%` vs `15.6%` chance, `naive = 17.2%`) and **`63.2%`** across 28 noisy Reddit emotions in `GoEmotions`.

### The Empirical `32 × 25` Periodic Table

Running all `3,200` `EmpatheticDialogues` personal stories through the 25 zero-label anchors in both `Mistral-7B-v0.1` and `OLMo-2-7B` produces an empirical `32 × 25` fingerprint that replicates across the two unrelated brains at **`r = +0.88` overall (`r = +0.903` on the 21-anchor core; every individual emotion `r = +0.80` to `+0.97`)**:

![Empirical 32 x 25 Biological Periodic Table of Human Emotion](figs/fig2_periodic_table.png)

**Figure 2.** *Consensus mean activation (z-score averaged across `Mistral-7B-v0.1` and `OLMo-2-7B`) of 25 strictly concrete, zero-emotion-label 64-bit MLP anchors across all 32 real human emotions (`EmpatheticDialogues`). Annotated cells mark strong consensus firings (`|z| ≥ 0.65` with identical sign in both models). No emotion word appeared in any anchor contrast.*

---

## 5. Layer 2: Primary instincts and where consensus psychology breaks down

Once Layer 1 anchors self-locate, Layer 2 needs no learned weights at all: primary emotions and aesthetics emerge as tiny unweighted `±1` boolean conjunctions over the same conserved landmarks.

- **In hearing (`melody-hash` Entries 118–123):** Two zero-label structural walls—**Belonging** (in-time, in-tune, in-line coherence against disorder) plus **Movement** (`−sim_short_mean`, zero-parameter anti-monotony)—plus Entry 99's label-free **Pulse** bonus replace both the human `"music"` label and ad-hoc boredom rules. On `1,007` untouched Expanded NHS2 field recordings across world cultures, this 100% label-free circuit clears **`56.9%`** above the frozen 10%-not-music line (`Dance` jumping `+14.1` pts from `34.2% → 48.3%` once Pulse is added), beating the `"music"`-label Entry 93 benchmark (`46.3%`) by `+10.6` points (`Untrained 7.2%`). On the **Speech-to-Song Illusion** (`OSF 7dgb2`, 447 humans × 14 Tierney spoken phrases where nothing in the audio changes except repeating it), simply looping the spoken phrase drives trained hearing maps sharply *up* toward music (`Everyday SoundLab +1.67σ`, `14/14` phrases UP; `BabyHuBERT BrainMus +0.35σ`, `13/14` UP) while `Untrained` crashes down (`−0.88` to `−2.41σ`), and `Shift ΔBel(Looped − Single)` correlates positively with human musicality and liking shifts in both trained maps (`+0.25` to `+0.35` vs `Untrained −0.01 / −0.15`).
- **In humor (`humor-hash` Entries 4b, 6–8):** The 5-way mechanistic X-ray replicated identically in `Mistral-7B-v0.1` and `OLMo-2-7B` confirms a two-component + benignity formula: **Reframe (`+COH ∧ +BRK`) × Degradation (`+DEF`) × Benignity (`−THR`)**. New Yorker captions isolate the clever-reframe half without degradation (`NYCC → Jester` is negative in `7/7` trained models, and `NYCC` neurons fire 2× higher on dry garden paths than on pure degradation); toilet/slapstick humor isolates the degradation half; genuine comedy requires both while gating out real threat.
- **In emotion (`instinct-map` Entries 4–5, Figure 4):** Watching both unrelated brains react to real human stories exposed **eight sharp contradictions** against standard textbook / pop-psychology taxonomies—and when we pitted textbook consensus formulas directly against the revised anti-consensus formulas (zero training `±1`), the revised model won **`8/8` rounds in `Mistral-7B-v0.1` (`0.603 → 0.755`, `+0.151`) AND `8/8` rounds in `OLMo-2-7B` (`0.569 → 0.736`, `+0.167`)**, while `naive` sat at chance (`3/8`, `0.507 vs 0.487`):
  1. **Nostalgia is a *smaller-world sanctuary*, not bittersweet loss (*"You're Coming Back With Me"*).** On real human stories, `nostalgic` has the **most negative `THR` (`−1.13 / −0.65`)** and **lowest `ANXIETY` (`−1.22`)** of all 32 emotions, positive `GOAL` (`+0.41 / +0.48`), `+KIN`, and **`−RIVAL` (`−0.55 / −0.51`)**—an escape from zero-sum status competition. Deleting the `PAST` anchor completely leaves a **strictly past-free Smaller-World circuit (`+SMALL_WORLD + KIN − RIVAL − THR − CONTAM`)** that separates timeless present-day small-world scenes from both modern global-scoreboard scenes (`AUC = 1.000 / 1.000`) and harsh 1980s/90s scenes (`AUC = 1.000 / 1.000`), and still predicts real human `EmpatheticDialogues` `nostalgic` stories (1-vs-31) at **`AUC = 0.778 / 0.751`** without using time at all (`naive 0.530`)!
  2. **Fear and Anxiety are orthogonal circuits.** `terrified / afraid` fire `+SUDDEN (+1.05/+0.83)`, `+CONTAM (+0.74/+0.64)`, `−AGENT`, and `+PAST` (sudden impersonal recoil); `anxious / apprehensive` fire `+OPEN (+0.78–+0.99)`, `+UNCERT (+0.75–+1.04)`, `−PAST`, `+EFFORT`, and near-zero `THR` (unresolved open-loop effort/gamble).
  3. **Embarrassed, Ashamed, and Guilty split cleanly three ways.** `embarrassed` is the public (`+OBS`), sudden (`+SUDDEN`), status-drop (`+DEF`) emotion—firing the highest `HUMOR (+0.64)` of all 32 emotions (public comedy happening to you). `ashamed` is private self-degradation (`+SELF_CAUSE, +RIVAL, −GOAL`). `guilty` is deliberate harm/betrayal of another (`+HARM_OTHER [+0.62/+1.30]`, `+AGENT`, `−OBS`, zero `SUDDEN`).
  4. **Anger and Disgust share a boundary-repulsion core (`+CONTAM ∧ −FAIR`)** across both personal stories and Reddit comments, splitting primarily on intentional `AGENT` (`+` for anger/fury, `−` for disgust) and ongoing `OPEN` friction (`annoyed`).
  5. **Disappointment is thwarted entitlement (`−GOAL + RIVAL − FAIR + DEF`, `ENVY ∧ ¬JOY`), not sadness;** `lonely` is an open isolated loop (`−OBS + OPEN − GOAL`); `faithful` is steadfast committed agency (`+AGENT − UNCERT − SUDDEN`), not warm attachment; and epistemic `curiosity / confusion` sit on `INFO_GAP − COH` outside valence space.

![Consensus vs Anti-Consensus Showdown and Zero-Past Nostalgia](figs/fig4_consensus_showdown.png)

**Figure 4.** *Left (A): Eight-round zero-training head-to-head showdown between textbook consensus formulas and revised anti-consensus formulas on held-out real human data (`8/8` wins in both `Mistral-7B-v0.1` and `OLMo-2-7B`; `naive` at chance). Right (B): Direct test of "You're Coming Back With Me"—a strictly past-free Smaller-World Sanctuary circuit (`NO PAST anchor`) scores `1.000 / 1.000` on timeless small-world vs. global-scoreboard and harsh-80s/90s scenes, and predicts real human `nostalgic` stories at `0.778 / 0.751` (1-vs-31) without using time.*

---

## 6. Layer 3: Hierarchical meta-instincts, temporal transitions `Δ(t)`, and composite desires

Once Layer-2 circuits exist, a third layer can operate strictly on **Layer-2 outputs** and their **temporal changes `Δ(t) = F(t_end) − F(t_setup)`**—requiring zero new cortical anchors and zero fitted weights (`instinct-map` Entries 2 & 6, Figure 5):

- **Static Layer-3 unions over Layer-2 outputs (zero raw anchors, zero training):** Watching *only* 10 Layer-2 outputs (including `humor-hash`'s `L2_HUMOR` and `L2_ANXIETY`) classifies 12 real `EmpatheticDialogues` meta-emotions at `0.721 / 0.725` 1-vs-31 AUC, transfers zero-shot to 2,000 unseen `dair-ai/emotion` tweets (`0.633 / 0.640` vs `naive 0.504`), and separates 8 unseen complex meta-emotions at **`0.851 / 0.847` mean AUC** (`MORAL_OUTRAGE 1.00/1.00`, `LOOPBACK_ANXIETY 1.00/0.99`, `NOSTALGIA 0.98/0.97`, **`SCHADENFREUDE (+L2_HUMOR + Anger − Warmth) 0.90/0.95`**, `CRINGE 0.85/0.70`, `RELIEF 0.83/0.81`, `BITTERSWEET 0.78/0.85`).
- **When linear sums cancel, nonlinear AND-gates fix it:** Linearly summing `+L2_HUMOR + L2_FEAR` for `DARK_HUMOR` scored `0.46 / 0.49` because `−THR` (in Humor) and `+THR` (in Fear) algebraically canceled. Replacing addition with a nonlinear **`min(HumorStruct, THR)` AND-gate** lifted `DARK_HUMOR` to **`0.653 / 0.573`** while dropping `naive` to `0.407`.
- **Dynamic temporal transitions `Δ(t)` (*The Epiphany Box*, *Avengers for Toddlers*, *Reroll the Universe*):** Evaluating our 25 anchors at both `t_setup` and `t_end` across 70 two-part narratives shows that **static endpoints fall completely for TED-talk cosplay** (`EPIPHANY > FAKE_PROFUNDITY = 0.010 / 0.400`), whereas **pure `Δ(t)`** rescues real epiphany (`0.690 / 0.670`) because real insight collapses `INFO_GAP` by `−2.26 / −2.28σ`. Full `STATE + Δ(t)` hits **`0.877 / 0.911` mean AUC (`71.4% / 80.0%` 7-way Top-1**, vs `naive 0.537 / 12.9%`). Even more simply, the **unsupervised norm of map movement `||Δ(t)||`** (zero parameters!) separates narrative collisions from boring `FLAT_HARMONY` at **`0.812 / 0.874`** and from `FAKE_PROFUNDITY` at **`0.906 / 0.804`**—directly measuring *"one agent, one obstacle, one change"*.
- **Decomposing complex desires (*Decompose Your Desires*):** Four complex human drives—`WIKI_GOODNESS` (`0.923 / 0.927`), `CONSPIRACY` (`0.837 / 0.773`), `DRAMA_ADDICTION` (`0.693 / 0.783`), and `FAME_LEGACY` (`0.727 / 0.767`)—classify at **`0.795 / 0.812` mean AUC** (`naive 0.507`) purely as unweighted `±1` unions of the same conserved anchors.

![Layer-3 Meta-Emotions and Temporal Transitions](figs/fig5_hierarchy_and_temporal.png)

**Figure 5.** *Left (A): Eight unseen Layer-3 meta-emotions built strictly on Layer-2 outputs (zero raw anchors, zero training), including `Schadenfreude` built on top of `humor-hash`'s `L2_HUMOR` and nonlinear `min()` gating for `Dark Humor`. Right (B): Temporal transitions `Δ(t) = F(end) − F(setup)` across 7 narrative classes, unsupervised map movement `||Δ(t)||` separating collisions from flat harmony and TED-talk cosplay, and four decomposed desires.*

---

## 7. Developmental birth order and cross-domain unity

If instincts are fixed low-bit circuits watching a learned predictive map, then as a single world model grows from infancy to adulthood (`EleutherAI/pythia-1.4b` across `0B → 2B → 17B → 67B → 300B` tokens on identical data), **different instincts should wake up in a staggered developmental birth order** dictated by how rich a world model their underlying anchors require (`humor-hash` Entry 9; `instinct-map` Entry 3B, Figure 6):

- **Age `2B` tokens (toddler world model):** Simple crude/degradation humor (`CrudeF1 = +0.456`, 86% of adult), survival threat (`terrified 85%`, `afraid 83%`), public slip-ups (`embarrassed 85%`), disgust (`70%`), `LOOPBACK_ANXIETY` (`0.93`), and `MORAL_OUTRAGE` (`0.89`) are already awake—while contextual punchline resolution (`QA 41.2%`), counterfactual `RELIEF` (`0.52`), and secondhand `CRINGE` (`0.59`) are still absent.
- **Age `17B` tokens:** Contextual 1-word twist (`H_del +0.190`), `surprised` (`87%`), `sentimental` (`85%`), and `NOSTALGIA` (`0.95`) snap on.
- **Age `67B → 300B` tokens (adult world model):** Full punchline resolution climbs steadily to `77.5%`, **counterfactual `RELIEF`** wakes up (`0.53 → 0.67 → 0.74`), **secondhand social shame (`CRINGE`)** finally wakes up at `300B` (`0.56 → 0.73`), and `SCHADENFREUDE` makes its final jump (`0.83 → 0.95`).

![Developmental Birth Order and Cross-Domain Convergence](figs/fig6_development_and_crossdomain.png)

**Figure 6.** *Left (A): Staggered developmental birthdays inside one growing network (`Pythia-1.4B`, `0B → 300B` tokens). Right (B): Identical architectural signatures—low-bit MLP circuits, privileged axes, and `76–95%` 1-hop / `99–111%` 2-hop neutral-data Plato's Key transfer—across hearing, humor, and emotion.*

---

## 8. What did not work, limits, and open questions

Following the discipline of `second-order-ca-automorphisms`, the failures and boundaries are as informative as the passes:

1. **Generative redundancy vs. causal ablation.** Norm-matched causal ablation of 64 zero-rating humor MLP neurons degraded live punchline resolution strongly in `OLMo-2-7B` (`−0.115` to `−0.164 nats` vs `+0.016` control), **but failed in `Mistral-7B-v0.1` (`< 0.01 nats`) and `MusicGen-medium` (`+0.0002 nats`)**. In large generative networks with 300k–450k MLP neurons, an ultra-clean 1–64 neuron readout can coexist with massive distributed redundancy in next-token generation.
2. **The remaining ~19% gap to 4,096-D.** Twenty-five zero-label anchors (`200 bytes`) recover `81.0%` of the 4,096-D ceiling on 32 `EmpatheticDialogues` emotions and `63.2%` on 28 noisy Reddit `GoEmotions` classes. Part of the remaining gap is lexical/topic shortcuts available to a 4,096-D probe; part reflects missing dynamic/epistemic nuance (e.g., `Guilty vs. Ashamed` improved from `0.51 → 0.59`, still modest compared to `Embarrassed vs. Guilty` at `0.81`).
3. **Short-text limits of `Δ(t)` and real-world `GoEmotions` `realization`.** Midpoint-split `Δ(t)` worked cleanly on two-sentence narratives (`0.877–0.911` AUC) and boosted `EmpatheticDialogues` (`0.832 → 0.839`) and `GoEmotions` `surprise` (`0.55 → 0.65`), but failed to move 1-line Reddit `realization` (`0.48 → 0.49`), where the prior premise lives outside the single comment.
4. **Raw field singing below the 70% mark (`melody-hash` Entry 123).** Label-free `Belonging + Movement + Pulse` beat the `"music"`-label Entry 93 benchmark by `+10.6` points on `1,007` untouched Expanded NHS2 recordings (`56.9%` vs `46.3%`, `Untrained 7.2%`), but still falls short of `70%` because unaccompanied chant-like dance and solo vocal traditions sit close to speech on models raised on modern recordings.
5. **Open next fronts.** (i) **Vision (*Roofline Overfit* + *First Owner Fallacy*):** testing whether the exact same `COH`, `CONTAM` (fakery/architectural dishonesty), and `SCALE` (Lindy durability) anchors self-locate on frozen `DINOv2` vision maps. (ii) **Intuition (*Instinctive Wiseman Luck*):** testing whether subcortical Layer-1/2 readouts over a converged world map detect hidden coherence, opportunity, or deception *before* explicit chain-of-thought reasoning can articulate why.
