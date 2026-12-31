# Cross-Disciplinary Literature Review — `humor-hash`

*Compiled 2026-12-30 across three parallel literature sweeps: (1) NLP & Mechanistic Interpretability of Humor in LLMs (2018–2026), (2) Cognitive Science, Neuroscience & Evolutionary Theories of Humor, and (3) Human Humor Taste Universality, PRH / Plato's Key Alignment, and LLM Scaling.*

## Executive Verdict: Is Anyone Else Coming at Humor From This Angle?

**No — the integrated angle of `humor-hash` is a genuine gap across every adjacent discipline (2018–2026).**

Specifically, **four pillars of our program have zero direct prior work**:
1. **Architecture + Two-Component Half-Formula Theory:** No prior work combines a **large frozen predictive world map + tiny fixed evolutionary readout/control layer** with **Garden-Path Reframe × Directional Degradation + Benignity** AND uses degenerate half-activations of that circuit to explain both *toilet humor* (Degradation without Reframe) and *New Yorker "cleverness"* (Reframe + in-group encryption without Degradation), plus *kids' absurdism* as a world-model precision/maturity effect.
2. **Frozen Base Maps + Tiny Binary `±1` MLP Neuron Circuits + Zero-Rating Structural Walls:** Almost all modern LLM humor studies evaluate *prompted outputs* of RLHF/Instruct models. Nobody has compared frozen base vs. instruct internal representations across eras (`Pythia-6.9B`, `Mistral-7B-v0.1`, `OLMo-2-7B`, `Qwen3`), extracted tiny unweighted binary `±1` raw SwiGLU MLP circuits (`1–64` neurons), or used **zero-rating Resolution-vs-Nonsense walls** (`edited > randswap`, `qa_real > qa_shuf`) to predict unseen human funniness benchmarks.
3. **Cross-Family "Plato's Key" Humor Transfer (Aligned Strictly on Non-Joke Prose):** Neither *Plato's Key* (Cheng et al., Dec 2026 — one-hop factual recall only) nor *Huang et al.* (ACL 2025 — safety/alignment/basic-affect steering only) nor PRH / `vec2vec` has ever transferred humor, sarcasm, irony, or aesthetic judgment across unrelated LLM families via an orthogonal Procrustes map cut purely on neutral non-joke text.
4. **Style-Hater Within-Style Agreement & Controlled Pythia Humor Scaling:** No psychology or NLP study has isolated people who *dislike* a humor style to test their within-style relative rank correlation against fans (`Entry 0: r_dis = +.770, +.806`), nor charted simple degradation vs. complex narrative reframe across the controlled Pythia scaling suite (`160M → 6.9B`).

---

## 1. Cognitive Science, Neuroscience & Evolutionary Theories of Humor

### Closest Theoretical Allies (and Exact Gaps)
- **Hurley, Dennett, & Adams (2011), *Inside Jokes: Using Humor to Reverse-Engineer the Mind* (MIT Press):** Closest architectural precursor — proposes real-time heuristic inference builds mental spaces with covertly committed assumptions, and **mirth** is a hardwired evolutionary reward ("mind candy") for debugging faulty assumptions when a punchline collapses them. *Gap:* Explicitly **content-agnostic / anti-directional**; cannot explain why *degradation/deflation* is systematically funnier than neutral reframes, nor why toilet humor works without epistemic error-collapse.
- **Wyer & Collins (1992, *Psychological Review*) & Apter (1982, *Reversal Theory*):** Closest *psychological* predecessors to Lucent's core formula! Wyer & Collins's **Comprehension-Elaboration Theory** explicitly requires **diminishment** (lowering the target's status, dignity, or value) *on top of* schema reinterpretation; Apter adds a **paratelic (playful/safe)** state + **cognitive synergy** + **diminishment**. *Gap:* Lack predictive world-model / neuro-evolutionary architecture, explicit temporal garden-path reparsing, and the half-formula / tribalism taxonomy.
- **Coulson (2001, *Semantic Leaps*) & Coulson & Kutas (2001, *Neuroscience Letters*):** Formalized jokes as **pragmatic garden-path frame-shifting** (retroactive reparsing of working memory), showing EEG **N400** (expectancy violation) followed by **sustained left negativity / P600-like positivity** specifically in good comprehenders.
- **Classic Structural & Benignity Foundations:** **Koestler (1964)** (*bisociation*), **Suls (1972)** (*Incongruity-Resolution*), **Attardo & Raskin (1991)** (*GTVH*), **Bain (1859)** (*degradation of dignity without strong competing emotion*), **Bergson (1900)** (*mechanical encrusted on the living*), **Veatch (1998)** (*Violation + Normalcy*), **Ramachandran (1998)** (*false alarm theory*), **McGraw & Warren (2010, *Psych. Sci.*)** & **Warren, Barsky, & McGraw (2021, *PSPR*)** (*Benign Violation Theory*). *Gap:* BVT lumps tickling, puns, toilet humor, and garden-path wit into one undifferentiated "violation" bucket without separating Reframe from Degradation.
- **In-Group / Specialized-Knowledge "Cozy Tribalism" Allies:**
  - **Flamson & Barrett (2008, *J. Evol. Psych.*) & Flamson & Bryant (2013):** **Encryption Theory of Humor** — jokes act as encrypted messages requiring shared background priors to decrypt; laughter honestly signals shared in-group membership.
  - **Curry & Dunbar (2013, *Evol. Hum. Behav.*):** Shared humor appreciation drives rapid affiliation and altruism.
  - **Topolinski (2014, *Cognition & Emotion*):** Sudden **processing fluency** (the cognitive "click" of solving an allusion/puzzle) produces mild positive affect easily blended with or mistaken for amusement (*New Yorker* "heh, clever").
  - **Westbury & Hollis (2019, *JEP: General*):** Even single words have measurable funniness driven by two orthogonal factors: **phonological surprisal (entropy)** and **bodily/taboo/insult semantic categories** (direct empirical support for the degradation-only half-formula).
- **Neuroscience & Neuro-AI Architecture:**
  - **Goel & Dolan (2001, *Nat. Neurosci.*), Mobbs et al. (2003, *Neuron*), Samson et al. (2008, 2009), Chan et al. (2013, *NeuroImage*), Vrticka, Black, & Reiss (2013, *Nat. Rev. Neurosci.*), Farkas et al. (2021, *Cortex*, 57-study ALE meta-analysis):** Cleanly dissociate distributed cortical comprehension (**IFG, TPJ, MTG, mPFC**) from subcortical reward/appreciation (**ventral striatum/NAcc, VTA, bilateral amygdala, vmPFC**). **Panksepp (2005, *Science*)** & **Gervais & Wilson (2005, *Q. Rev. Biol.*)** trace laughter to conserved mammalian subcortical **PLAY** circuits.
  - **Steven Byrnes (2022–2024, *Brain-Like AGI Safety*):** Closest architectural twin outside humor — models the brain as a giant cortical *Learning Subsystem* watched by a tiny genetically fixed subcortical *Steering Subsystem*, but has never formulated humor mechanics.
- **Developmental Psychology & Primitive World Models:**
  - **Zigler et al. (1966, 1967)** (*Cognitive Congruency Principle*), **Shultz (1972)**, **Pien & Rothbart (1976)**, **McGhee (1979)**, **Mireault et al. (2012, 2015, 2018)** (linking infant Violation-of-Expectation to social benignity gating), **Hoicka et al. (2012, 2022, *Early Humor Survey*)**, **Neely et al. (2012, *J. Neurosci.*)**. *Distinction:* Developmentalists usually frame kids' absurdism as a discrete pre-resolution Piagetian stage, whereas Lucent treats it as a **continuous precision threshold** on a constant fixed readout over a coarser, more easily subverted world model.

---

## 2. NLP & Mechanistic Interpretability of Humor in LLMs (2018–2026)

### Closest Allies & Anchor Papers
- **Sofroniew, Kauvar, Saunders, Lindsey, Olah et al. (Apr 2026, Anthropic, arXiv:2604.07729), *"Emotion Concepts and their Function in a Large Language Model"*:** **Closest mech-interp ally.** Mapped 171 functional emotion linear directions in Claude Sonnet 4.5 — explicitly including **amusement, humor, and playfulness** — and argued they are **inherited from pretraining** (needed to predict human character states) rather than created by RLHF. *Gap:* Dense concept vectors on a proprietary post-trained model; no frozen base-vs-instruct comparison, no tiny `±1` raw MLP neuron circuits, no zero-rating structural teachers, no humor ranking benchmarks.
- **Templeton et al. (2024, Anthropic) & Lieberum et al. (2024, Gemma Scope):** Massive overcomplete SAEs surface individual humor/sarcasm features, but without systematic ranking, base-vs-instruct controls, or cross-family transfer.
- **Gurnee et al. (2023, TMLR, *"Finding Neurons in a Haystack"*; 2024, *"Universal Neurons in GPT2"*) & Lan et al. (ICLR 2025):** Established $k$-sparse probing on Pythia base models and cross-model SAE universality — **never applied to humor**.
- **Tigges et al. (2024, BlackboxNLP), Hatua (Dec 2025, arXiv:2512.06681), Wang et al. (2026, *MemeScope*, EMNLP), *"Geometry of Metaphor"* (2026):** Probing/patching sentiment, sarcasm, memes, and metaphor — none test sparse binary humor circuits or zero-rating structural walls.
- **Malla, Choi, & Choi (Sep 2026, arXiv:2609.06951) & Kirk et al. (ICLR 2024):** Show RLHF/assistant defaults collapse diversity and interfere with abstract stance directions like humor (aligning with our Entry 1–4 finding that pure Base models beat Instruct and keep cleaner privileged axes!).
- **Surprisal vs. Nonsense Failure Mode:**
  - **Kao, Levy, & Goodman (2016, *Cog. Sci.*)**, **He, Peng, & Liang (NAACL 2019)**, **Xie, Li, & Pu (ACL 2021)** (GPT-2 scalar uncertainty + surprisal), **Liu & Hou (EACL 2023)** (quantum entropy).
  - **Larson (Sep 2026, arXiv:2610.00197), *"Comedic Fool's Gold: Reward Exploits and Countermeasures in Conversational Humor"*:** **Crucial empirical validation!** Proves surprise-based humor rewards are easily exploited by random word shuffles / incoherent nonsense — directly explaining why Entry 1's scalar `IC` scored zero and why our **Resolution-vs-Nonsense wall** (`edited > randswap`, `qa_real > qa_shuf`) is essential!
- **Parallel "Unfunning" & Supervised Preference Alignment Benchmarks:**
  - **West & Horvitz (AAAI 2019, *Unfun.me*)** & **Horvitz et al. (ACL 2024 Outstanding Paper, *"Getting Serious about Humor"*)**: Pair jokes with serious minimal counterparts (no nonsense wall, no base-model sparse neuron readout).
  - **Hossain et al. (NAACL 2019, *Humicroedit*)**, **Hessel et al. (ACL 2023, *NYCC*)**, **Jentzsch & Kersting (2023)**, **Mirowski et al. (FAccT 2024)**, **Zhang et al. (NeurIPS 2024)**, **Zhou et al. (EMNLP/ACL 2025)**, **Narad et al. (2025, *HumorBench*)**, **Zangari et al. (EMNLP 2025, *Pun Unintended*)**, **Loakman et al. (EMNLP 2025)**. Almost all evaluate *prompted outputs* of Instruct/RLHF models or train supervised preference models; none probe frozen base maps with zero-rating structural teachers.

---

## 3. Human Humor Taste Universality, PRH / Plato's Key Alignment, and LLM Scaling

### 3.1 Human Humor Taste & Individual Differences
- **Rosenbusch, Evans, & Zeelenberg (2022, *Psychological Science*, 5 studies, $N$ up to 54,905):** Perceiver × stimulus interaction explains the largest variance share (~35%), with stimulus main effects smaller — paralleling Vessel et al. (2018, *Cognition*) on visual art (8% shared vs. 46–50% faces).
- **Goldberg et al. (2001, *Jester*):** First two principal components ("eigenjokes") capture nearly half of gauge-set rating variance, confirming low-dimensional shared preference axes.
- **Ruch (1992, 3WD) & Ruch et al. (2018, *Comic Style Markers*) & Willinger et al. (2017, *Cogn. Process.*):** Funniness and aversiveness are nearly orthogonal ($r \approx 0$); comprehension dissociates from preference in black humor. **Schermer et al. (2019/2023, 28 countries, $N = 8,361$):** Cross-cultural structural similarities heavily outweigh mean cultural shifts.
- **Inter-rater ceilings in benchmarks:** Humicroedit Krippendorff's $\alpha = 0.20$ (Hossain et al., 2019 — matching our exact `ICC(1,1) = 0.183`!); NYCC pairwise human agreement 67.7%–77.3% (Zhou et al., 2025).
- **Gap:** **Zero prior studies directly test whether style-haters agree with style-lovers on held-out pairs inside the disliked style** (our Entry 0 result: `r_dis = +.770` and `+.806`, 67.2%–71.3% on wide pairs!).

### 3.2 PRH, Plato's Key & Cross-Model Alignment
- **Huh et al. (ICML 2024, *PRH*)**, **Moschella et al. (ICLR 2023)**, **Maiorca et al. (NeurIPS 2023)**, **Jha et al. (2025, `vec2vec`)**, **Doshi et al. (Oct 2026)**: None test humor, sarcasm, irony, or aesthetic judgment.
- **Cheng et al. (Dec 2026, arXiv:2612.33762, *Plato's Key*):** Centering + orthogonal Procrustes + uniform scaling across 12 base LLMs (8 families, 1.5B–27B) achieves 72.5% median factual-recall transfer and 97.9% 2-hop transitivity — **explicitly restricted to one-hop factual recall**, leaving reasoning, style, sentiment, pragmatics, humor, and instruct models untested.
- **Huang et al. (ACL 2025) & Oozeer et al. (ICML 2025):** Closest methodological neighbors — Huang et al. fit OLS linear maps on neutral Pile text to transfer 11 safety/alignment/basic-affect CAA/RepE steering vectors (`harmfulness`, `refusal`, `sycophancy`, `happiness`, `fear`). **Neither tests humor, irony, sarcasm, or aesthetic judgment.**

### 3.3 LLM Scaling & Garden-Path Dynamics
- **Agrawal & Mamidi (ACL/CHum 2026):** First within-family humor *generation* scaling on Qwen3 (8B–235B) — LLM-as-judge scales monotonically while human raters show no aggregate gain except on high-consensus themes ($p = .039$).
- **Hu et al. (ACL 2023)**, **Ruis et al. (NeurIPS 2023)**, **Sravanthi et al. (ACL 2024)**: Pragmatic implicature/humor/irony are the hardest pragmatic phenomena for scaling models.
- **Oh & Schuler (TACL 2023)**, **Huang et al. (JML 2024)**, **Cao & Schuler (CMCL 2025)**, **ACL 2025 Garden-Path paper**: Show scalar LM surprisal underestimates human garden-path reanalysis costs (aligning with our Entry 1 finding that scalar surprisal fails on humor!).
- **Gap:** **No prior study has run controlled Pythia (`160M → 6.9B`) scaling comparing simple degradation/crude humor vs. complex narrative garden-path reframe humor.**
