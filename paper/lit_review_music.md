# Literature Review: Is Anyone Else Working From the "One Map + Tiny Fixed Instinct" Angle in Music?

**Prepared:** 2026-12-30  
**Scope:** Six-domain cross-disciplinary synthesis covering foundational landmarks and recent 2022–2026 literature across (1) Auditory Neuroscience, (2) Audio Representations & Convergence, (3) Predictive Processing & Learning Progress, (4) Cross-Cultural Aesthetics & Taste Variance, (5) Evolutionary Musicology & Genomic Bottleneck, and (6) MIR & Computational Musical Aesthetics.

---

## Executive Verdict

**No one has put this complete angle together—not in neuroscience, not in AI/MIR, and not in evolutionary musicology.**

Every *individual pillar* now has major 2021–2026 papers sitting in separate academic silos, and several findings strongly validate pieces of `melody-hash`. Yet **nobody has unified all four parts**:
1. **Genomic bottleneck + One Map:** Because DNA cannot encode high-dimensional sensory definitions of music, a general predictive learner builds a convergent map of physical sound from ordinary life.
2. **Tiny fixed instinct / control layer:** A low-bit, rating-free readout watches places (or dynamics) on that convergent map—never receiving raw sound—and transfers across independent maps via rotation/scale.
3. **Unified music detection + liking without ratings:** Structural self-supervised lessons ("belonging together" + musical sound) separate music from non-music and predict human liking across both traditional/world and AI-generated music.
4. **Near-universal taste & sharp music boundary:** Shared map + shared instinct yields largely invariant musical judgment across people and cultures.

At the same time, the literature surfaces **five concrete empirical counter-results** (especially on *private vs. shared liking variance*, *heritability of music reward*, *octave/chroma equivalence*, *consonance plasticity*, and *newborn rhythm-vs-melody dissociation*) that sharpen where the thesis is strongest and where it must be refined or tested head-on.

---

## 1. Map of the Closest Work Across All Six Silos

| Pillar of the Thesis | Closest Existing Work | What Overlaps | What Is Missing vs. `melody-hash` |
|---|---|---|---|
| **Non-musical sound → music selectivity** | **Kim, Kim, & Jeong (2024, *Nat. Commun.* 15:148)** | Trained auditory DNNs strictly on *non-music* natural sounds (AudioSet excluding music); music-selective units spontaneously emerged and ablating them hurt general sound recognition. | Supervised sound classification (not SSL/infant audio); stops at coarse music detection—no musical primitives, no downstream fixed readout, no liking prediction, no cross-model transfer. |
| **Convergent "One Map" & wiring address in audio** | **Khosla, Srivastava, Williams, McDermott, & Kanwisher (2026, *Nat. Hum. Behav.*)**; **Pepino et al. (2025/2026, arXiv:2511.16849)**; **Ritter-Gutierrez et al. (2025, arXiv:2506.11403)** | Biological auditory cortices and natural-audio DNNs converge on **privileged representational axes** (explicitly reducing downstream wiring costs, Khosla 2026); 36 audio models align with auditory cortex fMRI ($r > 0.8$ with general audio skill, Pepino 2026); HuBERT (speech) and MERT (music) align layer-by-layer (Ritter-Gutierrez 2025). | No closed-form *Plato's Key* / orthogonal Procrustes transfer of tiny probes across heterogeneous audio families; **BabyHuBERT** (Charlot et al., Sep 2025) has never been probed for music or aesthetics. |
| **Frozen general sensory map → linear aesthetic readout** | **Iigaya, O'Doherty et al. (2021 *Nat. Hum. Behav.*; 2023 *Nat. Commun.*)** | Frozen general object-recognition CNN (no art training) + low-dimensional linear feature readout predicts human aesthetic liking and vmPFC reward activity. | **Visual art (static images)** only; per-subject fitted regression weights rather than a tiny universal rating-free instinct; no temporal dynamics or audition. |
| **Genomic bottleneck + World Model + immutable cost** | **Zador (2019, *Nat. Commun.*)**; **Shuvaev, Koulakov, & Zador (2024, *PNAS*)**; **Barabási et al. (2020, 2023)**; **LeCun (2022)**; **Edelman (1987)** | Formalizes DNA bit-budget limits (genomic bottleneck) and the exact *learned world model + tiny immutable intrinsic cost/value layer* control architecture. | Never applied to musical pleasure, auditory convergence, or cross-cultural musical universality. |
| **Auditory-to-reward bridge & predictive pleasure** | **Salimpoor & Zatorre (2013)**; **Mas-Herrero, Zatorre, & Marco-Pallarés (2025/2026, *TiCS*)**; **Cheung et al. (2019, 2024)**; **Gold et al. (2019, 2023)**; **Mas-Herrero & Marco-Pallarés (2025, *PNAS*)**; **Bjare et al. (2025, ICASSP/ISMIR)** | Separates cortical auditory prediction from ventral striatal/NAcc reward; maps uncertainty × surprise to liking and individual preferences; extracts raw-audio surprisal via autoregressive latent/diffusion models to predict EEG. | Predictors trained almost exclusively on **music-only** corpora; never pits *general-sound map coordinates* against *surprisal/learning progress* to explain why music (and not equally predictable speech/noise) unlocks reward. |
| **Rating-free structural quality / preference in MIR** | **Senderak, Miller, & Vessel (2025/2026, CUNY/SMPC)**; **Huang et al. (ISMIR 2025, MAD)**; **Yu (2026, CMPD)** | Senderak et al. extract a zero-shot scalar (Mean Attention Distance) from frozen general-audio **AST** correlating with moment-by-moment enjoyment ($N=28$, 2 genres); Huang/Yu use timing/detuning/structural perturbations to stress-test metrics. | The 2024–2026 MIR field overwhelmingly trains **supervised reward models on human ratings** (Meta Audiobox Aesthetics, MusicEval, SongEval, Music Arena, CMI-RM, DuetJudge). Nobody inverted structural perturbations into a tiny rating-free circuit across real + AI music. |

---

## 2. Deep Dive by Research Field

### 2.1 Auditory Neuroscience: Music-Selective Cortex & Auditory-to-Reward Circuits

* **Dedicated, training-free cortical selectivity:**
  * **Norman-Haignere, Kanwisher, & McDermott (2015, *Neuron*)** decomposed fMRI responses to 165 natural sounds into 4 acoustic components + distinct non-primary **speech** and **music** components.
  * **Boebinger et al. (2021, *J. Neurophysiol.*)** showed music-selective cortex arises **without musical training** and responds to unfamiliar non-Western music (e.g., Balinese gamelan).
  * **Norman-Haignere et al. (2022, *Curr. Biol.*)** (ECoG + fMRI) found a distinct **song-selective** population separable from speech and instrumental music.
  * **Kosakowski et al. (2023, *Dev. Sci.*)** reported preliminary music-selective voxels in sleeping **2–11-week-old infants** (non-primary auditory cortex).
  * **Sankaran, Leonard, Theunissen, & Chang (2024, *Science Advances*)** (high-density ECoG) found a striking split: **pitch and pitch-change** use the *exact same domain-general code* for speech and melody, whereas **melodic expectation (surprisal)** lives in *dedicated music-specific* STG populations that ignore speech.
  * **Boebinger et al. (2026, *Cerebral Cortex*)** showed music-selective cortex is jointly sensitive to structure in both pitch and time; **Norman-Haignere et al. (2025, *Nat. Neurosci.*)** showed auditory temporal integration windows are predominantly yoked to *absolute time*.
* **Solving the "coordinate-alignment" problem for Instincts over Map:**
  * A natural theoretical objection to *Instincts over Map* is: *if the map is learned and rotationally arbitrary, how does a fixed genetic instinct know where to point?*
  * **Khosla, Srivastava, Williams, McDermott, & Kanwisher (2026, *Nature Human Behaviour*; bioRxiv 2024)** directly addresses this: both biological sensory cortices (human/macaque visual & auditory) and natural-input DNNs converge on **consistent privileged representational axes**—not arbitrary rotated geometries—which explicitly **reduces downstream wiring costs** and explains category selectivity via symmetry breaking.
* **The separable auditory-to-reward bridge:**
  * **Salimpoor et al. (2011, 2013)**, **Martínez-Molina et al. (2016, *PNAS*)**, **Loui et al. (2017)**, **Mas-Herrero et al. (2018, *Nat. Hum. Behav.* TMS)**, **Ferreri et al. (2019, *PNAS* dopamine)**, **Zatorre (2024, *From Perception to Pleasure*)**, and **Mas-Herrero, Zatorre, & Marco-Pallarés (2025/2026, *TiCS*)** establish that specific musical anhedonia is an **auditory-to-reward (STG → NAcc) disconnection** with intact perception and intact general reward—anatomically validating a downstream circuit that never receives raw sound.
  * **Important nuances:** **Mori & Zatorre (2024, *PLOS Biology*)** show pre-listening resting STG–NAcc connectivity predicts chills (*state-dependent gate*), and **Feather et al. (2023, *Nat. Neurosci.*)** show high fMRI-encoding audio DNNs still produce unrecognizable metamers (*encoding accuracy $\neq$ matched perceptual invariances*).

### 2.2 Representational Convergence (PRH) & Non-Musical / Infant Audio SSL

* **Theoretical & cross-modal convergence (2024–2026):**
  * **Huh et al. (ICML 2024)** (*Platonic Representation Hypothesis*) and **Cheng et al. (Dec 2026, arXiv:2612.33762)** (*Plato's Key*: closed-form centering + orthogonal Procrustes + uniform scaling transferring factual knowledge across 12 frozen LLMs) focused on vision/text, leaving audio largely untouched.
  * **Balestriero & LeCun (Oct 2026, arXiv:2610.39302)** proved a *Platonic Representation Theorem* for **JEPAs**: predictive latent models trained separately on arbitrary modalities (explicitly naming audio) converge up to an orthogonal rotation iff positive pairs form good views, while next-token prediction is 42× less sample-efficient.
  * **Methodological warning — Gröger, Wen, & Brbić (ICML 2026, arXiv:2602.14486)** (*An Aristotelian View*) & **You (Sep 2026, arXiv:2609.27252):** Raw global CKA is severely confounded by network width/depth; local neighborhood structure and **functional readout transfer** (like `melody-hash`'s `cleankey.py`, entry 8) are far more trustworthy than uncalibrated CKA.
* **Audio convergence & model alignment:**
  * **Tuckute et al. (2023, *PLOS Biology*)** and **Pepino, Riera, Kamienkowski, & Ferrer (Nov 2025 / Mar 2026, arXiv:2511.16849)** (36 audio models against NH2015/B2021 fMRI) show strong correlation ($r > 0.8$) between general downstream audio capability and brain alignment, emerging early during masked reconstruction (**EnCodecMAE**) without brain supervision.
  * **Ritter-Gutierrez et al. (Jun 2025, arXiv:2506.11403)** aligned **HuBERT** (speech) and **MERT** (music) layer-by-layer via correlation permutations for model merging.
  * **MusicGen interpretability (single-model only):** SAEs and activation steering find linear chord/timbre/genre/tempo directions inside MusicGen (**Singh, Cherep, & Maes, ICLR 2026, arXiv:2505.18186**; Narashiman et al.; Crisostomi et al.), but nobody has transferred them across independent models.
* **Infant SSL & the sharp boundary condition on emergent musical primitives:**
  * **Charlot et al. (Sep 2025, arXiv:2509.15001)** introduced **BabyHuBERT** (>13,000h child-centered daylong recordings across >40 languages), evaluated solely on speech/VTC—**never probed for music or liking**.
  * **Direct counter-result — Grasse & Tata (Feb 2026, arXiv:2602.18635):** *"Musical Training, but not Mere Exposure to Music, Drives the Emergence of Chroma Equivalence in Artificial Neural Networks."* In Wav2Vec 2.0 and Data2Vec, **pitch height** emerged under passive SSL, **but octave/chroma equivalence did NOT emerge even from passive music exposure**—requiring supervised transcription. *(Notably, this closely parallels `melody-hash` Entry 11, where BabyHuBERT nailed intervals 86% and fifths 92% yet scored near chance [55%] on whether four chords share a key, and Jacoby et al. 2019 on Tsimané lacking octave equivalence.)*
  * **Contamination caveat:** AudioSet SSL models (`hubert-base-audioset`, AudioMAE, BEATs, EAT, Dasheng) contain heavy YouTube music; even daylong infant audio contains incidental lullabies/media. Only a controlled exposure gradient (speech-only / music-scrubbed natural sound → infant-day → AudioSet → music-only) cleanly proves T3.

### 2.3 Predictive Processing, Learning Progress & Neural Audio LM Surprisal

* **Gold-standard empirical benchmarks:**
  * **Huron (2006)** (*Sweet Anticipation*, ITPRA), **Pearce (2005, 2018)** (IDyOM; Python port *IDyOMpy* by Marion et al., 2024), **Gold et al. (2019 *PNAS*, 2019 *J. Neurosci.*, 2023 *Front. Neurosci.*)**, **Cheung et al. (2019 *Curr. Biol.*, 2024 *Phil. Trans. B*)**, **Vuust, Heggli, Friston, & Kringelbach (2022, *Nat. Rev. Neurosci.*)**.
  * **Cheung et al. (2024)** dissociated short-term *sensory/acoustic* expectations from long-term *cognitive/syntactic* expectations (both predict pleasure independently; cognitive accounts for >2× the surprise variance).
  * **Mas-Herrero & Marco-Pallarés (Jul 2025, *PNAS*)** showed individual inverted-U / IC × entropy predictive-coding parameters **predict real-world musical genre preferences** and pleasure during classical sonatas across two large cohorts.
* **Shift to raw-audio neural LM surprisal (2024–2026):**
  * **Bjare, Cantisani, Lattner, & Widmer (ICASSP 2025, arXiv:2501.07474; ISMIR 2025, arXiv:2508.05306)** trained autoregressive Transformers and diffusion models over **Music2Latent** continuous audio frames (Pasini et al., 2024) to estimate raw-audio Information Content (IC), successfully predicting human **EEG** during continuous songs.
  * **Denk et al. (*Brain2Music*, 2023 / *Nat. Commun.* 2025–2026)** aligned MusicLM/MuLan semantic embeddings with human auditory cortex fMRI; **Kondoh, Fujii et al. (2026, *iScience*)** paired frozen VGGish + per-subject LASSO + in-ear EEG to amplify chills.
* **Learning / compression progress:**
  * **Schmidhuber (1991, 2009, 2010)**, **Chater & Loewenstein (2016)**, **Gottlieb & Oudeyer (2018)**, **Ten et al. (2021, *Nat. Commun.*)**, **Matthews, Stupacher, & Vuust (2023)** (groove as learning progress), **Van de Cruys, Frascaroli, & Friston (2024, *Phil. Trans. B*)** (error-reduction trajectories).
  * **Gap exposed:** Standard predictive processing has a chronic **"Why music and not a predictable dripping tap or weather report?"** hole—it trains models exclusively on *music* and treats pleasure as content-blind scalar IC/entropy. **No published study** pits *map coordinates* against *surprisal/entropy/learning-progress* inside a *general-sound* predictive model.

### 2.4 Cross-Cultural Universality, Taste Variance & "Is It Music?"

* **What supports universality (shared perception, acoustics, and behavioral functions):**
  * **Savage et al. (2015, *PNAS*):** Statistical universals across 304 global recordings (discrete pitches, small steps, $\le 7$-note scales, isochronous beats).
  * **Mehr et al. (2019, *Science*):** Within-society song variation is **~6× larger** than between-society variation across formality (5.58×), arousal (6.39×), and religiosity (6.21×). **Expanded NHS:** **Bertolo, Mehr et al. (2025, *Open Mind*, 9:844–863)** (>1,000 global vocal excerpts on Zenodo).
  * **Bainbridge et al. (2021, *Nat. Hum. Behav.*)** (US infants relax to unfamiliar foreign lullabies), **Hilton et al. (2022, *Nat. Hum. Behav.*)** (universal infant-directed vocal acoustics), **Yurdum et al. (2023, *PNAS*)** (cross-cultural recognition of song function), **Ozaki et al. (2024, *Sci. Adv.*)** (46 countries / 55 languages: song is universally slower, higher $f_0$, more pitch-stable than speech), **Jacoby et al. (2024, *Nat. Hum. Behav.*)** (15 countries / 39 groups: universal small-integer rhythm ratios 1:1, 1:2, 2:1, culturally weighted), **McPherson et al. (2020, *Nat. Commun.*)** (Tsimané share harmonic interval *fusion*).
* **Strongest empirical challenges to universal *taste* (T5):**
  * **Perceptual/functional consensus dissociates sharply from hedonic liking:**
    * **McDermott et al. (2016, *Nature*)** & **Marjieh et al. (2024, *Nat. Commun.*):** Tsimané fuse harmonic intervals like Westerners yet are indifferent to dissonance; spectral timbre changes invert consonance preference.
    * **Jacoby et al. (2019, *Curr. Biol.*):** Tsimané share log-pitch and ~4 kHz phase-locking limit, but lack octave equivalence.
    * **Lee et al. (2025, arXiv:2502.14439; CogSci 2025):** 401,403 judgments across 10 countries and 5 parameter spaces — **melody preference had the highest cross-cultural variance of all 5 modalities**.
  * **Variance Component Analysis (VCA) of private vs. shared repeatable taste:**
    * **Vessel et al. (2018, *Cognition*):** Shared repeatable variance is **66%** for faces, **29%** for landscapes, **11–12%** for architecture, and **8%** for artworks (92% private).
    * **Bruder, Frieler, & Larrouy-Maestri (2024, *Royal Society Open Science*):** Directly applying VCA to singing/speaking voices (*the exact dataset in `corpora/tastedata/voices.csv`*): **59–75% of repeatable liking variance is private** (pop singing: 74% private / 26% shared, MM1 = 0.40; opera & lullaby: 61% private / 39% shared, MM1 = 0.49–0.51), whereas technical judgments like pitch accuracy show much higher consensus.
  * **Genetics & personality split musical taste:**
    * **Bignardi et al. (2025, *Nat. Commun.*, $N=9{,}169$ Swedish twins):** **~54% heritability** of music reward sensitivity, with **~70% independent of both general reward sensitivity AND objective pitch/rhythm/melody perception**.
    * **Greenberg et al. (2022, *JPSP*, $N>350{,}000$, 53 countries):** Big Five personality traits universally predict *divergent* musical genre preferences worldwide.
  * **Outsider within-genre quality agreement:** Direct "avowed genre-hater judging two songs of that genre" experiments are **surprisingly rare** in published psychology (making a direct test genuinely novel!). Adjacent benchmarks—**Salganik, Dodds, & Watts (2006, *Science*, MusicLab)** (intrinsic quality constrains only top/bottom extremes; middle tier dominated by social cascades), **Tsay (2013, *PNAS*)** (even experts fail audio-only ranking of elite classical competition finalists), and **Ackermann & Merrill (2022, *PLOS ONE*)**—suggest strong consensus at wide quality gaps and weak/divergent judgment inside narrow bands of finished music.
* **"Is it music?" boundary:**
  * **Larrouy-Maestri, Aydin, & Wald-Fuhrmann (2026, *Sci. Rep.* 16:16414):** High inter-rater agreement separates music, not-music, and an ambiguous middle, **but** low-level acoustics overlap heavily; separation rests on higher-level perceptual cues (instruments, melody, inferred intentionality).
  * **Speech-to-Song Illusion (Deutsch 2011; Kathios et al. 2025 *Sci. Rep.*; Rathcke & Smit 2025 *Sci. Rep.*; Rathcke & Canzi 2026 *Sci. Rep.*):** Graded perceptual accumulation across repetitions; notably, **musical anhedonia does NOT impair the speech-to-song percept** (Kathios et al., 2025)—further separating *"is it music?"* perception from *pleasure*.

### 2.5 Evolutionary Musicology, Genomic Bottleneck & Newborn / Animal Studies

* **Classic evolutionary camps:**
  * **Pinker (1997)** ("auditory cheesecake": byproduct hijacking pre-existing systems), **Patel (2008, 2021, 2024)** ("transformative technology of the mind" + vocal learning preadaptation + gene-culture coevolution), **Mehr et al. (2021, *BBS*)** (credible signaling adaptations for coalitions + infant care), **Savage et al. (2021, *BBS*)** (coevolved social bonding), **Trainor (2015)** (exaptation of Auditory Scene Analysis), **Bowling & Purves (2015)** (Vocal Similarity Hypothesis), **Dehaene & Cohen (2007)** (*Neuronal Recycling*), **Sperber (1994/1996)** (*proper vs. actual domain*).
  * **Why `melody-hash` sits outside all of them:** It resolves the Pinker-vs-Mehr deadlock via the **genomic bottleneck** (**Zador 2019**; **Shuvaev, Koulakov, & Zador 2024, *PNAS***; **Barabási et al. 2020, 2023**) + **convergent natural-sound maps** (Lewicki 2002; Saddler & McDermott 2021; Kim et al. 2024; Khosla et al. 2026) + **tiny fixed control layer** (analogous to **LeCun 2022**'s immutable intrinsic cost over a self-supervised world model and **Edelman 1987**'s subcortical value systems).
* **Major 2022–2026 developmental & animal updates:**
  * **Bianco, Tóth, Bigand, ..., Háden, Winkler, & Novembre (Feb 2026, *PLOS Biology*, doi:10.1371/journal.pbio.3003600):** Sleeping human newborns form neural predictions for **rhythmic structure**, **but NOT melodic/pitch structure**! Paired with **Háden et al. (2024, *Cognition*)** (newborn beat tracking exceeds simple transition-probability learning) and **Arenillas-Alcón et al. (2023) / Mariani et al. (2023)** (prenatal *in utero* tuning to speech/music), this cleanly splits a compact precocious/innate temporal-beat prior from postnatally learned pitch/melodic maps.
  * **Mammalian beat continuum (overturning strict vocal-learner dogma):** Untrained rats bop to Mozart/pop peaking at **120–140 bpm** via conserved mammalian auditory-cortex time constants (**Ito et al., 2022, *Sci. Adv.***); sea lions match/beat human undergrads on novel tempos (**Cook et al., May 2025, *Sci. Rep.***); macaques spontaneously sync to a subjective beat in real music (**Rajendran, Merchant et al., Nov 2025, *Science***); indri lemurs sing categorical 1:1 and 1:2 rhythms (**De Gregorio et al., 2021, *Curr. Biol.***).
  * **Genomics:** **Niarchou et al. (2022, *Nat. Hum. Behav.*, $N>600{,}000$)** found 69 polygenic loci for beat synchronization—broadly pleiotropic with general brain development, motor timing, breathing, and language, with no dedicated "music-definition gene."

### 2.6 MIR, Computational Musical Aesthetics & Generative Audio Evaluation

* **Overwhelming supervised paradigm (2024–2026):**
  * **Meta Audiobox Aesthetics** (Tjandra et al., Feb 2025, arXiv:2502.05139): frozen/layer-weighted **WavLM** + supervised MLP heads trained on human ratings for Production Quality, Production Complexity, Content Enjoyment, and Content Usefulness across speech/music/SFX.
  * **MusicEval** (Liu et al., ICASSP 2025, arXiv:2501.10811), **SongEval** (Yao et al., May 2025, arXiv:2505.10793), **AudioMOS Challenge 2025** (Huang et al., Sep 2025, arXiv:2509.01336), **Music Arena** (Kim et al., Jul 2025, arXiv:2507.20900), **MusicRL** (Cideron et al., 2024), **CMI-RM** (Ma et al., ICML 2026), **MuseCritic** (Zhuang et al., Aug 2026), **DuetJudge** (Zheng et al., Dec 2026), **MR-FlowDPO** (Ziv et al., Dec 2025).
  * **Tamm & Aljanaki (2024/2026, arXiv:2604.23077)** benchmarked 9 frozen music foundation models on music recommendation and found a **sharp gap between standard MIR benchmark accuracy and human preference prediction**.
* **Rating-free alternatives & why none match `melody-hash`:**
  * *Distribution-based* (**FADtk** Gui 2024; **KAD** Chung 2025; **MAUVE-MERT / MAD** Huang ISMIR 2025, `r = 0.62` on MusicPrefs; **AIME** Grötschla ICASSP 2025): require a curated reference music corpus.
  * *Audio-language prompting* (**PAM** Deshmukh Interspeech 2024): relies on text prompts over CLAP and mainly tracks acoustic fidelity.
  * *Self-supervised perturbations* (**NORESQA** 2021, **NOMAD** 2024 for speech fidelity; **Hilmkil et al. 2020** GAN discriminator for low-pass/distortion): none model musical structure ("belonging together") against human liking. **Huang et al. (ISMIR 2025)** and **Yu (2026, CMPD)** build rhythmic/detuning/structural perturbation suites *only* to audit existing metrics, never inverting them into a rating-free preference circuit.
  * *Closest zero-shot structural cousin:* **Senderak, Miller, & Vessel (2025/2026)** found late-layer **Mean Attention Distance (MAD)** in a frozen general AudioSet **AST** correlates with continuous enjoyment ($N=28$, classical & electronic)—a single hand-crafted scalar, no music-vs-nonmusic test, no cross-cultural/AI evaluation.

---

## 3. Strategic Implications for `melody-hash` (What This Changes Next)

1. **You have a genuinely unoccupied, publishable niche.** Combining *non-musical/general SSL convergence* (extending Kim et al. 2024 + Pepino et al. 2026 + Khosla et al. 2026 + *Plato's Key*) with a *tiny, rating-free, structurally taught control layer* predicting human musicality and liking across real/traditional and AI corpora is **not being done anywhere else**.
2. **Khosla et al. (2026) directly fortifies "Instincts over Map."** It provides empirical neuroscience backing for how a tiny fixed circuit can attach to a learned map without arbitrary rotational misalignment—because natural-sound maps spontaneously align along **privileged axes** that lower downstream wiring cost.
3. **Bianco et al. (Feb 2026) + Ito/Rajendran (2022–2025) vs. Grasse & Tata (Feb 2026) sharpen T3 & T4.**
   * Rhythm/pulse tracking is precocious/innate (newborns + mammals), whereas **melody/tonality and chroma equivalence** require postnatal learning/structure—matching our own empirical pattern (BabyHuBERT nailing intervals/fifths yet missing shared key in entry 11; pulse carrying huge cross-cultural weight on NHS field songs in entries 98–99).
4. **Reframe T5 carefully around the empirical distinction between *structural/wide-range consensus* and *narrow-band private taste*.**
   * The literature (Vessel 2018, Bruder 2024, Lee 2025, Bignardi 2025, Greenberg 2022, Mas-Herrero 2025) strongly refutes *"zero meaningful individual taste differences among finished songs."*
   * However, it leaves wide open—and largely **untested**—the refined claim that: (a) a large shared structural core separates music from non-music and anchors wide-range quality/function/beat consensus across humanity, **and** (b) even where listeners disagree sharply on *genre* or *personal favorites*, they still share a latent within-genre quality ranking (where published direct tests are surprisingly scarce!).
5. **High-leverage experimental priorities informed by this review:**
   * **Beat the "music leakage in ordinary life" objection (Kim 2024 vs. Entry 113):** Train matched small maps on *strictly music-free* everyday sound vs. prepared speech vs. everyday sound + 5% music (and test **JEPA / causal predictive** objectives alongside masked HuBERT, per Balestriero & LeCun Oct 2026).
   * **Crack the `.95` shared leftover on NHS field songs (Entry 105):** Pit **general-sound map coordinates** vs. **causal audio surprisal / uncertainty × surprise / AST-style temporal attention span** (Cheung 2019/2024, Bjare 2025, Senderak 2025/2026) + **real loudness/vocal affect**. This directly tests the core debate between predictive processing and map-coordinate instincts.
   * **Benchmark against 2025–2026 MIR baselines:** Compare our ~600-byte rating-free circuit head-to-head against supervised **Meta Audiobox Aesthetics** (WavLM) / **SongEval** and rating-free **PAM / FAD-CLAP / AST-MAD** on both traditional/cross-cultural songs (Expanded NHS, Bertolo et al. 2025) and AI music (MusicEval/SongEval/AIME).
