# Instincts Over One Map

**Interactive explainer:** [https://instinct.lucent.tools/](https://instinct.lucent.tools/)  
**Claims ledger:** [CLAIMS.md](CLAIMS.md) · **Theory:** [THEORY.md](THEORY.md) · **Pitfalls & negative controls:** [DESIGN_NOTES.md](DESIGN_NOTES.md)

This repository tests a single architectural hypothesis across **emotion, humor, music, and visual aesthetics**: independently trained predictive models converge onto one shared geometric world map (*One Map*), and complex feelings, tastes, and social drives can be wired on top of that map using tiny, conserved circuits (2–25 concrete, zero-label physical and social anchors, often 1–64 MLP neurons per anchor) plus a small set of dynamical operators.

## Seven Everyday Puzzles That This Model Explains

1. **Why do strangers agree on whether a song, joke, or photo is good, even in genres they dislike?** Brains that learn to predict the world build maps with the same geometry. Small circuits that watch for 2 to 25 concrete cues read the same pattern from that map, regardless of personal taste (`89–95%` cross-family transfer across audio, language, and vision).
2. **Why does treating anxiety as a "false alarm" make it come back louder?** When you ignore an unresolved problem and tell yourself to calm down, the problem is still open. That avoidance gets written back onto your map of the situation, so the same alarm fires harder on the next pass (`Dismiss > Resolve = 1.000`, `> Neutral = 0.986–1.000` in 3/3 base models).
3. **Why can't you get rid of resentment, boredom, or guilt without losing fairness, initiative, or accountability?** A frustrating drive and a useful habit often share the exact same underlying sensor (**BitTorrent dual-use law**). Erasing a single direction (`0.02%` of dimensions) drops both sides of the coin (`Restless↔Initiative −21.1σ`, `Guilt↔Accountability −19.0σ`, `Stubborn↔Grit −17.7σ`, `FOMO↔Curiosity −11.2σ`), while false pairs like snobbery and good taste separate cleanly.
4. **Why do we cry more in movies than in real life, and why do small models fall for cheap sentiment?** Real life is messy and pulls your attention in several directions, whereas a well-made film matches an innate script cleanly. Across models from `410M` to `32B` parameters, larger maps respond more strongly to genuine story arcs (`+1.88 → +5.40`, Hero's Journey `+2.02 → +7.72`), reject cheap sentimental writing that fools smaller models (`410M −1.07` vs. `32B +3.82`), and develop dedicated Mystery-Box neurons (`633 → 7,046`).
5. **Why is it hard to get out of bed when you feel worthless, and also when you feel certain of your own greatness?** Action sits inside a middle band between despair and complacency (`R3` beats both `R1` and `R5` in 3/3 families). A thermostat dampens prolonged euphoria (`8/8`) so restlessness returns, and quiet background drives like *renewal* and *curiosity* keep you moving even though standard emotion charts leave them out.
6. **Why does *"so close!"* stay in your head longer than a clean loss, and why does venting make anger worse?** A clean ending closes an open loop (`1.000`), whereas a near miss keeps both the unfinished goal and the bruised pride alive a week later (`0.88–1.00`, out-sticking cliffhangers in 3/3 models). Venting online feeds anger back into the loop instead of fixing what caused it (`VENT > ROOT_FIX = 1.000`, climbing `t1→t2`).
7. **Why are nostalgia and anxiety single basic feelings while "basic" anger and joy are mixtures?** When we drop traditional emotion labels and let real stories dictate the smallest set of building blocks, eight axes beat all 25 of our hand-picked cues (`0.865–0.883` AUC, `84–88%` of the 4,096-D ceiling). Nostalgia (`PR = 1.39`) and anxiety (`1.63`) each sit almost entirely on one axis, whereas anger (`5.30`) and joy (`5.62`) are mixtures of several.

---

## Headline Conclusions

| Domain | Core Finding | Key Metric (Cross-Family / Out-of-Sample) | Script & Log |
|---|---|---|---|
| **Scale Ladder (`410M → 32B`): Pure Scripts, Hero's Journey & Mystery-Box Neurons** | Across 7 pure base models (`410M → 32B`), **Pure Cinema > Confounded Life** rises strictly monotonically (`+1.88 → +5.40`), **Slop Immunity** flips (`410M −1.07` fooled vs. `24B +3.16 / 32B +3.82`), **Hero's Journey > No-Change** climbs `+2.02 → +7.72` (`NO_CHANGE` collapses to `MUNDANE`), and **Earned Mystery-Box > Cheap Twist** climbs `0.67 → 0.95` while dedicated **Mystery-Box specialist neurons** surge (`633 → 7,046` in `Mistral-24B`, ratio `0.56 → 1.01`) as base-emotion neurons saturate (`d16 ≈ 4.7–5.1`). Top-256 neutral-news Plato's Key tightens with scale (`Mistral-24B ↔ Pythia-12B` `0.674`). | `80×` monotonic script scaling · `0.95` Mystery-Box (`32B`) · `Mistral-24B` `d16=4.78` (`1.01×` base) | [12_large_base_scaling.py](experiments/emotions/12_large_base_scaling.py) · [13_narrative_scripts_and_mystery_box.py](experiments/emotions/13_narrative_scripts_and_mystery_box.py) |
| **Neuron Divergence (`410M → 24B`) & Large-Model `32 × 25` Periodic Table** | Sweeping 100% of MLP neurons (`98k → 1.31M`): sharp monosemantic specialists climb `2/32 (410M) → 8/32 (1.4B) → 16/32 (12B) → 22/32 (7B/14B) → 24/32 (24B)`. Coarse splits (`anxious|afraid`, `disgusted|angry`, `embarrassed|ashamed`) saturate by `7B`, while subtle cognitive/intensity siblings keep splitting at `24B` (`admiration|gratitude +0.74`, `devastated|sad +0.32`, `amusement|joy +0.26`, `remorse|embarrassment +0.24`, `realization|surprise +0.23`). Re-wiring the 64-neuron-per-anchor `32 × 25` grid on `Qwen3-14B` and `Mistral-24B` reproduces nearly the exact same 800-cell Periodic Table (`7B↔24B r=+0.9288`, `7B↔14B +0.9123`) while lifting Zero-Affect AUC to `0.8666`. | `7B↔24B` grid `r=+0.9288` · `24B` Zero-Affect `0.8666` · `17/18` sibling splits sharpen `7B→24B` | [14_neuron_splitting_and_large_grid.py](experiments/emotions/14_neuron_splitting_and_large_grid.py) · [log](experiments/results/emotions_neuron_splitting_and_large_grid.txt) |
| **Pure Zero-Folk Full Drive Basis (4,800 Unlabeled Situations)** | Discarding ALL emotion labels across 5 real human corpora (`r/confessions`, `AITA`, `Dear Abby`, `ROCStories`, `Moral Stories`), 20–24 purely unsupervised axes recover **both** 32 folk emotions (`0.853` AUC, `80.6%` of 5,120-D ceiling) and the 6 invisible OS drives (`0.995` AUC in `Mistral-24B`, beating folk-8D variance `1.4–1.7×`). Syntax-free, corpus-equalized audit surfaces conserved non-folk control axes: **Pair-Bond Stakes vs. Routine** (`r=0.95–0.96`, `L18:n20870 r=+0.78`), **Social-Judgment Brake vs. Uninhibited Impulse** (`r=0.85`), **Relational Strain vs. Solo Routine**, **Petty Exclusion vs. Physical Threat**, and **Active Maneuvering vs. Passive Collapse**. | `0.995` OS AUC & `0.853` ED AUC (zero labels) · Top-8 Plato cos `0.78–0.80` | [15_zero_folk_full_basis.py](experiments/emotions/15_zero_folk_full_basis.py) · [log](experiments/results/emotions_zero_folk_full_basis.txt) |
| **Real Human-Rated Writing & Twists (`410M → 24B`)** | On 200 same-prompt, length-matched (`≤15%`) real `r/WritingPrompts` pairs, zero-training Combined script score climbs `0.505 → 0.580`, and `Mistral-24B`'s zero-training **Earned Mystery-Box** jumps to **`0.630`** (`p=0.00014`, matching `0.640` 5-fold CV ceiling); `TwoSentenceHorror` MLP twist neurons climb monotonically (`d16: 0.550 → 0.620`). Honest control: raw fluency (`NegNLL`) also hits `0.655` on amateur Reddit prose, and caps-lock `SlopImm` is null (`0.48–0.51`). | `0.630` zero-train WP (`24B`) · `0.550→0.620` real twist `d16` · `NegNLL 0.655` control | [16_real_story_quality_scaling.py](experiments/emotions/16_real_story_quality_scaling.py) · [log](experiments/results/emotions_real_story_quality_scaling.txt) |
| **Zero-Folk-Psychology Minimal Atoms (`A1–A8`)** | Ignoring folk labels completely, just **8 data-discovered base atoms** recover `84–88%` of the full 4,096-D ceiling on 32 human emotions (beating 25 hand-crafted anchors; 2-atom ternary `±A_i±A_j` hits `0.816–0.849`). Inverts Ekman: `nostalgic` (`PR=1.39`) and `anxious` (`1.63`) are pure 1-atom bases, while `angry` (`5.30`) and `joyful` (`5.62`) are multi-atom sums. Live 1-D causal erasure confirms bipolar coins (`A4`: `nostalgic −20.7σ` & `angry −12.2σ`, `r=+0.822`). | `K=8`: `0.883 / 0.877 / 0.865` AUC · Single MLP neurons `|r|=0.68–0.75` · `A4` causal `r=+0.822` | [10_minimal_atom_discovery.py](experiments/emotions/10_minimal_atom_discovery.py) · [log](experiments/results/emotions_minimal_atom_discovery.txt) |
| **Emotions (25 Concrete Anchors)** | 25 concrete zero-emotion-label anchors recover ~80% of full 4,096-D probe performance across 32 real human emotions (*EmpatheticDialogues*) and 27 *GoEmotions* labels—holding up on strictly zero-affect-word stories (`82.6–84.3%` retention vs. TF-IDF `0.625`). | `0.838–0.849` macro AUC (32 ED) · `0.793–0.808` zero-affect AUC | [01_periodic_table.py](experiments/emotions/01_periodic_table.py) · [02_platos_key_and_controls.py](experiments/emotions/02_platos_key_and_controls.py) |
| **Plato's Key & Causal Control** | Unsupervised orthogonal alignment on 1,500 strictly disjoint neutral headlines transfers anchor circuits across `Mistral-7B`, `OLMo-2-7B`, and `Qwen3-8B` (`50×` Wrong-Key null `≈ 0.00`). Live `4×4` ablation & steering show diagonal specificity on neutral prompts. | Disjoint cross-family transfer + `4×4` causal double dissociation | [02_platos_key_and_controls.py](experiments/emotions/02_platos_key_and_controls.py) · [log](experiments/results/emotions_controls.txt) |
| **Dynamical Operators** | **Loopback** (`L2 → L0`) reproduces the U-shaped anxiety suppression trap (`DISMISS > RESOLVE = 1.000`, `> NEUTRAL = 0.986–1.000` in 3/3 models) plus embarrassment, laughter-suppression, and loneliness loopbacks; **Perspective Swap**, **Habituation** (`0.984–1.000`), **Counterfactuals** (`0.953–1.000`), and **Safe-Fiction Frame-Gate** (`1.000`) all emerge with zero training. | `0.95–1.00` AUC across `Mistral`, `OLMo-2`, `Qwen3` | [03_anxiety_loopback.py](experiments/emotions/03_anxiety_loopback.py) · [04_five_operators.py](experiments/emotions/04_five_operators.py) |
| **Affective OS Control System** | Action traces an **Inverted-U (`∩`)** peaking at Bounded Agency (`R3`) above BOTH Despondence (`R1`) and Certain Greatness (`R5`, `10/10, 7/10, 7/10`). 6-month surplus collapses euphoria (`8/8`) and rebounds restlessness. Six invisible OS drives (`Renewal`, `Collective Pull`, `Grok`, `Closure Itch`, `Agency Bias`, `Reflection Reward`) show `−17σ..−29σ` 1-D causal erasure specificity (`12–85×` chance overlap with emotions yet `84–95%` missing from folk wheels); erasing the 8-D folk-emotion chip kills Reflection (`3/3`, `−5.8..−11.6σ`). | Inverted-U `3/3` · OS `6×6` `−28.8 / −17.1 / −23.0σ` · Chip-Off Reflection `−5.8..−11.6σ` | [11_affective_os_control.py](experiments/emotions/11_affective_os_control.py) · [log](experiments/results/emotions_affective_os_control.txt) |
| **BitTorrent Dual-Use Law & 580-Pair Coin Sweep** | Erasing a **single 1-D residual direction** (`0.02%` of dims) of a "bad" drive selectively cripples its virtuous sibling (`Resentment→Reciprocity −2.6σ..−34.4σ`, `Boredom→Automate −9.4σ..−22.0σ`). An unbiased `18×18` behavioral + `16×16` real-ED sweep discovers unanimous `3/3` coins (`Restless↔Initiative −21.1σ`, `Guilt↔Accountability −19.0σ`, `Stubborn↔Grit −17.7σ`, `FOMO↔Curiosity −11.2σ`, `Cynicism↔CritThink −11.0σ`, `Lonely↔Nostalgic −12.6σ`, `Embarrassed↔Faithful −13.0σ`) while exposing false friends (`Greed≠Savings`, `Vengeful≠Justice`, `Snobbery≠Taste`). | `18×18` diag `−7.85 / −6.03 / −4.09σ` vs. off `−1.04 / −0.79 / +0.35σ` | [05_bittorrent_dual_use.py](experiments/emotions/05_bittorrent_dual_use.py) · [09_dual_use_coin_discovery.py](experiments/emotions/09_dual_use_coin_discovery.py) |
| **Anger, Closure & Meta-Basins** | Wrong-target anger keeps `OPEN` stuck (`1.000` vs. root fix) while venting reinforces anger (`1.000`, climbs `t1→t2`); **Faux-Closure** (*"so close!"*) is stickier a week later than complete closure (`0.875–1.000`); 4 atomic beliefs recover all 6 pairwise crashout paths zero-shot (`0.70–0.72` vs. `0.46` off-diag). | `1.000` anger retarget/vent · `0.875–1.000` faux-closure stickiness | [06_attractor_anger_closure.py](experiments/emotions/06_attractor_anger_closure.py) · [log](experiments/results/emotions_attractor_anger_closure.txt) |
| **Overshoot, Ramp & `×`-Gate** | Earned next-step imagination (`7→8`) beats absurd overshoot (`2→100`, `0.906–0.969`); gradual-ramp updates cut peak shock (`0.938–0.984`); intersecting stakes beat direct sentimental "slop" super-additively (`BOTH > SLOP = 0.891–1.000`). | `0.91–0.97` overshoot · `0.94–0.98` ramp · `0.89–1.00` vs. slop | [07_overshoot_override_gates.py](experiments/emotions/07_overshoot_override_gates.py) · [log](experiments/results/emotions_overshoot_override_gates.txt) |
| **Humor (Two-Walls Gate)** | Joke-free circuits (`+COH` + `DEF/BRK − THR`) separate real jokes from tragedy (`100%`) and dry garden-paths (`87–100%`). Live causal steering shows a Two-Walls double dissociation in 4/4 models (`Mistral`, `OLMo-2`, `Qwen3-Base`, `Qwen3-Instruct`), and `Base` beats `Instruct` on held-out comedy. | `4/4` causal double dissociation · `3×3` half-formula diagonal > off | [06_causal_steering.py](experiments/humor/06_causal_steering.py) · [log](experiments/results/humor_causal_steering.txt) |
| **Music (Label-Free NHS2)** | Two-Capped-Walls (`Belonging + Pulse + Movement`) wired in speech-trained `BabyHuBERT` with **zero music labels, ratings, or DSP** clears **`68.5%`** of 1,007 untouched global field songs (*Expanded NHS2*) and `96.5%` of `sealed6` (vs. `45.7%` pure DSP and `11.3%` untrained). `MusicGen` clears `86.5%` studio songs but `0%` (`0/131`) solo lullabies (upbringing overfit) and steers causally at `K=64` (`+5.6σ`). | `68.5%` NHS2 (label-free) · `96.5%` `sealed6` · `MusicGen +5.6σ` steer | [04_two_walls_and_musicgen_steering.py](experiments/music/04_two_walls_and_musicgen_steering.py) · [log](experiments/results/music_two_walls_and_steering.txt) |
| **Vision (`DINOv2` & AVA)** | Pure self-supervised `DINOv2-base` (zero text) needs `K=1` neuron for architectural coherence (`1.000` AUC) and `K=16` `±1` neurons (2 bytes) to hit `r = +0.484` (`0.851` AUC, `91.7%` of full 768-D) on 2,500 real human-rated *AVA* photos. Cross-family Vision Plato's Key (`DINOv2 ↔ CLIP`) retains `89.4%` (`99.5%` 2-hop). | `r = +0.484` (`0.851` AUC, 2 bytes) · `89.4%` Vision Plato's Key | [01_procedural_and_platos_key.py](experiments/vision/01_procedural_and_platos_key.py) · [02_ava_real_photos.py](experiments/vision/02_ava_real_photos.py) |

---

## Repository Layout

```text
├── README.md                  # Overview, headline results, reproduction guide
├── THEORY.md                  # Unified theoretical statement
├── CLAIMS.md                  # Full empirical claims ledger (Supported / Partial / Open)
├── DESIGN_NOTES.md            # Pitfalls, controls, and negative results ledger
├── Makefile                   # Reproducible fetch, build, preview, and verify targets
├── data/                      # Public corpus downloaders (no raw corpora/audio committed)
├── experiments/
│   ├── lib/                   # Shared 25 zero-emotion-label world-map anchors (Bank A + B)
│   ├── emotions/              # Periodic table, controls, operators, BitTorrent law, social circuits
│   ├── humor/                 # Universal taste, Two-Walls, genetic wiring, Pythia birth order, steering
│   ├── music/                 # Audio Plato's Key, MLP audio circuits, NHS2/Speech-to-Song, MusicGen steering
│   ├── vision/                # DINOv2 procedural aesthetics, Vision Plato's Key, real-photo AVA
│   └── results/               # Compact final summary logs and anchor_layer_map.json
├── paper/                     # Academic manuscript (tex/, figs/, WRITEUP.md, literature reviews)
├── scripts/                   # Site data generator (build_site_data.py)
└── site/                      # Live interactive explainer deployed to instinct.lucent.tools
```

---

## Reproducing

Raw corpora, audio files, and model weights are excluded from Git (`.gitignore`). To pull datasets and run experiments:

```bash
# 1. Verify all scripts compile
make verify

# 2. Download public evaluation corpora into corpora/
make fetch-emotions
make fetch-humor
make fetch-music
make fetch-vision

# 3. Run headline experiments (requires PyTorch + Transformers + CUDA GPU for 7B–8B base models)
PYTHONPATH=. python3 experiments/emotions/02_platos_key_and_controls.py
PYTHONPATH=. python3 experiments/emotions/04_five_operators.py
PYTHONPATH=. python3 experiments/emotions/05_bittorrent_dual_use.py
PYTHONPATH=. python3 experiments/humor/06_causal_steering.py
PYTHONPATH=. python3 experiments/music/04_two_walls_and_musicgen_steering.py
PYTHONPATH=. python3 experiments/vision/02_ava_real_photos.py

# 4. Preview the interactive explainer locally
make serve-site
```
