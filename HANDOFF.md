# Instinct-Map Workspace Handoff

Use this document to resume seamlessly in a fresh session rooted directly at `/home/lucent/instinct-map` (once the empty legacy folder `/home/lucent/melody-hash` is removed via `rmdir ~/melody-hash`).

- **Full prior conversation transcript & artifacts:** [prior-session](conversation://d68708fc-d72e-4ee5-9c3b-3b493bd5d923)
- **Cross-disciplinary lit review artifact:** `/home/lucent/.gemini/antigravity-cli/brain/d68708fc-d72e-4ee5-9c3b-3b493bd5d923/cross_disciplinary_lit_review.md`
- **GitHub repo & live site:** `Lucent/instinct-map` (`master`) → `https://instinct.lucent.tools/` (deploys `/site`). Local preview server runs on `http://localhost:8765/`.
- **STEAM GPU box:** `ssh.exe -n -T -o BatchMode=yes steam.bluff '<cmd>' < /dev/null` (note `< /dev/null` prevents Windows `ssh.exe` hang; RTX 4090 `24 GB` VRAM, Python env `/home/lucent/melody-hash/.venv/bin/python`, `PATH=$PATH:/usr/lib/wsl/lib` for `nvidia-smi`).

## Current State (Ready to Review & Push)
- **Old repos cleaned up:** `/home/lucent/humor-hash` deleted; `/home/lucent/melody-hash` emptied (`3.8 GB` freed; only empty folder remains for old shell CWD).
- **Uncommitted local edits in `/home/lucent/instinct-map` (verified locally, held for user approval before committing/pushing):**
  - `site/index.html` — Full plain-English rebuild (zero academic-psych jargon, zero em-dashes in main prose, 10 pure responsive vector `<svg>` charts including 4 new interactive SVG plates for Five Simple Moves, Shared Wires vs. False Friends, Bounded-Agency Thermostat + Data's Emotion Chip, and `410M→32B` Scaling, plus Exps 17–21 highlights and 45-claim ledger).
  - `scripts/build_site_data.py` & `site/site_data.json` — Exported real `coins`, `thermo`, and `scale` JSON datasets directly from `experiments/results/*.json`.
  - `CLAIMS.md` — Audited ledger updated through `E19` (Exps 17–21).
  - Five new completed & logged experiments (`experiments/emotions/17..21_*.py` + `experiments/results/*.json` & `*.txt`):
    - **Exp 17 (`17_hebbian_biological_wiring.py`)** — Local 3-factor Hebbian wiring (`448` signs = 56 B, zero contrast prompts) beats `10×` random (`0.666–0.707`, `+4.7σ..+7.0σ`), converges across families (`r=+0.75..+0.84`), and local Oja `K=24` hits `0.75–0.77` ED / `0.80–0.93` OS.
    - **Exp 18 (`18_cross_modal_one_map.py`)** — Frozen text-only LLMs ↔ vision-only `DINOv2` hit `0.958 / 0.929` on 20 unseen objects (`95%` Top-3) via 80-object neutral key; Text ↔ `HuBERT` hits `0.68–0.71` unseen sounds (`Text→NHS2 Song 0.890`); object-identity key transfers null AVA beauty (`r=+0.005`), revealing clean key-subspace boundary.
    - **Exp 19 (`19_nonfolk_causal_and_crosslingual.py`)** — 5×5 causal 1-D erasure of the 5 unlabeled non-folk drives hits `−33.3σ vs −2.0σ` (Mistral, 5/5) and `−40.1σ vs −1.35σ` (OLMo-2, 5/5); zero-shot `EN→ES/ZH/AR` hits `1.000` (Mistral) and `0.988–1.000` (Qwen3); pre-2023 `Pythia-12B` hits `0.933`.
    - **Exp 20 (`20_multisentence_behavioral_steering.py`)** — Nudging ONE 1-D zero-emotion direction during free 45-token story generation selectively steers entire multi-sentence plots (blind unsteered `OLMo-2` judge `4×4` diagonal `+1.80 [+6.5σ]` vs off `+0.22` in Mistral, `+1.54` vs `−0.30` in Qwen3; 8/8 diagonal peaks).
    - **Exp 21 (`21_real_world_stress_tests.py`)** — Fluency-controlled 400-pair `r/WritingPrompts` (`Mistral-24B`, independent 8-pair epiphany probe: `r(fluency)=−0.102`, fluency-residualized `0.562 p=0.0071`, fluency-matched `0.576`, anti-fluency `0.557`) + zero-music-label speech-encoder scale on all 1,007 untouched `NHS2` songs (`HuBERT-Base 0.762 → HuBERT-Large 0.845 → HuBERT-AudioSet 0.966`, 92.9% det @ 90% spec, lullaby 83.2%).

## Writing & Engineering Conventions
- **Style:** Plain, concrete Substack voice (Lucent's essays); follow Clark, Martin & Mahowald (2026) (`2610.29162v1.pdf`); zero convoluted academic-psychology jargon; zero mid-clause em-dashes in main prose.
- **Visuals:** 100% responsive vector `<svg viewBox="...">` (zero `<canvas>`, zero raster `.png` charts), mild-deutan high-ΔE emerald-teal vs. crimson palette.
- **Git:** Batch edits and commit/push only when a real milestone is done or requested — never commit per sentence tweak. Never touch/push `/home/lucent/bluff.estate`.
