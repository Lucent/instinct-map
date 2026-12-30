"""Instinct-Map Entry 4: Reverse-Engineering All Emotions from Known Base Fixed Points + Contradiction Dossier!
Zero forced fits! Runs our already-extracted real human stories (`EmpatheticDialogues` 32 emotions + `GoEmotions` 28 emotions)
through:
  (4A) Cross-family convergence audit (`Mistral-7B-v0.1` vs `OLMo-2-7B`) — proving which surprising patterns are
       real converged map geometry vs one-model noise.
  (4B) Reverse-engineering EVERY emotion strictly as sparse unions / intersections / differences of known
       base-emotion fixed points (`FEAR, ANGER, DISGUST, SADNESS, JOY, SHAME, WARMTH, SURPRISE, HUMOR, ANXIETY`).
  (4C) Reverse-engineering EVERY emotion's exact consensus 21-anchor fingerprint (Mistral & OLMo-2 agreement)
       across BOTH EmpatheticDialogues (32) and GoEmotions (28), testing linear vs nonlinear min()/max() gates.
  (4D) Contradiction Dossier: surfacing the sharpest contradictions between textbook/pop-psychology views of
       emotions and what BOTH unrelated base brains actually see in real human stories — printing exact
       anchor z-scores AND representative real human stories driving each contradiction!
"""
import json, collections
import numpy as np

zsc = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-8)
auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
cor = lambda a, b: float(np.corrcoef(a, b)[0, 1])

# Load saved 21-anchor activations for Mistral-7B-v0.1, OLMo-2-7B, and naive!
DM = np.load("results/anchors21_mistral7b_v01.npz", allow_pickle=True)
DO = np.load("results/anchors21_olmo2_base.npz", allow_pickle=True)
DN = np.load("results/anchors21_naive.npz", allow_pickle=True)

ANCH = list(DM["ANCH"])
ED_EMOS = list(DM["ED_EMOS"])
GE_EMOS = list(DM["GE_EMOS"])
y_ed = DM["y_ed"]; y_ge = DM["y_ge"]
ix = {k: i for i, k in enumerate(ANCH)}

# Reconstruct exact ED_items texts (same deterministic seed=0 as Entry 1/2!) for inspecting real stories
ED_all = json.load(open("corpora/empathetic_dialogues.json"))
rng = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all: ed_by_e[r["emotion"]].append(r)
ED_items = []
for e in ED_EMOS:
    pool = ed_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng.shuffle(te_p); rng.shuffle(tr_p)
    ED_items.extend((te_p + tr_p)[:100])
assert all(ED_EMOS.index(r["emotion"]) == y_ed[i] for i, r in enumerate(ED_items)), "Order mismatch!"

# Compute 32x21 and 28x21 empirical centroid matrices for Mistral & OLMo-2
M_ed = np.array([DM["F_ed"][y_ed == i].mean(0) for i in range(len(ED_EMOS))])
O_ed = np.array([DO["F_ed"][y_ed == i].mean(0) for i in range(len(ED_EMOS))])
M_ge = np.array([DM["F_ge"][y_ge == i].mean(0) for i in range(len(GE_EMOS))])
O_ge = np.array([DO["F_ge"][y_ge == i].mean(0) for i in range(len(GE_EMOS))])

print("======================================================================================================")
print("4A. CROSS-FAMILY CONVERGENCE AUDIT (Mistral-7B-v0.1 vs OLMo-2-7B — Two Unrelated Pretrained Brains!)")
print("======================================================================================================")
print(f"  Global 32x21 EmpatheticDialogues matrix correlation (Mistral vs OLMo-2): r = {cor(M_ed.ravel(), O_ed.ravel()):+.3f}")
print(f"  Global 28x21 GoEmotions          matrix correlation (Mistral vs OLMo-2): r = {cor(M_ge.ravel(), O_ge.ravel()):+.3f}")
anc_rs = [(cor(M_ed[:, j], O_ed[:, j]), ANCH[j]) for j in range(len(ANCH))]
anc_rs.sort(reverse=True)
print("  Per-anchor cross-family r across 32 emotions:")
print("    HIGH: " + " | ".join(f"{k}:{r:+.2f}" for r, k in anc_rs[:11]))
print("    LOW : " + " | ".join(f"{k}:{r:+.2f}" for r, k in anc_rs[11:]))

emo_rs = [(cor(M_ed[i], O_ed[i]), ED_EMOS[i]) for i in range(len(ED_EMOS))]
emo_rs.sort(reverse=True)
print("  Per-emotion cross-family profile r (across 21 anchors):")
print("    TOP : " + " | ".join(f"{e}:{r:+.2f}" for r, e in emo_rs[:10]))
print("    BOT : " + " | ".join(f"{e}:{r:+.2f}" for r, e in emo_rs[-8:]))

# ==============================================================================
# 4B. REVERSE-ENGINEERING ALL 32 ED EMOTIONS FROM KNOWN BASE EMOTIONS!
# ==============================================================================
# Define 10 clean, zero-emotion-label "Base Emotion Fixed Points" (from our conserved anchors!)
BASE_DEFS = {
    "FEAR":     [(+1,"THR"), (+1,"UNCERT"), (-1,"GOAL"), (+1,"SUDDEN")],
    "ANGER":    [(+1,"AGENT"), (-1,"FAIR"), (-1,"GOAL"), (+1,"THR")],
    "DISGUST":  [(+1,"CONTAM"), (-1,"FAIR")],
    "SADNESS":  [(-1,"GOAL"), (-1,"OPEN"), (+1,"PAST")],
    "JOY":      [(+1,"GOAL"), (-1,"THR"), (-1,"CONTAM"), (+1,"FAIR")],
    "SHAME":    [(+1,"DEF"), (+1,"OBS"), (+1,"SELF")],
    "WARMTH":   [(+1,"KIN"), (+1,"CARE"), (+1,"TRUST")],
    "SURPRISE": [(+1,"SUDDEN"), (+1,"BRK")],
    "HUMOR":    [(+1,"COH"), (+1,"BRK"), (+1,"DEF"), (-1,"THR")],
    "ANXIETY":  [(+1,"OPEN"), (+1,"UNCERT"), (+1,"SELF"), (-1,"PAST")],
    "PRIDE":    [(+1,"EFFORT"), (+1,"GOAL"), (-1,"DEF")],
    "ENVY":     [(+1,"RIVAL"), (-1,"FAIR"), (-1,"CARE")],
}
B_NAMES = list(BASE_DEFS.keys())

def make_base(F):
    B = np.zeros((len(F), len(B_NAMES)), np.float32)
    for j, nm in enumerate(B_NAMES):
        B[:, j] = zsc(sum(s * F[:, ix[k]] for s, k in BASE_DEFS[nm]))
    return B

BM_ed, BO_ed, BN_ed = make_base(DM["F_ed"]), make_base(DO["F_ed"]), make_base(DN["F_ed"])
BM_ge, BO_ge, BN_ge = make_base(DM["F_ge"]), make_base(DO["F_ge"]), make_base(DN["F_ge"])

print("\n======================================================================================================")
print("4B. REVERSE-ENGINEERING ALL 32 ED EMOTIONS BY WATCHING 12 KNOWN BASE EMOTIONS FIRE ON REAL STORIES!")
print("    (Showing consensus Mistral & OLMo-2 mean base-emotion z-scores + best 2-base AND/UNION/DIFF!)")
print("======================================================================================================")
hdr = f"  {'Emotion':13s}|" + "".join(f"{b[:5]:>6s}" for b in B_NAMES) + " | Best 2-Base Gate (M/O AUC)"
print(hdr); print("  " + "-" * (len(hdr) - 2))

for i, e in enumerate(ED_EMOS):
    m_v = BM_ed[y_ed == i].mean(0)
    o_v = BO_ed[y_ed == i].mean(0)
    avg = 0.5 * (m_v + o_v)
    # Search all 2-base combinations: A+B, A-B, min(A,B) [AND], min(A,-B) [AND-NOT], max(A,B) [OR]
    best_auc = 0.0; best_desc = ""; best_pair = (0, 0)
    pos_m = (y_ed == i); neg_m = ~pos_m
    for a in range(len(B_NAMES)):
        for b in range(a + 1, len(B_NAMES)):
            for op, fn in [
                ("+",     lambda X, a=a, b=b: X[:, a] + X[:, b]),
                ("-",     lambda X, a=a, b=b: X[:, a] - X[:, b]),
                ("inv-",  lambda X, a=a, b=b: X[:, b] - X[:, a]),
                ("AND",   lambda X, a=a, b=b: np.minimum(X[:, a], X[:, b])),
                ("AND~",  lambda X, a=a, b=b: np.minimum(X[:, a], -X[:, b])),
                ("~AND",  lambda X, a=a, b=b: np.minimum(-X[:, a], X[:, b])),
            ]:
                sm = fn(BM_ed); so = fn(BO_ed)
                am = auc(sm[pos_m], sm[neg_m]); ao = auc(so[pos_m], so[neg_m])
                sc = min(am, ao)  # require BOTH unrelated brains to agree!
                if sc > best_auc:
                    best_auc = sc; best_pair = (am, ao)
                    if op == "+":      best_desc = f"{B_NAMES[a]}+{B_NAMES[b]}"
                    elif op == "-":    best_desc = f"{B_NAMES[a]}-{B_NAMES[b]}"
                    elif op == "inv-": best_desc = f"{B_NAMES[b]}-{B_NAMES[a]}"
                    elif op == "AND":  best_desc = f"{B_NAMES[a]}&{B_NAMES[b]}"
                    elif op == "AND~": best_desc = f"{B_NAMES[a]}&~{B_NAMES[b]}"
                    elif op == "~AND": best_desc = f"{B_NAMES[b]}&~{B_NAMES[a]}"
    row = "".join(f"{avg[j]:+6.2f}" if np.sign(m_v[j]) == np.sign(o_v[j]) else "   ~  " for j in range(len(B_NAMES)))
    print(f"  {e:13s}|{row} | {best_desc:18s} ({best_pair[0]:.2f}/{best_pair[1]:.2f})")

print("\n======================================================================================================")
print("4C. SAME REVERSE-ENGINEERING ON REAL REDDIT COMMENTS (GoEmotions 28 Emotions — Cross-Corpus Check!)")
print("======================================================================================================")
for i, e in enumerate(GE_EMOS):
    m_v = BM_ge[y_ge == i].mean(0); o_v = BO_ge[y_ge == i].mean(0)
    # Top agreed base emotions
    agreed = [(0.5*(m_v[j]+o_v[j]), B_NAMES[j]) for j in range(len(B_NAMES)) if np.sign(m_v[j]) == np.sign(o_v[j]) and min(abs(m_v[j]), abs(o_v[j])) >= 0.15]
    agreed.sort(key=lambda x: abs(x[0]), reverse=True)
    # Top agreed raw anchors
    am_v = M_ge[i]; ao_v = O_ge[i]
    anc_ag = [(0.5*(am_v[j]+ao_v[j]), ANCH[j]) for j in range(len(ANCH)) if np.sign(am_v[j]) == np.sign(ao_v[j]) and min(abs(am_v[j]), abs(ao_v[j])) >= 0.18]
    anc_ag.sort(key=lambda x: abs(x[0]), reverse=True)
    b_str = ", ".join(f"{'+' if v>0 else '-'}{k}({v:+.2f})" for v, k in agreed[:4])
    a_str = ", ".join(f"{'+' if v>0 else '-'}{k}({v:+.2f})" for v, k in anc_ag[:4])
    print(f"  {e:15s} | Base: {b_str:48s} | Anchors: {a_str}")

print("\n======================================================================================================")
print("4D. CONTRADICTION DOSSIER: CONSENSUS 21-ANCHOR SIGNATURES + REAL STORIES FOR EVERY SURPRISING EMOTION!")
print("======================================================================================================")
# For every ED emotion, print top-5 agreed anchors (Mistral & OLMo-2 same sign!) so we see the raw truth
for i, e in enumerate(ED_EMOS):
    ag = [(0.5*(M_ed[i,j]+O_ed[i,j]), M_ed[i,j], O_ed[i,j], ANCH[j])
          for j in range(len(ANCH)) if np.sign(M_ed[i,j]) == np.sign(O_ed[i,j])]
    ag.sort(key=lambda x: abs(x[0]), reverse=True)
    top_s = "  ".join(f"{'+' if v>0 else '-'}{k}({m:+.2f}/{o:+.2f})" for v, m, o, k in ag[:5])
    print(f"  {e:14s} -> {top_s}")

# Inspect the sharpest textbook-vs-map contradictions with actual real human stories!
CONTRADICTIONS = [
    ("SHAME vs GUILT vs EMBARRASSED", ["ashamed", "guilty", "embarrassed"], ["OBS", "DEF", "SELF_CAUSE", "AGENT", "RIVAL", "FAIR", "SUDDEN"]),
    ("FEAR/TERRIFIED vs ANXIOUS/APPREHENSIVE", ["terrified", "afraid", "anxious", "apprehensive"], ["THR", "UNCERT", "OPEN", "CONTAM", "AGENT", "PAST", "SUDDEN", "EFFORT"]),
    ("ANGER/ANNOYED/FURIOUS vs DISGUSTED", ["angry", "annoyed", "furious", "disgusted"], ["CONTAM", "FAIR", "AGENT", "THR", "DEF", "OPEN", "BRK"]),
    ("SAD vs DEVASTATED vs LONELY vs DISAPPOINTED", ["sad", "devastated", "lonely", "disappointed"], ["GOAL", "THR", "OBS", "OPEN", "DEF", "FAIR", "PAST", "KIN", "SELF_CAUSE"]),
    ("SURPRISED vs ANTICIPATING vs HOPEFUL", ["surprised", "anticipating", "hopeful"], ["SUDDEN", "BRK", "EFFORT", "GOAL", "PAST", "UNCERT", "OPEN"]),
    ("JEALOUS vs ENVIOUS/RIVALRY", ["jealous", "furious", "disappointed"], ["RIVAL", "THR", "KIN", "CARE", "AGENT", "SELF", "FAIR", "GOAL"]),
    ("NOSTALGIC vs SENTIMENTAL vs GRATEFUL vs CONTENT", ["nostalgic", "sentimental", "grateful", "content"], ["PAST", "KIN", "GOAL", "THR", "SCALE", "CARE", "OBS", "EFFORT"]),
    ("PROUD vs CONFIDENT vs IMPRESSED vs PREPARED", ["proud", "confident", "impressed", "prepared"], ["EFFORT", "SELF", "SELF_CAUSE", "CARE", "OBS", "GOAL", "UNCERT", "SUDDEN"]),
]

print("\n======================================================================================================")
print("4E. SURGICAL CONTRADICTION TABLES (Mistral / OLMo-2 Side-by-Side) + REAL HUMAN STORIES!")
print("======================================================================================================")
ed_i = {e: i for i, e in enumerate(ED_EMOS)}
for title, emos, ancs in CONTRADICTIONS:
    print(f"\n  --- {title} ---")
    print("    " + f"{'Emotion':14s}|" + "".join(f"{a[:6]:>11s}" for a in ancs))
    for e in emos:
        ei = ed_i[e]
        vals = "".join(f" {M_ed[ei, ix[a]]:+.2f}/{O_ed[ei, ix[a]]:+.2f}" for a in ancs)
        print(f"    {e:14s}|{vals}")

# Print 3 representative real human stories for the 6 most surprising anchor firings!
STORY_PROBES = [
    ("guilty (why high AGENT & low OBS, low SELF_CAUSE?)", "guilty", "AGENT", +1),
    ("ashamed (why high SELF_CAUSE & RIVAL, low OBS?)", "ashamed", "SELF_CAUSE", +1),
    ("terrified (why high CONTAM & low AGENT?)", "terrified", "CONTAM", +1),
    ("surprised (why huge -EFFORT & +GOAL?)", "surprised", "EFFORT", -1),
    ("jealous (why -KIN, -SELF, +RIVAL, zero THR?)", "jealous", "RIVAL", +1),
    ("annoyed (why huge +CONTAM, +OPEN, -FAIR?)", "annoyed", "CONTAM", +1),
    ("nostalgic (why +GOAL & huge -THR instead of sadness?)", "nostalgic", "GOAL", +1),
    ("proud (why negative SELF & SELF_CAUSE?)", "proud", "SELF_CAUSE", -1),
]
print("\n======================================================================================================")
print("4F. ACTUAL REAL HUMAN STORIES BEHIND THE 8 WILDEST CONTRADICTIONS (Consensus Mistral+OLMo-2 Top Firing!)")
print("======================================================================================================")
for label, emo, anc, sgn in STORY_PROBES:
    ei = ed_i[emo]
    idxs = np.where(y_ed == ei)[0]
    sc = sgn * 0.5 * (DM["F_ed"][idxs, ix[anc]] + DO["F_ed"][idxs, ix[anc]])
    top3 = idxs[np.argsort(sc)[-3:][::-1]]
    print(f"\n  * {label}:")
    for k in top3:
        print(f"    [{anc}={0.5*(DM['F_ed'][k,ix[anc]]+DO['F_ed'][k,ix[anc]]):+.2f}] {ED_items[k]['text'][:150]}")
