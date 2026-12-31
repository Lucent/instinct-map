"""Generate site/site_data.json directly from committed NPZ matrices and anchor_layer_map.json
so no chart numbers in site/index.html are ever hand-transcribed.
"""
import json
import numpy as np

m = np.load("corpora/anchors25_mistral7b_v01.npz", allow_pickle=True)
o = np.load("corpora/anchors25_olmo2_base.npz", allow_pickle=True)
lmap = json.load(open("experiments/results/anchor_layer_map.json"))

ANCH = [str(x) for x in m["ANCH"]]
ED_EMOS = [str(x) for x in m["ED_EMOS"]]
ai = {a: i for i, a in enumerate(ANCH)}
ei = {e: i for i, e in enumerate(ED_EMOS)}

Zm = (m["F_ed"] - m["F_ed"].mean(0)) / (m["F_ed"].std(0) + 1e-8)
Zo = (o["F_ed"] - o["F_ed"].mean(0)) / (o["F_ed"].std(0) + 1e-8)
ym, yo = m["y_ed"], o["y_ed"]

# Compute exact consensus class means (averaged across Mistral and OLMo-2)
means = {}
for e in ["terrified", "afraid", "anxious", "apprehensive", "nostalgic", "sentimental", "content",
          "embarrassed", "ashamed", "guilty", "angry", "disgusted", "disappointed", "faithful"]:
    cm = Zm[ym == ei[e]].mean(0)
    co = Zo[yo == ei[e]].mean(0)
    means[e] = {a: round(float(0.5 * (cm[ai[a]] + co[ai[a]])), 2) for a in ANCH}

# Exact pairwise correlations for Fear vs Anxiety (Entry 2 definitions)
def z(v): return (v - v.mean()) / (v.std() + 1e-8)
fear_m = z(Zm[:, ai["THR"]] + Zm[:, ai["UNCERT"]] - Zm[:, ai["GOAL"]] + Zm[:, ai["SUDDEN"]])
anx_m  = z(Zm[:, ai["OPEN"]] + Zm[:, ai["UNCERT"]] + Zm[:, ai["SELF"]] - Zm[:, ai["PAST"]])
fear_o = z(Zo[:, ai["THR"]] + Zo[:, ai["UNCERT"]] - Zo[:, ai["GOAL"]] + Zo[:, ai["SUDDEN"]])
anx_o  = z(Zo[:, ai["OPEN"]] + Zo[:, ai["UNCERT"]] + Zo[:, ai["SELF"]] - Zo[:, ai["PAST"]])
r_fear_anx = [round(float(np.corrcoef(fear_m, anx_m)[0, 1]), 3),
              round(float(np.corrcoef(fear_o, anx_o)[0, 1]), 3)]

# Exact Nostalgia ablation AUCs on real ED (100 nostalgic vs 3100 other)
def auc_pos(scores, mask):
    a, b = scores[mask], scores[~mask]
    return round(float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :]))), 3)

mask_m, mask_o = (ym == ei["nostalgic"]), (yo == ei["nostalgic"])
def eval_nost(Z, mask):
    s_sw = Z[:, ai["SMALL_WORLD"]]
    s_past = Z[:, ai["PAST"]]
    s_nopast = Z[:, ai["SMALL_WORLD"]] + Z[:, ai["KIN"]] - Z[:, ai["RIVAL"]] - Z[:, ai["THR"]] - Z[:, ai["CONTAM"]]
    s_nopast_nosw = Z[:, ai["KIN"]] - Z[:, ai["RIVAL"]] - Z[:, ai["THR"]] - Z[:, ai["CONTAM"]]
    s_full = Z[:, ai["PAST"]] + Z[:, ai["SMALL_WORLD"]] + Z[:, ai["KIN"]] - Z[:, ai["RIVAL"]] - Z[:, ai["THR"]]
    s_full_nosw = Z[:, ai["PAST"]] + Z[:, ai["KIN"]] - Z[:, ai["RIVAL"]] - Z[:, ai["THR"]]
    return {
        "small_world_only": auc_pos(s_sw, mask),
        "no_past_with_sw": auc_pos(s_nopast, mask),
        "no_past_no_sw": auc_pos(s_nopast_nosw, mask),
        "full_with_sw": auc_pos(s_full, mask),
        "full_no_sw": auc_pos(s_full_nosw, mask),
        "past_only": auc_pos(s_past, mask),
    }

nost_ablation = {"mistral": eval_nost(Zm, mask_m), "olmo2": eval_nost(Zo, mask_o)}

# Compact Layer-0 World Map (all 25 anchors x 3 models: exact measured layer hist, mean layer, top5, all64)
models_slim = {}
for mk, mv in lmap["models"].items():
    sm = {"label": mv["label"], "nl": mv["n_layers"], "w": mv["mlp_width"], "a": {}}
    for ak, av in mv["anchors"].items():
        sm["a"][ak] = {
            "h": av["hist"],
            "m": av["mean_layer"],
            "t": av["top8"][:5],
            "n": av["all64"],
        }
    models_slim[mk] = sm

out = {
    "anchors": ANCH,
    "means": means,
    "r_fear_anx": r_fear_anx,
    "nostalgia_ablation": nost_ablation,
    "models": models_slim,
}

with open("site/site_data.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))

print("Wrote site/site_data.json! r_fear_anx =", r_fear_anx)
print("Nostalgia ablation:", json.dumps(nost_ablation))
print("Terrified OPEN:", means["terrified"]["OPEN"], "| Anxious THR:", means["anxious"]["THR"],
      "| Embarrassed HARM_OTHER:", means["embarrassed"]["HARM_OTHER"], "| Guilty SUDDEN:", means["guilty"]["SUDDEN"])
