"""Generate or update site/site_data.json directly from committed result JSONs
(and corpora/*.npz when present) so no chart numbers in site/index.html are hand-transcribed.
"""
import json
import os
import numpy as np


def build_base_from_npz():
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

    means = {}
    for e in ["terrified", "afraid", "anxious", "apprehensive", "nostalgic", "sentimental", "content",
              "embarrassed", "ashamed", "guilty", "angry", "disgusted", "disappointed", "faithful"]:
        cm = Zm[ym == ei[e]].mean(0)
        co = Zo[yo == ei[e]].mean(0)
        means[e] = {a: round(float(0.5 * (cm[ai[a]] + co[ai[a]])), 2) for a in ANCH}

    def z(v): return (v - v.mean()) / (v.std() + 1e-8)
    fear_m = z(Zm[:, ai["THR"]] + Zm[:, ai["UNCERT"]] - Zm[:, ai["GOAL"]] + Zm[:, ai["SUDDEN"]])
    anx_m  = z(Zm[:, ai["OPEN"]] + Zm[:, ai["UNCERT"]] + Zm[:, ai["SELF"]] - Zm[:, ai["PAST"]])
    fear_o = z(Zo[:, ai["THR"]] + Zo[:, ai["UNCERT"]] - Zo[:, ai["GOAL"]] + Zo[:, ai["SUDDEN"]])
    anx_o  = z(Zo[:, ai["OPEN"]] + Zo[:, ai["UNCERT"]] + Zo[:, ai["SELF"]] - Zo[:, ai["PAST"]])
    r_fear_anx = [round(float(np.corrcoef(fear_m, anx_m)[0, 1]), 3),
                  round(float(np.corrcoef(fear_o, anx_o)[0, 1]), 3)]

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

    models_slim = {}
    for mk, mv in lmap["models"].items():
        sm = {"label": mv["label"], "nl": mv["n_layers"], "w": mv["mlp_width"], "a": {}}
        for ak, av in mv["anchors"].items():
            sm["a"][ak] = {"h": av["hist"], "m": av["mean_layer"], "t": av["top8"][:5], "n": av["all64"]}
        models_slim[mk] = sm

    return {
        "anchors": ANCH,
        "means": means,
        "r_fear_anx": r_fear_anx,
        "nostalgia_ablation": {"mistral": eval_nost(Zm, mask_m), "olmo2": eval_nost(Zo, mask_o)},
        "models": models_slim,
    }


def build_atoms8_and_zerofolk():
    ma = json.load(open("experiments/results/minimal_atom_discovery.json"))
    zf = json.load(open("experiments/results/zero_folk_full_basis.json"))

    emos = ma["ed_emos"]
    L = np.array(ma["ed_loadings_z"], dtype=float)  # (32, 8)
    emo_rows = []
    for i, e in enumerate(emos):
        w = L[i] ** 2
        pr = float((w.sum() ** 2) / (np.sum(w ** 2) + 1e-8))
        emo_rows.append({
            "e": e,
            "pr": round(pr, 2),
            "v": [round(float(x), 2) for x in L[i]],
        })

    neurons_slim = {}
    for mk in ("mistral", "olmo2", "qwen3"):
        neurons_slim[mk] = {}
        for j in range(8):
            k = f"A{j+1}"
            nd = ma["neurons"][mk][k]
            t0 = nd["top5"][0]
            neurons_slim[mk][k] = {
                "L": int(t0[0]),
                "n": int(t0[1]),
                "r": round(float(t0[2]), 3),
                "ml": round(float(nd["mean_layer"]), 1),
            }

    pareto_atoms = {}
    for mk in ("mistral", "olmo2", "qwen3"):
        pm = ma["pareto"][mk]["ed"]
        pareto_atoms[mk] = {
            "full": round(float(pm["full"]), 4),
            "pts": [[int(k), round(float(pm[str(k)]["lin"]), 4), round(float(pm[str(k)]["t2"]), 4)]
                    for k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25)],
        }

    pareto_zf = {}
    for mk, zmk in (("mistral", "mistral7b"), ("olmo2", "olmo2_7b"), ("qwen3", "qwen3_8b"), ("mistral24b", "mistral24b")):
        if zmk not in zf["pareto"]:
            continue
        zp = zf["pareto"][zmk]
        pareto_zf[mk] = {
            "full": round(float(zp["ed_full"]), 4),
            "os_folk8": round(float(zp["os_folk8"]), 1),
            "pts": [[int(k), round(float(zp["ks"][str(k)]["ed"]), 4), round(float(zp["ks"][str(k)]["os_auc"]), 4), round(float(zp["ks"][str(k)]["os_var"]), 1)]
                    for k in (4, 8, 12, 16, 20, 24)],
        }

    return {
        "emos": emo_rows,
        "neurons": neurons_slim,
        "pareto": pareto_atoms,
        "zerofolk_pareto": pareto_zf,
    }


if os.path.exists("corpora/anchors25_mistral7b_v01.npz"):
    out = build_base_from_npz()
else:
    out = json.load(open("site/site_data.json"))

out["atoms8"] = build_atoms8_and_zerofolk()

with open("site/site_data.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))

print("Updated site/site_data.json! Keys:", list(out.keys()), "| atoms8 emos:", len(out["atoms8"]["emos"]))
