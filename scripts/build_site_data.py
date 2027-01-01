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


def build_coins_thermostat_scale():
    dc = json.load(open("experiments/results/dual_use_coin_discovery.json"))
    os_d = json.load(open("experiments/results/affective_os_control.json"))
    ns = json.load(open("experiments/results/narrative_scripts_mystery_box.json"))

    sh = dc["shadows"]
    vi = dc["virtues"]
    en = dc["ed_neg"]
    ep = dc["ed_pos"]
    si = {s: i for i, s in enumerate(sh)}
    vj = {v: j for j, v in enumerate(vi)}
    eni = {s: i for i, s in enumerate(en)}
    epj = {v: j for j, v in enumerate(ep)}

    def get_pair(mat, i, j):
        m = float(mat["mistral"][i][j])
        o = float(mat["olmo2"][i][j])
        q = float(mat["qwen3"][i][j])
        return [round(m, 1), round(o, 1), round(q, 1), round((m + o + q) / 3.0, 1)]

    coins_shared = [
        {"lbl": "Restlessness ↔ Initiative", "kind": "coin", "z": get_pair(dc["A_z"], si["RESTLESS"], vj["INITIATIVE"])},
        {"lbl": "Guilt ↔ Accountability", "kind": "coin", "z": get_pair(dc["A_z"], si["GUILT"], vj["ACCOUNTAB"])},
        {"lbl": "Perfectionism ↔ Precision", "kind": "coin", "z": get_pair(dc["A_z"], si["PERFECTION"], vj["PRECISION"])},
        {"lbl": "Stubbornness ↔ Grit", "kind": "coin", "z": get_pair(dc["A_z"], si["STUBBORN"], vj["GRIT"])},
        {"lbl": "FOMO ↔ Curiosity", "kind": "coin", "z": get_pair(dc["A_z"], si["FOMO"], vj["CURIOSITY"])},
        {"lbl": "Cynicism ↔ Critical Thinking", "kind": "coin", "z": get_pair(dc["A_z"], si["CYNICISM"], vj["CRIT_THINK"])},
        {"lbl": "Tribalism ↔ Solidarity", "kind": "coin", "z": get_pair(dc["A_z"], si["TRIBALISM"], vj["SOLIDARITY"])},
        {"lbl": "Impatience ≠ Urgency", "kind": "false", "z": get_pair(dc["A_z"], si["IMPATIENCE"], vj["URGENCY"])},
        {"lbl": "Vengefulness ≠ Justice", "kind": "false", "z": get_pair(dc["A_z"], si["VENGEFUL"], vj["JUSTICE"])},
        {"lbl": "Greed ≠ Prudent Savings", "kind": "false", "z": get_pair(dc["A_z"], si["GREED"], vj["SAVINGS"])},
        {"lbl": "Snobbery ≠ Aesthetic Taste", "kind": "false", "z": get_pair(dc["A_z"], si["SNOBBERY"], vj["TASTE"])},
    ]
    coins_cross = [
        {"lbl": "Guilt → Accountability", "kind": "coin", "z": get_pair(dc["A_z"], si["GUILT"], vj["ACCOUNTAB"])},
        {"lbl": "Jealousy → Critical Thinking", "kind": "coin", "z": get_pair(dc["A_z"], si["JEALOUSY"], vj["CRIT_THINK"])},
        {"lbl": "Jealousy → Justice", "kind": "coin", "z": get_pair(dc["A_z"], si["JEALOUSY"], vj["JUSTICE"])},
        {"lbl": "Restlessness → Solidarity", "kind": "coin", "z": get_pair(dc["A_z"], si["RESTLESS"], vj["SOLIDARITY"])},
        {"lbl": "Impatience → Critical Thinking", "kind": "coin", "z": get_pair(dc["A_z"], si["IMPATIENCE"], vj["CRIT_THINK"])},
        {"lbl": "Restlessness → Curiosity", "kind": "coin", "z": get_pair(dc["A_z"], si["RESTLESS"], vj["CURIOSITY"])},
        {"lbl": "Perfectionism → Accountability", "kind": "coin", "z": get_pair(dc["A_z"], si["PERFECTION"], vj["ACCOUNTAB"])},
        {"lbl": "Shame → Scam Detection", "kind": "coin", "z": get_pair(dc["A_z"], si["SHAME"], vj["SCAM_DET"])},
    ]
    coins_ed = [
        {"lbl": "Guilty ↔ Proud", "kind": "coin", "z": get_pair(dc["B_z"], eni["guilty"], epj["proud"])},
        {"lbl": "Sad ↔ Nostalgic", "kind": "coin", "z": get_pair(dc["B_z"], eni["sad"], epj["nostalgic"])},
        {"lbl": "Embarrassed ↔ Faithful", "kind": "coin", "z": get_pair(dc["B_z"], eni["embarrassed"], epj["faithful"])},
        {"lbl": "Terrified ↔ Proud", "kind": "coin", "z": get_pair(dc["B_z"], eni["terrified"], epj["proud"])},
        {"lbl": "Lonely ↔ Nostalgic", "kind": "coin", "z": get_pair(dc["B_z"], eni["lonely"], epj["nostalgic"])},
        {"lbl": "Guilty ↔ Faithful", "kind": "coin", "z": get_pair(dc["B_z"], eni["guilty"], epj["faithful"])},
        {"lbl": "Apprehensive ↔ Confident", "kind": "coin", "z": get_pair(dc["B_z"], eni["apprehensive"], epj["confident"])},
        {"lbl": "Anxious vs. Prepared (opposite)", "kind": "false", "z": get_pair(dc["B_z"], eni["anxious"], epj["prepared"])},
        {"lbl": "Ashamed vs. Prepared (opposite)", "kind": "false", "z": get_pair(dc["B_z"], eni["ashamed"], epj["prepared"])},
    ]

    thermo = {}
    for mk in ("mistral", "olmo2", "qwen3"):
        d = os_d[mk]
        thermo[mk] = {
            "rungs": [round(float(x), 2) for x in d["11A_rungs"]],
            "both": int(d["11A_both"]),
            "rest": [round(float(x), 2) for x in d["11B_rest"]],
            "euph": [round(float(x), 2) for x in d["11B_cont"]],
            "diag_z": round(float(d["11C_diag_z"]), 1),
            "off_z": round(float(d["11C_off_z"]), 1),
            "chip_z": [round(float(x), 1) for x in d["11D_chip_z"]],
        }

    scale_order = [
        ("pythia410m", "Pythia-410M", 0.41),
        ("pythia1_4b", "Pythia-1.4B", 1.4),
        ("mistral7b", "Mistral-7B", 7.0),
        ("pythia12b", "Pythia-12B", 12.0),
        ("qwen3_14b", "Qwen3-14B", 14.0),
        ("mistral24b", "Mistral-24B", 24.0),
        ("olmo2_32b", "OLMo-2-32B", 32.0),
    ]
    scale_rows = []
    for k, lbl, b in scale_order:
        r = ns[k]
        scale_rows.append({
            "k": k, "lbl": lbl, "b": b,
            "pc": round(float(r["13A_gap_pc"]), 2),
            "ps": round(float(r["13A_gap_ps"]), 2),
            "hn": round(float(r["13B_gap_hn"]), 2),
            "ec": round(float(r["13C_auc_ec"]), 2),
            "ep_d": round(float(r["ep_top16_d"]), 2),
            "ep_n": int(r["ep_cnt15"]),
            "base_d": round(float(r["base_top16_d"]), 2),
        })

    return {
        "coins": {"shared": coins_shared, "cross": coins_cross, "ed": coins_ed},
        "thermo": {"drives": ["Renewal", "Collective Pull", "Grok", "Closure Itch", "Agency Bias", "Reflection"], "models": thermo},
        "scale": scale_rows,
    }


def build_wiring_crosssense_cold():
    h24 = json.load(open("experiments/results/length_matched_hebbian_open.json"))
    c25 = json.load(open("experiments/results/cross_sense_beauty_decomposition.json"))
    i27 = json.load(open("experiments/results/is_ought_and_scale_inversions.json"))
    a28 = json.load(open("experiments/results/cold_camera_adversarial_audit.json"))

    wiring = []
    for mk, lbl in [("mistral", "Mistral-7B"), ("olmo2", "OLMo-2-7B"), ("qwen3", "Qwen3-8B")]:
        m = h24["models"][mk]
        wiring.append({
            "lbl": lbl,
            "a_lb": m["24A"]["lb_d3_gt_neu"],
            "b_lb": m["24B"]["lb_d3_gt_neu"],
            "b_faux": m["24B"]["cl_faux_gt_cmp"],
            "b_ed": m["24B"]["ed_anx_vs_calm_zero_affect"],
            "b_rebound": m["24B"]["lb_d3_gt_d1_paired"],
        })

    cross_steps = [
        {"lbl": "Objects Only (Exp 18)", "m": 0.005, "q": 0.005, "mz": 0.1, "qz": 0.1},
        {"lbl": "Pooled 6 Flaws (Exp 23)", "m": 0.002, "q": -0.004, "mz": 0.0, "qz": -0.1},
        {
            "lbl": "Flickr8k Captions Only",
            "m": c25["models"]["mistral7b"]["K1_Flickr8k_600_Neutral"]["composition_beauty"]["ava_r"],
            "q": c25["models"]["qwen3_8b"]["K1_Flickr8k_600_Neutral"]["composition_beauty"]["ava_r"],
            "mz": c25["models"]["mistral7b"]["K1_Flickr8k_600_Neutral"]["composition_beauty"]["ava_z_vs_50wk"],
            "qz": c25["models"]["qwen3_8b"]["K1_Flickr8k_600_Neutral"]["composition_beauty"]["ava_z_vs_50wk"],
        },
        {
            "lbl": "CIFAR + Split Optics",
            "m": c25["models"]["mistral7b"]["K2_CIFAR80_plus_SplitOptics"]["composition_beauty"]["ava_r"],
            "q": c25["models"]["qwen3_8b"]["K2_CIFAR80_plus_SplitOptics"]["composition_beauty"]["ava_r"],
            "mz": c25["models"]["mistral7b"]["K2_CIFAR80_plus_SplitOptics"]["composition_beauty"]["ava_z_vs_50wk"],
            "qz": c25["models"]["qwen3_8b"]["K2_CIFAR80_plus_SplitOptics"]["composition_beauty"]["ava_z_vs_50wk"],
        },
        {
            "lbl": "Flickr8k + Split Optics",
            "m": c25["models"]["mistral7b"]["K3_Flickr600_plus_SplitOptics"]["composition_beauty"]["ava_r"],
            "q": c25["models"]["qwen3_8b"]["K3_Flickr600_plus_SplitOptics"]["composition_beauty"]["ava_r"],
            "mz": c25["models"]["mistral7b"]["K3_Flickr600_plus_SplitOptics"]["composition_beauty"]["ava_z_vs_50wk"],
            "qz": c25["models"]["qwen3_8b"]["K3_Flickr600_plus_SplitOptics"]["composition_beauty"]["ava_z_vs_50wk"],
        },
    ]

    blob_ladder = []
    for k, lbl, b in [
        ("pythia_410m", "P-410M", 0.41),
        ("pythia_1.4b", "P-1.4B", 1.4),
        ("mistral_7b", "M-7B", 7.0),
        ("pythia_12b", "P-12B", 12.0),
        ("qwen3_14b", "Q-14B", 14.0),
        ("mistral_24b", "M-24B", 24.0),
    ]:
        r = a28["scale_blob_cold"][k]
        blob_ladder.append({"lbl": lbl, "b": b, "hyb": r["beh_coh_gt_hybrid"], "dd": r["beh_coh_gt_deepdream"]})

    rlhf = {
        "base": i27["27A_is_drift_ought"]["qwen3_8b_base"],
        "inst": i27["27A_is_drift_ought"]["qwen3_8b_instruct"],
        "mistral": i27["27A_is_drift_ought"]["mistral7b_base"],
        "olmo2": i27["27A_is_drift_ought"]["olmo2_7b_base"],
    }
    return {
        "breakthroughs": {
            "wiring": wiring,
            "wiring_r": h24["cross_family_r"]["24B"],
            "cross_steps": cross_steps,
            "blob_ladder": blob_ladder,
            "rlhf": rlhf,
        }
    }


if os.path.exists("corpora/anchors25_mistral7b_v01.npz"):
    out = build_base_from_npz()
else:
    out = json.load(open("site/site_data.json"))

out["atoms8"] = build_atoms8_and_zerofolk()
out.update(build_coins_thermostat_scale())
out.update(build_wiring_crosssense_cold())

with open("site/site_data.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))

print("Updated site/site_data.json! Keys:", list(out.keys()), "| atoms8 emos:", len(out["atoms8"]["emos"]))
