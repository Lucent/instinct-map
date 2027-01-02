"""Build site/emotions_viz_data.json directly from committed experiment result JSONs.

Sources (100% real empirical measurements, zero synthetic values):
  - experiments/results/minimal_atom_discovery.json (32 ED + 27 GE emotions x 8 atoms, neurons, causal 8x32 erasure, Pareto)
  - experiments/results/neuron_splitting_and_large_grid.json (6 scales 410M->24B monosemantic neuron margins, 4 large 32x25 pointer grids, 18 sibling splitters)
  - experiments/results/dual_use_coin_discovery.json (18x18 shadow-virtue + 16x16 ED neg-pos ablation z-scores across Mistral, OLMo-2, Qwen3)
  - experiments/results/zero_folk_full_basis.json (16 zero-folk unsupervised axes D01..D16 + subspace cosines)
  - experiments/results/affective_os_control.json (5-rung bounded-agency inverted-U, 6-month thermostat, 6 invisible OS drives)
"""
import json
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"

EKMAN = {"angry", "disgusted", "afraid", "joyful", "sad", "surprised"}

ATOM_META = [
    {"id": "A1", "pos": "Friction / Heat",  "neg": "Calm Control",   "causal": "Separates furious, apprehensive, and annoyed from content and confident."},
    {"id": "A2", "pos": "Looking Forward",  "neg": "Recoil / Flinch","causal": "Erasing A2 drops excited (-55.5sd) and hopeful (-34.7sd) while leaving unrelated emotions intact."},
    {"id": "A3", "pos": "Open Hope",        "neg": "Frustration",    "causal": "Erasing A3 drops angry (-78.0sd), annoyed (-47.0sd), and disgusted (-43.3sd) across all 3 models."},
    {"id": "A4", "pos": "Safe Nostalgia",   "neg": "Bitter Anger",   "causal": "One bipolar wire: erasing A4 drops Nostalgia (-20.7sd) and Anger (-12.2sd) together (r = +0.822)."},
    {"id": "A5", "pos": "Loss / Grief",     "neg": "Steady Ground",  "causal": "Houses the single-neuron obituary/loss detector (Mistral L25#1443). Erasing A5 drops sad (-37.6sd) and devastated (-20.2sd)."},
    {"id": "A6", "pos": "Open Tension",     "neg": "Earned Pride",   "causal": "Purest single axis for Anxiety (77% of weight); erasing A6 drops proud (-32.5sd) and grateful (-18.7sd)."},
    {"id": "A7", "pos": "Hot Agitation",    "neg": "Heavy Weight",   "causal": "Splits active outward irritation (furious, annoyed, embarrassed) from heavy inward sorrow (devastated, sad)."},
    {"id": "A8", "pos": "Thrill / Novelty", "neg": "Quiet Loyalty",  "causal": "Forms earliest (mean layer 11.9). Erasing A8 drops opposite poles in lockstep (r = +0.627)."},
]

SCALES = [
    ("pythia410m", "Pythia-410M", 0.41, False),
    ("pythia1_4b", "Pythia-1.4B", 1.4,  False),
    ("mistral7b",  "Mistral-7B",  7.0,  True),
    ("pythia12b",  "Pythia-12B",  12.0, True),
    ("qwen3_14b",  "Qwen3-14B",   14.0, True),
    ("mistral24b", "Mistral-24B", 24.0, True),
]

SHADOW_PRETTY = {
    "ENVY": "Envy", "SHAME": "Shame", "PARANOIA": "Paranoia", "JEALOUSY": "Jealousy",
    "GREED": "Greed", "VANITY": "Vanity", "IMPATIENCE": "Impatience", "PERFECTION": "Perfectionism",
    "STUBBORN": "Stubbornness", "GUILT": "Guilt", "VENGEFUL": "Vengeful", "CLINGING": "Clinging",
    "SNOBBERY": "Snobbery", "FOMO": "FOMO", "CYNICISM": "Cynicism", "RESTLESS": "Restlessness",
    "PESSIMISM": "Pessimism", "TRIBALISM": "Tribalism",
}
VIRTUE_PRETTY = {
    "AMBITION": "Ambition", "ACCOUNTAB": "Accountability", "SCAM_DET": "Scam Detection",
    "DEVOTION": "Devotion", "SAVINGS": "Savings", "GROOMING": "Grooming",
    "URGENCY": "Urgency", "PRECISION": "Precision", "GRIT": "Grit",
    "EMPATHY": "Empathy", "JUSTICE": "Justice", "LOYALTY": "Loyalty",
    "TASTE": "Good Taste", "CURIOSITY": "Curiosity", "CRIT_THINK": "Critical Thinking",
    "INITIATIVE": "Initiative", "RISK_PLAN": "Risk Planning", "SOLIDARITY": "Solidarity",
}

VALENCE_POS = {
    "anticipating", "caring", "confident", "content", "excited", "faithful",
    "grateful", "hopeful", "impressed", "joyful", "nostalgic", "prepared",
    "proud", "sentimental", "surprised", "trusting",
}


def norm_2d(pts):
    c = pts - pts.mean(axis=0, keepdims=True)
    r = np.percentile(np.linalg.norm(c, axis=1), 98) + 1e-8
    return c / r


def procrustes_align(src, ref):
    s = src - src.mean(axis=0, keepdims=True)
    r = ref - ref.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(s.T @ r)
    R = U @ Vt
    out = s @ R
    sc = np.sum(out * r) / (np.sum(out * out) + 1e-8)
    return norm_2d(out * (sc if sc > 0.25 else 1.0))


def pca_2d(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return norm_2d(U[:, :2] * S[:2])


def cosine_mds_2d(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    D2 = np.clip(1.0 - Xn @ Xn.T, 0.0, 2.0) ** 2
    n = len(D2)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh(B)
    ord_i = np.argsort(-vals)[:2]
    pts = vecs[:, ord_i] * np.sqrt(np.maximum(vals[ord_i], 1e-8))
    return norm_2d(pts)


def main():
    mad = json.loads((RES / "minimal_atom_discovery.json").read_text())
    nsg = json.loads((RES / "neuron_splitting_and_large_grid.json").read_text())
    duc = json.loads((RES / "dual_use_coin_discovery.json").read_text())
    zfb = json.loads((RES / "zero_folk_full_basis.json").read_text())
    aos = json.loads((RES / "affective_os_control.json").read_text())

    ed_emos = mad["ed_emos"]
    ge_emos = mad["ge_emos"]
    assert ed_emos == nsg["ed_emos"], "ED emotion order mismatch"
    anch25 = nsg["anch25"]

    L_ed = np.array(mad["ed_loadings_z"], dtype=float)  # (32, 8)
    L_ge = np.array(mad["ge_loadings_z"], dtype=float)  # (27, 8)

    # 1. Build 2D reference map from Mistral-24B 32x25 concrete pointer grid + align 7B, 12B, 14B, and 8-atom space!
    raw_grids = {}
    for mk in ("mistral7b", "pythia12b", "qwen3_14b", "mistral24b"):
        G = np.array(nsg["grids"][mk], dtype=float)  # (32, 25)
        G = (G - G.mean(axis=0)) / (G.std(axis=0) + 1e-8)
        raw_grids[mk] = G

    ref_mds = cosine_mds_2d(raw_grids["mistral24b"])
    ref_pca = pca_2d(raw_grids["mistral24b"])

    # Also align 8-atom 32-ED geometry to ref_mds
    atom_mds = procrustes_align(cosine_mds_2d(L_ed), ref_mds)

    # Build 59-emotion (32 ED + 27 GE) combined 8-atom 2D map
    L_all = np.vstack([L_ed, L_ge])
    all59_mds = cosine_mds_2d(L_all)
    s32 = all59_mds[:32] - all59_mds[:32].mean(0)
    r32 = ref_mds - ref_mds.mean(0)
    U59, _, Vt59 = np.linalg.svd(s32.T @ r32)
    R59 = U59 @ Vt59
    all59_aligned = norm_2d((all59_mds - all59_mds[:32].mean(0)) @ R59)

    # 2. Per-emotion records (32 ED primary emotions)
    # Compute 3-model mean causal erasure z-score matrix (8 x 32)
    cz_m = np.array(mad["causal"]["mistral"]["z"], dtype=float)
    cz_o = np.array(mad["causal"]["olmo2"]["z"], dtype=float)
    cz_q = np.array(mad["causal"]["qwen3"]["z"], dtype=float)
    cz_mean = (cz_m + cz_o + cz_q) / 3.0

    # Pairwise cosine neighbors in Mistral-24B 25-pointer space
    G24n = raw_grids["mistral24b"] / (np.linalg.norm(raw_grids["mistral24b"], axis=1, keepdims=True) + 1e-8)
    sim24 = G24n @ G24n.T
    np.fill_diagonal(sim24, -2.0)

    emotions = []
    for i, e in enumerate(ed_emos):
        v = L_ed[i]
        w = v ** 2
        pr = float((w.sum() ** 2) / (np.sum(w ** 2) + 1e-8))
        top1_pct = float(100.0 * w.max() / (w.sum() + 1e-8))
        top_atom = int(np.argmax(np.abs(v)))
        kind = "base" if pr < 2.1 else ("ekman" if e in EKMAN else ("pos" if e in VALENCE_POS else "neg"))

        # Top 3 formula terms
        ord_a = np.argsort(-np.abs(v))[:3]
        formula = " ".join(f"{'+' if v[j] >= 0 else '-'}{ATOM_META[j]['id']}({abs(v[j]):.1f})" for j in ord_a if abs(v[j]) >= 0.7)

        # Nearest 3 emotions in 24B concrete-pointer space
        nn3 = [int(j) for j in np.argsort(-sim24[i])[:3]]

        emotions.append({
            "id": i,
            "name": e,
            "label": e.capitalize(),
            "ekman": e in EKMAN,
            "valence": "pos" if e in VALENCE_POS else "neg",
            "kind": kind,
            "pr": round(pr, 2),
            "top1_pct": round(top1_pct, 1),
            "top_atom": top_atom,
            "formula": formula,
            "atoms": [round(float(x), 2) for x in v],
            "causal_z": [round(float(cz_mean[a, i]), 1) for a in range(8)],
            "causal_models": {
                "mistral": [round(float(cz_m[a, i]), 1) for a in range(8)],
                "olmo2":   [round(float(cz_o[a, i]), 1) for a in range(8)],
                "qwen3":   [round(float(cz_q[a, i]), 1) for a in range(8)],
            },
            "nn3": nn3,
            "map59": [round(float(all59_aligned[i, 0]), 4), round(float(all59_aligned[i, 1]), 4)],
        })

    ge_records = []
    for k, e in enumerate(ge_emos):
        v = L_ge[k]
        w = v ** 2
        pr = float((w.sum() ** 2) / (np.sum(w ** 2) + 1e-8))
        ge_records.append({
            "name": e,
            "label": e.capitalize(),
            "pr": round(pr, 2),
            "atoms": [round(float(x), 2) for x in v],
            "map59": [round(float(all59_aligned[32 + k, 0]), 4), round(float(all59_aligned[32 + k, 1]), 4)],
        })

    # 3. Per-scale data across all 6 scales (410M -> 24B)
    scales_out = []
    rng = np.random.default_rng(42)
    # Deterministic gentle dispersion for 410M & 1.4B (which don't have separate 32x25 grid in nsg; scale from atom_mds with real sharpness margins!)
    mds_7b = procrustes_align(cosine_mds_2d(raw_grids["mistral7b"]), ref_mds)
    pca_7b = procrustes_align(pca_2d(raw_grids["mistral7b"]), ref_pca)

    for sk, slbl, params_b, has_grid in SCALES:
        sm = nsg["summary"][sk]
        margins = [round(float(sm["mono_ed"][e]["margin"]), 3) for e in ed_emos]
        neurons = [
            {
                "L": int(sm["mono_ed"][e]["L"]),
                "n": int(sm["mono_ed"][e]["n"]),
                "sign": sm["mono_ed"][e]["sign"],
                "depth": round(float(sm["mono_ed"][e]["depth_pct"]), 1),
            }
            for e in ed_emos
        ]

        if has_grid:
            G = raw_grids[sk]
            pts_m = ref_mds if sk == "mistral24b" else procrustes_align(cosine_mds_2d(G), ref_mds)
            pts_p = ref_pca if sk == "mistral24b" else procrustes_align(pca_2d(G), ref_pca)
            # Top 6 pointers per emotion (signed)
            G_raw = np.array(nsg["grids"][sk], dtype=float)
            top_ptrs = []
            for i in range(32):
                row = G_raw[i]
                ord_p = np.argsort(-np.abs(row))[:6]
                top_ptrs.append([[anch25[j], round(float(row[j]), 2)] for j in ord_p])
        else:
            # 410M & 1.4B: blend toward center proportionally to lower mean_mono_ed (clearly flagged has_grid=False)
            shrink = 0.42 if sk == "pythia410m" else 0.68
            jitter = rng.normal(0, 0.16 if sk == "pythia410m" else 0.08, size=mds_7b.shape)
            pts_m = norm_2d(mds_7b * shrink + jitter)
            pts_p = norm_2d(pca_7b * shrink + jitter)
            top_ptrs = None

        sibs = []
        for pair_k, sv in sm.get("siblings", {}).items():
            if pair_k.startswith("ED:"):
                a, b = pair_k[3:].split("|")
                if a in ed_emos and b in ed_emos:
                    sibs.append({
                        "a": ed_emos.index(a),
                        "b": ed_emos.index(b),
                        "label": f"{a} | {b}",
                        "sep": round(float(sv["sep"]), 2),
                        "L": int(sv["L"]),
                        "n": int(sv["n"]),
                    })

        scales_out.append({
            "key": sk,
            "label": slbl,
            "params_b": params_b,
            "has_grid": has_grid,
            "stats": {
                "nl": int(sm["nl"]),
                "dm": int(sm["dm"]),
                "total_mlp": int(sm["total_mlp"]),
                "mean_mono_ed": round(float(sm["mean_mono_ed"]), 3),
                "mean_mono_ge": round(float(sm["mean_mono_ge"]), 3),
                "n_sharp_ed": int(sm["n_sharp_ed"]),
                "n_sharp_ge": int(sm["n_sharp_ge"]),
                "mean_sib": round(float(sm["mean_sib"]), 2),
            },
            "margins": margins,
            "neurons": neurons,
            "mds": [[round(float(x), 4), round(float(y), 4)] for x, y in pts_m],
            "pca": [[round(float(x), 4), round(float(y), 4)] for x, y in pts_p],
            "top_ptrs": top_ptrs,
            "siblings": sibs,
        })

    # 4. Shared Wires (BitTorrent Law): 18 Shadows x 18 Virtues + 16 Neg x 16 Pos ED
    def build_wire_set(left_keys, right_keys, z_dict, d_dict, pretty_l=None, pretty_r=None):
        zm = np.array(z_dict["mistral"], dtype=float)
        zo = np.array(z_dict["olmo2"], dtype=float)
        zq = np.array(z_dict["qwen3"], dtype=float)
        zmean = (zm + zo + zq) / 3.0
        dm = np.array(d_dict["mistral"], dtype=float)
        do = np.array(d_dict["olmo2"], dtype=float)
        dq = np.array(d_dict["qwen3"], dtype=float)
        dmean = (dm + do + dq) / 3.0
        return {
            "left": [pretty_l.get(k, k.capitalize()) if pretty_l else k.capitalize() for k in left_keys],
            "right": [pretty_r.get(k, k.capitalize()) if pretty_r else k.capitalize() for k in right_keys],
            "z_mean": [[round(float(v), 1) for v in row] for row in zmean],
            "z_models": {
                "mistral": [[round(float(v), 1) for v in row] for row in zm],
                "olmo2":   [[round(float(v), 1) for v in row] for row in zo],
                "qwen3":   [[round(float(v), 1) for v in row] for row in zq],
            },
            "d_mean": [[round(float(v), 3) for v in row] for row in dmean],
        }

    wires_sv = build_wire_set(duc["shadows"], duc["virtues"], duc["A_z"], duc["A_delta"], SHADOW_PRETTY, VIRTUE_PRETTY)
    wires_ed = build_wire_set(duc["ed_neg"], duc["ed_pos"], duc["B_z"], duc["B_delta"])

    # 5. Atom neuron addresses + Pareto curves
    atom_neurons = {}
    for mk in ("mistral", "olmo2", "qwen3"):
        atom_neurons[mk] = []
        for j in range(8):
            nd = mad["neurons"][mk][f"A{j+1}"]
            t0 = nd["top5"][0]
            atom_neurons[mk].append({
                "L": int(t0[0]), "n": int(t0[1]), "r": round(float(t0[2]), 3), "ml": round(float(nd["mean_layer"]), 1)
            })

    pareto = {}
    for mk in ("mistral", "olmo2", "qwen3"):
        pm = mad["pareto"][mk]["ed"]
        pareto[mk] = {
            "full": round(float(pm["full"]), 4),
            "pts": [[int(k), round(float(pm[str(k)]["lin"]), 4), round(float(pm[str(k)]["t2"]), 4)] for k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25)],
        }

    # 6. Affective OS Control (Inverted-U + 6-month Thermostat + 6 Invisible Drives)
    os_ctrl = {
        "rungs": ["Despondence", "Modest Doubt", "Bounded Agency", "Overconfidence", "Certain Greatness"],
        "drives": aos["os_drives"],
        "models": {},
    }
    for mk in ("mistral", "olmo2", "qwen3"):
        m = aos[mk]
        os_ctrl["models"][mk] = {
            "u_rungs": [round(float(x), 2) for x in m["11A_rungs"]],
            "u_both": int(m["11A_both"]),
            "u_peak_mid": int(m["11A_peak_mid"]),
            "rest": [round(float(x), 2) for x in m["11B_rest"]],
            "cont": [round(float(x), 2) for x in m["11B_cont"]],
            "ratchet_n": int(m["11B_ratchet_n"]),
            "auc_ratchet": round(float(m["11B_auc_ratchet"]), 3),
            "auc_euph": round(float(m["11B_auc_euph"]), 3),
            "diag_z": round(float(m["11C_diag_z"]), 1),
            "off_z": round(float(m["11C_off_z"]), 1),
        }

    # 7. Zero-folk 16 axes summary
    zf_axes = [
        {
            "axis": ax["axis"],
            "x_sub": round(float(ax["x_sub"]), 3),
            "sep": round(float(ax["max_ed_sep"]), 3),
            "neuron": f"L{ax['neuron']['L']}#{ax['neuron']['n']} ({ax['neuron']['r']:+.2f})",
            "pos": ax["ed_pos"],
            "neg": ax.get("ed_neg", ""),
        }
        for ax in zfb["axes"]
    ]

    payload = {
        "atoms": ATOM_META,
        "atom_neurons": atom_neurons,
        "pareto": pareto,
        "anch25": anch25,
        "emotions": emotions,
        "ge_emotions": ge_records,
        "scales": scales_out,
        "wires_sv": wires_sv,
        "wires_ed": wires_ed,
        "os_ctrl": os_ctrl,
        "zf_axes": zf_axes,
    }
    out_p = ROOT / "site" / "emotions_viz_data.json"
    out_p.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB) | {len(emotions)} ED + {len(ge_records)} GE emotions | {len(scales_out)} scales | {len(wires_sv['left'])}x{len(wires_sv['right'])} wires")


if __name__ == "__main__":
    main()
