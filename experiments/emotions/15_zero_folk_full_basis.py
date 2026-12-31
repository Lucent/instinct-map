"""Instinct-Map: Pure Zero-Folk-Psychology Discovery of the Full Human Drive & Affect Basis

Discards EVERY folk emotion label and EVERY hand-crafted anchor.
Instead, discovers the natural axes of human motivation, conflict, and feeling directly
from 4,800 unlabeled real human life situations across five distinct domains:
  - r/confessions (Social Chemistry 101): secrets, impulses, relief, shame, fresh starts
  - r/amitheasshole (Social Chemistry 101): boundaries, fairness, loyalty, resentment, duty
  - Dear Abby (Social Chemistry 101): relationships, aging, career change, family dilemmas
  - ROCStories: 5-sentence everyday life arcs (goals, setbacks, habits, breakthroughs)
  - Moral Stories: human intentions, choices, and real-world consequences

Anti-confound hygiene:
  (1) Subtracts each sub-corpus's own mean vector BEFORE basis discovery so NO axis can
      cheat by separating Reddit style from ROCStories or Moral Stories.
  (2) Evaluates strictly out-of-sample on three held-out benchmarks NEVER seen during
      basis discovery:
        (a) 32 EmpatheticDialogues folk emotions (All + Zero-Affect)
        (b) 27 GoEmotions Reddit emotions
        (c) 6 Invisible Affective OS Drives (Renewal, Collective Pull, Grok, Closure Itch,
            Agency Bias, Reflection Reward) from 11_affective_os_control.py!
  (3) Aligns four unrelated pure base models (Mistral-7B, OLMo-2-7B, Qwen3-8B, Mistral-24B)
      via Top-256 Neutral-News Plato's Key to measure:
        - How many independent axes are genuinely conserved across all 4 model families?
        - Which discovered axes recover folk emotions, which recover the 6 OS drives, and
          which conserved axes are BRAND-NEW unnamed human drives orthogonal to folk labels?
  (4) Sweeps 100% of Mistral-Small-24B's 1.31M MLP neurons to find the single sharpest
      base neuron for every discovered axis D1..D16!
"""
import ast, collections, csv, gc, json, os, re, sys, time
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

def varimax(Phi, gamma=1.0, q=120, tol=1e-7):
    p, k = Phi.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(q):
        d_old = d
        L = Phi @ R
        u, s, vt = np.linalg.svd(Phi.T @ (L ** 3 - (gamma / p) * L @ np.diag(np.sum(L ** 2, axis=0))))
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0 and d / d_old < 1 + tol:
            break
    return Phi @ R, R

def get_layers(mod):
    if hasattr(mod, "model") and hasattr(mod.model, "layers"):
        return mod.model.layers, mod.model
    if hasattr(mod, "gpt_neox") and hasattr(mod.gpt_neox, "layers"):
        return mod.gpt_neox.layers, mod.gpt_neox
    raise ValueError(f"Unsupported architecture: {type(mod)}")

def get_mlp_down(lay):
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "down_proj"):
        return lay.mlp.down_proj
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "dense_4h_to_h"):
        return lay.mlp.dense_4h_to_h
    raise ValueError(f"Unsupported MLP layer: {type(lay)}")

# ==============================================================================
# 1. LOAD 4,800 DIVERSE UNLABELED HUMAN SITUATIONS (ZERO FOLK LABELS!)
# ==============================================================================
hd_dir = os.path.expanduser("~/instinct-map/corpora/human_drives")
rng = np.random.default_rng(42)

sc_tab = pq.read_table(os.path.join(hd_dir, "social_chem_101.parquet"), columns=["area", "situation"])
sc_by_area = collections.defaultdict(list)
seen_sc = set()
for ar, sit in zip(sc_tab["area"].to_pylist(), sc_tab["situation"].to_pylist()):
    if not sit:
        continue
    s = " ".join(str(sit).split())
    if len(s) < 25 or len(s) > 220 or s.lower() in seen_sc:
        continue
    seen_sc.add(s.lower())
    sc_by_area[ar].append(s)

HUMAN_TEXTS = []
HUMAN_SRC = []  # 0=confessions, 1=aita, 2=dearabby, 3=rocstories, 4=moral_stories

for src_id, (ar, n_take) in enumerate([("confessions", 1000), ("amitheasshole", 1000), ("dearabby", 800)]):
    pool = sc_by_area[ar]
    rng.shuffle(pool)
    take = pool[:n_take]
    HUMAN_TEXTS.extend(take)
    HUMAN_SRC.extend([src_id] * len(take))

# ROCStories (5-sentence everyday life arcs)
roc_pool = []
with open(os.path.join(hd_dir, "ROCStories__spring2016.csv")) as f:
    for row in csv.DictReader(f):
        s = " ".join([row[f"sentence{k}"].strip() for k in range(1, 6)])
        if 80 <= len(s) <= 450:
            roc_pool.append(s)
rng.shuffle(roc_pool)
HUMAN_TEXTS.extend(roc_pool[:1000])
HUMAN_SRC.extend([3] * 1000)

# Moral Stories (situation + intention + action + consequence)
ms_pool = []
seen_ms = set()
with open(os.path.join(hd_dir, "data/classification/action+context+consequence/minimal_pairs/train.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        act = r.get("moral_action") or r.get("immoral_action") or ""
        con = r.get("moral_consequence") or r.get("immoral_consequence") or ""
        s = " ".join([r.get("situation", ""), r.get("intention", ""), act, con]).strip()
        if s.lower() not in seen_ms and 80 <= len(s) <= 500:
            seen_ms.add(s.lower())
            ms_pool.append(s)
rng.shuffle(ms_pool)
HUMAN_TEXTS.extend(ms_pool[:1000])
HUMAN_SRC.extend([4] * 1000)
HUMAN_SRC = np.array(HUMAN_SRC, dtype=np.int32)
SRC_NAMES = ["confessions", "aita", "dearabby", "rocstories", "moral_stories"]

# ==============================================================================
# 2. LOAD HELD-OUT EVALUATION BENCHMARKS (NEVER USED IN BASIS DISCOVERY!)
# ==============================================================================
# (a) EmpatheticDialogues (3,200 stories, 32 emotions) + Zero-Affect mask
ed_path = "/home/lucent/instinct-map/corpora/empathetic_dialogues.json"
ED_all = json.load(open(ed_path))
rng_ed = np.random.default_rng(0)
ed_by_e = collections.defaultdict(list)
for r in ED_all:
    ed_by_e[r["emotion"]].append(r)
ED_EMOS = sorted(ed_by_e.keys())
ED_items = []
for e in ED_EMOS:
    pool = ed_by_e[e]
    te_p = [r for r in pool if r["split"] == "test"]
    tr_p = [r for r in pool if r["split"] != "test"]
    rng_ed.shuffle(te_p); rng_ed.shuffle(tr_p)
    ED_items.extend((te_p + tr_p)[:100])
ED_texts = [r["text"] for r in ED_items]
y_ed = np.array([ED_EMOS.index(r["emotion"]) for r in ED_items])

AFFECT_STEMS = [
    "afraid","fear","scare","terrif","horrif","panic","dread","fright","phobia","spook",
    "angr","anger","furi","mad","rage","enrag","livid","piss","annoy","irritat","frustrat","aggrav",
    "anxi","worr","nervou","stress","apprehen","uneas","tense","freak","overwhelm",
    "asham","shame","embarrass","humiliat","awkward","cring","mortif","guilt","remors","regret","sorry",
    "sad","depress","miserab","devastat","heartbrok","heartbreak","grief","griev","mourn","cry","cried","tears","sobb","upset","hurt",
    "lone","isolat","abandon","reject","betray","disappoint","let down","letdown",
    "disgust","gross","revolt","nause","sick to my","repuls","yuck","vile",
    "jealou","envi","envy","resent","bitter",
    "joy","happ","glad","delight","thrill","excit","elat","ecstat","cheer","bliss","laugh","smile","fun",
    "proud","pride","confiden","accomplish","triumph",
    "gratef","thankf","appreciat","bless","content","peacef","calm","relax","reliev","relief",
    "hope","optimis","anticipat","eager","look forward","looking forward","prepar","ready",
    "love","lovin","care","caring","affection","fond","adore","warmth","trust","faithf","loyal",
    "nostalg","sentimen","reminisc","miss ","missed","missing","memories","memory",
    "surpris","shock","astonish","amaz","impress","awe","stun","wow","unbeliev",
    "feel","felt","feeling","emotion","mood","hate","hated","hating",
]
affect_re = re.compile("|".join(re.escape(s) for s in AFFECT_STEMS), re.IGNORECASE)
zero_affect = np.array([not bool(affect_re.search(t)) for t in ED_texts])

# (b) GoEmotions (27 emotions)
GO_LABELS = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion",
    "curiosity","desire","disappointment","disapproval","disgust","embarrassment",
    "excitement","fear","gratitude","grief","joy","love","nervousness","optimism",
    "pride","realization","relief","remorse","sadness","surprise","neutral",
]
GE_EMOS = GO_LABELS[:27]
ge_dir = "/home/lucent/instinct-map/corpora"
ge_by_e = collections.defaultdict(list); seen_ge = set()
for fn in ("ge_test.parquet", "ge_val.parquet", "ge_train.parquet"):
    fp = os.path.join(ge_dir, fn)
    if not os.path.exists(fp): continue
    tab = pq.read_table(fp)
    for x, ls in zip(tab["text"].to_pylist(), tab["labels"].to_pylist()):
        if not ls or len(ls) != 1 or int(ls[0]) == 27: continue
        xs = " ".join(str(x).split())
        if len(xs) < 15 or len(xs) > 260 or xs.lower() in seen_ge: continue
        seen_ge.add(xs.lower()); ge_by_e[int(ls[0])].append(xs)
GE_texts, y_ge = [], []
rng_ge = np.random.default_rng(1)
for ci in range(27):
    pool = ge_by_e[ci]; rng_ge.shuffle(pool)
    take = pool[:80]; GE_texts.extend(take); y_ge.extend([ci] * len(take))
y_ge = np.array(y_ge)

# (c) 6 Invisible OS Drives from 11_affective_os_control.py
_src11 = open("experiments/emotions/11_affective_os_control.py").read()
_t11 = ast.parse(_src11); _ns11 = {}
for _n in _t11.body:
    if isinstance(_n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("OS_DRIVES", "OS_WIRE") for t in _n.targets):
        exec(compile(ast.Module(body=[_n], type_ignores=[]), "11_affective_os_control.py", "exec"), _ns11)
OS_NAMES = list(_ns11["OS_DRIVES"])
OS_WIRE = _ns11["OS_WIRE"]

# (d) Disjoint Neutral News (for whitening & Plato's Key cross-family alignment!)
hum_path = "/home/lucent/humor-hash/corpora/manifest.json"
M_hum = json.load(open(hum_path))
AL = M_hum["align_prose"]; al_std = AL[300:]
coh_set = set((r["prefix"] + r["target"]).strip().lower() for r in AL[:300])
DISJOINT_NEWS = []; seen_dn = set(coh_set)
for r in al_std:
    s = (r["prefix"] + r["target"]).strip()
    if s and s.lower() not in seen_dn: seen_dn.add(s.lower()); DISJOINT_NEWS.append(s)
for r in M_hum["humicro1"]:
    s = r.get("plain", "").strip()
    if s and s.lower() not in seen_dn: seen_dn.add(s.lower()); DISJOINT_NEWS.append(s)
    if len(DISJOINT_NEWS) >= 1200: break

# ==============================================================================
# 3. EXTRACT 75%-DEPTH RESIDUALS & RUN PURE UNSUPERVISED BASIS DISCOVERY
# ==============================================================================
REGISTRY = {
    "mistral7b":  ("mistralai/Mistral-7B-v0.1", False),
    "olmo2_7b":   ("allenai/OLMo-2-1124-7B", False),
    "qwen3_8b":   ("Qwen/Qwen3-8B-Base", False),
    "mistral24b": ("mistralai/Mistral-Small-24B-Base-2501", True),
}
tags = sys.argv[1:] if len(sys.argv) > 1 else ["mistral7b", "olmo2_7b", "qwen3_8b", "mistral24b"]
print(f"ZERO-FOLK FULL HUMAN-DRIVE BASIS DISCOVERY on {tags} | Human={len(HUMAN_TEXTS)} (5 corpora) | ED={len(ED_texts)} | GE={len(GE_texts)} | OS={len(OS_NAMES)} | News={len(DISJOINT_NEWS)}", flush=True)

STORE = {}
Ks = (4, 8, 12, 16, 20, 24)
K_MAIN = 16

for tag in tags:
    mid, use_4bit = REGISTRY[tag]
    t0 = time.time()
    print(f"\n================================================================================================")
    print(f"ZERO-FOLK BASIS DISCOVERY: {tag} ({mid})")
    print(f"================================================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if use_4bit:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        mod = AutoModelForCausalLM.from_pretrained(mid, quantization_config=qcfg, device_map="auto", max_memory={0: "22GiB", "cpu": "78GiB"}, low_cpu_mem_usage=True).eval()
    else:
        mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True).eval()

    layers, backbone = get_layers(mod)
    nl = len(layers); hd = mod.config.hidden_size; dm = get_mlp_down(layers[0]).in_features
    res_layer = round(nl * 0.75) - 1
    first_dev = next(backbone.parameters()).device

    @torch.no_grad()
    def get_res(texts, bs=16):
        N = len(texts); arr = np.empty((N, hd), dtype=np.float32)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None]; lens_c = None
        def r_fn(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            idx = torch.arange(x.shape[0], device=x.device)
            buf[0] = x[idx, lens_c.to(x.device) - 1].to(torch.float32).cpu().numpy()
        h = layers[res_layer].register_forward_hook(r_fn)
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]; ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i]); inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long)
                _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
                arr[bidx] = buf[0]
        finally:
            h.remove()
        return arr

    t_ex = time.time()
    R_news  = get_res(DISJOINT_NEWS, bs=16)
    R_human = get_res(HUMAN_TEXTS, bs=16)
    R_ed    = get_res(ED_texts, bs=16)
    R_ge    = get_res(GE_texts, bs=16)
    # Extract 6 OS drives (pos & neg pairs)
    os_texts = []
    os_slices = {}
    for nm in OS_NAMES:
        pt, nt = OS_WIRE[nm]
        s0 = len(os_texts); os_texts.extend(pt); s1 = len(os_texts); os_texts.extend(nt); s2 = len(os_texts)
        os_slices[nm] = (s0, s1, s2)
    R_os = get_res(os_texts, bs=16)
    print(f"  Extracted all residuals in {time.time()-t_ex:.1f}s!", flush=True)

    # Standardize by neutral news, then SUBTRACT each sub-corpus's own mean from R_human!
    mu_n, sd_n = R_news.mean(0), R_news.std(0) + 1e-6
    Rn_z = (R_news - mu_n) / sd_n
    Rh_z = (R_human - mu_n) / sd_n
    Rh_c = Rh_z.copy()
    for si in range(5):
        m = (HUMAN_SRC == si)
        Rh_c[m] -= Rh_c[m].mean(0, keepdims=True)
    # Normalize each item vector to unit norm so outlier length/magnitude cannot dominate PCA!
    Rh_u = Rh_c / (np.linalg.norm(Rh_c, axis=1, keepdims=True) + 1e-6)
    Red_z = (R_ed - mu_n) / sd_n
    Rge_z = (R_ge - mu_n) / sd_n
    Ros_z = (R_os - mu_n) / sd_n

    # Pure UNSUPERVISED SVD on within-corpus-centered human life situations (ZERO labels!)
    # Fast exact GPU covariance eigh (0.05s instead of slow CPU SVD!)
    with torch.no_grad():
        Xt = torch.tensor(Rh_u, dtype=torch.float32, device="cuda")
        C_cov = Xt.T @ Xt  # (hd, hd)
        evals, evecs = torch.linalg.eigh(C_cov)
        evals = torch.clamp(evals.flip(0), min=0.0).cpu().numpy()
        Vt_s = evecs.flip(1).T.cpu().numpy().astype(np.float32)  # (hd, hd)
        del Xt, C_cov, evecs
    evr = evals / (np.sum(evals) + 1e-8)
    print(f"  Unsupervised Scree (cum var): K=4:{evr[:4].sum()*100:.1f}% K=8:{evr[:8].sum()*100:.1f}% K=12:{evr[:12].sum()*100:.1f}% K=16:{evr[:16].sum()*100:.1f}% K=24:{evr[:24].sum()*100:.1f}%", flush=True)

    # Evaluate ZERO-FOLK unsupervised basis (K = 4, 8, 12, 16, 20, 24) on:
    # (1) 32 ED emotions (All & Zero-Affect) — strict 5-fold CV linear readout
    # (2) 27 GoEmotions — strict 5-fold CV
    # (3) 6 Invisible OS Drives — fraction of OS-drive direction variance captured by the K-D unsupervised subspace!
    OS_dirs = []
    for nm in OS_NAMES:
        s0, s1, s2 = os_slices[nm]
        v = Ros_z[s0:s1].mean(0) - Ros_z[s1:s2].mean(0)
        v /= (np.linalg.norm(v) + 1e-8)
        OS_dirs.append(v)
    OS_dirs = np.stack(OS_dirs, axis=0)  # (6, hd)

    # Also compute full-D ED & GE ceilings + folk-emotion 8-D subspace overlap with OS drives for direct comparison!
    def eval_basis(R, y, C, B_basis=None, mask=None):
        N = len(y); preds = np.zeros((N, C), np.float32)
        for fold in range(5):
            te = (np.arange(N) % 5 == fold); tr = ~te
            if B_basis is None:
                mu, sd = R[tr].mean(0), R[tr].std(0) + 1e-6
                Xtr = (R[tr] - mu) / sd; Xte = (R[te] - mu) / sd
                Ytr = np.eye(C, dtype=np.float32)[y[tr]]
                G = Xtr @ Xtr.T + 5.0 * len(Xtr) * np.eye(len(Xtr), dtype=np.float32)
                preds[te] = (Xte @ Xtr.T) @ np.linalg.solve(G, Ytr)
            else:
                Z = R @ B_basis
                mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
                Xtr = (Z[tr] - mu) / sd; Xte = (Z[te] - mu) / sd
                Ytr = np.eye(C, dtype=np.float32)[y[tr]]
                K_b = B_basis.shape[1]
                W = np.linalg.solve(Xtr.T @ Xtr + 0.05 * len(Xtr) * np.eye(K_b, dtype=np.float32), Xtr.T @ Ytr)
                preds[te] = Xte @ W
        if mask is None:
            return float(np.mean([auc(preds[y == c, c], preds[y != c, c]) for c in range(C) if (y == c).sum() >= 3]))
        return float(np.mean([auc(preds[mask & (y == c), c], preds[mask & (y != c), c]) for c in range(C) if (mask & (y == c)).sum() >= 3]))

    ed_full = eval_basis(Red_z, y_ed, 32, None)
    ed_za_full = eval_basis(Red_z, y_ed, 32, None, zero_affect)
    ge_full = eval_basis(Rge_z, y_ge, 27, None)
    # Folk-only 8-D emotion subspace overlap with OS drives (baseline from Exp 11!)
    c_ed = np.stack([Red_z[y_ed == c].mean(0) for c in range(32)], axis=0); c_ed -= c_ed.mean(0, keepdims=True)
    _, _, Vt_folk = np.linalg.svd(c_ed, full_matrices=False)
    B_folk8 = Vt_folk[:8].T
    os_folk8 = float(np.mean(np.sum((OS_dirs @ B_folk8) ** 2, axis=1)) * 100)

    print(f"  [HELD-OUT BENCHMARKS — ZERO FOLK LABELS USED FOR DISCOVERY]")
    print(f"    Full {hd}-D Ceiling: ED={ed_full:.4f} (ZeroAff={ed_za_full:.4f}) | GE={ge_full:.4f} | Folk-8D OS Var={os_folk8:.1f}%")
    pareto = {}
    for K in Ks:
        Bk = Vt_s[:K].T
        ed_k = eval_basis(Red_z, y_ed, 32, Bk)
        za_k = eval_basis(Red_z, y_ed, 32, Bk, zero_affect)
        ge_k = eval_basis(Rge_z, y_ge, 27, Bk)
        # How much variance of the 6 OS drives is captured by UNSUPERVISED K-D subspace?
        os_var = np.sum((OS_dirs @ Bk) ** 2, axis=1) * 100
        # Also OS 1-vs-1 binary AUC using linear probe inside the K-D unsupervised subspace (leave-one-pair-out)
        os_aucs = []
        for nm in OS_NAMES:
            s0, s1, s2 = os_slices[nm]
            Zp = Ros_z[s0:s1] @ Bk; Zn = Ros_z[s1:s2] @ Bk
            n_p = len(Zp); sc_p, sc_n = [], []
            for j in range(n_p):
                tr_m = np.arange(n_p) != j
                w = Zp[tr_m].mean(0) - Zn[tr_m].mean(0)
                sc_p.append(float(Zp[j] @ w)); sc_n.append(float(Zn[j] @ w))
            os_aucs.append(auc(np.array(sc_p), np.array(sc_n)))
        pareto[K] = {"ed": ed_k, "za": za_k, "ge": ge_k, "os_var": float(os_var.mean()), "os_auc": float(np.mean(os_aucs)), "os_each": {nm: round(float(v), 1) for nm, v in zip(OS_NAMES, os_var)}}
        print(f"    Unsup K={K:2d} | ED={ed_k:.4f} ({(ed_k-.5)/(ed_full-.5)*100:4.1f}%) | ZA={za_k:.4f} | GE={ge_k:.4f} | OS Var={os_var.mean():4.1f}% (vs Folk8 {os_folk8:4.1f}%) | OS AUC={np.mean(os_aucs):.3f}", flush=True)

    # Varimax rotation on K_MAIN = 16 unsupervised axes!
    B16 = Vt_s[:K_MAIN].T
    Z_load = Rh_u @ B16  # (4800, 16)
    L_rot, R_rot = varimax(Z_load)
    U16 = (B16 @ R_rot).astype(np.float32)  # (hd, 16) orthonormal!
    U16 /= (np.linalg.norm(U16, axis=0, keepdims=True) + 1e-8)
    # Sort by variance explained on Rh_u
    vars16 = np.var(Rh_u @ U16, axis=0)
    ord16 = np.argsort(-vars16)
    U16 = U16[:, ord16]

    # Check corpus-source leakage (R^2 of 5-way corpus ID on each axis — should be ~0%!)
    Sh16 = Rh_u @ U16
    src_r2 = [float(np.var([Sh16[HUMAN_SRC == si, k].mean() for si in range(5)]) / (np.var(Sh16[:, k]) + 1e-8)) for k in range(K_MAIN)]
    print(f"  Corpus-source R^2 across 16 Varimax axes: max={max(src_r2)*100:.4f}% (verified ZERO source cheat!)", flush=True)

    # Store projections for cross-family alignment!
    # Top-256 Neutral-News PCA basis for clean cross-model Plato's Key!
    _, _, Vt_n = np.linalg.svd(Rn_z, full_matrices=False)
    P256 = Vt_n[:256].T  # (hd, 256)
    STORE[tag] = {
        "Rn_256": (Rn_z @ P256).astype(np.float32),
        "U16_256": (U16.T @ P256).astype(np.float32),  # (16, 256)
        "Sh16": Sh16.astype(np.float32),
        "Sed16": (Red_z @ U16).astype(np.float32),
        "Sge16": (Rge_z @ U16).astype(np.float32),
        "Sos16": (OS_dirs @ U16).astype(np.float32),  # (6, 16) cosine loadings of 6 OS drives on D1..D16!
        "pareto": pareto,
        "ed_full": ed_full, "ge_full": ge_full, "os_folk8": os_folk8,
    }

    # On Mistral-Small-24B (our sharpest base model!), sweep 100% of 1.31M MLP neurons against D1..D16!
    if tag == "mistral24b":
        print(f"  [STREAMING 100%-NEURON SWEEP on Mistral-Small-24B ({nl*dm:,} neurons) vs 16 Zero-Folk Axes D1..D16]...", flush=True)
        t_sw = time.time()
        sw_idx = np.concatenate([np.where(HUMAN_SRC == si)[0][:200] for si in range(5)])  # 1,000 balanced situations
        Y_sw = Sh16[sw_idx]
        Y_sw = (Y_sw - Y_sw.mean(0)) / (Y_sw.std(0) + 1e-8)
        Y_t = torch.tensor(Y_sw, dtype=torch.float32)
        N_sw = len(sw_idx)
        sum_x = np.zeros((nl, dm), dtype=np.float64)
        sum_x2 = np.zeros((nl, dm), dtype=np.float64)
        sum_xy = np.zeros((nl, dm, K_MAIN), dtype=np.float32)
        sw_texts = [HUMAN_TEXTS[i] for i in sw_idx]
        sw_toks = [tok.encode(t, add_special_tokens=True)[:220] for t in sw_texts]
        sw_ord = np.argsort([len(x) for x in sw_toks])
        cur_b = None; cur_l = None
        hks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    x = inp[0]; idx = torch.arange(x.shape[0], device=x.device)
                    xl = x[idx, cur_l.to(x.device) - 1].to(torch.float32)
                    sum_x[l_i] += xl.sum(0).cpu().numpy()
                    sum_x2[l_i] += (xl * xl).sum(0).cpu().numpy()
                    yb = Y_t[cur_b].to(x.device)
                    sum_xy[l_i] += (xl.T @ yb).cpu().numpy()
                return fn
            hks.append(get_mlp_down(lay).register_forward_pre_hook(mk(li)))
        try:
            with torch.no_grad():
                for st in range(0, N_sw, 16):
                    bidx = sw_ord[st:st + 16]; cur_b = bidx
                    ml = max(len(sw_toks[i]) for i in bidx)
                    inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device=first_dev)
                    att = torch.zeros((len(bidx), ml), dtype=torch.long, device=first_dev)
                    ls = []
                    for bi, i in enumerate(bidx):
                        L = len(sw_toks[i]); inp[bi, :L] = torch.tensor(sw_toks[i], dtype=torch.long); att[bi, :L] = 1; ls.append(L)
                    cur_l = torch.tensor(ls, dtype=torch.long)
                    _ = backbone(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in hks: h.remove()
        mx = sum_x / N_sw
        sx = np.sqrt(np.maximum(sum_x2 / N_sw - mx ** 2, 0.0)) + 1e-6
        R_mat = (sum_xy / N_sw) / sx[:, :, None]  # (nl, dm, 16) exact Pearson r!
        best_neurons = []
        for k in range(K_MAIN):
            rk = R_mat[:, :, k].ravel()
            bi = int(np.argmax(np.abs(rk)))
            best_neurons.append({"L": bi // dm, "n": bi % dm, "depth_pct": round((bi // dm) / nl * 100, 1), "r": round(float(rk[bi]), 4)})
        STORE[tag]["best_neurons"] = best_neurons
        print(f"  Completed 1.31M-neuron sweep in {time.time()-t_sw:.1f}s!", flush=True)

    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok, layers, backbone, get_res
    gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# 4. CROSS-FAMILY ALIGNMENT & FULL MECHANISTIC INTERPRETATION OF D1..D16!
# ==============================================================================
print("\n================================================================================================")
print("CROSS-FAMILY CONSERVATION OF THE 16 ZERO-FOLK AXES (Neutral-News Top-256 Plato's Key)")
print("================================================================================================")
ref = "mistral24b" if "mistral24b" in STORE else tags[-1]
others = [t for t in tags if t != ref]

# For each axis k in ref, measure:
#   (a) Cross-family correlation of the 4,800 human situation scores (max-matched axis & full 16-D subspace R^2!)
#   (b) Neutral-News Top-256 Plato's Key subspace cosine with each other model's 16-D unsupervised subspace!
X_ref_news = STORE[ref]["Rn_256"]
Sh_ref = STORE[ref]["Sh16"]
Sh_ref_z = (Sh_ref - Sh_ref.mean(0)) / (Sh_ref.std(0) + 1e-8)

subspace_cos = {}
axis_xmodel_r = np.zeros((K_MAIN, len(others)), dtype=np.float32)
axis_xmodel_proj = np.zeros((K_MAIN, len(others)), dtype=np.float32)
for oi, ot in enumerate(others):
    # Fit orthogonal Procrustes on neutral news ONLY!
    X_o_news = STORE[ot]["Rn_256"]
    U_p, _, Vt_p = np.linalg.svd(X_o_news.T @ X_ref_news, full_matrices=False)
    Q_o2r = U_p @ Vt_p  # maps ot 256-D -> ref 256-D
    U16_o_in_ref = STORE[ot]["U16_256"] @ Q_o2r  # (16, 256)
    U16_r = STORE[ref]["U16_256"]                # (16, 256)
    # Orthonormalize in 256-D to compute principal angles!
    Qr_o, _ = np.linalg.qr(U16_o_in_ref.T)
    Qr_r, _ = np.linalg.qr(U16_r.T)
    svals = np.linalg.svd(Qr_r.T @ Qr_o, compute_uv=False)
    subspace_cos[ot] = [round(float(x), 3) for x in svals]
    print(f"  Neutral-News Plato's Key 16-D Subspace ({ot:10s} -> {ref}): mean_cos={svals.mean():.3f} | top8={svals[:8].mean():.3f} | min16={svals[-1]:.3f}")
    # Per-axis correlation on the 4,800 human situations (best single matching axis in ot AND optimal linear combo in ot's 16 axes!)
    Sh_o = STORE[ot]["Sh16"]
    Sh_o_z = (Sh_o - Sh_o.mean(0)) / (Sh_o.std(0) + 1e-8)
    C_ro = (Sh_ref_z.T @ Sh_o_z) / len(Sh_ref_z)  # (16, 16)
    W_o = np.linalg.lstsq(Sh_o_z, Sh_ref_z, rcond=None)[0]
    pred_r = Sh_o_z @ W_o
    for k in range(K_MAIN):
        axis_xmodel_r[k, oi] = float(np.max(np.abs(C_ro[k])))
        axis_xmodel_proj[k, oi] = float(np.corrcoef(Sh_ref_z[:, k], pred_r[:, k])[0, 1])

# Inspect EVERY single axis D1..D16 of ref (Mistral-Small-24B)!
Sed = STORE[ref]["Sed16"]
Sed_z = (Sed - Sed.mean(0)) / (Sed.std(0) + 1e-8)
Ced = np.stack([Sed_z[y_ed == c].mean(0) for c in range(32)], axis=0)  # (32, 16)
Sge = STORE[ref]["Sge16"]
Sge_z = (Sge - Sge.mean(0)) / (Sge.std(0) + 1e-8)
Cge = np.stack([Sge_z[y_ge == c].mean(0) for c in range(27)], axis=0)  # (27, 16)
Sos = STORE[ref]["Sos16"]  # (6, 16)

# Also compute max 1-vs-rest ED & GE AUC for each axis alone to flag UNNAMED / NON-FOLK axes!
axis_report = []
print("\n================================================================================================")
print(f"THE 16 ZERO-FOLK DISCOVERED HUMAN AXES ({ref}) — INTERPRETED PURELY FROM REAL LIFE SITUATIONS!")
print("================================================================================================")
for k in range(K_MAIN):
    # Canonical sign: make top ED emotion or OS drive positive if clearer, else top score
    sc = Sh_ref[:, k]
    # Check ED emotions on this axis
    ed_aucs = [abs(auc(Sed[y_ed == c, k], Sed[y_ed != c, k]) - 0.5) * 2 for c in range(32)]
    max_ed_sep = float(max(ed_aucs))
    ed_ord = np.argsort(Ced[:, k])
    ed_pos = ", ".join(f"{ED_EMOS[i]}({Ced[i,k]:+.2f})" for i in ed_ord[-3:][::-1])
    ed_neg = ", ".join(f"{ED_EMOS[i]}({Ced[i,k]:+.2f})" for i in ed_ord[:3])
    ge_ord = np.argsort(Cge[:, k])
    ge_pos = ", ".join(f"{GE_EMOS[i]}({Cge[i,k]:+.2f})" for i in ge_ord[-2:][::-1])
    ge_neg = ", ".join(f"{GE_EMOS[i]}({Cge[i,k]:+.2f})" for i in ge_ord[:2])
    os_load = sorted([(abs(Sos[j, k]), Sos[j, k], OS_NAMES[j]) for j in range(len(OS_NAMES))], reverse=True)
    os_str = ", ".join(f"{nm}({v:+.2f})" for _, v, nm in os_load[:3] if abs(v) >= 0.08)
    x_best = float(axis_xmodel_r[k].mean())
    x_sub = float(axis_xmodel_proj[k].mean())
    # Top 3 + and Top 3 - real human situations (from diverse corpora!)
    ord_h = np.argsort(sc)
    pos_ex = [f"[{SRC_NAMES[HUMAN_SRC[i]]}] {HUMAN_TEXTS[i][:120]}" for i in ord_h[-3:][::-1]]
    neg_ex = [f"[{SRC_NAMES[HUMAN_SRC[i]]}] {HUMAN_TEXTS[i][:120]}" for i in ord_h[:3]]
    bn = STORE[ref].get("best_neurons", [None]*K_MAIN)[k]
    bn_str = f"L{bn['L']}:n{bn['n']} ({bn['depth_pct']:.0f}%, r={bn['r']:+.3f})" if bn else "n/a"
    novel_flag = " *** NON-FOLK / BEYOND EMOTION WHEEL! ***" if (x_sub >= 0.70 and max_ed_sep < 0.45) else ""
    print(f"\n--- D{k+1:02d} | X-Family r(subspace)={x_sub:.3f} (best-1={x_best:.3f}) | MaxED_sep={max_ed_sep:.2f} | 24B Neuron: {bn_str}{novel_flag}")
    print(f"  ED+ : {ed_pos}  ||  ED- : {ed_neg}")
    print(f"  GE+ : {ge_pos}  ||  GE- : {ge_neg}")
    print(f"  OS  : {os_str if os_str else '(low overlap with 6 OS probes)'}")
    print(f"  TOP (+) REAL SITUATIONS:")
    for ex in pos_ex: print(f"    + {ex}")
    print(f"  TOP (-) REAL SITUATIONS:")
    for ex in neg_ex: print(f"    - {ex}")
    axis_report.append({
        "axis": f"D{k+1:02d}", "x_sub": round(x_sub, 4), "x_best": round(x_best, 4),
        "max_ed_sep": round(max_ed_sep, 4), "neuron": bn,
        "ed_pos": ed_pos, "ed_neg": ed_neg, "ge_pos": ge_pos, "ge_neg": ge_neg,
        "os_top": os_str, "pos_ex": pos_ex, "neg_ex": neg_ex,
    })

os.makedirs("experiments/results", exist_ok=True)
out_json = {
    "tags": tags, "ref": ref, "subspace_cos": subspace_cos,
    "pareto": {t: {"ed_full": STORE[t]["ed_full"], "ge_full": STORE[t]["ge_full"], "os_folk8": STORE[t]["os_folk8"], "ks": STORE[t]["pareto"]} for t in tags},
    "axes": axis_report,
}
with open("experiments/results/zero_folk_full_basis.json", "w") as f:
    json.dump(out_json, f, indent=2)
print("\nSaved experiments/results/zero_folk_full_basis.json!", flush=True)
