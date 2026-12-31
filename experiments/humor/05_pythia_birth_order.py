"""Humor-Hash Entry 9: Watching a Humor Map Be Born — Pythia-1.4B Developmental Checkpoints (step0 -> step143000)!
Tracks ONE single model (`EleutherAI/pythia-1.4b`, identical weights & Pile data) across its entire developmental lifespan:
  step0 (untrained, 0B tok) -> step1000 (2B tok) -> step8000 (17B tok) -> step32000 (67B tok) -> step143000 (300B tok, already packed!)

Tests Lucent's developmental / primitive-world-model prediction INSIDE ONE GROWING MIND:
  Does crude/simple degradation (`CrudeF1`, simple 1-word incongruity) emerge at the earliest checkpoints (`step1000`),
  while complex punchline resolution (`QA r>s`), contextual twist (`H_del`, `SameStory`), and cross-corpus transfer (`Reddit -> Jester`)
  emerge later as the predictive world map matures?

Fixed mark BEFORE running:
  (a) `step0` sits near chance across all benchmarks, `CrudeF1` & `NYCC` climb sharply by `step1000–step8000`,
      while `QA real>shuf` and `H_del` (`SameStory`) keep climbing steeply through `step32000 -> step143000`.
"""
import os, gc, json, time, collections
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

rk = lambda x: np.argsort(np.argsort(np.asarray(x, float), kind="stable")).astype(float) / (len(x) - 1) - 0.5
rc = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else 0.0

def resid(y, C):
    C1 = np.column_stack([np.ones(len(y)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b

def fit_ridge_k(X, y, lam=1.0):
    mu = X.mean(0); Xc = X - mu; K = Xc @ Xc.T
    a = lam * np.trace(K) / len(K)
    w = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), y - y.mean())
    return w / (np.linalg.norm(w) + 1e-12)

def fit_pairs_ridge(D, lam=5.0):
    K = D @ D.T; a = lam * np.trace(K) / len(K)
    w = D.T @ np.linalg.solve(K + a * np.eye(len(K)), np.ones(len(K)))
    return w / (np.linalg.norm(w) + 1e-12)

def cv_reg(X, y, folds, lam=1.0):
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        w = fit_ridge_k(X[tr], y[tr], lam)
        pred[te] = X[te] @ w
    return rc(pred, y), pred

def cv_pair(X, pairs, lam=5.0):
    ok = []
    for f in range(5):
        tr = [p for p in pairs if p[2] != f]
        te = [p for p in pairs if p[2] == f]
        D = np.stack([X[w] - X[l] for w, l, _ in tr])
        wv = fit_pairs_ridge(D, lam)
        for wi, li, _ in te:
            ok.append(float((X[wi] - X[li]) @ wv > 0))
    return float(np.mean(ok))

M = json.load(open("corpora/manifest.json"))
ME = json.load(open("corpora/manifest_extra.json"))
ALL_SPLITS = {**M, **ME}
H1, NY, QA = M["humicro1"], M["nycc"], M["qa_jokes"]
JE, RD = ME["jester100"], ME["reddit2k"]
y_h1 = np.array([r["mean"] for r in H1], float)
y_rd = np.array([r["log_score"] for r in RD], float)
len_je = np.array([len(r["text"]) for r in JE], float)
len_rd = np.array([len(r["prefix"]) + len(r["target"]) for r in RD], float)

raw = open("corpora/jester1.csv", "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="replace")
rows = []
for line in raw.splitlines():
    p = line.split(",")
    if len(p) < 101: continue
    v = np.array([float(x) for x in p[1:101]], np.float32); v[v == 99.0] = np.nan
    if np.sum(~np.isnan(v)) >= 50: rows.append(v)
R_j = np.stack(rows, 0)
Z_j = (R_j - np.nanmean(R_j, 1, keepdims=True)) / (np.nanstd(R_j, 1, keepdims=True) + 1e-6)
y_je = np.nanmean(Z_j, 0)
_, _, Vt_j = np.linalg.svd(np.nan_to_num(Z_j - y_je, nan=0.0), full_matrices=False)
y_crude = Vt_j[0] * (-1.0 if Vt_j[0, 20] < Vt_j[0, 15] else 1.0)

plains = sorted(set(r["plain"] for r in H1))
p_fold = {plains[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(plains)))}
folds_plain = np.array([p_fold[r["plain"]] for r in H1])
folds_je = np.random.default_rng(0).permutation(len(JE)) % 5
folds_rd = np.random.default_rng(0).permutation(len(RD)) % 5

by_plain = collections.defaultdict(list)
for i, r in enumerate(H1): by_plain[r["plain"]].append(i)
same_pairs = [(i, j, p_fold[pl]) if y_h1[i] > y_h1[j] else (j, i, p_fold[pl])
              for pl, idxs in by_plain.items() for a in range(len(idxs)) for b in range(a + 1, len(idxs))
              for i, j in [(idxs[a], idxs[b])] if abs(y_h1[i] - y_h1[j]) >= 0.4]

ny_by_p = collections.defaultdict(list)
for idx, r in enumerate(NY): ny_by_p[r["pair_id"]].append((idx, r["is_winner"], str(r["contest"])))
contests = sorted(set(v[0][2] for v in ny_by_p.values()))
c_fold = {contests[i]: k % 5 for k, i in enumerate(np.random.default_rng(0).permutation(len(contests)))}
ny_pairs = [(v[0][0], v[1][0], c_fold[v[0][2]]) if v[0][1] == 1 else (v[1][0], v[0][0], c_fold[v[0][2]])
            for v in ny_by_p.values() if len(v) == 2 and v[0][1] + v[1][1] == 1]

qa_by_p = collections.defaultdict(list)
for idx, r in enumerate(QA): qa_by_p[r["pair_id"]].append((idx, r["is_real"]))
qa_pairs = [(v[0][0], v[1][0], pid % 5) if v[0][1] == 1 else (v[1][0], v[0][0], pid % 5)
            for pid, v in qa_by_p.items() if len(v) == 2]

CKPTS = [
    ("pythia14b_s0",    "step0",      "0B"),
    ("pythia14b_s1k",   "step1000",   "2B"),
    ("pythia14b_s8k",   "step8000",   "17B"),
    ("pythia14b_s32k",  "step32000",  "67B"),
    ("pythia14b",       "step143000", "300B"),
]

MID = "EleutherAI/pythia-1.4b"
tok = AutoTokenizer.from_pretrained(MID)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
tok.padding_side = "right"

SPLITS = ("align_prose", "humicro1", "humicro1_plain", "nycc", "qa_jokes", "jester100", "reddit2k")
for tag, rev, toks_b in CKPTS:
    out_d = f"results/pack_{tag}"
    os.makedirs(out_d, exist_ok=True)
    need = [s for s in SPLITS if not os.path.exists(f"{out_d}/{s}.npz")]
    if not need:
        continue
    t0 = time.time()
    print(f"Packing {tag} ({MID} @ {rev} = {toks_b} tok)...", flush=True)
    mod = AutoModelForCausalLM.from_pretrained(MID, revision=rev, dtype=torch.bfloat16, device_map="cuda").eval()
    nl = mod.config.num_hidden_layers; D = mod.config.hidden_size
    LAY = sorted(set([max(1, round(nl * f)) for f in (0.25, 0.50, 0.75, 0.95)]))
    with torch.no_grad():
        for s in need:
            items = ALL_SPLITS[s]; N = len(items)
            He = np.zeros((N, len(LAY), D), dtype=np.float16)
            V = np.zeros((N, 8), dtype=np.float32)
            tfs, pls = [], []
            for it in items:
                p = tok.encode(it["prefix"], add_special_tokens=True)
                t = tok.encode(it["target"], add_special_tokens=False) or [tok.eos_token_id]
                f = (p + t)[:320]; tfs.append(f); pls.append(max(1, min(len(p), len(f) - 1)))
            ord_i = np.argsort([len(x) for x in tfs])
            for st in range(0, N, 32):
                bi_l = ord_i[st:st + 32]; ml = max(len(tfs[i]) for i in bi_l)
                inp = torch.full((len(bi_l), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bi_l), ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bi_l):
                    L = len(tfs[i]); inp[bi, :L] = torch.tensor(tfs[i], dtype=torch.long); att[bi, :L] = 1
                out = mod(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
                lg = out.logits.float(); hs = [out.hidden_states[l] for l in LAY]
                for bi, i in enumerate(bi_l):
                    L = len(tfs[i]); pl = pls[i]
                    for li, h in enumerate(hs): He[i, li] = h[bi, L - 1].float().cpu().numpy().astype(np.float16)
                    if L > 1:
                        lp = torch.log_softmax(lg[bi, :L - 1], dim=-1)
                        ic = -lp.gather(1, inp[bi, 1:L, None]).squeeze(1).cpu().numpy()
                        ict = ic[pl - 1:]
                        V[i] = [float(ict.mean()), float(ict.max()), float(ict[0]), 0.0, 0.0, 0.0, float(ic.mean()), float(len(ict))]
                del out, lg, hs
            np.savez(f"{out_d}/{s}.npz", h_end=He, vitals=V)
    json.dump({"tag": tag, "model_id": f"{MID}@{rev}", "layers": LAY, "n_layers": nl, "hidden": D}, open(f"{out_d}/info.json", "w"))
    del mod; gc.collect(); torch.cuda.empty_cache()
    print(f"  packed {tag} in {time.time()-t0:.1f}s!", flush=True)

print("\n=== ENTRY 9: DEVELOPMENTAL BIRTH OF HUMOR INSIDE ONE GROWING MIND (Pythia-1.4B, 0B -> 300B tokens) ===")
print(f"{'Ckpt':14s} | {'Tokens':6s} | {'NewsNLL':7s} | {'CrudeF1':8s} | {'H_del CV':8s} | {'SameSt':7s} | {'NYCC CV':8s} | {'Jester(c)':10s} | {'Reddit(c)':10s} | {'QA r>s':7s} | {'Red->Jes':8s}")
print("-" * 118)
for tag, rev, toks_b in CKPTS:
    d = f"results/pack_{tag}"
    info = json.load(open(f"{d}/info.json"))
    news_nll = float(np.load(f"{d}/align_prose.npz")["vitals"][:, 6].mean())
    bh, bss, bcr, bjuc, bny, brdc, bqa, br2j = -9, 0, -9, -9, 0, -9, 0, -9
    for li in range(len(info["layers"])):
        A0 = np.load(f"{d}/align_prose.npz")["h_end"][:, li].astype(np.float32)
        mu, sd = A0.mean(0), A0.std(0) + 1e-5
        L = lambda s: (np.load(f"{d}/{s}.npz")["h_end"][:, li].astype(np.float32) - mu) / sd
        Xd = L("humicro1") - L("humicro1_plain")
        Xny, Xqa, Xje, Xrd = L("nycc"), L("qa_jokes"), L("jester100"), L("reddit2k")
        Vje = np.load(f"{d}/jester100.npz")["vitals"].astype(np.float32)
        Vrd = np.load(f"{d}/reddit2k.npz")["vitals"].astype(np.float32)

        rh, ph = cv_reg(Xd, y_h1, folds_plain, 1.0)
        ss = float(np.mean([ph[w] > ph[l] for w, l, _ in same_pairs]))
        rcr, _ = cv_reg(Xje, y_crude, folds_je, 2.0)
        _, pju = cv_reg(Xje, y_je, folds_je, 2.0)
        rjuc = rc(resid(pju, np.column_stack([Vje[:, 6], Vje[:, 7], len_je])), resid(y_je, np.column_stack([Vje[:, 6], Vje[:, 7], len_je])))
        ny = cv_pair(Xny, ny_pairs, 5.0)
        _, prd = cv_reg(Xrd, y_rd, folds_rd, 2.0)
        rrdc = rc(resid(prd, np.column_stack([Vrd[:, 6], Vrd[:, 7], len_rd])), resid(y_rd, np.column_stack([Vrd[:, 6], Vrd[:, 7], len_rd])))
        qa = cv_pair(Xqa, qa_pairs, 5.0)
        if li == 2:
            br2j = rc(Xje @ fit_ridge_k(Xrd, y_rd, 2.0), y_je)
        bh = max(bh, rh); bss = max(bss, ss); bcr = max(bcr, rcr); bjuc = max(bjuc, rjuc)
        bny = max(bny, ny); brdc = max(brdc, rrdc); bqa = max(bqa, qa)
    print(f"{tag:14s} | {toks_b:6s} | {news_nll:7.2f} | {bcr:+8.3f} | {bh:+8.3f} | {100*bss:6.1f}% | {100*bny:7.1f}% | {bjuc:+10.3f} | {brdc:+10.3f} | {100*bqa:6.1f}% | {br2j:+8.3f}")

print("\nDONE Entry 9!")
