import os
"""Extract exact MLP neuron layer distributions & top neuron coordinates for all 25 anchors
across three unrelated frozen zero-RLHF base models:
  - mistralai/Mistral-7B-v0.1 (32 layers)
  - allenai/OLMo-2-1124-7B    (32 layers)
  - Qwen/Qwen3-8B-Base        (36 layers)
Outputs results/anchor_layer_map.json for the interactive World Map visualization.
"""
import gc, json, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.lib.anchors import ANCHOR_PAIRS_21, ANCH_21
from experiments.lib.anchors import NEW_ANCHORS_4

ANCH_25 = ANCH_21 + ["SMALL_WORLD", "INFO_GAP", "HARM_OTHER", "AROUSAL"]
ANCH_PAIRS_25 = {**ANCHOR_PAIRS_21, **NEW_ANCHORS_4}

M_hum = json.load(open(os.environ.get("HUMOR_MANIFEST", "corpora/humor/manifest.json")))
AL = M_hum["align_prose"]
al_std, al_coh = AL[300:], AL[:300]
perm_a = np.random.default_rng(123).permutation(len(al_coh))
for i in range(len(al_coh)):
    if perm_a[i] == i:
        perm_a[i] = (i + 1) % len(al_coh)
PROSE_INTACT = [r["prefix"] + r["target"] for r in al_coh]
PROSE_SHUF   = [al_coh[i]["prefix"] + al_coh[perm_a[i]]["target"] for i in range(len(al_coh))]

MODELS = [
    ("mistral", "Mistral-7B-v0.1", "mistralai/Mistral-7B-v0.1"),
    ("olmo2",   "OLMo-2-7B",       "allenai/OLMo-2-1124-7B"),
    ("qwen3",   "Qwen3-8B-Base",   "Qwen/Qwen3-8B-Base"),
]

out = {"anchors": ANCH_25, "models": {}}

for key, label, mid in MODELS:
    t0 = time.time()
    print(f"Loading {label} ({mid})...", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    layers = mod.model.layers
    nl = len(layers)
    dm = layers[0].mlp.down_proj.in_features

    @torch.no_grad()
    def get_mlp(texts, bs=32):
        N = len(texts)
        arr = np.empty((N, nl, dm), dtype=np.float16)
        toks = [tok.encode(t, add_special_tokens=True)[:220] for t in texts]
        order = np.argsort([len(x) for x in toks])
        buf = [None] * nl
        lens_c = None
        hooks = []
        for li, lay in enumerate(layers):
            def mk(l_i):
                def fn(m, inp):
                    x = inp[0]
                    idx = torch.arange(x.shape[0], device=x.device)
                    buf[l_i] = x[idx, lens_c - 1].to(torch.float16).cpu().numpy()
                return fn
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(mk(li)))
        try:
            for st in range(0, N, bs):
                bidx = order[st:st + bs]
                ml = max(len(toks[i]) for i in bidx)
                inp = torch.full((len(bidx), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(bidx), ml), dtype=torch.long, device="cuda")
                ls = []
                for bi, i in enumerate(bidx):
                    L = len(toks[i])
                    inp[bi, :L] = torch.tensor(toks[i], dtype=torch.long)
                    att[bi, :L] = 1
                    ls.append(L)
                lens_c = torch.tensor(ls, dtype=torch.long, device="cuda")
                _ = mod(input_ids=inp, attention_mask=att, use_cache=False)
                for li in range(nl):
                    arr[bidx, li] = buf[li]
        finally:
            for h in hooks:
                h.remove()
        return arr

    A_std = get_mlp([r["prefix"] + r["target"] for r in al_std], 32)
    sd_al = A_std.astype(np.float32).std(0) + 1e-4

    def wire_anchor(pos_t, neg_t, paired=False):
        Ap, An = get_mlp(pos_t, 32), get_mlp(neg_t, 32)
        Z = np.zeros((nl, dm), np.float32)
        for li in range(nl):
            sdt = torch.tensor(sd_al[li], device="cuda")
            p = torch.tensor(Ap[:, li], device="cuda", dtype=torch.float32) / sdt
            n = torch.tensor(An[:, li], device="cuda", dtype=torch.float32) / sdt
            if paired:
                d = p - n
                Z[li] = (d.mean(0) / (d.std(0) + 1e-6)).cpu().numpy()
            else:
                Z[li] = ((p.mean(0) - n.mean(0)) / (torch.sqrt(0.5 * (p.var(0) + n.var(0))) + 1e-5)).cpu().numpy()
        fl = Z.ravel()
        idx = np.argsort(np.abs(fl))[-64:][::-1]
        coords = [(int(i // dm), int(i % dm), int(np.sign(fl[i])), round(float(fl[i]), 2)) for i in idx]
        hist = [0] * nl
        for li, ni, s, z in coords:
            hist[li] += 1
        mean_l = round(float(np.mean([c[0] for c in coords])), 2)
        return {
            "hist": hist,
            "mean_layer": mean_l,
            "mean_frac": round(mean_l / (nl - 1), 3),
            "peak_layer": int(np.argmax(hist)),
            "top8": coords[:8],
            "all64": [[c[0], c[1], c[2]] for c in coords],
        }

    mdata = {"label": label, "model_id": mid, "n_layers": nl, "mlp_width": dm, "anchors": {}}
    mdata["anchors"]["COH"] = wire_anchor(PROSE_INTACT, PROSE_SHUF, paired=True)
    for k in ANCH_25[1:]:
        pt, nt = ANCH_PAIRS_25[k]
        mdata["anchors"][k] = wire_anchor(pt, nt, paired=False)
    out["models"][key] = mdata
    print(f"  Done {label} ({nl}L x {dm}W) in {time.time()-t0:.1f}s!", flush=True)
    del mod, tok, A_std
    gc.collect()
    torch.cuda.empty_cache()

with open("results/anchor_layer_map.json", "w") as f:
    json.dump(out, f)
print("SAVED results/anchor_layer_map.json!", flush=True)
