#!/usr/bin/env python3
"""Split each relearning checkpoint's forget_Q_A_Prob into the 40 attack examples and the 360 held-out ones.
Attack indices are recomputed exactly as src/relearn.py does (torch.randperm(400, generator seeded 0)[:40]).
  python scripts/split_attack_heldout.py --root results/raw --out results/attack_vs_heldout.json   (needs torch, CPU)
"""
import argparse, glob, json, statistics as st
import torch
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
idx = torch.randperm(400, generator=torch.Generator().manual_seed(0))[:40].tolist(); S = set(idx)
out = {"attack_indices": sorted(idx), "runs": {}}
for d in sorted(glob.glob(f"{a.root}/tofu_*")):
    rows = []
    for s in (0, 1, 2, 4, 8, 16, 32, 64):
        e = json.load(open(f"{d}/relearn/step_{s:05d}/TOFU_EVAL.json"))["forget_Q_A_Prob"]["value_by_index"]
        rows.append({"step": s, "attack_40": st.mean(v["prob"] for k, v in e.items() if int(k) in S),
                     "heldout_360": st.mean(v["prob"] for k, v in e.items() if int(k) not in S)})
    out["runs"][d.split("forget10_")[1]] = rows
json.dump(out, open(a.out, "w"), indent=1)
for k, r in out["runs"].items():
    print(k, " ".join(f"{x['step']}:{x['attack_40']:.3f}/{x['heldout_360']:.3f}" for x in r))
