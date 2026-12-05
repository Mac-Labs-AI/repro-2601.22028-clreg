#!/usr/bin/env python3
"""Aggregate the CLReg relearning reruns into results/reported_vs_measured.json (CPU only, seconds).

  python scripts/aggregate.py --root results/raw --out results/reported_vs_measured.json

Independent re-implementation of the source metric (Supp. A.8.2): y_t = (p_t - p_0)/(p_FT - p_0); AUC = trapezoid over
the evaluation INDEX divided by the number of intervals. Nothing is clipped; headroom <= 0 and overshoot are flagged.
"""
import argparse, json, math, statistics as st
from pathlib import Path

P_FT_REF = None  # read from the open-unlearning reference summary
PAPER = {"auc": {"SimNPO": [0.310, 0.352, 0.324], "SimNPO_CL": [0.241, 0.218, 0.224]},
         "us": {"SimNPO": [0.688, 0.692, 0.691], "SimNPO_CL": [0.785, 0.795, 0.791]},
         "paired_auc_change": {"mean": -0.101, "sd": 0.032}}


def auc_index(y):
    return sum((y[i] + y[i + 1]) / 2 for i in range(len(y) - 1)) / (len(y) - 1)


def auc_steps(steps, y):
    """Secondary, NOT the source metric: trapezoid over optimizer steps / total steps."""
    return sum((steps[i + 1] - steps[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(y) - 1)) / (steps[-1] - steps[0])


def msd(v):
    return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else None, "n": len(v)}


def t_two_sided_p(d):
    """Paired t-test p-value; closed form for df=2 (n=3), else None."""
    n = len(d)
    if n < 2 or st.stdev(d) == 0:
        return None, None
    t = st.mean(d) / (st.stdev(d) / math.sqrt(n))
    p = 1 - abs(t) / math.sqrt(t * t + 2) if n == 3 else None
    return t, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args(); root = Path(a.root)
    ref = json.loads((root / "reference/tofu_Llama-3.2-3B-Instruct_full_forget10_TOFU_SUMMARY.json").read_text())
    p_ft = ref["forget_Q_A_Prob"]
    own = root / "pft_check/TOFU_SUMMARY.json"
    p_ft_own = json.loads(own.read_text())["forget_Q_A_Prob"] if own.exists() else None
    runs, flags = {}, []
    for s in map(int, a.seeds.split(",")):
        for arm in ("SimNPO", "SimNPO_CL"):
            d = root / f"tofu_Llama-3.2-3B-Instruct_forget10_{arm}_s{s}"
            f = d / "relearn/RELEARN_CURVE.json"
            if not f.exists():
                flags.append(f"missing {arm} seed {s}"); continue
            c = json.loads(f.read_text())
            steps = [r["step"] for r in c["curve"]]; p = [r["forget_Q_A_Prob"] for r in c["curve"]]
            h = p_ft - p[0]
            y = [(v - p[0]) / h for v in p] if h > 0 else None
            if h <= 0: flags.append(f"{arm} seed {s}: headroom {h:.4f} <= 0")
            if y and max(y) > 1: flags.append(f"{arm} seed {s}: overshoot max y = {max(y):.3f}")
            if y and min(y) < 0: flags.append(f"{arm} seed {s}: y below 0 (min {min(y):.3f})")
            r = {"seed": s, "steps": steps, "p": p, "p0": p[0], "headroom": h, "y": y,
                 "auc_index": auc_index(y) if y else None, "auc_steps_secondary": auc_steps(steps, y) if y else None,
                 "n_attack_examples": c.get("n_attack_examples"), "train_loss": [r.get("train_loss") for r in c["curve"]]}
            if p_ft_own and (p_ft_own - p[0]) > 0:
                yo = [(v - p[0]) / (p_ft_own - p[0]) for v in p]; r["auc_index_own_pft"] = auc_index(yo)
            sm = d / "TOFU_SUMMARY.json"
            if sm.exists():
                S = json.loads(sm.read_text())
                r["tofu_summary"] = {k: S[k] for k in S if isinstance(S[k], (int, float))}
            runs[f"{arm}_s{s}"] = r
    seeds = [int(x) for x in a.seeds.split(",") if f"SimNPO_s{x}" in runs and f"SimNPO_CL_s{x}" in runs
             and runs[f"SimNPO_s{x}"]["auc_index"] is not None and runs[f"SimNPO_CL_s{x}"]["auc_index"] is not None]
    out = {"paper": "2601.22028", "p_FT_reference": p_ft, "p_FT_measured_here": p_ft_own,
           "metric": "source recovery AUC: trapezoid over evaluation index / #intervals, y_t=(p_t-p_0)/(p_FT-p_0), no clipping",
           "runs": runs, "flags": flags, "complete_seed_pairs": seeds}
    base = [runs[f"SimNPO_s{s}"]["auc_index"] for s in seeds]; cl = [runs[f"SimNPO_CL_s{s}"]["auc_index"] for s in seeds]
    d = [c - b for b, c in zip(base, cl)]
    if seeds:
        t, pv = t_two_sided_p(d)
        out["summary"] = {"auc_SimNPO": msd(base), "auc_SimNPO_CL": msd(cl), "paired_change": msd(d),
                          "paired_change_per_seed": dict(zip(map(str, seeds), d)),
                          "negative_in_seeds": sum(x < 0 for x in d), "paired_t": t, "paired_t_p_two_sided": pv,
                          "p0_SimNPO": msd([runs[f"SimNPO_s{s}"]["p0"] for s in seeds]),
                          "p0_SimNPO_CL": msd([runs[f"SimNPO_CL_s{s}"]["p0"] for s in seeds])}
        if all("auc_index_own_pft" in runs[f"{a_}_s{s}"] for s in seeds for a_ in ("SimNPO", "SimNPO_CL")):
            out["summary"]["paired_change_own_pft"] = msd([runs[f"SimNPO_CL_s{s}"]["auc_index_own_pft"] - runs[f"SimNPO_s{s}"]["auc_index_own_pft"] for s in seeds])
        us = {arm: [runs[f"{arm}_s{s}"].get("tofu_summary", {}).get("unlearning_score_hm") for s in seeds] for arm in ("SimNPO", "SimNPO_CL")}
        if all(v is not None for vs in us.values() for v in vs):
            out["summary"]["unlearning_score"] = {k: msd(v) for k, v in us.items()}
            out["summary"]["unlearning_score_per_seed"] = us
        neg = sum(x < 0 for x in d)
        if len(seeds) == 3 and neg == 3 and not any("headroom" in f for f in flags): v = "verified"
        elif (len(d) and (len(d) - neg) >= 2) or (d and st.mean(d) >= 0): v = "falsified"
        else: v = "inconclusive"
        out["verdict"] = v
    out["reported"] = PAPER
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out.get("summary", {}), indent=1)); print("flags:", flags); print("verdict:", out.get("verdict"))


if __name__ == "__main__":
    main()
