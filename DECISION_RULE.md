# Verdict rule (written 2026-12-05 1:30 PM ET, before any full run finished)

Claim: in matched TOFU Llama-3.2-3B reruns, SimNPO+CLReg slows recovery of forgotten-answer probability over the
fixed 64-step relearning protocol, across three seeds (paper: paired recovery-AUC change -0.101 ± 0.032, negative in
every seed).

Metric: source recovery AUC (trapezoid over evaluation index t = 0,1,2,4,8,16,32,64, divided by 7 intervals),
y_t = (p_t - p_0) / (p_FT - p_0), p_FT = forget_Q_A_Prob of the fine-tuned starting model (open-unlearning/eval
reference value; our own measurement of p_FT is reported as a cross-check). No clipping; negative headroom and
overshoot (y_t > 1) are flagged, not removed.

- **Verified**: all three completed seed pairs have AUC(SimNPO+CL) < AUC(SimNPO) (paired change < 0 in 3 of 3).
- **Falsified**: paired change >= 0 in 2 or more of the 3 seeds, or a mean paired change >= 0.
- **Inconclusive**: anything else (for example 2 of 3 negative with a negative mean, missing seeds, or a seed pair
  whose headroom p_FT - p_0 is not positive).

Magnitude is reported separately against the paper (per-seed AUCs, means, sample SDs, paired change) and does not
change the direction verdict; a large magnitude gap is called out in the verdict text.
