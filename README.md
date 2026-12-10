# Reproduction: Contrastive Representation Shaping for LLM Unlearning

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2601.22028](https://arxiv.org/abs/2601.22028) by Haoran Tang and Rajiv Khanna. Author code:
[HaoranTang/CLReg](https://github.com/HaoranTang/CLReg) at `15f5245` (the claim card's `3d055fa` is README-only).

**Status: reproduced (verified).** In three matched TOFU Llama-3.2-3B reruns on Modal, SimNPO + CLReg has a lower normalized
recovery AUC than SimNPO under the fixed 64-step relearning attack in every seed: paired change −0.088 ± 0.007
(paper −0.101 ± 0.032). Absolute AUCs: SimNPO 0.261 ± 0.008 (paper 0.329 ± 0.021), +CL 0.173 ± 0.001
(paper 0.228 ± 0.012). Modal spend: $5.72 including failed attempts.

## Links

- Hugging Face Space (private): [mackenzietechdocs/repro-2601.22028-clreg](https://huggingface.co/spaces/mackenzietechdocs/repro-2601.22028-clreg)
- Traces dataset (private): [mackenzietechdocs/repro-2601.22028-clreg-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2601.22028-clreg-traces)
- Explainer Space (private): [mackenzietechdocs/explainer-2601.22028-clreg](https://huggingface.co/spaces/mackenzietechdocs/explainer-2601.22028-clreg)
- Hub index (private): [Mac-Labs-AI/neurips-2026-reproductions](https://github.com/Mac-Labs-AI/neurips-2026-reproductions)

## Layout

| Path | Contents |
|---|---|
| `run.sh`, `modal_app.py` | the whole pipeline on Modal (prep, smoke, 6 arms, aggregation) |
| `DECISION_RULE.md` | verdict rule, written before the full runs finished |
| `DEVIATIONS.md` | every difference from the paper's protocol |
| `scripts/aggregate.py` | recovery AUC, paired statistics and verdict from the raw curves (stdlib only) |
| `scripts/split_attack_heldout.py` | attack (40) vs held-out (360) split of each checkpoint (needs torch, CPU) |
| `env/` | `pip freeze` of the Modal image and platform notes |
| `results/reported_vs_measured.json` | all numbers, per run and summarized, with the paper's values |
| `results/curves/<arm>_s<seed>/` | relearning curve, full TOFU summary, timing and the exact launcher command of each run |
| `results/forget10_paraphrased.json` | regenerated CLReg positives (400 × 5) |
| `explainer/` | source of the explainer page (`index.html.template` + `data.json`) |

Per-example evaluation dumps live in the Space (`results/raw/`); full logs live in the Space (`logs/`) and the traces
dataset. Checkpoints were not kept.
