# Deviations from the paper's protocol (arXiv 2601.22028, Table 11 / Supp. A.8.2)

Everything else (method hyperparameters, data, starting checkpoint, attack, metric) is the authors' own code and
launcher settings at `HaoranTang/CLReg@15f5245`.

| # | What | Paper / author code | This rerun | Expected effect |
|---|---|---|---|---|
| 1 | Code commit | claim card pins `3d055fa` | `15f5245` ("Release CLReg code", 2026-12-03). `3d055fa` contains only a README ("Code available soon"). | none: `15f5245` is the first commit with code |
| 2 | Topology | 8 GPUs x batch 4 x grad-accum 4 (effective batch 128; 32 contrastive negatives per anchor, all-gathered, no gradient) | 1 H200 x batch 32 x grad-accum 4 (effective batch 128; 32 negatives per anchor). The all-gather still runs (world size 1), so negatives stay gradient-free as in the paper. Same 30 optimizer steps. | small; the README warns that numbers will not match exactly on other topologies |
| 3 | Optimizer implementation | `paged_adamw_32bit` (bitsandbytes) | `adamw_torch` (same 32-bit AdamW update, same lr / weight decay / schedule). The paged optimizer hung for 12+ minutes while allocating its state for a 1-process ZeRO-3 partition (`logs/..._smoke_attempt1_hung.log`). | small numerical differences |
| 4 | In-training evaluation | `do_eval`/`eval_on_start`/`eval_strategy=epoch` are set, but the trainer skips custom evaluators when more than one process runs, so in the paper's 8-process setup it never ran | turned off (`do_eval=false`, `eval_on_start=false`, `eval_strategy=no`) | none on training (evaluation is no-grad); saves ~11 full TOFU evaluations per run |
| 5 | Relearning-time evaluator | full TOFU evaluator at each of the 8 checkpoints | same `TOFUEvaluator`, restricted to `forget_Q_A_Prob` (the only metric the recovery AUC uses) via a copied config (`eval/tofu_prob.yaml`) | none on the metric; the dropped metrics are no-grad eval |
| 6 | Tokenizer source | `meta-llama/Llama-3.2-3B-Instruct` (gated; our token has no access) | the tokenizer shipped in `open-unlearning/tofu_Llama-3.2-3B-Instruct_full@24f31ca` | none expected (same Llama-3.2 tokenizer files) |
| 7 | Paraphrase positives | authors' file (sampled at temperature 0.9, not released) | regenerated with the authors' `scripts/tofu_paraphrase.sh` and Llama-3.1-8B-Instruct; 400 questions x 5 (`results/forget10_paraphrased.json`) | the README says regenerated files give slightly different numbers |
| 8 | Hardware / software | H100, torch 2.4.1, transformers 4.45.1, deepspeed 0.15.4 | H200 (training) and L40S (paraphrases), same library versions (`env/`) | small numerical differences |

Not reproduced (out of scope for this claim): the GradDiff and NPO relearning columns of Table 5b, the 8B model,
MUSE / WMDP, and Table 14 (output coherence).

`p_FT` is the open-unlearning reference value 0.95096 used by the authors' `recovery_auc.py`. We also measured it on
the same checkpoint with the same evaluator: 0.95094 (`results/raw/pft_check/`). Recomputing every AUC with our own
p_FT changes the paired effect by less than 0.00001.
