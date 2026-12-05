#!/usr/bin/env bash
# End-to-end rerun of the CLReg relearning claim (arXiv 2601.22028) on Modal.
# Needs: a Modal account (`modal token new` or MODAL_TOKEN_ID/MODAL_TOKEN_SECRET) and HF_TOKEN with access to
# meta-llama/Llama-3.1-8B-Instruct (paraphrase generator). Budget seen in our run: see results/cost.json.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -q "modal==1.7.0"
modal run modal_app.py::prep                 # eval references, TOFU paraphrases (8B), p_FT cross-check   (L40S)
modal run modal_app.py::smoke                # 2 train + 2 relearn steps                                   (H200)
modal run modal_app.py::main --seeds 0,1,2   # SimNPO and SimNPO+CLReg x 3 seeds, train -> relearn -> eval (H200, <=2 at once)
mkdir -p results/raw
modal volume get --force clreg-repro results results/raw_tmp && cp -r results/raw_tmp/results/* results/raw/ 2>/dev/null || true
python scripts/aggregate.py --root results/raw --out results/reported_vs_measured.json
