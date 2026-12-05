# Platform

All GPU work ran as preemptible Modal Functions (no Sandboxes), app `clreg-repro-2601-22028`.

| Step | GPU | CPU / RAM requested | Timeout |
|---|---|---|---|
| prep: eval references, paraphrases (Llama-3.1-8B-Instruct), p_FT check | 1x NVIDIA L40S (48 GB) | 4 cores / 32 GiB | 45 min |
| smoke, and each of the 6 arms (train, relearn, full TOFU eval) | 1x NVIDIA H200 (141 GB) | 4 cores / 48 GiB | 55 min |

At most 2 arms ran at once (workspace GPU cap shared with other reproductions).

Image: `nvidia/cuda:12.1.1-devel-ubuntu22.04` + Python 3.11.17; torch 2.4.1+cu121 (CUDA 12.1), transformers 4.45.1, deepspeed 0.15.4,
accelerate 0.34.2, datasets 3.0.1, flash-attn 2.6.3 (prebuilt wheel). These match the versions the authors list
(torch 2.4.1 / CUDA 12.1, transformers 4.45.1, datasets 3.0.1, accelerate 0.34.2, deepspeed 0.15.4). Full list:
`requirements.lock.txt` (`pip freeze` inside the image).

Author code: `HaoranTang/CLReg` at `15f5245f664ee08fcd8d067019e9d65bdd654814`, installed with `pip install -e '.[lm-eval]'`.
