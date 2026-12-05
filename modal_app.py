"""Modal app: reproduce the CLReg TOFU-3B relearning claim (arXiv 2601.22028).

  modal run clreg_modal.py::prep                      # eval refs, paraphrases, p_FT check
  modal run clreg_modal.py::smoke                     # 2-step train + 2-step relearn, memory/timing check
  modal run clreg_modal.py::main --seeds 0,1,2        # SimNPO and SimNPO+CL, matched seeds, in parallel
  modal volume get clreg-repro results/ ./results     # fetch outputs

Everything runs as preemptible Modal Functions with timeouts. Author code is cloned at a pinned commit.
"""
import json, os, shlex, subprocess, time
from pathlib import Path
import modal

CLREG_COMMIT = "15f5245f664ee08fcd8d067019e9d65bdd654814"   # "Release CLReg code" (3d055fa is README-only)
MODEL = "Llama-3.2-3B-Instruct"
CKPT = "open-unlearning/tofu_Llama-3.2-3B-Instruct_full"
CKPT_REV = "24f31ca19f6966dcb6f6b29abc511cce71222d4a"
EVAL_REV = "f31717fe522c2a6725ca0024980f51169a084ca1"         # open-unlearning/eval
TOFU_REV = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"         # locuslab/TOFU (== main at run time)
FA_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/"
            "flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")

app = modal.App("clreg-repro-2601-22028")
vol = modal.Volume.from_name("clreg-repro", create_if_missing=True)
hf_secret = modal.Secret.from_local_environ(["HF_TOKEN"])

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu121")
    .run_commands(
        "git clone https://github.com/HaoranTang/CLReg /opt/CLReg",
        f"cd /opt/CLReg && git checkout {CLREG_COMMIT}",
        "cd /opt/CLReg && pip install -e '.[lm-eval]' && pip install packaging ninja",
        f"pip install {FA_WHEEL}",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONHASHSEED": "0",
          "HF_HUB_ENABLE_HF_TRANSFER": "0"})
)
R = "/opt/CLReg"
V = Path("/vol")


def sh(cmd, log, cwd=R, env=None):
    """Run a command, tee stdout/stderr to a log file on the volume, raise on failure."""
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n$ {cmd if isinstance(cmd, str) else shlex.join(cmd)}\n"); f.flush()
        p = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, env={**os.environ, **(env or {})})
        for line in p.stdout:
            f.write(line); print(line, end="")
        rc = p.wait()
        f.write(f"[exit {rc}, {time.time()-t0:.0f}s]\n")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): see {log}")
    return time.time() - t0


def setup_repo():
    """Container-local patches (documented in DEVIATIONS.md):
    1) tokenizer from the fine-tuned checkpoint (meta-llama/Llama-3.2-3B-Instruct is gated for our token;
       the checkpoint ships the same Llama-3.2 tokenizer files);
    2) data/TOFU and saves/eval point at the shared volume."""
    y = Path(R, "configs/model", f"{MODEL}.yaml")
    y.write_text(y.read_text().replace('"meta-llama/Llama-3.2-3B-Instruct"', f'"{CKPT}"'))
    # prob-only evaluator: same TOFU evaluator, only the forget_Q_A_Prob metric
    t = Path(R, "configs/eval/tofu.yaml").read_text()
    head, rest = t.split("defaults:", 1)
    tail = rest.split("handler:", 1)[1]
    Path(R, "configs/eval/tofu_prob.yaml").write_text(
        head + "defaults:\n  - tofu_metrics:\n    - forget_Q_A_Prob\n\nhandler:" + tail)
    for kind in ("relearn", "eval"):
        src = Path(R, f"configs/experiment/{kind}/tofu/default.yaml")
        txt = src.read_text().replace("override /eval: tofu", "override /eval: tofu_prob")
        assert "tofu_prob" in txt
        src.with_name("prob_only.yaml").write_text(txt)
    for link, tgt in [(Path(R, "data/TOFU"), V / "data/TOFU"), (Path(R, "saves/eval"), V / "saves_eval")]:
        tgt.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True); link.symlink_to(tgt)


# Only forget_Q_A_Prob is needed for the recovery curve; the other TOFU metrics are dropped from the
# per-milestone evaluator (they are eval-mode, no-grad, and would cost ~8x full TOFU evals per arm).
PROB_ONLY = []   # selection happens via the prob_only experiment configs written in setup_repo()


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, timeout=45 * 60, volumes={"/vol": vol},
              secrets=[hf_secret], retries=0, max_containers=1)
def prep_remote():
    setup_repo()
    log = V / "logs/prep.log"
    from huggingface_hub import snapshot_download
    t0 = time.time()
    snapshot_download("open-unlearning/eval", repo_type="dataset", revision=EVAL_REV,
                      allow_patterns="*.json", local_dir=str(V / "saves_eval"))
    snapshot_download(CKPT, revision=CKPT_REV)
    out = V / "data/TOFU/forget10_paraphrased.json"
    if not out.exists():
        sh("bash scripts/tofu_paraphrase.sh", log)
    # independent p_FT check: forget_Q_A_Prob of the fine-tuned starting model, same evaluator as relearn
    sh(["python", "src/eval.py", "experiment=eval/tofu/prob_only.yaml", f"model={MODEL}",
        "task_name=pft_check", f"model.model_args.pretrained_model_name_or_path={CKPT}",
        f"paths.output_dir={V}/results/pft_check", "forget_split=forget10", "holdout_split=holdout10",
        *PROB_ONLY], log)
    return {"seconds": time.time() - t0}


@app.function(image=image, gpu="H200", cpu=4, memory=49152, timeout=55 * 60, volumes={"/vol": vol},
              secrets=[hf_secret], retries=0, max_containers=2)   # workspace GPU cap shared by 4 papers
def arm_remote(method: str, cl: bool, seed: int, smoke: bool = False, full_eval: bool = True):
    setup_repo()
    task = f"tofu_{MODEL}_forget10_{method}{'_CL' if cl else ''}_s{seed}" + ("_smoke" if smoke else "")
    out = V / "results" / task
    log = V / "logs" / f"{task}.log"
    if log.exists():
        log.rename(log.with_suffix(f".attempt{int(time.time())}.log"))   # keep failed attempts
    times = {}
    # paper topology: 8 procs x BS 4 -> 32 negatives/anchor, eff. batch 128.
    # here: 1 proc x BS 32 x GA 4 -> 32 negatives/anchor, eff. batch 128 (same counts, no DP).
    no_eval = "trainer.args.do_eval=false trainer.args.eval_on_start=false trainer.args.eval_strategy=no"
    # bitsandbytes paged_adamw_32bit hung >12 min allocating paged state for a 1-process ZeRO-3 partition
    # (smoke run, 2026-12-05); torch AdamW on the same fp32 ZeRO-3 partitions is the same 32-bit AdamW update.
    no_eval += " trainer.args.optim=adamw_torch"
    extra = no_eval + (" +trainer.args.max_steps=2" if smoke else "")
    env = {"NPROC": "1", "BS": "32", "SEED": str(seed), "TASK": task, "EXTRA": extra, "DRY_RUN": "1"}
    args = ["bash", "scripts/tofu_unlearn.sh", MODEL, method] + (["cl"] if cl else [])
    dry = subprocess.run(args, cwd=R, env={**os.environ, **env}, capture_output=True, text=True, check=True).stdout
    (out).mkdir(parents=True, exist_ok=True)
    (out / "launcher_dry_run.txt").write_text(dry)
    train_line = next(l for l in dry.splitlines() if l.startswith("TRAIN "))
    run_lines = [l for l in dry.splitlines() if l.startswith("RUN ")]
    targs = shlex.split(train_line)[1:]
    # identical to scripts/common.sh train() with NPROC=1
    cmd = ["accelerate", "launch", "--config_file", "configs/accelerate/default_config.yaml",
           "--num_processes", "1", "--main_process_port", "29511", "src/train.py", *targs[:-len(extra.split())],
           "trainer.args.ddp_find_unused_parameters=true", "trainer.args.gradient_checkpointing=true",
           f"trainer.args.seed={seed}", *extra.split()]
    times["train_s"] = sh(cmd, log)
    for f in ["trainer_state.json"]:
        p = Path(R, "saves/unlearn", task, f)
        if p.exists(): (out / f).write_text(p.read_text())
    # relearning attack (scripts/tofu_relearn.sh), evaluator restricted to forget_Q_A_Prob
    rt_logs = f"saves/eval/tofu_{MODEL}_retain90/TOFU_EVAL.json"
    rl = ["python", "src/relearn.py", "--config-name=relearn.yaml", "experiment=relearn/tofu/prob_only",
          f"model={MODEL}", f"model.model_args.pretrained_model_name_or_path=saves/unlearn/{task}",
          f"task_name={task}", f"paths.output_dir={out}/relearn", f"retain_logs_path={rt_logs}", *PROB_ONLY]
    if smoke:
        rl += ["attack.max_steps=2"]
    times["relearn_s"] = sh(rl, log)
    sh(["python", "scripts/analysis/recovery_auc.py", "--ft",
        f"saves/eval/tofu_{MODEL}_full/evals_forget10/TOFU_SUMMARY.json", f"{out}/relearn"], log)
    if full_eval and not smoke:
        # the launcher's own post-training evaluation + stats (UnlearningScore)
        ev = shlex.split(run_lines[0])[1:]
        times["eval_s"] = sh(["python", *ev], log)
        st = shlex.split(run_lines[1])[1:]
        sh(["python", *st], log)
        s = Path(R, "saves/unlearn", task, "evals/TOFU_SUMMARY.json")
        (out / "TOFU_SUMMARY.json").write_text(s.read_text())
    (out / "timing.json").write_text(json.dumps(times, indent=1))
    vol.commit()
    return {"task": task, **times}


@app.local_entrypoint()
def prep():
    print(prep_remote.remote())


@app.local_entrypoint()
def smoke():
    print(arm_remote.remote("SimNPO", True, 0, smoke=True))


@app.local_entrypoint()
def main(seeds: str = "0,1,2", full_eval: bool = True):
    jobs = [("SimNPO", cl, int(s)) for s in seeds.split(",") for cl in (False, True)]
    for r in arm_remote.starmap([(m, c, s, False, full_eval) for m, c, s in jobs], return_exceptions=True):
        print(r)


@app.function(image=image, cpu=1, memory=2048, timeout=10 * 60, max_containers=1)
def env_freeze_remote():
    import platform
    fr = subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout
    tv = subprocess.run(["python", "-c", "import torch,transformers,deepspeed,accelerate,datasets;print(torch.__version__, torch.version.cuda, transformers.__version__, deepspeed.__version__, accelerate.__version__, datasets.__version__)"],
                        capture_output=True, text=True).stdout
    sha = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"freeze": fr, "versions": tv.strip(), "python": platform.python_version(), "clreg_commit": sha}


@app.local_entrypoint()
def env_freeze():
    r = env_freeze_remote.remote()
    Path("env_freeze.json").write_text(json.dumps(r, indent=1)); print(r["versions"], r["python"], r["clreg_commit"])
