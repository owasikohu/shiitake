# Kaggle T4 infrastructure probe

Use `notebooks/kaggle_smoke.ipynb` or the equivalent commands below. The probe uses synthetic tensors, a pinned pilot ID file and a small network to exercise forward/backward, gradient accumulation, FP16 scaling and checkpointing. Classifier training and teacher generation are later issues.

## Environment and budget

1. Stage the repo at an exact commit and record the notebook version. Use uv 0.11.26 and Python 3.12 on Linux x86-64. The environment lock pins the complete CPU and CUDA 11.8 dependency sets. Stage the wheels in the uv cache or an attached private dataset if the session lacks internet. Run ingest and validation on CPU.
2. Check the actual Kaggle quota and session limit. Count GPU-enabled notebook **wall time**, including install, idle time, export and retries, once per session. Track the actual quota deductions alongside the session wall estimates. The total plan is 30 h across all phases and the environment allocation is 1 h. The supplied probe config caps an individual GPU session at 0.15 h and reserves a minute for export. Set a smaller cap when the quota is lower.
3. Enable T4 only when ready. Record the actual session start in Unix seconds and the cumulative prior infrastructure GPU-enabled hours. The probe checks CUDA device 0 and uses one card, FP16 autocast and GradScaler. Diagnostics list the driver information, GPU count and VRAM per card, CUDA/PyTorch versions and device precision support. The runner only controls its own process. End the GPU session after export to stop consuming quota. [Kaggle notebook docs](https://www.kaggle.com/docs/notebooks)

## Probe and resume

```sh
uv sync --project notebooks/environment --locked --extra cpu --python 3.12
notebooks/environment/.venv/bin/python notebooks/smoke.py \
  --config notebooks/smoke.json --pilot data/pilot.jsonl --output artifacts/smoke-continuous
```

On Kaggle, install the `t4` extra instead of `cpu`. Use the same command with `--device cuda --session-started UNIX_SECONDS --prior-gpu-hours HOURS` and a run directory under `/kaggle/working`. Supply the real elapsed-session inputs to both the initial run and any resume. The runner logs throughput, peak allocated VRAM, projected probe time and remaining session time. `run.json` records the planned cap and elapsed wall time at exit. Record the observed quota difference after stopping the GPU session, for example as a private CSV with notebook version, run ID, session start/end, task, cap and quota before/after.

For a restart comparison, run with `--stop-after 3` in a new output directory, persist it, then repeat from the same commit and environment with `--resume PATH/checkpoint.pt`. Use another output directory and retain the earlier logs alongside the resumed logs, or copy the entire old run directory first and resume in place. Compare the final checkpoints using `notebooks/compare_checkpoints.py CONTINUOUS RESUMED` with the locked environment. The comparison checks weights, optimizer, scheduler, scaler, RNG state, config, dataset hash and step. Floating tensors use relative tolerance 1e-5 and absolute tolerance 1e-6, with exact comparisons for other values.

Before ending a session, save a Kaggle Notebook version that preserves the run outputs, or explicitly download the checkpoint, config and logs. Resume by attaching that version or the uploaded private dataset, then verify the hashes of the restored files. Keep at least the last known good output version. `/kaggle/working` is session-local. A manual export can only recover through the last exported checkpoint.

Local CPU probe and checkpoint comparison are available. Kaggle T4 execution, cross-kernel artifact restoration, and a real-data minibatch remain acceptance checks for #11. No GPU-enabled session was started in this phase.
