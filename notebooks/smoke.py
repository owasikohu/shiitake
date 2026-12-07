"""Bounded infrastructure probe using synthetic tensors and a pinned pilot file."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter, time

import torch


@dataclass(frozen=True)
class Config:
    seed: int
    batch_size: int
    accumulation: int
    max_steps: int
    checkpoint_interval: int
    max_gpu_session_hours: float
    expected_device: str

    def validate(self) -> None:
        if (not 0 < self.max_gpu_session_hours <= 1 or not 1 <= self.max_steps <= 100
                or not 1 <= self.batch_size <= 64 or not 1 <= self.accumulation <= 16
                or not 1 <= self.checkpoint_interval <= self.max_steps):
            raise ValueError("Probe configuration exceeds infrastructure bounds")


def git_revision() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                   cwd=Path(__file__).resolve().parent).strip()


def diagnostics(cuda: bool) -> dict:
    report = {"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
              "gpu_count": torch.cuda.device_count(), "gpus": []}
    if cuda:
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        report["gpus"] = [
            {"name": props.name, "vram_bytes": props.total_memory, "compute_capability": [props.major, props.minor]}
            for index in range(torch.cuda.device_count())
            for props in [torch.cuda.get_device_properties(index)]
        ]
        report.update(fp16=True, native_bf16=torch.cuda.is_bf16_supported(including_emulation=False))
    return report


def atomic_checkpoint(path: Path, state: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    config = Config(**json.loads(args.config.read_bytes()))
    config.validate()
    cuda = args.device == "cuda"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    started = perf_counter()
    deadline = math.inf
    if cuda:
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if config.expected_device not in torch.cuda.get_device_name(0):
            raise ValueError(f"Expected {config.expected_device} at CUDA index 0")
        if args.session_started is None or args.prior_gpu_hours is None:
            raise ValueError("Provide the GPU session start timestamp and prior GPU-enabled hours")
        elapsed = time() - args.session_started
        prior = args.prior_gpu_hours
        if not math.isfinite(elapsed) or elapsed < 0 or not math.isfinite(prior) or not 0 <= prior < 1:
            raise ValueError("Invalid session start or prior infrastructure hours")
        remaining = min(1 - prior, config.max_gpu_session_hours) * 3600 - elapsed
        deadline = started + remaining - 60  # leave time to export and stop the session
        if deadline <= started:
            raise ValueError("Insufficient infrastructure session time remaining")
    device = torch.device("cuda:0" if cuda else "cpu")
    environment = diagnostics(cuda)
    print(json.dumps(environment, indent=2), flush=True)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    torch.set_num_threads(1)
    config_data = vars(config)
    pilot_data = args.pilot.read_bytes()
    pilot = [json.loads(line)["id"] for line in pilot_data.splitlines() if line]
    identity = {"config": config_data, "dataset_sha256": hashlib.sha256(pilot_data).hexdigest(),
                "repo_commit": git_revision(), "device": args.device, "torch": str(torch.__version__),
                "cuda_device": environment["gpus"][0] if cuda else None}
    if not 1 <= len(pilot) <= 300 or len(set(pilot)) != len(pilot):
        raise ValueError("Use a unique, bounded catalog pilot")

    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(),
                                torch.nn.Dropout(.1), torch.nn.Linear(64, len(pilot))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.9)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    step = 0
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "checkpoint.pt"
    if target.exists() and (not args.resume or target.resolve() != args.resume.resolve()):
        raise ValueError("Checkpoint exists in output; use a new output or explicitly resume it")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint identity differs from this run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["torch_rng"])
        random.setstate(checkpoint["python_rng"])
        if cuda:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        step = checkpoint["step"]

    stop_requested = False

    def stop(*_: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    limit = config.max_steps if args.stop_after is None else min(config.max_steps, args.stop_after)
    if not step <= limit or limit < 1:
        raise ValueError("Stop step precedes checkpoint or is invalid")
    records_per_step = config.batch_size * config.accumulation
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def save() -> None:
        atomic_checkpoint(target, {
            "identity": identity, "step": step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
        })

    log_path = args.output / "metrics.jsonl"
    if args.resume and log_path.exists():
        # Discard rows written after the last durable checkpoint.
        retained = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                break
            if event["step"] <= step:
                retained.append(line)
        log_path.write_text("".join(line + "\n" for line in retained), encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as log:
        while step < limit and not stop_requested and perf_counter() < deadline:
            tick = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for _ in range(config.accumulation):
                inputs = torch.randn(config.batch_size, 32, device=device)
                labels = torch.randint(len(pilot), (config.batch_size,), device=device)
                with torch.autocast(device.type, torch.float16, enabled=cuda):
                    loss = torch.nn.functional.cross_entropy(model(inputs), labels)
                losses.append(loss.detach())
                scaler.scale(loss / config.accumulation).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            step += 1
            mean_loss = torch.stack(losses).mean().item()
            duration = perf_counter() - tick
            metrics = {
                "step": step, "loss": mean_loss, "records_per_second": records_per_step / duration,
                "estimated_probe_seconds_remaining": duration * (config.max_steps - step),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if cuda else 0,
                "runner_seconds": perf_counter() - started,
                "remaining_session_seconds_before_export": max(0, deadline - perf_counter()) if cuda else None,
            }
            line = json.dumps(metrics)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if step % config.checkpoint_interval == 0:
                save()
    save()
    (args.output / "run.json").write_text(json.dumps({
        "identity": identity, "step": step, "diagnostics": environment,
        "planned_total_gpu_hours": 30, "planned_infrastructure_gpu_hours": 1,
        "prior_infrastructure_gpu_hours": args.prior_gpu_hours,
        "session_elapsed_hours_at_runner_exit": (time() - args.session_started) / 3600 if cuda else 0,
        "actual_kaggle_quota_deduction_hours": None,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--session-started", type=float, help="GPU-enabled session start as Unix seconds")
    parser.add_argument("--prior-gpu-hours", type=float, help="Prior GPU-enabled infrastructure wall hours")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
