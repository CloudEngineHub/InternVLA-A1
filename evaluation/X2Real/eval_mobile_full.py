#!/usr/bin/env python3
"""Run the full public X2Real Mobile ID suite (3 tasks x 40 episodes = 120 episodes).

Runs one isolated Policy Space server + ManaEnv simulator per worker across the
requested GPUs with the official X2Real Table 2 90s ID budget (2,700 steps at 30 Hz),
supports ``--resume --run-dir PATH``, and writes ``mobile_summary.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.X2Real.eval_report import build_report, format_summary_text, inspect_case, write_report

BOARD = "quanta_x1_mobile"
DEFAULT_CHECKPOINT = "InternRobotics/SageVLA-A2-X2Real-Mobile"


def parse_gpus(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPUs must be comma-separated non-negative indices") from exc
    if not result or any(i < 0 for i in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("GPU indices must be non-negative and unique")
    return result


def resolve_x2real_root(raw: str | None) -> Path:
    candidates = []
    if raw:
        candidates.append(Path(raw).expanduser())
    if os.environ.get("X2REAL_ROOT"):
        candidates.append(Path(os.environ["X2REAL_ROOT"]).expanduser())
    candidates.extend([REPO_ROOT / "third_party/x2real", REPO_ROOT.parent / "x2real"])
    for path in candidates:
        if (path / "manaenv/scripts/x2real_eval.py").is_file():
            return path.resolve()
    raise FileNotFoundError("Could not locate X2Real checkout; pass --x2real-root or set X2REAL_ROOT")


def get_cases(x2real: Path) -> list[dict]:
    sys.path.insert(0, str(x2real))
    from manaenv.scripts.x2real_eval import load_eval_cases

    cases = [dataclasses.asdict(case) for case in load_eval_cases(BOARD)]
    if len(cases) != 3 or len({case["env"] for case in cases}) != 3:
        raise ValueError(f"Expected 3 unique official mobile ID cases, got {len(cases)}")
    return cases


def port_available(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def terminate(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    except ProcessLookupError:
        pass


def wait_ready(proc: subprocess.Popen, port: int, stop: threading.Event, timeout: int) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not stop.is_set():
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            stop.wait(2)
    return False


def run_worker(
    gpu: int,
    slot: int,
    port: int,
    tasks: queue.Queue,
    run_dir: Path,
    checkpoint: str,
    x2real: Path,
    num_episodes: int,
    timeout_s: int,
    seed: int,
    stop: threading.Event,
    startup_timeout: int,
    startup_delay: int = 0,
) -> list[str]:
    worker_id = f"gpu{gpu}_worker{slot}"
    logs = run_dir / "logs" / worker_id
    logs.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    if startup_delay and stop.wait(startup_delay):
        return [f"{worker_id}: stopped before startup"]

    service = None
    service_env = os.environ.copy()
    service_env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(gpu),
        X2REAL_DEVICE="cuda:0",
        X2REAL_CHECKPOINT=checkpoint,
        X2REAL_HOST="127.0.0.1",
        X2REAL_PORT=str(port),
    )
    sim_env = os.environ.copy()
    sim_env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(gpu),
        X2REAL_ROOT=str(x2real),
    )
    try:
        with (logs / "model.log").open("a", buffering=1) as log:
            print(f"[{worker_id}] starting mobile policy service on 127.0.0.1:{port}", flush=True)
            service = subprocess.Popen(
                ["bash", str(HERE / "serve_mobile.sh")],
                env=service_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            if not wait_ready(service, port, stop, startup_timeout):
                failures.append(f"{worker_id}: model service failed to start; see {logs / 'model.log'}")
                return failures
            while not stop.is_set():
                try:
                    case = tasks.get_nowait()
                except queue.Empty:
                    break
                env_name = case["env"]
                try:
                    result = inspect_case(run_dir, case, target_episodes=num_episodes)
                    if result["status"] == "complete":
                        print(f"[{worker_id}] already complete: {env_name}", flush=True)
                        continue
                    if result["status"] == "invalid":
                        failures.append(f"{env_name}: cannot safely resume: {result['errors']}")
                        continue
                    if service.poll() is not None:
                        failures.append(f"{worker_id}: model service stopped; task {env_name} not run")
                        break
                    case_dir = run_dir / "cases" / env_name
                    case_dir.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        "bash",
                        str(HERE / "eval_mobile.sh"),
                        "--board",
                        BOARD,
                        "--env",
                        env_name,
                        "--seed",
                        str(seed),
                        "--num-episodes",
                        str(num_episodes),
                        "--timeout-s",
                        str(timeout_s),
                        "--save-path",
                        str(case_dir),
                        "--resume",
                        "--server-address",
                        "127.0.0.1",
                        "--server-port",
                        str(port),
                        "--device",
                        "cuda:0",
                        f"--kit_args=--/renderer/activeGpu={gpu} --/physics/cudaDevice=0 "
                        "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
                    ]
                    print(f"[{worker_id}] {env_name}: {result['completed_episodes']}/{num_episodes}", flush=True)
                    with (logs / f"{env_name}.log").open("a", buffering=1) as eval_log:
                        proc = subprocess.Popen(
                            cmd,
                            env=sim_env,
                            stdout=eval_log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        try:
                            while proc.poll() is None and not stop.wait(2):
                                if service.poll() is not None:
                                    failures.append(f"{env_name}: model service stopped")
                                    break
                        finally:
                            terminate(proc)
                        if stop.is_set():
                            failures.append(f"{env_name}: interrupted")
                            break
                        checked = inspect_case(run_dir, case, target_episodes=num_episodes)
                        if proc.returncode != 0 or checked["status"] != "complete":
                            failures.append(
                                f"{env_name}: exit={proc.returncode}, status={checked['status']}, "
                                f"episodes={checked['completed_episodes']}/{num_episodes}, "
                                f"errors={checked['errors']}; log={logs / (env_name + '.log')}"
                            )
                        else:
                            print(
                                f"[{worker_id}] finished {env_name}: success={checked['success_count']}/{num_episodes}",
                                flush=True,
                            )
                except Exception as exc:
                    failures.append(f"{env_name}: {type(exc).__name__}: {exc}")
                finally:
                    tasks.task_done()
    finally:
        terminate(service)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0"))
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=18201)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--startup-stagger", type=int, default=25)
    parser.add_argument("--checkpoint", default=os.environ.get("X2REAL_CHECKPOINT", DEFAULT_CHECKPOINT))
    parser.add_argument("--x2real-root", default=None)
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--timeout-s", type=int, default=90, help="Matches X2Real Table 2 ID 90s budget")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, help="Output directory; required with --resume")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Print the 3 official cases without running")
    args = parser.parse_args()

    if args.workers_per_gpu < 1 or args.startup_timeout < 1 or args.startup_stagger < 0 or args.num_episodes < 1:
        parser.error("Invalid positive/non-negative numeric argument")
    if args.resume and args.run_dir is None:
        parser.error("--resume requires --run-dir")

    count = len(args.gpus) * args.workers_per_gpu
    if args.base_port < 1 or args.base_port + count - 1 > 65535:
        parser.error("Invalid port range")

    root = resolve_x2real_root(args.x2real_root)
    cases = get_cases(root)
    if args.plan:
        print(
            json.dumps(
                {
                    "board": BOARD,
                    "split": "id",
                    "checkpoint": args.checkpoint,
                    "case_count": len(cases),
                    "episodes_per_case": args.num_episodes,
                    "timeout_s": args.timeout_s,
                    "seed": args.seed,
                    "gpus": args.gpus,
                    "workers": count,
                    "cases": [c["env"] for c in cases],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    run_dir = (
        args.run_dir
        or REPO_ROOT / "outputs/x2real/mobile" / (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_full_id")
    ).expanduser().resolve()
    manifest_path = run_dir / "manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest for resume: {manifest_path}")
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError(f"Output directory is not empty: {run_dir}; pass --resume to continue")
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "board": BOARD,
            "split": "id",
            "checkpoint": args.checkpoint,
            "x2real_root": str(root),
            "episodes_per_case": args.num_episodes,
            "timeout_s": args.timeout_s,
            "seed": args.seed,
            "language_mode": os.environ.get("X2REAL_LANGUAGE_MODE", "auto"),
            "inference_order": os.environ.get("X2REAL_INFERENCE_ORDER", "auto"),
            "cases": cases,
        }
        with manifest_path.open("x", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    lock = (run_dir / ".run.lock").open("a")
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is already running in {run_dir}") from exc

        pending = [c for c in cases if inspect_case(run_dir, c, target_episodes=args.num_episodes)["status"] != "complete"]
        if not pending:
            report = build_report(run_dir, cases, target_episodes=args.num_episodes)
            write_report(run_dir / "mobile_summary.json", report)
            print(format_summary_text(report))
            return 0

        ports = list(range(args.base_port, args.base_port + count))
        occupied = [p for p in ports if not port_available(p)]
        if occupied:
            raise RuntimeError(f"Worker ports already in use: {occupied}; choose another --base-port")

        tasks: queue.Queue = queue.Queue()
        for case in pending:
            tasks.put(case)

        stop = threading.Event()
        old_handlers = {}

        def _handle_stop(signum, _frame):
            print(f"Received signal {signum}; stopping workers cleanly (resume with --resume --run-dir {run_dir}).", flush=True)
            stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, _handle_stop)

        print(f"Run directory: {run_dir}\nGPUs: {args.gpus} (workers={count}); pending cases: {len(pending)}", flush=True)
        threads: list[threading.Thread] = []
        failures: list[str] = []
        failure_lock = threading.Lock()

        def _start(gpu: int, slot: int, port: int, delay: int) -> None:
            try:
                errs = run_worker(
                    gpu,
                    slot,
                    port,
                    tasks,
                    run_dir,
                    args.checkpoint,
                    root,
                    args.num_episodes,
                    args.timeout_s,
                    args.seed,
                    stop,
                    args.startup_timeout,
                    delay,
                )
            except Exception as exc:
                errs = [f"gpu{gpu}_worker{slot}: {type(exc).__name__}: {exc}"]
            with failure_lock:
                failures.extend(errs)

        for i in range(count):
            t = threading.Thread(
                target=_start,
                args=(args.gpus[i // args.workers_per_gpu], i % args.workers_per_gpu, ports[i], i * args.startup_stagger),
                daemon=False,
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        for sig, old in old_handlers.items():
            signal.signal(sig, old)

        report = build_report(run_dir, cases, target_episodes=args.num_episodes)
        report["worker_errors"] = failures
        write_report(run_dir / "mobile_summary.json", report)
        print(format_summary_text(report))
        for err in failures:
            print("ERROR:", err, file=sys.stderr)
        print(f"Summary: {run_dir / 'mobile_summary.json'}")
        return 0 if report["complete"] and not failures and not stop.is_set() else 1
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
