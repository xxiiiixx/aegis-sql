"""Start the AegisSQL API and Next.js workbench together for local development."""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
POLL_INTERVAL = 0.1
SHUTDOWN_TIMEOUT = 5.0
API_HEALTH_URL = "http://127.0.0.1:8000/health"
API_HEALTH_REQUEST_TIMEOUT = 0.5
API_READY_TIMEOUT = 30.0


@dataclass(frozen=True)
class Service:
    """Describe one local development service."""

    name: str
    command: tuple[str, ...]
    cwd: Path


def build_services(repo_root: Path = REPO_ROOT) -> tuple[Service, Service]:
    """Build commands from the repository location, not the caller's directory."""
    root = repo_root.resolve()
    return (
        Service("API", ("uv", "run", "aegis-sql"), root),
        Service("WEB", ("npm", "run", "dev"), root / "frontend"),
    )


def check_requirements(services: Sequence[Service]) -> None:
    """Fail early when a required executable is not available on PATH."""
    missing = [
        executable
        for executable in dict.fromkeys(service.command[0] for service in services)
        if shutil.which(executable) is None
    ]
    if missing:
        raise RuntimeError(
            f"Missing required command(s): {', '.join(missing)}. "
            "Install uv and Node.js (npm), then try again."
        )


def _read_output(
    service_name: str,
    stream: TextIO,
    output: queue.Queue[tuple[str, str]],
) -> None:
    """Forward child output to the main thread so log lines can be labelled."""
    try:
        for line in stream:
            output.put((service_name, line.rstrip("\r\n")))
    finally:
        stream.close()


def _drain_output(output: queue.Queue[tuple[str, str]]) -> None:
    while True:
        try:
            service_name, line = output.get_nowait()
        except queue.Empty:
            return
        print(f"[{service_name}] {line}", flush=True)


def _signal_process_group(process_group_id: int, signum: int) -> None:
    """Signal the whole service group, including npm/uv child processes."""
    try:
        os.killpg(process_group_id, signum)
    except ProcessLookupError:
        pass


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_processes(
    processes: Sequence[subprocess.Popen[str]],
    timeout: float = SHUTDOWN_TIMEOUT,
) -> None:
    """Stop every service group gracefully, then force-stop groups that remain."""
    if not processes:
        return

    for process in processes:
        _signal_process_group(process.pid, signal.SIGTERM)

    deadline = time.monotonic() + timeout
    while True:
        for process in processes:
            process.poll()

        remaining = [
            process.pid for process in processes if _process_group_exists(process.pid)
        ]
        if not remaining or time.monotonic() >= deadline:
            break
        time.sleep(min(POLL_INTERVAL, max(0.0, deadline - time.monotonic())))

    for process_group_id in remaining:
        _signal_process_group(process_group_id, signal.SIGKILL)

    for process in processes:
        process.wait()


def wait_for_api_ready(
    process: subprocess.Popen[str],
    output: queue.Queue[tuple[str, str]],
    stop_requested: threading.Event,
    timeout: float = API_READY_TIMEOUT,
) -> bool:
    """Wait for FastAPI startup, including its PostgreSQL connection pool, to finish.
    输入: process（API 子进程）, output（API 日志队列）, stop_requested（退出信号）, timeout（等待上限）
    输出: /health 返回 status=ok 时为 True；进程退出、超时或收到停止信号时为 False
    步骤:
      ├─ 1. 轮询本机 /health，并持续输出 API 日志
      ├─ 2. 检查 API 是否提前退出，或用户是否按下 Ctrl+C
      └─ 3. 超时后返回 False，阻止前端启动
    """
    deadline = time.monotonic() + timeout
    while not stop_requested.is_set():
        _drain_output(output)
        if process.poll() is not None:
            return False

        try:
            with urlopen(API_HEALTH_URL, timeout=API_HEALTH_REQUEST_TIMEOUT) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if (
                response.status == 200
                and isinstance(payload, dict)
                and payload.get("status") == "ok"
            ):
                _drain_output(output)
                return process.poll() is None
        except (OSError, TimeoutError, ValueError):
            pass

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        stop_requested.wait(min(POLL_INTERVAL, remaining))

    return False


def run_services(services: Sequence[Service]) -> int:
    """Run both services and stop the other whenever one exits or startup fails."""
    if os.name != "posix":
        print(
            "The development runner currently supports macOS and Linux only.",
            file=sys.stderr,
        )
        return 1

    try:
        check_requirements(services)
    except RuntimeError as error:
        print(f"[AegisSQL] {error}", file=sys.stderr)
        return 1

    output: queue.Queue[tuple[str, str]] = queue.Queue()
    processes: list[subprocess.Popen[str]] = []
    readers: list[threading.Thread] = []
    stop_requested = threading.Event()
    received_signals: list[int] = []
    previous_handlers: dict[int, object] = {}

    def request_stop(signum: int, _frame: object) -> None:
        if not received_signals:
            received_signals.append(signum)
        stop_requested.set()

    exit_code = 0
    current_service: Service | None = None

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_stop)

        for service in services:
            if stop_requested.is_set():
                break

            current_service = service
            print(
                f"[AegisSQL] Starting {service.name}: {' '.join(service.command)}",
                flush=True,
            )
            process = subprocess.Popen(
                service.command,
                cwd=service.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
            processes.append(process)

            if process.stdout is None:
                raise RuntimeError(f"{service.name} did not provide an output stream.")

            reader = threading.Thread(
                target=_read_output,
                args=(service.name, process.stdout, output),
                name=f"{service.name.lower()}-log-reader",
                daemon=True,
            )
            reader.start()
            readers.append(reader)

            if service.name == "API":
                print("[AegisSQL] Waiting for API readiness...", flush=True)
                if not wait_for_api_ready(process, output, stop_requested):
                    return_code = process.poll()
                    if not stop_requested.is_set():
                        if return_code is not None:
                            print(
                                "[AegisSQL] API exited before becoming ready. "
                                "Check PostgreSQL / PG_DSN, LLM_API_KEY, and API logs.",
                                file=sys.stderr,
                            )
                            exit_code = return_code if return_code != 0 else 1
                            if return_code < 0:
                                exit_code = 128 - return_code
                        else:
                            print(
                                f"[AegisSQL] API did not become ready within "
                                f"{API_READY_TIMEOUT:g} seconds. Check PostgreSQL / "
                                "PG_DSN, LLM_API_KEY, and API logs.",
                                file=sys.stderr,
                            )
                            exit_code = 1
                    stop_requested.set()
                    break
                print("[AegisSQL] API is ready.", flush=True)

        if len(processes) == len(services) and not stop_requested.is_set():
            print(
                "[AegisSQL] API and Web are running. Press Ctrl+C to stop.",
                flush=True,
            )

        while not stop_requested.is_set():
            _drain_output(output)

            for service, process in zip(services, processes, strict=False):
                return_code = process.poll()
                if return_code is not None:
                    print(
                        f"[AegisSQL] {service.name} exited with code {return_code}.",
                        flush=True,
                    )
                    exit_code = return_code if return_code >= 0 else 128 - return_code
                    stop_requested.set()
                    break

            if not stop_requested.is_set():
                stop_requested.wait(POLL_INTERVAL)

        if received_signals:
            exit_code = 128 + received_signals[0]

    except OSError as error:
        service_name = current_service.name if current_service else "service"
        print(f"[AegisSQL] Failed to start {service_name}: {error}", file=sys.stderr)
        exit_code = 1
        stop_requested.set()
    except RuntimeError as error:
        print(f"[AegisSQL] {error}", file=sys.stderr)
        exit_code = 1
        stop_requested.set()
    finally:
        if processes:
            for service, _process in reversed(list(zip(services, processes, strict=False))):
                print(f"[AegisSQL] Stopping {service.name}...", flush=True)
            stop_processes(processes)

        for reader in readers:
            reader.join(timeout=1.0)
        _drain_output(output)

        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

        if processes:
            print("[AegisSQL] All services stopped.", flush=True)

    return exit_code


def main() -> int:
    """Resolve the repository root and start the local development services."""
    return run_services(build_services())


if __name__ == "__main__":
    raise SystemExit(main())
