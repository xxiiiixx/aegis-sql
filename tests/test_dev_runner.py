"""Tests for the local development process runner."""

from __future__ import annotations

import importlib.util
import io
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "dev.py"
MODULE_SPEC = importlib.util.spec_from_file_location("aegis_dev_runner", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError("Could not load scripts/dev.py for tests.")
dev = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dev
MODULE_SPEC.loader.exec_module(dev)


def test_build_services_uses_repository_root(tmp_path: Path) -> None:
    services = dev.build_services(tmp_path)

    assert services == (
        dev.Service("API", ("uv", "run", "aegis-sql"), tmp_path.resolve()),
        dev.Service("WEB", ("npm", "run", "dev"), tmp_path.resolve() / "frontend"),
    )


def test_check_requirements_reports_missing_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    services = dev.build_services(Path("/repo"))
    monkeypatch.setattr(dev.shutil, "which", lambda name: None if name == "npm" else "/usr/bin/uv")

    with pytest.raises(RuntimeError, match="npm"):
        dev.check_requirements(services)


def test_wait_for_api_ready_accepts_successful_health_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HealthyResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return b'{"status":"ok"}'

    process = SimpleNamespace(poll=Mock(return_value=None))
    monkeypatch.setattr(dev, "urlopen", lambda *_args, **_kwargs: HealthyResponse())

    assert dev.wait_for_api_ready(
        process,
        dev.queue.Queue(),
        dev.threading.Event(),
        timeout=1,
    )


def test_wait_for_api_ready_stops_when_api_process_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = SimpleNamespace(poll=Mock(return_value=1))
    monkeypatch.setattr(
        dev,
        "urlopen",
        Mock(side_effect=AssertionError("health check must not run after process exit")),
    )

    assert not dev.wait_for_api_ready(
        process,
        dev.queue.Queue(),
        dev.threading.Event(),
        timeout=1,
    )


def test_wait_for_api_ready_returns_false_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StartingResponse:
        status = 503

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return b'{"status":"starting"}'

    process = SimpleNamespace(poll=Mock(return_value=None))
    monkeypatch.setattr(dev, "urlopen", lambda *_args, **_kwargs: StartingResponse())

    assert not dev.wait_for_api_ready(
        process,
        dev.queue.Queue(),
        dev.threading.Event(),
        timeout=0,
    )


def test_stop_processes_sends_sigterm_and_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    process = SimpleNamespace(pid=12345, poll=Mock(return_value=0), wait=Mock())
    sent_signals: list[tuple[int, int]] = []
    monkeypatch.setattr(
        dev,
        "_signal_process_group",
        lambda process_group_id, signum: sent_signals.append((process_group_id, signum)),
    )
    monkeypatch.setattr(dev, "_process_group_exists", lambda _process_group_id: False)

    dev.stop_processes([process], timeout=0)

    assert sent_signals == [(12345, signal.SIGTERM)]
    process.wait.assert_called_once_with()


def test_stop_processes_escalates_to_sigkill(monkeypatch: pytest.MonkeyPatch) -> None:
    process = SimpleNamespace(pid=23456, poll=Mock(return_value=0), wait=Mock())
    sent_signals: list[tuple[int, int]] = []
    monkeypatch.setattr(
        dev,
        "_signal_process_group",
        lambda process_group_id, signum: sent_signals.append((process_group_id, signum)),
    )
    monkeypatch.setattr(dev, "_process_group_exists", lambda _process_group_id: True)

    dev.stop_processes([process], timeout=0)

    assert sent_signals == [
        (23456, signal.SIGTERM),
        (23456, signal.SIGKILL),
    ]
    process.wait.assert_called_once_with()


def test_runner_does_not_start_web_when_api_is_not_ready(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = (
        dev.Service("API", ("uv", "run", "aegis-sql"), Path("/repo")),
        dev.Service("WEB", ("npm", "run", "dev"), Path("/repo/frontend")),
    )
    api_process = SimpleNamespace(
        pid=67890,
        stdout=io.StringIO("PostgreSQL connection refused\n"),
        poll=Mock(return_value=None),
        wait=Mock(),
    )
    sent_signals: list[tuple[int, int]] = []

    monkeypatch.setattr(dev.shutil, "which", lambda _name: "/usr/bin/tool")
    popen = Mock(return_value=api_process)
    monkeypatch.setattr(dev.subprocess, "Popen", popen)
    monkeypatch.setattr(dev, "wait_for_api_ready", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        dev,
        "_signal_process_group",
        lambda process_group_id, signum: sent_signals.append((process_group_id, signum)),
    )
    monkeypatch.setattr(dev, "_process_group_exists", lambda _process_group_id: False)

    assert dev.run_services(services) == 1

    popen.assert_called_once()
    assert sent_signals == [(67890, signal.SIGTERM)]
    api_process.wait.assert_called_once_with()
    output = capsys.readouterr()
    assert "PostgreSQL / PG_DSN" in output.err
    assert "Starting WEB" not in output.out


def test_runner_stops_started_service_when_next_service_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    services = (
        dev.Service("API", ("uv", "run", "aegis-sql"), Path("/repo")),
        dev.Service("WEB", ("npm", "run", "dev"), Path("/repo/frontend")),
    )
    process = SimpleNamespace(
        pid=34567,
        stdout=io.StringIO("API ready\n"),
        poll=Mock(return_value=0),
        wait=Mock(),
    )
    sent_signals: list[tuple[int, int]] = []

    monkeypatch.setattr(dev.shutil, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setattr(dev, "wait_for_api_ready", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        dev.subprocess,
        "Popen",
        Mock(side_effect=[process, FileNotFoundError("npm not found")]),
    )
    monkeypatch.setattr(
        dev,
        "_signal_process_group",
        lambda process_group_id, signum: sent_signals.append((process_group_id, signum)),
    )
    monkeypatch.setattr(dev, "_process_group_exists", lambda _process_group_id: False)

    assert dev.run_services(services) == 1

    assert sent_signals == [(34567, signal.SIGTERM)]
    process.wait.assert_called_once_with()
    output = capsys.readouterr()
    assert "[API] API ready" in output.out
    assert "Failed to start WEB" in output.err
    assert "All services stopped" in output.out


def test_runner_stops_both_services_when_one_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = (
        dev.Service("API", ("uv", "run", "aegis-sql"), Path("/repo")),
        dev.Service("WEB", ("npm", "run", "dev"), Path("/repo/frontend")),
    )
    api_process = SimpleNamespace(
        pid=45678,
        stdout=io.StringIO(""),
        poll=Mock(return_value=2),
        wait=Mock(),
    )
    web_process = SimpleNamespace(
        pid=56789,
        stdout=io.StringIO(""),
        poll=Mock(return_value=None),
        wait=Mock(),
    )
    sent_signals: list[tuple[int, int]] = []

    monkeypatch.setattr(dev.shutil, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setattr(dev, "wait_for_api_ready", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(dev.subprocess, "Popen", Mock(side_effect=[api_process, web_process]))
    monkeypatch.setattr(
        dev,
        "_signal_process_group",
        lambda process_group_id, signum: sent_signals.append((process_group_id, signum)),
    )
    monkeypatch.setattr(dev, "_process_group_exists", lambda _process_group_id: False)

    assert dev.run_services(services) == 2

    assert sent_signals == [
        (45678, signal.SIGTERM),
        (56789, signal.SIGTERM),
    ]
    api_process.wait.assert_called_once_with()
    web_process.wait.assert_called_once_with()
