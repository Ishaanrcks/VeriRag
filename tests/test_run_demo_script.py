"""scripts/run_demo.sh: Hub-offline only when every model is cached, and the first run stays online."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "run_demo.sh"
MODELS = ("BAAI/bge-base-en-v1.5", "BAAI/bge-reranker-base", "cross-encoder/nli-deberta-v3-base")


def run_check(hf_home: Path, **extra: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "GRADIO_SERVER_PORT")}
    env.update(HF_HOME=str(hf_home), HUGGINGFACE_HUB_CACHE=str(hf_home / "hub"), PYTHON=sys.executable,
               DEEPSEEK_API_KEY="test-key-not-real", **extra)
    return subprocess.run(["bash", str(SCRIPT), "--check"], capture_output=True, text=True, env=env, cwd=REPO, timeout=120)


def fake_cache(hub: Path, models) -> None:
    for model in models:
        folder = hub / ("models--" + model.replace("/", "--"))
        (folder / "refs").mkdir(parents=True)
        (folder / "refs" / "main").write_text("abc123")
        (folder / "snapshots" / "abc123").mkdir(parents=True)
        (folder / "snapshots" / "abc123" / "config.json").write_text("{}")


def test_an_empty_cache_stays_online_so_the_first_run_can_download(tmp_path):
    result = run_check(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "staying online" in result.stdout and "HF_HUB_OFFLINE=1" not in result.stdout
    assert "not cached" in result.stderr


def test_a_partly_cached_set_also_stays_online(tmp_path):
    fake_cache(tmp_path / "hub", MODELS[:2])
    assert "staying online" in run_check(tmp_path).stdout


def test_a_full_cache_goes_offline(tmp_path):
    fake_cache(tmp_path / "hub", MODELS)
    assert "-> HF_HUB_OFFLINE=1" in run_check(tmp_path).stdout


def test_a_caller_setting_is_respected(tmp_path):
    assert "set by the caller" in run_check(tmp_path, HF_HUB_OFFLINE="0").stdout


def test_a_busy_port_refuses_to_start(tmp_path):
    import socket
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        result = run_check(tmp_path, GRADIO_SERVER_PORT=str(busy.getsockname()[1]))
    assert result.returncode == 3 and "already in use" in result.stderr
