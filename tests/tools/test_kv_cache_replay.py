# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV cache replay tool drives this install's scheduler and KV cache
manager on CPU through 100 requests of a hybrid (Mamba + attention) model,
and its byte accounting agrees with the block tables at every check."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import vllm

REPO_ROOT = Path(__file__).resolve().parents[2]


# The replay runs in a subprocess; this process holds no device state.
@pytest.mark.skip_global_cleanup
def test_replay_hybrid_model(tmp_path: Path):
    out = tmp_path / "summary.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.kv_cache_replay",
            "run",
            "--vllm-src",
            str(Path(vllm.__file__).resolve().parents[1]),
            "--model",
            "ibm-granite/granite-4.0-h-micro",
            "--trace",
            "agentx-base",
            "--trace-dir",
            str(tmp_path),
            "--max-requests",
            "100",
            "--closed-loop",
            "16",
            "--kv-gib",
            "x1.0",
            "--max-model-len",
            "auto",
            "--account",
            "--check-every",
            "16",
            "--out",
            str(out),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        check=True,
        timeout=900,
    )
    s = json.loads(out.read_text())
    assert s["requests"] == 100
    assert s["finished"] == s["admitted"] == 100 - s["skipped_too_long"] > 0
    # agentx sessions resend their history, so the prefix cache must hit.
    assert 0 < s["hit_pct"] < 100
    assert s["steps"] > 0 and s["preemptions"] >= 0
    assert 0 < s["held_bytes"]["peak"] <= s["pool"]["bytes"]
    assert any(g["state"] for g in s["groups"]) and s["mamba_held"]
    assert s["check_failures"] == {}
