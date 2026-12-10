# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay one trace through several vLLM commits and print one table.

Each arm is `name=ref` or `name=ref+patch`: a detached git worktree of `ref`
in `--repo`, with `patch` applied by `git apply`. Every arm runs in its own
process with the replay arguments after `--`.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import replay, traces


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--repo",
        type=Path,
        default=replay.REPO_ROOT,
        help="vLLM git checkout the refs are in (default: this one)",
    )
    ap.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="NAME=REF[+PATCH]",
        help="repeat for every arm; the first is the baseline of steps/base",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=traces.default_dir().parent / "worktrees",
        help="where the arm worktrees go (kept and reused)",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("kv_cache_replay_out"))
    ap.add_argument("--jobs", type=int, default=1, help="arms run at once")
    ap.add_argument(
        "replay_args",
        nargs=argparse.REMAINDER,
        help="-- then the arguments of `run` (--model, --trace, --kv-gib, ...)",
    )


def _git(*args, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def parse_arm(spec: str) -> tuple[str, str, Path | None]:
    name, _, ref = spec.partition("=")
    if not name or not ref:
        raise SystemExit(f"--arm {spec!r}: expected NAME=REF[+PATCH]")
    ref, _, patch = ref.partition("+")
    return name, ref, Path(patch).expanduser().resolve() if patch else None


def worktree(repo: Path, work_dir: Path, name: str, ref: str, patch: Path | None):
    """A detached worktree of `ref` with `patch` applied, reused when the same
    commit and patch were checked out before."""
    sha = _git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=repo)
    tag = sha[:10]
    if patch is not None:
        tag += "-" + hashlib.sha256(patch.read_bytes()).hexdigest()[:8]
    path = work_dir / f"{name}-{tag}"
    if not path.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        _git("worktree", "add", "--detach", str(path), sha, cwd=repo)
        if patch is not None:
            _git("apply", str(patch), cwd=path)
    return path


def run_arm(name: str, src: Path, out: Path, replay_args: list[str]) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "tools.kv_cache_replay",
        "run",
        "--vllm-src",
        str(src),
        "--label",
        name,
        "--out",
        str(out),
        "--quiet",
        *replay_args,
    ]
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=replay.REPO_ROOT, stdout=f, stderr=f).returncode
    if rc:
        tail = log.read_text().splitlines()[-5:]
        return dict(tree=name, error=f"exit {rc}, see {log}: " + " | ".join(tail))
    return json.loads(out.read_text())


def table(rows: list[dict]) -> str:
    base = next((r["steps"] for r in rows if "error" not in r), None)
    head = (
        "arm",
        "commit",
        "hit %",
        "preemptions",
        "steps",
        "steps/base",
        "finished",
        "refused",
        "failed allocs",
    )
    lines = [head]
    for r in rows:
        if "error" in r:
            lines.append((r["tree"], "", r["error"]))
            continue
        lines.append(
            (
                r["tree"],
                r["tree_sha"],
                f"{r['hit_pct']:.1f}",
                str(r["preemptions"]),
                str(r["steps"]),
                f"{r['steps'] / base:.3f}" if base else "",
                f"{r['finished']}/{r['requests']}",
                str(r["refused_admissions"]),
                str(r["failed_allocations"]),
            )
        )
    widths = [max(len(x[i]) for x in lines if i < len(x)) for i in range(len(head))]
    out = []
    for x in lines:
        if len(x) < len(head):  # an arm that failed
            out.append(f"{x[0]:<{widths[0]}}  {x[2]}")
            continue
        cells = [
            c.ljust(w) if i < 2 else c.rjust(w)
            for i, (c, w) in enumerate(zip(x, widths))
        ]
        out.append("  ".join(cells))
    out.append("")
    out.append(
        "Preemptions are the column that tracks GPU throughput: a preempted "
        "request recomputes its prefill in chunks next to other work, so steps "
        "understate what a preemption costs."
    )
    return "\n".join(out)


def run(a: argparse.Namespace) -> list[dict]:
    replay_args = a.replay_args[1:] if a.replay_args[:1] == ["--"] else a.replay_args
    repo = a.repo.expanduser().resolve()
    arms = [parse_arm(s) for s in a.arm]
    if len({n for n, _, _ in arms}) != len(arms):
        raise SystemExit("arm names must differ")
    srcs = [worktree(repo, a.work_dir.expanduser(), *arm) for arm in arms]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        rows = list(
            pool.map(
                lambda x: run_arm(
                    x[0][0], x[1], a.out_dir / f"{x[0][0]}.json", replay_args
                ),
                zip(arms, srcs),
            )
        )
    text = table(rows)
    (a.out_dir / "table.txt").write_text(text + "\n")
    print(text)
    return rows
