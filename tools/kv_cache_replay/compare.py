# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay one trace through several vLLM commits and print one table.

Each arm is `name=ref` or `name=ref+patch`: a detached git worktree of `ref`
in `--repo`, with `patch` applied by `git apply`. Every arm runs in its own
process with the replay arguments after `--`.

The worktrees live under `--work-dir` and are registered in `--repo`; its
own working tree is never touched. `--clean` removes them.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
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
        default=[],
        metavar="NAME=REF[+PATCH]",
        help="repeat for every arm; the first is the baseline of steps/base",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=traces.default_dir().parent / "worktrees",
        help="where the arm worktrees go (kept and reused)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        help="summaries, logs and table.txt (default: a new directory under "
        "the cache dir)",
    )
    ap.add_argument(
        "--clean",
        action="store_true",
        help="remove every arm worktree under --work-dir from --repo and exit",
    )
    ap.add_argument("--jobs", type=int, default=1, help="arms run at once")
    ap.add_argument(
        "replay_args",
        nargs=argparse.REMAINDER,
        help="-- then the arguments of `run` (--model, --trace, --kv-gib, ...)",
    )


class GitError(RuntimeError):
    pass


# Written in the worktree's git dir: the sha256 of the patch it was made with.
PATCH_RECORD = "kv_cache_replay_patch"


def _git(*args, cwd: Path) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()
    except subprocess.CalledProcessError as e:
        raise GitError(f"git {' '.join(map(str, args))} in {cwd}:\n{e.stderr}") from e


def parse_arm(spec: str) -> tuple[str, str, Path | None]:
    name, _, ref = spec.partition("=")
    if not name or not ref:
        raise SystemExit(f"--arm {spec!r}: expected NAME=REF[+PATCH]")
    ref, _, patch = ref.partition("+")
    return name, ref, Path(patch).expanduser().resolve() if patch else None


def _patch_record(path: Path) -> Path:
    return Path(_git("rev-parse", "--absolute-git-dir", cwd=path)) / PATCH_RECORD


def worktree(repo: Path, work_dir: Path, name: str, ref: str, patch: Path | None):
    """A detached worktree of `ref` with `patch` applied. One made before for
    the same commit and patch is reused; a half-made one never is, since the
    worktree gets its final path only after the patch applies."""
    sha = _git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=repo)
    digest = hashlib.sha256(patch.read_bytes()).hexdigest() if patch else "none"
    tag = sha[:10] + (f"-{digest[:8]}" if patch else "")
    path = work_dir / f"{name}-{tag}"
    if path.exists():
        record = _patch_record(path)
        found = record.read_text().strip() if record.exists() else "missing"
        if found != digest:
            raise SystemExit(
                f"{path} was made with patch {found}, not {digest}; "
                "remove it with `compare --clean`"
            )
        return path
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = work_dir / f".{path.name}.{os.getpid()}"
    _git("worktree", "add", "--detach", str(tmp), sha, cwd=repo)
    try:
        if patch is not None:
            _git("apply", str(patch), cwd=tmp)
        _patch_record(tmp).write_text(digest + "\n")
    except GitError as e:
        _git("worktree", "remove", "--force", str(tmp), cwd=repo)
        raise SystemExit(f"arm {name}: {e}") from e
    _git("worktree", "move", str(tmp), str(path), cwd=repo)
    return path


def clean(repo: Path, work_dir: Path) -> None:
    """Remove the arm worktrees under `work_dir` from `repo`."""
    root = work_dir.resolve()
    listing = _git("worktree", "list", "--porcelain", cwd=repo)
    for line in listing.splitlines():
        path = Path(line.removeprefix("worktree "))
        if line.startswith("worktree ") and path.is_relative_to(root):
            _git("worktree", "remove", "--force", str(path), cwd=repo)
            print(f"removed {path}")
    _git("worktree", "prune", cwd=repo)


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
    if a.clean:
        clean(repo, a.work_dir.expanduser())
        return []
    if not a.arm:
        raise SystemExit("give at least one --arm NAME=REF[+PATCH]")
    if a.out_dir is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        a.out_dir = traces.default_dir().parent / "compare" / stamp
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
    print(f"\nSummaries and logs: {a.out_dir}")
    return rows
