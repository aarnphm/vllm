# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request traces: one request per line, sorted by arrival.

    {"t": 12.5, "sid": 3, "turn": 7, "segs": [[seg_id, ntok], ...], "out": 250}

`t` is the arrival time in seconds, `sid` and `turn` name the session and the
request's place in it, `segs` is the prompt as a list of segments and `out` is
the number of output tokens. A segment's tokens depend only on its id and the
position inside it, so equal seg_ids give identical token ids and prefix
caching sees exactly the sharing the trace describes. A seg_id always has the
same length within a file.
"""

import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from typing import NamedTuple

SCHEMA = "kv-cache-replay-trace/1"
# Schemas `load` reads: earlier names of the same format.
READABLE_SCHEMAS = (SCHEMA, "slab-atlas-trace/1")


class TraceRequest(NamedTuple):
    arrival: float
    segments: list[tuple[int, int]]
    output_len: int
    session: int | None
    turn: int | None

    @property
    def num_tokens(self) -> int:
        return sum(n for _, n in self.segments) + self.output_len


def default_dir() -> Path:
    root = os.environ.get("VLLM_CACHE_ROOT") or Path(
        os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"), "vllm"
    )
    return Path(root).expanduser() / "kv_cache_replay" / "traces"


def resolve(spec: str, trace_dir: Path) -> Path:
    """A trace file path, or the name of a trace in `trace_dir`. The built-in
    names (the agentx profiles and the weka-cc samples) are generated or
    downloaded into `trace_dir` on first use."""
    from . import agentx, weka

    path = Path(spec).expanduser()
    if path.suffix in (".jsonl", ".gz") or path.exists():
        return path
    for suffix in (".jsonl", ".jsonl.gz"):
        if (trace_dir / f"{spec}{suffix}").exists():
            return trace_dir / f"{spec}{suffix}"
    if spec in agentx.PROFILES:
        agentx.generate(spec, trace_dir)
    elif spec in weka.SAMPLES:
        weka.convert(
            weka.download(trace_dir / "raw"), trace_dir, spec, **weka.SAMPLES[spec]
        )
    else:
        raise FileNotFoundError(
            f"no trace {spec!r} in {trace_dir}; built-in names: "
            f"{', '.join([*agentx.PROFILES, *weka.SAMPLES])}"
        )
    return trace_dir / f"{spec}.jsonl"


def load(path: Path, max_requests: int | None = None) -> list[TraceRequest]:
    """The first `max_requests` lines of a trace, sorted by arrival. A
    `.meta.json` next to it, if there is one, must name a readable schema."""
    meta = path.parent / (path.name.split(".jsonl")[0] + ".meta.json")
    if meta.exists():
        schema = json.loads(meta.read_text()).get("schema")
        if schema not in READABLE_SCHEMAS:
            raise ValueError(f"{path}: schema {schema!r}, expected {SCHEMA!r}")
    rows = []
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as f:
        for line in f:
            if max_requests and len(rows) >= max_requests:
                break
            r = json.loads(line)
            rows.append(
                TraceRequest(
                    float(r["t"]),
                    [(s[0], int(s[1])) for s in r["segs"]],
                    int(r["out"]),
                    r.get("sid"),
                    r.get("turn"),
                )
            )
    rows.sort(key=lambda r: r.arrival)
    return rows


def segment_token_ids(np, seg_id, n: int, vocab_size: int):
    """Token ids of a segment: a hash of (seg_id, position), inside the vocab."""
    digest = hashlib.blake2b(repr(seg_id).encode(), digest_size=8).digest()
    x = np.arange(n, dtype=np.uint64) + np.uint64(int.from_bytes(digest, "little"))
    x *= np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(29)
    return (x % np.uint64(vocab_size - 1000) + np.uint64(500)).astype(np.int64)


def _percentile(sorted_values: list, p: float):
    """Nearest-rank percentile of an ascending list."""
    if not sorted_values:
        return None
    n = len(sorted_values)
    return sorted_values[max(0, min(n - 1, int(round(p / 100.0 * n + 0.5)) - 1))]


def summarize(reqs: list[dict]) -> dict:
    """Trace statistics. `prefix_hit_ceiling` is the share of prompt tokens
    whose whole segment prefix appeared in an earlier request: the hit rate of
    an infinite, token-exact cache."""
    seg_len: dict = {}
    seen_prefixes = set()
    prompt_lens, hit_tokens = [], 0
    sessions: dict = {}
    for r in reqs:
        h = matched = length = 0
        still = True
        for seg_id, n in r["segs"]:
            if seg_len.setdefault(seg_id, n) != n:
                raise ValueError(
                    f"segment {seg_id} has {seg_len[seg_id]} and {n} tokens"
                )
            h = hash((h, seg_id))
            if still and h in seen_prefixes:
                matched += n
            else:
                still = False
            length += n
        h = 0
        for seg_id, _ in r["segs"]:
            h = hash((h, seg_id))
            seen_prefixes.add(h)
        hit_tokens += matched
        prompt_lens.append(length)
        sessions[r["sid"]] = sessions.get(r["sid"], 0) + 1
    pl, ol = sorted(prompt_lens), sorted(r["out"] for r in reqs)
    total = sum(pl)
    return {
        "requests": len(reqs),
        "sessions": len(sessions),
        "duration_s": round(reqs[-1]["t"] - reqs[0]["t"], 3) if reqs else 0,
        "prompt_len": {f"p{p}": _percentile(pl, p) for p in (50, 90, 99)}
        | {"max": pl[-1] if pl else None},
        "output_len": {f"p{p}": _percentile(ol, p) for p in (50, 99)}
        | {"max": ol[-1] if ol else None},
        "total_prompt_tokens": total,
        "total_output_tokens": sum(ol),
        "total_unique_tokens": sum(seg_len.values()),
        "prefix_hit_ceiling": round(hit_tokens / total, 4) if total else 0.0,
    }


def write(
    out_dir: Path, name: str, reqs: list[dict], params: dict, source: dict
) -> dict:
    """Sort and write `<name>.jsonl` and `<name>.meta.json`; returns the meta."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reqs.sort(key=lambda r: (r["t"], r["sid"], r["turn"]))
    for r in reqs:
        if not r["segs"] or any(n <= 0 for _, n in r["segs"]):
            raise ValueError(f"bad segments in session {r['sid']} turn {r['turn']}")
        r["out"] = max(1, r["out"])
    path = out_dir / f"{name}.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    sha = hashlib.sha256()
    with open(tmp, "w") as f:
        for r in reqs:
            row = dict(t=round(r["t"], 3), sid=r["sid"], turn=r["turn"], segs=r["segs"])
            line = json.dumps(row | {"out": r["out"]}, separators=(",", ":")) + "\n"
            sha.update(line.encode())
            f.write(line)
    os.replace(tmp, path)
    meta = {
        "name": name,
        "schema": SCHEMA,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha.hexdigest(),
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source,
        "params": params,
        "summary": summarize(reqs),
    }
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
    return meta
