# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert the public SemiAnalysis Claude Code traces (Weka KV-cache-tester
format, Apache-2.0) into the replay's trace format.

The source has one JSON object per session. Every request lists the hash ids
of its whole prompt in 64-token blocks, scoped to the session, and `subagent`
entries nest their own requests. Each agent stream (the main thread and every
sub-agent) becomes one `sid`. Block hash ids get a per-session offset, so no
two sessions share a prefix, and runs of blocks that always occur together
become one segment.
"""

import hashlib
import json
import random
from pathlib import Path

from . import traces

REPO = "semianalysisai/cc-traces-weka-062126"
REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
FILE = "traces.jsonl"  # 1.85 GB
BLOCK_TOKENS = 64
# Built-in trace names: a seeded sample of the source's 393 sessions.
SAMPLES = {
    "weka-cc-s64": dict(sessions=64, seed=0),
    "weka-cc-full": dict(sessions=None, seed=0),
}


def download(cache_dir: Path) -> Path:
    from vllm.transformers_utils.repo_utils import hf_api

    return Path(
        hf_api().hf_hub_download(
            REPO, FILE, repo_type="dataset", revision=REVISION, cache_dir=cache_dir
        )
    )


def compact_chains(seqs: list[list]) -> tuple[dict, list[list]]:
    """Merge keys into maximal runs that always occur together. Within any
    sequence a run's keys are adjacent and complete, so one segment per run
    keeps exactly which prompts share which prefixes."""
    multi, start, end = object(), object(), object()
    succ: dict = {}
    pred: dict = {}
    for s in seqs:
        prev = start
        for k in s:
            p = pred.get(k)
            if p is None:
                pred[k] = prev
            elif p is not multi and p != prev:
                pred[k] = multi
            if prev is not start:
                q = succ.get(prev)
                if q is None:
                    succ[prev] = k
                elif q is not multi and q != k:
                    succ[prev] = multi
            prev = k
        if prev is not start:
            q = succ.get(prev)
            if q is None:
                succ[prev] = end
            elif q is not end:
                succ[prev] = multi

    def joins(a):
        b = succ.get(a)
        return b is not None and b is not multi and b is not end and pred.get(b) == a

    chain_of: dict = {}
    chains: list[list] = []
    for k in pred:  # first appearance order: deterministic
        if k in chain_of:
            continue
        p = pred[k]
        if p is not start and p is not multi and joins(p):
            continue  # reached from the head of its chain
        chain = [k]
        chain_of[k] = len(chains)
        while joins(chain[-1]):
            nxt = succ[chain[-1]]
            if nxt in chain_of:
                break
            chain_of[nxt] = len(chains)
            chain.append(nxt)
        chains.append(chain)
    for k in pred:  # keys left on pure cycles
        if k not in chain_of:
            chain_of[k] = len(chains)
            chains.append([k])
    return chain_of, chains


def to_segments(seqs: list[list], base_id: int) -> tuple[list[list], int]:
    """Block-key sequences as [[seg_id, ntok], ...] lists."""
    chain_of, chains = compact_chains(seqs)
    out = []
    for s in seqs:
        segs, i = [], 0
        while i < len(s):
            c = chain_of[s[i]]
            n = len(chains[c])
            if s[i : i + n] != chains[c]:
                raise ValueError("a chain split inside a sequence")
            segs.append([base_id + c, n * BLOCK_TOKENS])
            i += n
        out.append(segs)
    return out, len(chains)


def convert(
    raw: Path,
    out_dir: Path,
    name: str,
    sessions: int | None = None,
    seed: int = 0,
    gap_cap: float = 1800.0,
    stagger: float = 60.0,
) -> dict:
    """Sample `sessions` sessions (all if None), cap every idle gap on a
    session's timeline at `gap_cap` seconds, and start sessions as a Poisson
    process with mean spacing `stagger` seconds (the source starts all at 0)."""
    offsets = []
    sha = hashlib.sha256()
    with open(raw, "rb") as f:
        pos = 0
        for line in f:
            sha.update(line)
            if line.strip():
                offsets.append(pos)
            pos += len(line)
    picked = list(range(len(offsets)))
    if sessions is not None and sessions < len(offsets):
        picked = sorted(random.Random(seed).sample(picked, sessions))
    rng = random.Random(seed + 1)
    start = 0.0
    reqs: list[dict] = []
    next_sid = next_seg = subagents = gaps_capped = 0
    with open(raw, "rb") as f:
        for i in picked:
            f.seek(offsets[i])
            streams: list[tuple[int, list]] = []

            def add_stream(rs, streams):
                nonlocal next_sid, subagents
                sid, mine = next_sid, []
                next_sid += 1
                for r in rs:
                    if r.get("type") == "subagent":
                        subagents += 1
                        add_stream(r.get("requests") or [], streams)
                    else:
                        mine.append(r)
                streams.append((sid, mine))

            add_stream(json.loads(f.readline())["requests"], streams)
            flat = sorted(
                (
                    float(r["t"]),
                    sid,
                    turn,
                    [int(x) for x in r["hash_ids"]],
                    int(r["out"]),
                )
                for sid, rs in streams
                for turn, r in enumerate(rs, 1)
            )
            if not flat:
                continue
            segs_list, n_chains = to_segments([x[3] for x in flat], next_seg)
            next_seg += n_chains
            t_prev, t_new = flat[0][0], 0.0
            for (t, sid, turn, _, out), segs in zip(flat, segs_list):
                gap = t - t_prev
                if gap > gap_cap:
                    gap = gap_cap
                    gaps_capped += 1
                t_new += gap
                t_prev = t
                reqs.append(
                    dict(t=start + t_new, sid=sid, turn=turn, segs=segs, out=out)
                )
            start += rng.expovariate(1.0 / stagger) if stagger > 0 else 0.0
    source = dict(
        kind="public",
        license="Apache-2.0",
        origin=f"https://huggingface.co/datasets/{REPO} @ {REVISION[:10]}, {FILE}",
        raw_sha256=sha.hexdigest(),
    )
    params = dict(
        block_tokens=BLOCK_TOKENS,
        gap_cap_s=gap_cap,
        stagger_mean_s=stagger,
        seed=seed,
        sessions_sampled=len(picked),
        sessions_in_source=len(offsets),
        subagent_entries=subagents,
        gaps_capped=gaps_capped,
    )
    return traces.write(out_dir, name, reqs, params, source)
