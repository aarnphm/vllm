# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a request trace through a vLLM tree's v1 Scheduler and KV cache
manager on CPU, with no model and no workers.

Each step the mock model output samples one token for every request whose
scheduled tokens reach its end (a decode, or the last chunk of a prefill) and
none for a partial prefill chunk. The clock advances `--ms-per-step` per step
that schedules tokens.
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from . import compat, emulator, kv_config, traces
from .accounting import CATEGORIES, PoolAccounting, StateHeld

REPO_ROOT = Path(__file__).resolve().parents[2]
IDLE_STEP_LIMIT = 10_000


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--vllm-src",
        type=Path,
        default=REPO_ROOT,
        help="vLLM checkout to replay (default: the one this tool is in)",
    )
    ap.add_argument("--label", help="arm name in the output (default: checkout dir)")
    ap.add_argument("--model", required=True, help="Hugging Face id or local dir")
    ap.add_argument(
        "--trace",
        required=True,
        help="trace file, or a name in --trace-dir (built-in names are "
        "generated or downloaded on first use)",
    )
    ap.add_argument("--trace-dir", type=Path, default=traces.default_dir())
    ap.add_argument(
        "--kv-gib",
        required=True,
        help="KV cache memory per rank in GiB, or xF: F times the closed-loop "
        "peak need of the trace (needs --closed-loop)",
    )
    ap.add_argument("--device", default="gb300", choices=sorted(emulator.DEVICES))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--dcp", type=int, help="decode_context_parallel_size")
    ap.add_argument("--pcp", type=int, help="prefill_context_parallel_size")
    ap.add_argument(
        "--dp",
        type=int,
        help="data_parallel_size (one rank's scheduler replays the whole trace)",
    )
    ap.add_argument("--pp", type=int, help="pipeline_parallel_size")
    ap.add_argument("--ep", action="store_true", help="enable_expert_parallel")
    ap.add_argument("--kv-cache-dtype")
    ap.add_argument(
        "--kv-cache-layout",
        help="VLLM_KV_CACHE_LAYOUT for the run (default: the tree resolves it)",
    )
    ap.add_argument(
        "--max-model-len",
        default="model",
        help="model: the model's own (default); auto: the next power of two at "
        "or above the longest request, at least 8192; or N",
    )
    ap.add_argument(
        "--engine-args",
        default="{}",
        help="JSON merged into EngineArgs last, e.g. scheduler limits or "
        "CacheConfig fields",
    )
    ap.add_argument("--max-requests", type=int)
    ap.add_argument(
        "--closed-loop",
        type=int,
        help="keep N requests in flight and ignore arrival times",
    )
    ap.add_argument("--ms-per-step", type=float, default=50.0)
    ap.add_argument("--max-steps", type=int, default=10**8)
    ap.add_argument(
        "--account",
        action="store_true",
        help="split the pool into byte categories every step (about 10 ms a "
        "step on slab trees)",
    )
    ap.add_argument(
        "--check-every",
        type=int,
        default=64,
        help="every N steps, recount from the block tables and sample slab use "
        "(0 = never)",
    )
    ap.add_argument("--out", type=Path, help="summary JSON")
    ap.add_argument("--series", type=Path, help="per-step series (.csv.gz)")
    ap.add_argument(
        "--rss-limit-gib",
        type=float,
        default=28.0,
        help="exit with stacks when RSS passes this (0 = no limit)",
    )
    ap.add_argument("--quiet", action="store_true")


def git_sha(src: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(src), "rev-parse", "--short=10", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def _dist(np, x) -> dict:
    if not len(x):
        return {}
    return dict(
        mean=float(x.mean()),
        p50=float(np.percentile(x, 50)),
        p99=float(np.percentile(x, 99)),
        max=float(x.max()),
    )


def run(a: argparse.Namespace) -> dict:
    src = a.vllm_src.expanduser().resolve()
    label = a.label or src.name
    sha = git_sha(src)
    if a.kv_cache_layout:
        os.environ["VLLM_KV_CACHE_LAYOUT"] = a.kv_cache_layout
    if a.rss_limit_gib:
        emulator.rss_guard(a.rss_limit_gib)
    import numpy as np

    world = a.tp * (a.pp or 1) * (a.dp or 1)
    emulator.install(src, emulator.DEVICES[a.device], world)
    # Downloads go through the tree's Hugging Face helpers, so after install.
    trace_path = traces.resolve(a.trace, a.trace_dir)
    rows = traces.load(trace_path, a.max_requests)
    longest = max(r.num_tokens for r in rows)
    model_dir = kv_config.resolve_model(a.model)

    import vllm

    if not Path(vllm.__file__).resolve().is_relative_to(src):
        raise RuntimeError(f"vllm imported from {vllm.__file__}, not {src}")
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import kv_cache_planning as P
    from vllm.v1.core import kv_cache_utils as U
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    engine_args = dict(kv_config.SCHEDULER_DEFAULTS)
    if a.kv_cache_dtype:
        engine_args["kv_cache_dtype"] = a.kv_cache_dtype
    engine_args.update(json.loads(a.engine_args))
    topology = dict(dcp=a.dcp, pcp=a.pcp, dp=a.dp, pp=a.pp, ep=a.ep)
    auto_mml = max(8192, 1 << (longest - 1).bit_length())
    mml = {"model": None, "auto": auto_mml}.get(a.max_model_len)
    if mml is None and a.max_model_len != "model":
        mml = int(a.max_model_len)
    notes: list[str] = []
    t_build = time.time()

    def plan(mml):
        try:
            return kv_config.plan(model_dir, a.tp, mml, topology, engine_args)
        except Exception as e:
            if mml is None or "max_model_len" not in str(e):
                raise
            notes.append(f"max_model_len {mml} refused by the model; used the model's")
            return kv_config.plan(model_dir, a.tp, None, topology, engine_args)

    p = plan(mml)
    sizing = None
    if a.kv_gib.startswith("x"):
        if not a.closed_loop:
            raise SystemExit("--kv-gib xF needs --closed-loop N")
        sizing = kv_config.closed_loop_need(rows, a.closed_loop, p)
        avail = int(float(a.kv_gib[1:]) * sizing["need_bytes"])
    else:
        avail = int(float(a.kv_gib) * 2**30)
    while True:
        try:
            cfgs, sc = kv_config.get_kv_cache_configs(p, avail)
            break
        except ValueError as e:
            # The pool cannot hold one request of max_model_len: plan for the
            # trace's longest request (blocks_per_slab may change with it).
            cur = p.vllm_config.model_config.max_model_len
            if "To serve at least one request" not in str(e) or cur <= auto_mml:
                raise
            notes.append(
                f"a pool of {avail / 2**30:.2f} GiB cannot hold max_model_len "
                f"{cur}; replanned at {auto_mml}"
            )
            p = plan(auto_mml)
    sc, block_size, hash_block_size = kv_config.scheduler_kv_cache_config(p, cfgs, sc)
    vc = p.vllm_config
    sched = Scheduler(
        vllm_config=vc,
        kv_cache_config=sc,
        structured_output_manager=StructuredOutputManager(vc),
        block_size=block_size,
        hash_block_size=hash_block_size,
        include_finished_set=False,
        collect_stats=False,
    )
    hash_fn = get_hash_fn_by_name(vc.cache_config.prefix_caching_hash_algo)
    U.init_none_hash(hash_fn)
    hasher = U.get_request_block_hasher(
        hash_block_size, hash_fn, vc.num_hash_lookahead_tokens
    )
    t_build = time.time() - t_build

    # Pool geometry. Every KVCacheTensor names the one backing allocation.
    km = sched.kv_cache_manager
    mgrs = km.coordinator.single_type_managers
    num_slabs = sc.num_blocks
    pool_bytes = max(t.size for t in cfgs[0].kv_cache_tensors if not t.host_resident)
    if p.slab_tree:
        S = compat.slab_bytes(P, p.groups, p.layout)
    else:
        S = pool_bytes // num_slabs
    assert S * num_slabs == pool_bytes, (S, num_slabs, pool_bytes)
    G = []
    for gi, (g, m) in enumerate(zip(sc.kv_cache_groups, mgrs)):
        payload = sum(kv_config.unpadded(s) for s in g.kv_cache_specs.values())
        k = getattr(g, "blocks_per_slab", 1)
        G.append(
            dict(
                id=gi,
                manager=type(m).__name__,
                state=type(m).__name__ in kv_config.STATE_MANAGERS,
                block_size=m.block_size,
                k=k,
                payload=payload,
                layers=len(g.kv_cache_specs),
                pad_frac_of_slab=1 - k * payload / S,
                planner_max_blocks_per_request=g.max_allocated_blocks_per_request(vc),
            )
        )
    state = StateHeld(sched, G)
    pools = list({id(m.block_pool): m.block_pool for m in mgrs}.values())
    pool_payload = {
        id(pool): float(
            np.mean(
                [G[gi]["payload"] for gi, m in enumerate(mgrs) if m.block_pool is pool]
            )
        )
        for pool in pools
    }
    # After `pools`: accounting may wrap a group's pool in a view.
    acct = PoolAccounting(np, sched, G, S, num_slabs, state) if a.account else None

    # Counters around the allocator and preemption.
    ctr = dict(preemptions=0, refused_admissions=0, failed_allocations=0)
    detail = dict(self=0, by_prefill=0, by_decode=0, victim_prefill=0, admitted=0)
    fail_free = fail_spare = 0.0
    refused: set[str] = set()
    victims: dict[str, int] = {}
    last_alloc = [None]
    allocate_slots, preempt_request = km.allocate_slots, sched._preempt_request

    def in_prefill(q) -> bool:
        return q.num_computed_tokens < max(q.num_prompt_tokens, q.num_tokens - 1)

    def counted_allocate_slots(request, *args, **kwargs):
        nonlocal fail_free, fail_spare
        last_alloc[0] = request
        was_running = request.status == RequestStatus.RUNNING
        res = allocate_slots(request, *args, **kwargs)
        if res is None and was_running:
            ctr["failed_allocations"] += 1
            fail_free += compat.num_free_slabs(compat.any_block_pool(km))
            fail_spare += sum(
                sum(map(len, compat.free_blocks_by_slab(pool).values()))
                / getattr(pool, "blocks_per_slab", 1)
                for pool in pools
            )
        elif res is None:
            ctr["refused_admissions"] += 1
            refused.add(request.request_id)
        elif not was_running:
            detail["admitted"] += 1
        return res

    def counted_preempt_request(request, *args, **kwargs):
        ctr["preemptions"] += 1
        asker = last_alloc[0]
        detail["self"] += request is asker
        if asker is not None:
            detail["by_prefill" if in_prefill(asker) else "by_decode"] += 1
        detail["victim_prefill"] += in_prefill(request)
        victims[request.request_id] = victims.get(request.request_id, 0) + 1
        return preempt_request(request, *args, **kwargs)

    km.allocate_slots = counted_allocate_slots
    sched._preempt_request = counted_preempt_request

    def free_in_held_slabs() -> tuple[int, float]:
        """Free blocks in slabs a pool holds, and their bytes."""
        n, b = 0, 0.0
        for pool in pools:
            c = sum(map(len, compat.free_blocks_by_slab(pool).values()))
            n += c
            b += c * pool_payload[id(pool)]
        return n, b

    # Replay.
    reqs = sched.requests
    vocab = vc.model_config.get_vocab_size()
    max_len = vc.model_config.max_model_len
    pending = deque(rows)
    live_reqs: dict = {}  # rid -> (request, prompt_len)
    first_hit: dict[str, int] = {}
    stats = dict(prompt_tokens=0, hit_tokens=0, finished=0, too_long=0, out_tokens=0)
    series = []
    slab_samples = []
    bad_checks: dict[str, int] = {}
    clock = 0.0
    steps = idle_steps = next_id = 0
    t_sched = t_acc = 0.0
    t0 = time.time()

    def admit(row: traces.TraceRequest) -> None:
        nonlocal next_id
        if row.num_tokens > max_len:
            stats["too_long"] += 1
            return
        tokens = np.concatenate(
            [traces.segment_token_ids(np, s, n, vocab) for s, n in row.segments]
        ).tolist()
        sp = SamplingParams(max_tokens=max(1, row.output_len), ignore_eos=True)
        sp.update_from_generation_config({}, None)
        rid = f"r{next_id}"
        next_id += 1
        req = Request(rid, tokens, sp, None, arrival_time=clock, block_hasher=hasher)
        sched.add_request(req)
        live_reqs[rid] = (req, len(tokens))

    while (pending or sched.has_unfinished_requests()) and steps < a.max_steps:
        if a.closed_loop:
            while pending and len(live_reqs) < a.closed_loop:
                admit(pending.popleft())
        else:
            while pending and pending[0].arrival <= clock:
                admit(pending.popleft())
            if not sched.has_unfinished_requests():
                clock = pending[0].arrival
                continue
        ts = time.perf_counter()
        so = sched.schedule()
        for nr in so.scheduled_new_reqs:  # the prefix hit at first admission
            if nr.req_id not in first_hit and reqs[nr.req_id].num_preemptions == 0:
                first_hit[nr.req_id] = nr.num_computed_tokens
        ids = list(so.num_scheduled_tokens)
        sampled = []
        for rid in ids:
            q = reqs[rid]
            done = q.num_computed_tokens >= q.num_tokens
            sampled.append([1000 + q.num_computed_tokens % 997] if done else [])
        mro = ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        for eco in sched.update_from_output(so, mro).values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    q, plen = live_reqs.pop(o.request_id)
                    stats["finished"] += 1
                    stats["prompt_tokens"] += plen
                    stats["hit_tokens"] += first_hit.pop(o.request_id, 0)
                    stats["out_tokens"] += q.num_output_tokens
        tm = time.perf_counter()
        t_sched += tm - ts
        if so.total_num_scheduled_tokens == 0:
            idle_steps += 1
            if not sched.running and idle_steps > IDLE_STEP_LIMIT:
                raise RuntimeError(
                    f"no progress after {IDLE_STEP_LIMIT} idle steps with "
                    f"{len(sched.waiting)} waiting and none running: a request "
                    "the pool cannot hold?"
                )
            if not a.closed_loop and pending:
                clock = max(clock, pending[0].arrival)
            continue
        steps += 1
        held = (num_slabs - 1 - compat.num_free_slabs(compat.any_block_pool(km))) * S
        state.observe(steps)
        exact = bool(a.check_every) and (steps - 1) % a.check_every == 0
        if acct is not None:
            out, stranded, chk = acct.account(exact)
            total = sum(out.values())
            assert abs(total - pool_bytes) < 1e-6 * pool_bytes, (steps, total, out)
            assert all(v >= -1e-6 * pool_bytes for v in out.values()), (steps, out)
            for key, v in chk.items():
                if v:
                    bad_checks[key] = bad_checks.get(key, 0) + 1
        else:
            out, stranded = dict.fromkeys(CATEGORIES, 0.0), 0.0
        if exact and p.slab_tree:
            slab_samples.append((held, *free_in_held_slabs()))
        t_acc += time.perf_counter() - tm
        series.append(
            (
                steps,
                clock,
                len(sched.running),
                len(sched.waiting),
                held,
                *(out[c] for c in CATEGORIES),
                stranded,
            )
        )
        clock += a.ms_per_step / 1000
        if not a.quiet and steps % 2000 == 0:
            print(
                f"step {steps} t={clock:.0f}s done {stats['finished']}/{len(rows)} "
                f"running {len(sched.running)} waiting {len(sched.waiting)} "
                f"preempt {ctr['preemptions']} ({time.time() - t0:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
    wall = time.time() - t0

    cols = ("step", "clock_s", "running", "waiting", "held", *CATEGORIES, "stranded")
    arr = np.array(series, dtype=np.float64) if series else np.zeros((0, len(cols)))
    col = {c: arr[:, j] for j, c in enumerate(cols)}
    n_fail = max(1, ctr["failed_allocations"])
    summary = dict(
        tree=label,
        tree_sha=sha,
        vllm_file=vllm.__file__,
        model=a.model,
        trace=a.trace,
        trace_path=str(trace_path),
        preemptions=ctr["preemptions"],
        hit_pct=100 * stats["hit_tokens"] / max(stats["prompt_tokens"], 1),
        steps=steps,
        idle_steps=idle_steps,
        requests=len(rows),
        admitted=next_id,
        finished=stats["finished"],
        skipped_too_long=stats["too_long"],
        refused_admissions=ctr["refused_admissions"],
        refused_distinct_requests=len(refused),
        failed_allocations=ctr["failed_allocations"],
        preempt_detail=dict(
            detail,
            victims=len(victims),
            per_victim_max=max(victims.values(), default=0),
            fail_free_slabs_mean=fail_free / n_fail,
            fail_spare_slabs_mean=fail_spare / n_fail,
        ),
        prompt_tokens=stats["prompt_tokens"],
        hit_tokens=stats["hit_tokens"],
        out_tokens=stats["out_tokens"],
        sim_seconds=clock,
        running=_dist(np, col["running"]),
        waiting=_dist(np, col["waiting"]),
        held_bytes=dict(
            peak=float(col["held"].max()) if steps else 0.0,
            mean=float(col["held"].mean()) if steps else 0.0,
            peak_pct=100 * float(col["held"].max()) / pool_bytes if steps else 0.0,
        ),
        slab_use=_slab_use(np, slab_samples) if p.slab_tree else None,
        mamba_held=state.summary(),
        pool=dict(
            bytes=pool_bytes,
            num_slabs=num_slabs,
            slab_bytes=S,
            kv_bytes_budget=avail,
            kv_gib_per_rank=avail / 2**30,
            layout=p.layout.name,
            scheduler_block_size=block_size,
            hash_block_size=hash_block_size,
            slab_sharing=getattr(sc, "slab_sharing", None)
            or getattr(sc, "slab_sharing_preference", None),
        ),
        groups=G,
        kv_cache_dtype=vc.cache_config.cache_dtype,
        max_model_len=max_len,
        longest_request=longest,
        topology=dict(
            tp=vc.parallel_config.tensor_parallel_size,
            dcp=vc.parallel_config.decode_context_parallel_size,
            pcp=getattr(vc.parallel_config, "prefill_context_parallel_size", 1),
            dp=vc.parallel_config.data_parallel_size,
            pp=vc.parallel_config.pipeline_parallel_size,
            ep=vc.parallel_config.enable_expert_parallel,
        ),
        engine_kwargs=p.engine_kwargs,
        sizing=sizing,
        notes=notes,
        impl_failures=dict(emulator.IMPL_FAILURES),
        timing=dict(
            build_s=round(t_build, 2),
            wall_s=round(wall, 2),
            sched_ms_per_step=1e3 * t_sched / max(steps, 1),
            account_ms_per_step=1e3 * t_acc / max(steps, 1),
        ),
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
    )
    if acct is not None:
        summary.update(_account_summary(np, col, acct, pool_bytes, S, bad_checks))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=1, default=str))
    if a.series:
        with gzip.open(a.series, "wt") as f:
            f.write(",".join(cols) + "\n")
            np.savetxt(f, arr, delimiter=",", fmt="%.6g")
    if not a.quiet:
        _print_summary(summary)
    return summary


def _slab_use(np, samples: list) -> dict:
    """Free blocks in held slabs, sampled every --check-every steps."""
    if not samples:
        return {}
    held, blocks, free_bytes = (np.array(x, dtype=np.float64) for x in zip(*samples))
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(held > 0, free_bytes / held, 0.0)
    return dict(
        samples=len(samples),
        free_blocks_in_held_slabs=_dist(np, blocks),
        free_bytes_pct_of_held=_dist(np, 100 * frac),
    )


def _account_summary(np, col, acct, pool_bytes, S, bad_checks) -> dict:
    def pct(x):
        return {k: 100 * v / pool_bytes for k, v in _dist(np, x).items()}

    split = {c: pct(col[c]) for c in (*CATEGORIES, "stranded")}
    frag = col["unwritten"] + col["internal"] + col["padding"] + col["mamba_over"]
    split["fragmented"] = pct(frag)
    split["internal_plus_stranded"] = pct(col["internal"] + col["stranded"])
    referenced = col["live"] + col["unwritten"] + col["mamba_over"]
    return dict(
        split_pct=split,
        peak_bytes=dict(
            live=float(col["live"].max()) if len(frag) else 0.0,
            referenced=float(referenced.max()) if len(frag) else 0.0,
        ),
        stranded_pct_by_k={
            str(k): 100 * v[0] / max(v[1], 1) / pool_bytes
            for k, v in acct.stranded_by_k.items()
        },
        check_failures=bad_checks,
    )


def _print_summary(s: dict) -> None:
    pool = s["pool"]
    print(
        f"{s['model']} {s['tree']}@{s['tree_sha']} trace={s['trace']} "
        f"slabs={pool['num_slabs']} slab={pool['slab_bytes']:,} B\n"
        f"  preemptions {s['preemptions']}  hit {s['hit_pct']:.1f}%  "
        f"steps {s['steps']}  finished {s['finished']}/{s['requests']}  "
        f"held peak {s['held_bytes']['peak_pct']:.1f}%  "
        f"wall {s['timing']['wall_s']:.0f}s"
    )
    for c, d in (s.get("split_pct") or {}).items():
        if d:
            print(
                f"  {c:<22} mean {d['mean']:6.2f}%  p99 {d['p99']:6.2f}%  "
                f"max {d['max']:6.2f}%"
            )
    for gi, d in s["mamba_held"].items():
        print(
            f"  Mamba group {gi}: at most {d['max_held']} blocks per request, "
            f"planner {d['planner_max_blocks_per_request']}; "
            f"{d['requests_over_planner']} requests over"
        )
    for note in s["notes"]:
        print(f"  note: {note}")
    if s.get("check_failures"):
        print(f"  check failures (steps): {s['check_failures']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m tools.kv_cache_replay run")
    add_arguments(ap)
    run(ap.parse_args(argv))
