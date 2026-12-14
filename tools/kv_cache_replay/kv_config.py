# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a vLLM tree's own KVCacheConfig for a model, as
`v1/engine/core.py` `_initialize_kv_caches` does, from its config.json alone.

The model is built with its real `__init__` on the meta device of the
emulated GPU, once per PP stage, so the KV cache specs come from the layers
the tree would build. `get_kv_cache_configs` then gets one layer-config dict
per stage, as it gets one per worker.
"""

import functools
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import compat, emulator

# config.json and the small files EngineArgs reads next to it. No weights.
CONFIG_FILES = [
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "params.json",
]
STATE_MANAGERS = ("MambaManager", "CircularBufferManager")
TOPOLOGY = {
    "dcp": "decode_context_parallel_size",
    "pcp": "prefill_context_parallel_size",
    "dp": "data_parallel_size",
    "pp": "pipeline_parallel_size",
}
# Scheduler limits of the replay. --engine-args goes in after them.
SCHEDULER_DEFAULTS = dict(
    max_num_batched_tokens=8192,
    max_num_seqs=256,
    enable_chunked_prefill=True,
    enable_prefix_caching=True,
)


def resolve_model(model: str) -> Path:
    """A local directory with config.json, or a Hugging Face id whose config
    files are downloaded (weights never are)."""
    path = Path(model).expanduser()
    if (path / "config.json").exists() or (path / "params.json").exists():
        return path.resolve()
    from vllm.transformers_utils.repo_utils import hf_api

    return Path(hf_api().snapshot_download(model, allow_patterns=CONFIG_FILES))


def unpadded(spec) -> int:
    """Page bytes of a KV cache spec without the layout's padding."""
    try:
        return replace(spec, page_size_padded=None).page_size_bytes
    except TypeError:
        return spec.page_size_bytes


@dataclass
class Plan:
    vllm_config: Any
    engine_kwargs: dict
    groups: list  # global KV cache groups
    stage_layer_configs: list[dict]  # one per PP stage
    layout: Any
    slab_tree: bool
    notes: list[str] = field(default_factory=list)


def plan(
    model_dir: Path,
    tp: int,
    max_model_len: int | None,
    topology: dict,
    engine_args: dict,
) -> Plan:
    """Build the model on meta and run the tree's planner up to the global KV
    cache groups. `topology` holds dcp/pcp/dp/pp sizes and ep (a bool)."""
    import torch

    from vllm.distributed.kv_transfer.kv_connector.utils import (
        get_current_attn_backends,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.platforms import current_platform
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )
    from vllm.v1.core import kv_cache_planning as P
    from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs

    kw = dict(
        model=str(model_dir),
        skip_tokenizer_init=True,
        load_format="dummy",
        tensor_parallel_size=tp,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        async_scheduling=False,
        seed=0,
        language_model_only=True,
    )
    if max_model_len:
        kw["max_model_len"] = max_model_len
    kw.update({name: topology[k] for k, name in TOPOLOGY.items() if topology.get(k)})
    if topology.get("ep"):
        kw["enable_expert_parallel"] = True
    kw.update(engine_args)
    vc = EngineArgs(**kw).create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER
    )
    pc = vc.parallel_config
    engram = getattr(vc, "engram_config", None)
    etp = engram.get_parallel_size(pc) if engram is not None else None
    forward_context = vc.compilation_config.static_forward_context
    stage_layers = []
    for pp_rank in range(pc.pipeline_parallel_size):
        seen = set(forward_context)
        emulator.fake_parallel_groups(pc, pp_rank=pp_rank, etp=etp)
        with (
            emulator.meta_build(),
            torch.device("meta"),
            set_default_torch_dtype(vc.model_config.dtype),
        ):
            initialize_model(vc)
        stage_layers.append([n for n in forward_context if n not in seen])
    emulator.fake_parallel_groups(pc, pp_rank=0, etp=etp)
    current_platform.update_block_size_for_backend(vc)
    # The platform sets a hybrid's mamba_block_size; an explicit one wins.
    if engine_args.get("mamba_block_size"):
        vc.cache_config.mamba_block_size = engine_args["mamba_block_size"]

    def layer_configs():
        lcs = get_kv_cache_layer_configs(vc)
        split = [{n: lcs[n] for n in names if n in lcs} for names in stage_layers]
        split[0].update(
            {n: c for n, c in lcs.items() if not any(n in s for s in split)}
        )
        return lcs, split

    lcs, stage_lcs = layer_configs()
    supported = [
        [x.name for x in get_supported_kv_cache_layouts(get_current_attn_backends(vc))]
    ]
    slab_tree = compat.has_slabs(P)
    # examples/layout_choice.diff: the layout whose plan holds the fewest slab
    # bytes per request, chosen after the Mamba block size.
    layout_cost = getattr(P, "kv_cache_bytes_per_request", None)
    if slab_tree and layout_cost is None:
        # #71224 resolves the layout before the Mamba block size
        resolve_kv_cache_layout(vc, supported, list(lcs.values()))
    mamba_block_size = P.resolve_mamba_block_size(vc, stage_lcs)
    if mamba_block_size is not None:
        vc.cache_config.mamba_block_size = mamba_block_size
        lcs, stage_lcs = layer_configs()
    if layout_cost is not None:
        resolve_kv_cache_layout(
            vc,
            supported,
            list(lcs.values()),
            cost=functools.partial(layout_cost, vc, stage_lcs),
        )
    elif not slab_tree:
        resolve_kv_cache_layout(vc, supported, list(lcs.values()))
    return Plan(
        vllm_config=vc,
        engine_kwargs=kw,
        groups=P.get_global_kv_cache_groups(vc, stage_lcs),
        stage_layer_configs=stage_lcs,
        layout=vc.cache_config.get_resolved_kv_cache_layout(),
        slab_tree=slab_tree,
    )


def get_kv_cache_configs(p: Plan, available_bytes: int) -> tuple[list, Any]:
    """The tree's per-stage KVCacheConfigs for `available_bytes` per rank, and
    the scheduler's KVCacheConfig when the tree plans both in one call
    (`plan_kv_cache`), else None."""
    from vllm.v1.core import kv_cache_planning as P

    vc = p.vllm_config
    vc.adjust_dcp_kv_cache_interleave_size(p.groups)
    args = (vc, p.stage_layer_configs, [available_bytes] * len(p.stage_layer_configs))
    if hasattr(P, "plan_kv_cache"):
        sc, cfgs = P.plan_kv_cache(*args, p.groups)
        return cfgs, sc
    cfgs = P.get_kv_cache_configs(*args, p.groups)
    for c in cfgs:
        c.kv_cache_layout = vc.cache_config.kv_cache_layout
    return cfgs, None


def scheduler_kv_cache_config(p: Plan, cfgs: list, sc=None):
    """The rest of `_initialize_kv_caches`: the scheduler's KVCacheConfig and
    its block_size and hash block size."""
    from vllm.v1.core import kv_cache_planning as P
    from vllm.v1.core import kv_cache_utils as U

    vc = p.vllm_config
    if sc is None:
        sc = U.generate_scheduler_kv_cache_config(cfgs)
    vc.cache_config.num_gpu_blocks = sc.num_blocks
    groups = sc.kv_cache_groups
    cacheable = [g.block_size for g in groups if g.prefix_cacheable]
    vc.cache_config.block_size = min(cacheable or [g.block_size for g in groups])
    U.update_kv_cache_capacity(vc, sc)
    vc.validate_block_size()
    block_size, hash_block_size = U.resolve_kv_cache_block_sizes(sc, vc)
    align = U.resolve_cache_hit_alignment_tokens(sc, vc, block_size, hash_block_size)
    for c in (*cfgs, sc):
        c.hash_block_size = hash_block_size
        c.cache_hit_alignment_tokens = align
    if hasattr(P, "get_pipeline_stages"):
        stages = P.get_pipeline_stages(vc, cfgs)
        for c in (*cfgs, sc):
            c.pipeline_stages = stages
    return sc, block_size, hash_block_size


def closed_loop_need(rows: list, n: int, p: Plan) -> dict:
    """Peak KV bytes one rank needs for `n` requests in flight in trace order.

    For each PP stage, the most, over every window of n consecutive requests
    that fit max_model_len, of the unique prompt tokens (a shared prefix counts
    once) plus every output token, times the stage's full-attention bytes per
    token, plus each request's sliding window, plus one state per request per
    Mamba group. Every rank gets the same budget, so the need is the largest
    stage's. Unpadded page bytes, so every tree gets the same number for the
    same model."""
    vc = p.vllm_config
    mml = vc.model_config.max_model_len
    dcp = vc.parallel_config.decode_context_parallel_size
    reqs = [(r.segments, r.output_len) for r in rows if r.num_tokens <= mml]
    stages = [
        _window_need(reqs, n, *_bytes_per_token(p.groups, set(layers), dcp))
        for layers in p.stage_layer_configs
    ]
    need = max(stages, key=lambda x: x["need_bytes"])
    return dict(
        need,
        stage=stages.index(need),
        need_bytes_by_stage=[x["need_bytes"] for x in stages],
        window=n,
        requests_that_fit=len(reqs),
    )


def _bytes_per_token(groups: list, layers: set, dcp: int):
    """(full-attention bytes per token, state bytes per request, sliding
    windows as (tokens, bytes per token)) of the `layers` of one stage."""
    full = state = 0.0
    swa = []
    for g in groups:
        page = sum(
            unpadded(s) for name, s in g.kv_cache_specs.items() if name in layers
        )
        if not page:
            continue
        tokens_per_block = g.block_size * (
            dcp if getattr(g, "dcp_sharded", False) else 1
        )
        params = g.manager_config.params
        window = getattr(params, "sliding_window", None) or getattr(
            params, "attention_chunk_size", None
        )
        if g.manager_cls.__name__ in STATE_MANAGERS:
            state += page
        elif window:
            swa.append((window + tokens_per_block, page / tokens_per_block))
        else:
            full += page / tokens_per_block
    return full, state, swa


def _window_need(reqs: list, n: int, full: float, state: float, swa: list) -> dict:
    count: dict = {}
    uniq = outs = swa_bytes = best = 0.0
    win: deque = deque()
    for segs, out in reqs:
        sb = sum(min(sum(x for _, x in segs) + out, w) * b for w, b in swa)
        win.append((segs, out, sb))
        for s, x in segs:
            c = count.get(s, 0)
            if not c:
                uniq += x
            count[s] = c + 1
        outs += out
        swa_bytes += sb
        if len(win) > n:
            old_segs, old_out, old_sb = win.popleft()
            for s, x in old_segs:
                count[s] -= 1
                if not count[s]:
                    uniq -= x
                    del count[s]
            outs -= old_out
            swa_bytes -= old_sb
        best = max(best, (uniq + outs) * full + swa_bytes + len(win) * state)
    return dict(
        need_bytes=best,
        full_bytes_per_token=full,
        state_bytes_per_request=state,
        swa=swa,
    )
