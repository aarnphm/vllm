# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vllm.distributed.kv_events import AllBlocksCleared, KVCacheEvent
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockDemand, BlockPool, BlockSelection, SlabPool
from vllm.v1.core.checkpoint_cache import (
    CheckpointCache,
    CheckpointEvictionPolicy,
    CheckpointNode,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    partial_hash_hits_enabled,
)
from vllm.v1.core.prefix_cache_lookup import (
    extend_full_context_hit,
    split_lookup_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
    create_single_type_manager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    PrefixLookupGroup,
    get_reusable_prefix_length,
)
from vllm.v1.request import Request, RequestStatus


@dataclass(slots=True)
class StepPlan:
    """A request's allocation step counted per device group."""

    request: Request
    hits: tuple[Sequence[KVCacheBlock], ...]
    # Token counts the groups were counted for.
    counts: dict[str, Any]
    groups: dict[BlockPool, BlockDemand]


def _validate_prefix_cache_retention_interval(
    retention_interval: int | None,
    scheduler_block_size: int,
    kv_cache_config: KVCacheConfig,
) -> None:
    if retention_interval is None or retention_interval == 0:
        return

    # Mamba models only support dense (None) or semantic-boundary (0)
    # retention; positive periodic intervals apply only to sliding-window
    # attention.
    if any(
        issubclass(g.manager_cls, MambaManager) for g in kv_cache_config.kv_cache_groups
    ):
        raise ValueError(
            f"prefix_cache_retention_interval ({retention_interval}) "
            "must be 0 or None for models with Mamba KV cache groups."
        )

    # Positive retention intervals sparsify sliding-window checkpoints;
    # full-attention and chunked-local groups cache densely and ignore it
    # (their hit granularity must stay fine).
    if not any(
        issubclass(g.manager_cls, SlidingWindowManager)
        for g in kv_cache_config.kv_cache_groups
    ):
        raise ValueError(
            "prefix_cache_retention_interval is set but this model has "
            "no sliding-window KV cache group, so retention has no "
            "effect. Set it to 0 or None (positive values only apply to "
            "sliding-window attention)."
        )

    if retention_interval < 0 or retention_interval % scheduler_block_size != 0:
        raise ValueError(
            f"prefix_cache_retention_interval ({retention_interval}) "
            "must be non-negative and a multiple of scheduler_block_size "
            f"({scheduler_block_size})."
        )


def replay_boundaries(
    num_prompt_tokens: int,
    num_hash_lookahead_tokens: int,
) -> tuple[int, int]:
    """Prompt positions that sparse retention keeps reachable.

    - Resend of the same prompt: `get_reusable_prefix_length`, which leaves
      the last token for logits and the lookahead tokens for the hash.
    - Request extending the prompt (e.g. the next turn): the full prompt. With
      Mamba and L >= 2 this adds nothing: the state is freed before its
      lookahead hash exists.

    `reachable_block_mask` floors both to the hit alignment, so they keep
    different tails only when a boundary falls in the prompt's last
    `max(1, num_hash_lookahead_tokens)` tokens.
    """
    resend = get_reusable_prefix_length(
        num_prompt_tokens, num_hash_lookahead_tokens=num_hash_lookahead_tokens
    )
    return resend, num_prompt_tokens


def _pin_block(block: KVCacheBlock) -> None:
    assert block.pool is not None and (pool := block.pool()) is not None
    pool.pin_block(block)


def _unpin_block(block: KVCacheBlock) -> None:
    assert block.pool is not None and (pool := block.pool()) is not None
    pool.unpin_block(block)


class KVCacheCoordinator(ABC):
    """Coordinate the KV cache of different KV cache groups."""

    enable_partial_hash_hits = False

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        # The scheduling granularity (LCM of all group block sizes), must be a multiple
        # of the hash_block_size and the block size of each group.
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
        self.scheduler_block_size = scheduler_block_size

        # 0 = keep only semantic boundaries (replay / shared-prefix); None = dense.
        # Positive intervals apply only to sliding-window attention and must be a
        # multiple of `scheduler_block_size`.
        self.retention_interval = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )

        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.enable_kv_cache_events = enable_kv_cache_events
        # Every group's block pool takes its slabs from, and publishes its events
        # to, these.
        self.slab_pool = SlabPool(kv_cache_config.num_blocks)
        # One checkpoint tree indexes the blocks of every group's pool.
        self.checkpoint_cache = CheckpointCache(hash_block_size)
        self.slab_pool.checkpoint_cache = self.checkpoint_cache
        self.checkpoint_cache.on_pin = _pin_block
        self.checkpoint_cache.on_unpin = _unpin_block
        self.full_context_groups: list[PrefixLookupGroup] = []
        self.limited_context_groups: list[PrefixLookupGroup] = []
        self.kv_event_queue: list[KVCacheEvent] = []
        groups = kv_cache_config.kv_cache_groups
        self.single_type_managers = tuple(
            create_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=BlockPool(
                    kv_cache_config.num_blocks,
                    enable_caching,
                    hash_block_size,
                    enable_kv_cache_events,
                    metrics_collector,
                    num_hash_lookahead_tokens,
                    slab_pool=self.slab_pool,
                    kv_event_queue=self.kv_event_queue,
                    blocks_per_slab=kv_cache_group.blocks_per_slab,
                    # Packed groups fill the free blocks of their slabs first.
                    slab_sharing_preference="shared"
                    if kv_cache_group.manager_cls.packs_slabs
                    else kv_cache_config.slab_sharing_preference,
                ),
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                scheduler_block_size=self.scheduler_block_size,
                needs_kv_cache_zeroing=self.kv_cache_config.needs_kv_cache_zeroing,
                retention_interval=self.retention_interval,
            )
            for i, kv_cache_group in enumerate(groups)
        )
        self.device_managers = tuple(
            m
            for m, group in zip(self.single_type_managers, groups)
            if not group.host_resident
        )
        # Held slabs can satisfy only their owner. Leave each other group
        # enough capacity for one request before taking optional slabs.
        if len(self.device_managers) > 1:
            for m in self.device_managers:
                peak = m.max_admission_blocks_per_request or cdiv(
                    max_model_len, m.block_size
                )
                m.block_pool.slab_reserve = m.block_pool.slabs_to_cover(
                    peak, free_blocks=0
                )
        self.group_block_sizes = tuple(
            manager.block_size for manager in self.single_type_managers
        )

    def get_remaining_blocks(
        self, request: Request, num_tokens: int, main_end: int
    ) -> Counter[int]:
        """Blocks per group id an admitted request still takes to hold
        `num_tokens` tokens."""
        computed = request.num_computed_tokens
        return Counter(
            {
                m.kv_cache_group_id: m.get_num_blocks_to_reserve(
                    request,
                    (),
                    total_computed_tokens=computed,
                    num_local_computed_tokens=computed,
                    num_tokens_main_model=main_end,
                    num_tokens=num_tokens,
                )
                for m in self.device_managers
            }
        )

    def get_num_slabs(self, blocks: Mapping[int, int]) -> int:
        """Free slabs `blocks` more blocks per group id take beyond the free
        blocks of held slabs."""
        return sum(
            m.block_pool.slabs_to_cover(blocks.get(m.kv_cache_group_id, 0))
            for m in self.device_managers
        )

    def plan_step(
        self,
        request: Request,
        hits: tuple[Sequence[KVCacheBlock], ...],
        **counts: Any,
    ) -> StepPlan | None:
        """Plan each device group's allocation unless a hit must wait."""
        groups = {}
        for m in self.device_managers:
            demand = m.get_block_demand(request, hits[m.kv_cache_group_id], counts)
            if demand is None:
                return None
            groups[m.block_pool] = demand
        return StepPlan(request, hits, counts, groups)

    def get_full_blocks(
        self, plan: StepPlan, full_num_tokens: int
    ) -> dict[BlockPool, int]:
        """Blocks needed for full-sequence admission, including this step's peak."""
        step_end = plan.counts["num_tokens_main_model"]
        lookahead = plan.counts["num_tokens"] - step_end
        counts: dict[str, Any] = {
            **plan.counts,
            "step_end": step_end,
            "num_tokens_main_model": full_num_tokens,
            "num_tokens": min(full_num_tokens + lookahead, self.max_model_len),
        }
        full = {}
        for m in self.device_managers:
            demand = plan.groups[m.block_pool]
            peak = m.get_num_blocks_to_reserve(plan.request, demand.hits, **counts)
            full[m.block_pool] = max(peak, demand.num_blocks)
        return full

    def fits_alone(
        self,
        request: Request,
        hits: tuple[Sequence[KVCacheBlock], ...],
        num_hit_tokens: int,
        num_lookahead_tokens: int = 0,
    ) -> bool:
        """Whether the request could hold its whole sequence from these hits
        with the pool to itself. A cached block holds its whole slab, so a hit
        spread over many slabs can take more than recomputing it."""
        if self.defers_hit(request.request_id, hits, num_hit_tokens):
            # The hit waits a step for its blocks rather than being shortened.
            return True
        counts: dict[str, Any] = {
            "total_computed_tokens": num_hit_tokens,
            "num_local_computed_tokens": num_hit_tokens,
            "num_tokens_main_model": request.num_tokens,
            "num_tokens": min(
                request.num_tokens + num_lookahead_tokens, self.max_model_len
            ),
        }
        groups = {}
        for m in self.device_managers:
            kept = m.keep_hits(
                request.request_id, hits[m.kv_cache_group_id], num_hit_tokens
            )
            num_blocks = m.get_num_blocks_to_reserve(request, kept, **counts)
            groups[m.block_pool] = BlockDemand(num_blocks, kept)
        return self.slab_pool.fits(groups, alone=True)

    def find_cache_hit(
        self, request: Request, max_cache_hit_length: int, num_lookahead_tokens: int = 0
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """The longest cache hit the request could start from with the pool to
        itself, or the longest hit if none, not even recomputing, could."""

        def find(max_length: int) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
            return self.find_longest_cache_hit(
                request.block_hashes, max_length, request.num_tokens
            )

        hit = find(max_cache_hit_length)
        if not hit[1] or self.fits_alone(request, *hit[:2], num_lookahead_tokens):
            return hit
        # Whole-block full-attention hits only add slabs as they grow. Other
        # hits can drop slabs (e.g. a sliding window moves off a boundary),
        # so try each shorter hit in descending order.
        can_bisect = not self.enable_partial_hash_hits and all(
            isinstance(m, FullAttentionManager) for m in self.device_managers
        )
        lo, hi = 0, hit[1] - 1
        while lo <= hi:
            bound = (lo + hi) // 2 if can_bisect else hi
            probe = find(bound)
            if self.fits_alone(request, *probe[:2], num_lookahead_tokens):
                hit, lo = probe, bound + 1
            else:
                hi = probe[1] - 1
        return hit

    def allocate(
        self,
        plan: StepPlan,
        keep_free: int,
        reserved: Mapping[int, int],
        full_num_tokens: int | None = None,
    ) -> list[BlockSelection] | None:
        by_pool = (
            {
                m.block_pool: reserved.get(m.kv_cache_group_id, 0)
                for m in self.device_managers
            }
            if reserved
            else None
        )
        full = (
            self.get_full_blocks(plan, full_num_tokens)
            if full_num_tokens is not None
            else None
        )
        return self.slab_pool.try_allocate(
            plan.groups, keep_free=keep_free, reserved=by_pool, full=full
        )

    def get_growth_blocks(self, num_tokens: int) -> Counter[int]:
        """Blocks per group a speculative step takes beyond those already held."""
        return Counter(
            {
                m.kv_cache_group_id: blocks
                for m in self.device_managers
                if (blocks := m.get_growth_blocks(num_tokens))
            }
        )

    def get_num_state_headroom_slabs(self, request_id: str, num_tokens: int) -> int:
        """Whole slabs for the states of other requests to grow."""
        return sum(
            m.block_pool.slabs_to_cover(blocks, free_blocks=0)
            for m in self.device_managers
            if (blocks := m.get_state_headroom_blocks(request_id, num_tokens))
        )

    def post_process_allocation(
        self,
        request: Request,
        selections: list[BlockSelection],
        skip_zeroing_group_ids: tuple[int, ...],
        *,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        delay_cache_blocks: bool = False,
    ) -> tuple[list[KVCacheBlock], ...]:
        """Install claimed blocks and queue the step's copy and cache work."""
        new_blocks = []
        for i, (m, selection) in enumerate(
            zip(self.single_type_managers, selections, strict=True)
        ):
            kept_hits, blocks = selection
            # A step with neither hits nor new blocks only extends the table.
            changed = bool(kept_hits or blocks)
            if changed:
                m.process_partial_hits(
                    request,
                    kept_hits,
                    blocks,
                    total_computed_tokens=total_computed_tokens,
                    num_local_computed_tokens=num_local_computed_tokens,
                    num_tokens_main_model=num_tokens_main_model,
                )
                m.record_blocks_for_zeroing(
                    request,
                    kept_hits,
                    blocks,
                    total_computed_tokens=total_computed_tokens,
                    num_local_computed_tokens=num_local_computed_tokens,
                    num_tokens_main_model=num_tokens_main_model,
                    zero_external=i not in skip_zeroing_group_ids,
                )
            new_blocks.append(
                m.update_block_table(
                    request,
                    kept_hits,
                    blocks,
                    total_computed_tokens=total_computed_tokens,
                    num_local_computed_tokens=num_local_computed_tokens,
                    num_tokens_main_model=num_tokens_main_model,
                    delay_cache_blocks=delay_cache_blocks,
                )
            )
            if changed:
                m.prepare_checkpoint(
                    request,
                    blocks,
                    total_computed_tokens=total_computed_tokens,
                    num_tokens_main_model=num_tokens_main_model,
                    delay_cache_blocks=delay_cache_blocks,
                )
        return tuple(new_blocks)

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Return the prefix eligible for hashing."""
        return num_computed_tokens

    def cache_blocks(
        self, request: Request, num_computed_tokens: int, *, start: int | None = None
    ) -> None:
        """Cache the blocks for the request.

        When `start` is supplied, also index the new prompt boundaries where
        all groups can resume. Decode checkpoints wait for the model output.
        """
        boundaries = replay_boundaries(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )
        num_cacheable_tokens = self.get_num_cacheable_tokens(num_computed_tokens)
        for manager in self.single_type_managers:
            if not manager.enable_caching:
                continue
            manager.cache_blocks(
                request,
                num_cacheable_tokens,
                retention_interval=self.retention_interval,
                replay_boundaries=boundaries,
            )
        if start is not None and start < request.num_prompt_tokens:
            self.cache_checkpoints(
                request, start, min(num_cacheable_tokens, request.num_prompt_tokens)
            )

    def get_replay_boundaries(self, request: Request) -> tuple[int, ...]:
        boundaries = replay_boundaries(
            request.num_prompt_tokens, self.num_hash_lookahead_tokens
        )
        if request.shared_prefix_boundary:
            return (*boundaries, request.shared_prefix_boundary)
        return boundaries

    @property
    def checkpoint_alignment(self) -> int:
        return self.scheduler_block_size

    def get_checkpoint_start(self, request: Request) -> int:
        # Scheduling already indexed the prompt up to the last known hash.
        completed = request.num_computed_tokens - request.num_in_flight_tokens
        return min(
            max(request.num_prompt_tokens, completed),
            len(request.block_hashes) * self.hash_block_size,
        )

    def cache_checkpoints(
        self, request: Request, start: int = 0, prompt_end: int | None = None
    ) -> None:
        """Index scheduled prompt blocks and completed decode states."""
        if not self.checkpoint_cache.block_sizes:
            return
        completed = (
            request.num_computed_tokens - request.num_in_flight_tokens
            if prompt_end is None
            else prompt_end
        )
        step = self.checkpoint_alignment
        end = min(completed, len(request.block_hashes) * self.hash_block_size)
        interval = self.retention_interval
        # Keep the prompt recent even after decode releases its local state.
        if (
            prompt_end is None
            and interval is not None
            and completed >= request.num_prompt_tokens
        ):
            pos = get_reusable_prefix_length(
                request.num_prompt_tokens, self.num_hash_lookahead_tokens, step
            )
            if 0 < pos <= end:
                self.checkpoint_cache.touch(
                    request.block_hashes[pos // self.hash_block_size - 1]
                )

        start = round_down(start, step) + step
        if start > end:
            return

        if interval is None:
            for pos in range(start, end + 1, step):
                self._cache_checkpoint(request, pos)
            return

        # The sparse mask retains replay positions and optional periodic windows.
        if start <= request.num_prompt_tokens or interval:
            positions = {
                round_down(n, step) for n in self.get_replay_boundaries(request)
            }
            if interval:
                first = round_down(start - 1, interval) + interval
                positions.update(range(first, end + 1, interval))
            for pos in sorted(positions):
                if start <= pos <= end:
                    self._cache_checkpoint(request, pos)

        if interval == 0 and end > request.num_prompt_tokens:
            # Save committed states before the request releases them.
            size = self.scheduler_block_size
            first = round_down(max(start - 1, request.num_prompt_tokens), size) + size
            for pos in range(first, end + 1, size):
                self._cache_checkpoint(request, pos, save_decode=True)

    def _cache_checkpoint(
        self, request: Request, pos: int, *, save_decode: bool = False
    ) -> None:
        """Index a checkpoint only when every group can resume here."""
        step = self.checkpoint_alignment
        hashes = request.block_hashes
        key = hashes[pos // self.hash_block_size - 1]
        if key in self.checkpoint_cache.nodes:
            return

        parent = self.checkpoint_cache.find_checkpoint(hashes, pos - step, step)
        node = self._build_checkpoint(
            hashes, pos, parent, request, save_decode=save_decode
        )
        if node is not None:
            self.checkpoint_cache.insert(key, node, request.num_prompt_tokens)

    def _build_checkpoint(
        self,
        hashes: list[BlockHash],
        pos: int,
        parent: BlockHash | None,
        request: Request | None = None,
        *,
        save_decode: bool = False,
    ) -> CheckpointNode | None:
        managers = self.single_type_managers
        first_block = [0] * len(managers)
        for group in self.limited_context_groups:
            first, end = group.get_required_context_block_range(pos, pos)
            for gid in group.group_ids:
                first_block[gid] = first
                if save_decode:
                    assert request is not None
                    managers[gid].cache_decode_blocks(request, first, end)

        parent_tokens = (
            self.checkpoint_cache.nodes[parent].num_tokens if parent is not None else 0
        )

        blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in managers]
        for gid, size in self.checkpoint_cache.block_sizes.items():
            # Only complete blocks can be inherited from the parent.
            first = max(first_block[gid], parent_tokens // size)
            blocks = managers[gid].get_cached_blocks(hashes, first, pos, request)
            if blocks is None:
                return None
            blocks_by_group[gid] = blocks
        if not any(blocks_by_group):
            return None
        return CheckpointNode(parent, pos, first_block, blocks_by_group)

    def _rollback_cache_blocks(self, request: Request) -> None:
        """Discard writes cancelled by priority preemption before execution."""
        for manager in self.single_type_managers:
            blocks = manager.req_to_blocks.get(request.request_id, ())
            start = request.num_computed_tokens // manager.block_size
            pool = manager.block_pool
            pool.evict_blocks(
                {
                    block.block_id
                    for block in blocks[start:]
                    if (block.block_hash_num_tokens or 0) > request.num_computed_tokens
                    and pool.is_block_unmaterialized(block)
                }
            )

    def _cache_prefix_on_free(self, request: Request) -> None:
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        if not self.checkpoint_cache.block_sizes:
            return
        # Preemption frees the request before changing its status.
        if request.status == RequestStatus.RUNNING:
            self._rollback_cache_blocks(request)
        if self.retention_interval is None:
            return

        # Save the last complete decode window before releasing its blocks.
        processed = min(
            request.num_computed_tokens - request.num_in_flight_tokens,
            len(request.block_hashes) * self.hash_block_size,
        )
        boundary = round_down(processed, self.scheduler_block_size)
        if boundary > request.num_prompt_tokens:
            self._cache_checkpoint(request, boundary, save_decode=True)

    def find_checkpoint_hit(
        self, block_hashes: list[BlockHash], max_cache_hit_length: int
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """The longest indexed checkpoint, extended by cached full attention."""
        alignment = self.checkpoint_alignment
        end = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            alignment,
        )
        key = self.checkpoint_cache.find_checkpoint(block_hashes, end, alignment)
        node = self.checkpoint_cache.nodes[key] if key is not None else None
        hit = shared = node.num_tokens if node else 0
        if hit < end and self.limited_context_groups and self.full_context_groups:
            group = self.full_context_groups[0]
            pool = self.single_type_managers[group.group_ids[0]].block_pool
            shared = extend_full_context_hit(
                group, pool, block_hashes, hit, end, alignment
            )
            if shared > hit and self.retention_interval is not None:
                # A sibling can branch inside a retained window. Validate
                # just that boundary without indexing every shorter prefix.
                node = self._build_checkpoint(block_hashes, shared, key) or node
        null = KVCacheBlock(-1)
        blocks, hit = self.checkpoint_cache.get_checkpoint_blocks(
            node, len(self.single_type_managers), null
        )
        for gid, group_blocks in enumerate(blocks):
            # Each group's pool has its own null block.
            pool_null = self.single_type_managers[gid].block_pool.null_block
            for i, block in enumerate(group_blocks):
                if block is not null:
                    break
                group_blocks[i] = pool_null
        return tuple(blocks), hit, shared - hit

    def emit_cached_block_events(
        self, request: Request, computed_blocks: tuple[list[KVCacheBlock], ...]
    ) -> None:
        for group_idx, group_blocks in enumerate(computed_blocks):
            if group_blocks:
                manager = self.single_type_managers[group_idx]
                manager.block_pool.emit_cached_block_events(
                    request,
                    len(group_blocks),
                    manager.block_size,
                    group_idx,
                )

    def reset_prefix_cache(self) -> bool:
        """Reset the group caches and emit a single global reset event."""
        if self.slab_pool.get_num_free_slabs() == len(self.slab_pool.slabs) - 1:
            # Unpin every block so the pools can drop their hashes.
            self.checkpoint_cache.evict(len(self.slab_pool.slabs) ** 2)
            assert not self.checkpoint_cache.nodes
        if not all(
            [
                m.block_pool.reset_prefix_cache(emit_event=False)
                for m in self.single_type_managers
            ]
        ):
            return False
        for manager in self.single_type_managers:
            manager.reset_prefix_cache()
        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())
        return True

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events of every group's block pool."""
        events = self.kv_event_queue[:]
        self.kv_event_queue.clear()
        return events

    def evict_blocks(self, block_ids: Sequence[Iterable[int]]) -> None:
        """Evict blocks from the prefix cache, given their IDs per group."""
        for manager, group_block_ids in zip(self.single_type_managers, block_ids):
            manager.block_pool.evict_blocks(group_block_ids)

    def free(self, request: Request) -> None:
        """Free the blocks for the request.

        Args:
            request: The request.

        """
        self._cache_prefix_on_free(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Pop the request's bookkeeping from all single-type managers and
        return its blocks without returning them to the block pool. The
        caller must eventually pass the returned blocks to
        `block_pool.free_blocks`, freeing them in reverse order (so that
        tail blocks are evicted first).

        Args:
            request: The request.

        Returns:
            The request's blocks in allocation order.

        """
        blocks: list[KVCacheBlock] = []
        self._cache_prefix_on_free(request)
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
        num_scheduled_tokens: int | None = None,
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            processed_computed_tokens: Computed-token prefix length covering
                fully processed and committed tokens only (safe to free).
            num_prompt_tokens: Optional prompt length. R-SWA managers use this to
                free gap blocks between the prefill tail and decode window; other
                manager types ignore it.
            num_scheduled_tokens: Computed-token prefix length including
                in-flight tokens, for managers that free by the scheduled boundary.

        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(
                request_id,
                num_scheduled_tokens
                if num_scheduled_tokens is not None
                and manager.frees_by_scheduled_tokens
                else processed_computed_tokens,
                num_prompt_tokens,
            )

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """Get the blocks for the request."""
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Returns the per-group hit blocks, the hit length, and the number of
        `num_uncached_common_prefix_tokens` (a shared prefix that a
        sparse-retention group has not cached yet; 0 unless hybrid).

        `num_request_tokens` is the request length in the coordinates of
        `block_hashes`. `None` means `max_cache_hit_length + 1`, which is
        at most the request length: an underestimate only asks for more blocks,
        while an overestimate could skip blocks a draft reads.
        """
        pass

    def has_unmaterialized_hit(
        self,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
    ) -> bool:
        """Whether adopting `new_computed_blocks` would read a block cached in
        the current step before its contents are materialized on device."""
        return any(
            manager.has_unmaterialized_hit(blocks, num_local_computed_tokens)
            for manager, blocks in zip(self.single_type_managers, new_computed_blocks)
        )

    def new_step_starts(self) -> None:
        """Notify each manager that a new step is starting."""
        for manager in self.single_type_managers:
            manager.new_step_starts()

    def defers_hit(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_computed_tokens: int,
    ) -> bool:
        """Whether any group must wait a step to read a kept block."""
        return any(
            manager.defers_hit(request_id, blocks, num_computed_tokens)
            for manager, blocks in zip(
                self.single_type_managers, new_computed_blocks, strict=True
            )
        )


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.group_block_size = self.kv_cache_config.kv_cache_groups[0].block_size
        self.manager_config = self.kv_cache_config.kv_cache_groups[0].manager_config
        self.dcp_world_size = self.single_type_managers[0].dcp_world_size
        self.block_size = self.single_type_managers[0].block_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.single_type_managers[0].block_pool,
            block_size=self.group_block_size,
            manager_config=self.manager_config,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            num_request_tokens=num_request_tokens,
        )
        # Single group: nothing "uncached common" -- no other group to lag it.
        return hit_blocks, hit_length, 0


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        allow_partial_hash_hits: bool = True,
        enable_checkpoint_cache: bool = False,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.dcp_world_size = dcp_world_size
        # Only groups that participate in prefix caching must satisfy the
        # divisibility constraint; groups that opt out (e.g. circular buffers
        # such as the GLM-5.3-Flash indexer tail) are scratch and excluded.
        cacheable_block_sizes = [
            manager.block_size
            for manager, group in zip(
                self.single_type_managers, kv_cache_config.kv_cache_groups
            )
            if group.prefix_cacheable
        ]
        assert all(
            block_size % hash_block_size == 0 for block_size in cacheable_block_sizes
        ), (
            "Each KV cache group's real block_size must be divisible by "
            f"hash_block_size. block_sizes={cacheable_block_sizes}, "
            f"hash_block_size={hash_block_size}"
        )
        if dcp_world_size > 1:
            for g in kv_cache_config.kv_cache_groups:
                assert issubclass(g.manager_cls, FullAttentionManager) or (
                    not g.dcp_sharded
                ), (
                    "DCP with hybrid KV cache layouts only supports "
                    "full-attention, Mamba, and replicated draft groups, got: "
                    f"{g.manager_cls.__name__}."
                )
        # Fine-grained hash hits require compatible cache managers in every
        # group. TP needs hashing finer than the Mamba block;
        # DCP accepts equality because it scales the effective full-attention
        # block instead.
        self.enable_partial_hash_hits = (
            allow_partial_hash_hits
            and kv_cache_config.cache_hit_alignment_tokens in (None, hash_block_size)
            and partial_hash_hits_enabled(
                kv_cache_config.kv_cache_groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in self.single_type_managers],
            )
        )
        cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = cache_hit_alignment_tokens
        self.verify_and_split_kv_cache_groups()
        self._setup_checkpoints(enable_checkpoint_cache)

    @property
    def checkpoint_alignment(self) -> int:
        return self._cache_hit_alignment_tokens

    def _setup_checkpoints(self, enable: bool) -> None:
        full, limited = split_lookup_groups(self.attention_groups)
        self.full_context_groups = full
        self.limited_context_groups = limited
        if not enable:
            return
        managers = self.single_type_managers
        retention = self.retention_interval
        if not any(g.manager_cls.supports_sparse_retention for g in limited):
            retention = None
        window_reaches = []
        for g in limited:
            if any(managers[i].dcp_world_size != 1 for i in g.group_ids):
                return
            window_reaches.append(g.manager_cls.sliding_window_reach(g.manager_config))

        # Checkpoints need fixed dependencies.
        for m in managers:
            if m.retains_longer_hit or isinstance(m, DFlashSlidingWindowManager):
                return

        if not limited:
            policy = CheckpointEvictionPolicy.TAIL_FIRST
        elif retention is None and max(window_reaches) >= 2 * self.scheduler_block_size:
            # Dense overlapping windows are cheaper to look up directly.
            return
        elif retention == 0 and min(window_reaches) > self.scheduler_block_size:
            policy = CheckpointEvictionPolicy.PREFER_PROMPT
        else:
            policy = CheckpointEvictionPolicy.PREFER_LAST
        self.retention_interval = retention
        self.checkpoint_cache.eviction_policy = policy
        self.checkpoint_cache.block_sizes = {
            i: g.block_size for g in (*limited, *full) for i in g.group_ids
        }

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        # Fine-grained partial hits may return hash-block-aligned lengths;
        # otherwise it must stay scheduler-block-aligned.
        return (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.scheduler_block_size
        )

    def verify_and_split_kv_cache_groups(self) -> None:
        """Groups KV cache groups by their manager policy for efficient batch processing
        during cache hit lookup.
        """
        # Groups that opt out of prefix caching (e.g. circular buffers) hold
        # per-request scratch and never take part in hit lookup; their slot in
        # the per-group hit tuple stays empty.
        groups = self.kv_cache_config.kv_cache_groups
        self.attention_groups = [
            PrefixLookupGroup(group.manager_config, group.block_size, [i])
            for i, group in enumerate(groups)
            if group.prefix_cacheable
        ]

        assert self.attention_groups, (
            "HybridKVCacheCoordinator requires at least one cacheable group."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
        )

        # Dense reference group for per-group lookups (None when the model
        # has no full-attention layers): full attention is downward-closed,
        # so any group reporting a longer per-group hit implies the union of
        # per-group hits is not consistent at a single boundary (#46453).
        first = self.attention_groups[0]
        self.full_attention_group_id: int | None = (
            first.group_ids[0]
            if issubclass(first.manager_cls, FullAttentionManager)
            else None
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Largest finalized prefix a future cache hit could match."""
        # Hits are scheduler-block aligned, except partial hits: their sub-block
        # Mamba tails publish only at the exact chunk end, so keep it unrounded.
        if self.enable_partial_hash_hits:
            return num_computed_tokens
        return round_down(num_computed_tokens, self.scheduler_block_size)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.
            num_request_tokens: The request length; see the base class.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the reconciled (combined) cache hit.
                - `num_uncached_common_prefix_tokens`: a shared prefix that a
                  sparse-retention group has not cached yet (0 unless hybrid).

        """
        if self.checkpoint_cache.block_sizes:
            return self.find_checkpoint_hit(block_hashes, max_cache_hit_length)
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0].manager_cls, FullAttentionManager
        )

        while True:
            curr_hit_length = hit_length

            for manager_config, block_size, group_ids in self.attention_groups:
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                cached_blocks = hit_blocks_by_group[first_group_id]
                if (
                    issubclass(manager_cls, FullAttentionManager)
                    and cached_blocks is not None
                ):
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    continue

                hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=block_hashes,
                    max_length=curr_hit_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.single_type_managers[first_group_id].block_pool,
                    block_size=block_size,
                    manager_config=manager_config,
                    alignment_tokens=self._cache_hit_alignment_tokens,
                    dcp_world_size=self.single_type_managers[
                        first_group_id
                    ].dcp_world_size,
                    num_request_tokens=num_request_tokens,
                )
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks

                longest_hit_length = max(longest_hit_length, curr_hit_length)

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate every full-attention group (target and draft) blocks
        # to final hit_length.
        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            manager = self.single_type_managers[group.group_ids[0]]
            if manager.retains_longer_hit:
                continue
            group_block_size = manager.block_size
            num_blocks = cdiv(hit_length, group_block_size)
            partial_hash = (
                block_hashes[hit_length // self.hash_block_size - 1]
                if hit_length % group_block_size != 0
                else None
            )
            for group_id in group.group_ids:
                block_pool = self.single_type_managers[group_id].block_pool
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]
                    if (
                        partial_hash is not None
                        and blks
                        and block_pool.is_block_unmaterialized(blks[-1])
                    ):
                        # Full attention is downward-closed only for
                        # materialized blocks: an unmaterialized block from
                        # this step cannot back a pre-forward CoW. Fall back to
                        # an already-materialized partial block at `hit_length`
                        # if one is cached.
                        cached = block_pool.get_cached_block(partial_hash, [group_id])
                        if cached and not block_pool.is_block_unmaterialized(cached[0]):
                            blks[-1] = cached[0]

        # Uncached shared prefix detection: if any attn. group cached a longer
        # prefix than the reconciled hit, it is an uncached common prefix across
        # requests that a sparse-retention group hasn't cached yet.
        num_uncached_common_prefix_tokens = longest_hit_length - hit_length
        cache_hit_blocks = tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        )
        return cache_hit_blocks, hit_length, num_uncached_common_prefix_tokens

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Like find_longest_cache_hit but evaluates each group independently.

        Returns:
            (blocks_per_group, hit_lengths_per_group)

        """
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups

        for manager_config, block_size, group_ids in self.attention_groups:
            manager_cls = manager_config.manager_cls
            manager = self.single_type_managers[group_ids[0]]
            blocks, group_hit = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=manager.block_pool,
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=self._cache_hit_alignment_tokens,
                dcp_world_size=manager.dcp_world_size,
                num_request_tokens=num_request_tokens,
            )
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit

        return tuple(hit_blocks), tuple(hit_lengths)


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_in_flight_tokens: int,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
    allow_partial_hash_hits: bool = True,
    enable_checkpoint_cache: bool = False,
) -> KVCacheCoordinator:
    no_cache_cls = KVCacheCoordinatorNoPrefixCache
    hybrid_cls = HybridKVCacheCoordinator
    if kv_cache_config.hisparse_host_num_blocks is not None:
        from vllm.v1.hisparse.coordinator import (
            HiSparseHybridKVCacheCoordinator,
            HiSparseKVCacheCoordinatorNoPrefixCache,
        )

        no_cache_cls = HiSparseKVCacheCoordinatorNoPrefixCache
        hybrid_cls = HiSparseHybridKVCacheCoordinator
    if not enable_caching:
        return no_cache_cls(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    return hybrid_cls(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        allow_partial_hash_hits=allow_partial_hash_hits,
        enable_checkpoint_cache=enable_checkpoint_cache,
    )
