# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Names that differ between vLLM main and the SlabPool trees of #71224.

On main a slab is one block (`blocks_per_slab` is absent and reads as 1).
"""


def has_slabs(kv_cache_planning) -> bool:
    return hasattr(kv_cache_planning, "_get_region_widths")


def slab_bytes(kv_cache_planning, groups, layout) -> int:
    return kv_cache_planning._get_kv_cache_bytes_per_slab(groups, layout)


def any_block_pool(kv_cache_manager):
    """A block pool of the manager. On main every group shares one; on #71224
    every group has its own over one SlabPool, and from 97b741ecfc
    `KVCacheManager.block_pool` raises for more than one group."""
    return kv_cache_manager.coordinator.single_type_managers[0].block_pool


def held_checkpoints(manager) -> list:
    """Mamba checkpoints a manager holds outside `req_to_blocks`: detached
    prefill checkpoints, and from 62e6261545 the prompt checkpoint kept
    through decode."""
    blocks = [
        b for _, b in getattr(manager, "_pending_prefill_checkpoints", {}).values()
    ]
    return blocks + list(getattr(manager, "_prompt_checkpoints", {}).values())


def num_free_slabs(block_pool) -> int:
    slab_pool = getattr(block_pool, "slab_pool", None)
    if slab_pool is None:
        return block_pool.get_num_free_blocks()
    return slab_pool.get_num_free_slabs()


def free_blocks_by_slab(block_pool) -> dict[int, list[int]]:
    """Free block ids in the slabs a block pool holds, by slab id. #71224 keeps
    them in `open_slabs`, then `free_blocks_by_slab`, then in a list of free
    blocks: `_free_block_order` (ed1e121928) or `_candidates` (dfc72fbb19)."""
    for name in ("open_slabs", "free_blocks_by_slab"):
        if (by_slab := getattr(block_pool, name, None)) is not None:
            return by_slab
    if not hasattr(block_pool, "blocks_per_slab"):
        return {}
    k, refs = block_pool.blocks_per_slab, block_pool.slab_pool.ref_counts
    free = getattr(block_pool, "_free_block_order", None)
    by_slab: dict[int, list[int]] = {}
    for b in free or getattr(block_pool, "_candidates", ()):
        if refs[b // k]:
            by_slab.setdefault(b // k, []).append(b)
    return by_slab
