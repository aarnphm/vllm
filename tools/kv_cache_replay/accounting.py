# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where every byte of the KV cache pool is after a scheduler step.

Categories, in bytes (they add up to the pool):

- live: tokens running requests have written, times the bytes per token of the
  KV cache group; for a Mamba (or other fixed-state) group, one block per
  running request that has computed tokens.
- unwritten: blocks running requests hold beyond their written tokens (the
  partly written last block, lookahead, a state block not yet written).
- internal: unreferenced, uncached blocks inside slabs that hold a referenced
  block.
- padding: slab bytes no block covers, in slabs that hold a referenced block.
- mamba_over: Mamba blocks held beyond one live state per request per group
  (checkpoints, the state copied from at a boundary, speculative blocks).
- cached: cached unreferenced blocks. `stranded` is the part of it inside slabs
  a referenced block holds.
- free: the rest of the free slabs.
- null: slab 0, the null block.

On main a slab is one block, so internal and stranded are 0. Each step costs
O(running requests + held slabs); every `check_every` steps the referenced
counts are recomputed from the block tables and differences are recorded.
"""

from operator import attrgetter

from . import compat

CATEGORIES = (
    "live",
    "unwritten",
    "internal",
    "padding",
    "mamba_over",
    "cached",
    "free",
    "null",
)


class StateHeld:
    """Mamba (fixed-state) blocks per request: the most one request held at
    once in a group (its block table and a detached prefill checkpoint),
    against the planner's `max_allocated_blocks_per_request`."""

    def __init__(self, sched, groups: list[dict]):
        self.sched = sched
        self.G = groups
        self.mgrs = sched.kv_cache_manager.coordinator.single_type_managers
        self.groups = [i for i, g in enumerate(groups) if g["state"]]
        self.hold_max = {gi: 0 for gi in self.groups}
        self.hold_where: dict = {}
        self.hold_over: dict = {gi: set() for gi in self.groups}
        self.last: dict = {}  # gi -> (live states, unwritten blocks)

    def observe(self, step: int) -> None:
        """Count every state group's blocks after `step`."""
        self.last = {gi: self._count(gi, step) for gi in self.groups}

    def _count(self, gi: int, step: int) -> tuple[int, int]:
        """(requests with a live state, blocks of requests with nothing written)."""
        m, reqs = self.mgrs[gi], self.sched.requests
        detached = getattr(m, "_pending_prefill_checkpoints", None) or {}
        cap = self.G[gi]["planner_max_blocks_per_request"]
        is_null = attrgetter("is_null")
        live = unwritten = 0
        for rid, blocks in m.req_to_blocks.items():
            nn = len(blocks) - list(map(is_null, blocks)).count(True)
            held = nn + (rid in detached)
            if held > self.hold_max[gi]:
                self.hold_max[gi] = held
                q = reqs[rid]
                self.hold_where[gi] = dict(
                    step=step,
                    request=rid,
                    num_computed_tokens=q.num_computed_tokens,
                    num_tokens=q.num_tokens,
                    num_prompt_tokens=q.num_prompt_tokens,
                    positions=[i for i, b in enumerate(blocks) if not b.is_null],
                    detached=rid in detached,
                    table_len=len(blocks),
                )
            if held > cap:
                self.hold_over[gi].add(rid)
            if not nn:
                continue
            if reqs[rid].num_computed_tokens > 0:
                live += 1
            else:
                unwritten += nn
        return live, unwritten

    def summary(self) -> dict:
        return {
            gi: dict(
                planner_max_blocks_per_request=self.G[gi][
                    "planner_max_blocks_per_request"
                ],
                max_held=self.hold_max[gi],
                requests_over_planner=len(self.hold_over[gi]),
                where_max=self.hold_where.get(gi),
            )
            for gi in self.groups
        }


class PoolAccounting:
    def __init__(
        self, np, sched, groups: list[dict], slab_bytes: int, num_slabs: int, state
    ):
        from vllm.v1.core import kv_cache_utils as U
        from vllm.v1.core.block_pool import BlockPool

        self.np = np
        self.sched = sched
        self.G = groups
        self.S = slab_bytes
        self.num_slabs = num_slabs
        self.state = state
        km = sched.kv_cache_manager
        self.mgrs = mgrs = km.coordinator.single_type_managers
        self.null_head_len = U.null_head_len
        self.state_g = state.groups
        self.attn_g = [i for i, g in enumerate(groups) if not g["state"]]
        self.stranded_by_k: dict = {}  # k -> [stranded bytes summed over steps, steps]
        self.slabbed = any(g["k"] > 1 for g in groups)
        if not self.slabbed:
            # One block pool, or (#71224 ff712a5908 and later) one pool per
            # group over a shared SlabPool, whose free count is global.
            self.pool0 = mgrs[0].block_pool
            sp0 = getattr(self.pool0, "slab_pool", None)
            assert all(
                m.block_pool is self.pool0
                or (sp0 is not None and m.block_pool.slab_pool is sp0)
                for m in mgrs
            )
            self._count_cached_blocks(U)
            return
        self.slab_pool = slab_pool = mgrs[0].block_pool.slab_pool
        # SlabPool only indexes these lists; numpy arrays let a step read them
        # without a copy.
        assert not any(slab_pool.ref_counts) and not any(slab_pool.cached_counts)
        slab_pool.ref_counts = np.zeros(num_slabs, dtype=np.int64)
        slab_pool.cached_counts = np.zeros(num_slabs, dtype=np.int64)
        by_pool: dict = {}
        for gi, m in enumerate(mgrs):
            by_pool.setdefault(id(m.block_pool), (m.block_pool, []))[1].append(gi)
        # Pools of one blocks_per_slab are accounted together.
        self.kpools: dict = {}
        for pool, gis in by_pool.values():
            e = self.kpools.setdefault(pool.blocks_per_slab, ([], []))
            e[0].append(pool)
            e[1].extend(gis)
        self.pay_of_k = np.zeros(max(g["k"] for g in groups) + 1)
        for k, (_, gis) in self.kpools.items():
            pays = {groups[gi]["payload"] for gi in gis}
            self.pay_of_k[k] = pays.pop() if len(pays) == 1 else -1.0
        self.owner_k = np.zeros(num_slabs, dtype=np.int64)  # k of the slab's pool
        self.own_pay = np.zeros(num_slabs)  # payload of the group that took it
        self._track_slab_owners(BlockPool, list(by_pool.values()))

    def _count_cached_blocks(self, U) -> None:
        """Cached blocks per group, from hooks on the block's hash setters."""
        self.ncached = ncached = [0] * len(self.G)
        block_cls, group_id = U.KVCacheBlock, U.get_group_id
        set_hash, reset_hash = block_cls.set_block_hash, block_cls.reset_hash

        def set_block_hash(block, h, num_tokens=None):
            set_hash(block, h, num_tokens)
            ncached[group_id(h)] += 1

        def reset(block):
            if block.block_hash is not None:
                ncached[group_id(block.block_hash)] -= 1
            reset_hash(block)

        block_cls.set_block_hash, block_cls.reset_hash = set_block_hash, reset

    def _track_slab_owners(self, BlockPool, pools) -> None:
        """Record the blocks_per_slab and payload of every slab a pool takes.
        ed1e121928 takes slabs in `get_new_blocks`; dfc72fbb19 and later
        select blocks and claim them, and a slab changes owner in `_claim_slab`."""
        slab_pool, owner_k, own_pay, pay_of_k = (
            self.slab_pool,
            self.owner_k,
            self.own_pay,
            self.pay_of_k,
        )
        get_new_blocks = BlockPool.get_new_blocks

        def tracked_get_new_blocks(pool, *args, **kwargs):
            ret = get_new_blocks(pool, *args, **kwargs)
            if ret and pool.slab_pool is slab_pool:
                k = pool.blocks_per_slab
                idx = [b.block_id // k for b in ret]
                owner_k[idx] = k
                own_pay[idx] = pay_of_k[k]
            return ret

        BlockPool.get_new_blocks = tracked_get_new_blocks
        claim_slab = getattr(BlockPool, "_claim_slab", None)
        if claim_slab is not None:

            def tracked_claim_slab(pool, *args, **kwargs):
                ret = claim_slab(pool, *args, **kwargs)
                if ret and pool.slab_pool is slab_pool:
                    k = pool.blocks_per_slab
                    i = ret[0].block_id // k
                    owner_k[i] = k
                    if pay_of_k[k] >= 0:
                        own_pay[i] = pay_of_k[k]
                return ret

            BlockPool._claim_slab = tracked_claim_slab
        for pool, gis in pools:
            if pay_of_k[pool.blocks_per_slab] < 0:
                # A slab's blocks belong to the group that took it, so its
                # payload is that group's (MiniMax-M3 mixes 3- and 57-layer
                # groups at k=2).
                for gi in gis:
                    self.mgrs[gi].block_pool = _OwnedPool(
                        pool, self.G[gi]["payload"], own_pay
                    )

    def _referenced(self, m) -> dict:
        """Unique non-null blocks the requests of `m` hold, detached
        checkpoints included."""
        lists = [*m.req_to_blocks.values(), compat.held_checkpoints(m)]
        uniq: dict = {}  # id -> block (KVCacheBlock is not hashable)
        for blocks in lists:
            uniq.update(zip(map(id, blocks), blocks))
        uniq.pop(id(m.block_pool.null_block), None)
        return uniq

    def _unwritten_tokens(self, m, block_size: int) -> int:
        reqs = self.sched.requests
        n = 0
        for rid, blocks in m.req_to_blocks.items():
            d = len(blocks) * block_size - reqs[rid].num_computed_tokens
            if d > 0:
                n += d
        return n

    def account(self, exact: bool) -> tuple[dict, float, dict]:
        """(bytes per category, stranded bytes, check differences), after
        `StateHeld.observe` for the same step."""
        out = dict.fromkeys(CATEGORIES, 0.0)
        G, mgrs = self.G, self.mgrs
        unw_b = [0.0] * len(G)
        for gi in self.attn_g:
            bs = G[gi]["block_size"]
            unw_b[gi] = self._unwritten_tokens(mgrs[gi], bs) / bs * G[gi]["payload"]
        if self.slabbed:
            return self._account_slabs(out, unw_b, exact)
        return self._account_blocks(out, unw_b, exact)

    def _account_slabs(self, out, unw_b, exact):
        np, G, mgrs, S = self.np, self.G, self.mgrs, self.S
        chk: dict = {}
        stranded = 0.0
        st_live = self.state.last
        sp = self.slab_pool
        ref, cached = sp.ref_counts, sp.cached_counts
        held = ref > 0
        held[0] = False
        ks, pay = self.owner_k, self.own_pay
        out["padding"] = float(np.sum((S - ks * pay)[held]))
        free_m = ~held
        free_m[0] = False
        cached_free = float(np.sum((cached * pay)[free_m]))
        for k, (kps, gis) in self.kpools.items():
            inpool = held & (ks == k)
            R = int(ref[inpool].sum())
            Pp = self.pay_of_k[k]
            mixed = Pp < 0
            if mixed:
                # Groups of different payloads in one pool: state groups count
                # their own blocks, attention takes the rest.
                Pp = 0.0
                R_s = 0
                for gi in gis:
                    if G[gi]["state"]:
                        Pg = G[gi]["payload"]
                        live, unw = st_live[gi]
                        Ug = len(self._referenced(mgrs[gi]))
                        R_s += Ug
                        out["live"] += live * Pg
                        out["unwritten"] += unw * Pg
                        out["mamba_over"] += (Ug - live - unw) * Pg
                        if Ug - live - unw < 0:
                            chk[f"g{gi}_over_neg"] = Ug - live - unw
                ag = [gi for gi in gis if not G[gi]["state"]]
                if ag:
                    unw = sum(unw_b[gi] for gi in ag)
                    out["unwritten"] += unw
                    out["live"] += (
                        sum(
                            len(self._referenced(mgrs[gi])) * G[gi]["payload"]
                            for gi in ag
                        )
                        - unw
                    )
                else:
                    chk[f"k{k}_state_ref"] = R - R_s
            elif G[gis[0]]["state"]:
                live = sum(st_live[gi][0] for gi in gis)
                unw = sum(st_live[gi][1] for gi in gis)
                out["live"] += live * Pp
                out["unwritten"] += unw * Pp
                out["mamba_over"] += (R - live - unw) * Pp
                if R - live - unw < 0:
                    chk[f"k{k}_over_neg"] = R - live - unw
            else:
                unw = sum(unw_b[gi] for gi in gis)
                out["unwritten"] += unw
                out["live"] += R * Pp - unw
            # Unreferenced blocks of held slabs: cached (stranded) or not (internal).
            unref = int((k - ref[inpool]).sum())
            n_open = n_str = 0
            b_unref = b_str = 0.0  # at each slab's own payload (mixed pools)
            for pool in kps:
                blocks = pool.blocks
                for slab_id, free in compat.free_blocks_by_slab(pool).items():
                    n_open += len(free)
                    s = len(free) - [blocks[i].block_hash for i in free].count(None)
                    n_str += s
                    b_unref += len(free) * pay[slab_id]
                    b_str += s * pay[slab_id]
            acc = self.stranded_by_k.setdefault(k, [0.0, 0])
            acc[0] += b_str if mixed else n_str * Pp
            acc[1] += 1
            if mixed:
                stranded += b_str
                out["internal"] += b_unref - b_str
            else:
                stranded += n_str * Pp
                out["internal"] += (unref - n_str) * Pp
            if exact:
                chk[f"k{k}_ref_vs_tables"] = R - sum(
                    len(self._referenced(mgrs[gi])) for gi in gis
                )
                chk[f"k{k}_open_vs_unref"] = n_open - unref
        out["cached"] = cached_free + stranded
        out["null"] = S
        out["free"] = sp.get_num_free_slabs() * S - cached_free
        if exact:
            chk["free_slabs"] = int(free_m.sum()) - sp.get_num_free_slabs()
        return out, stranded, chk

    def _account_blocks(self, out, unw_b, exact):
        """One pool, a slab is a block, and groups of every kind share it."""
        G, mgrs, S = self.G, self.mgrs, self.S
        get_hash = attrgetter("block_hash")
        chk: dict = {}
        R = self.num_slabs - 1 - self.pool0.get_num_free_blocks()
        U_state = 0
        cached = 0.0
        for gi in self.state_g:
            m, Pg = mgrs[gi], G[gi]["payload"]
            uniq = self._referenced(m)
            live, unw = self.state.last[gi]
            out["live"] += live * Pg
            out["unwritten"] += unw * Pg
            out["mamba_over"] += (len(uniq) - live - unw) * Pg
            out["padding"] += len(uniq) * (S - Pg)
            hashed = len(uniq) - list(map(get_hash, uniq.values())).count(None)
            cached += (self.ncached[gi] - hashed) * Pg
            U_state += len(uniq)
        if self.attn_g:
            # Attention groups by payload. The largest class's referenced
            # blocks come from the pool (R less the rest), the others by look.
            classes: dict = {}
            for gi in self.attn_g:
                classes.setdefault(G[gi]["payload"], []).append(gi)
            sizes = {
                Pc: sum(sum(map(len, mgrs[gi].req_to_blocks.values())) for gi in gis)
                for Pc, gis in classes.items()
            }
            last = max(sizes, key=sizes.get)
            U_cls = {
                Pc: sum(len(self._referenced(mgrs[gi])) for gi in gis)
                for Pc, gis in classes.items()
                if Pc != last
            }
            U_cls[last] = R - U_state - sum(U_cls.values())
            for Pc, gis in classes.items():
                U_attn = U_cls[Pc]
                nonnull = cached_nonnull = 0
                for gi in gis:
                    m = mgrs[gi]
                    ncb = m.num_cached_block
                    full = type(m).__name__ == "FullAttentionManager"
                    for rid, blocks in m.req_to_blocks.items():
                        nh = self.null_head_len(blocks)
                        nonnull += len(blocks) - nh
                        if not full:  # a sliding window caches some; its tail is short
                            cached_nonnull += (
                                len(blocks)
                                - nh
                                - list(map(get_hash, blocks[nh:])).count(None)
                            )
                        else:  # every block below num_cached_block, plus partial hashes
                            c = max(nh, min(ncb.get(rid, 0), len(blocks)))
                            cached_nonnull += (
                                c
                                - nh
                                + len(blocks)
                                - c
                                - list(map(get_hash, blocks[c:])).count(None)
                            )
                # Blocks two requests share are prefix hits, so cached: dedupe.
                hashed_attn = cached_nonnull - (nonnull - U_attn)
                unw = sum(unw_b[gi] for gi in gis)
                out["unwritten"] += unw
                out["live"] += U_attn * Pc - unw
                out["padding"] += U_attn * (S - Pc)
                cached += (sum(self.ncached[gi] for gi in gis) - hashed_attn) * Pc
                if exact:
                    uniqs = [self._referenced(mgrs[gi]) for gi in gis]
                    chk["attn_ref_vs_tables"] = chk.get("attn_ref_vs_tables", 0) + abs(
                        U_attn - sum(map(len, uniqs))
                    )
                    chk["attn_hashed_formula"] = chk.get(
                        "attn_hashed_formula", 0
                    ) + abs(
                        hashed_attn
                        - sum(
                            len(u) - list(map(get_hash, u.values())).count(None)
                            for u in uniqs
                        )
                    )
        else:
            chk["ref_vs_tables"] = R - U_state
        out["cached"] = cached
        out["null"] = S
        out["free"] = self.pool0.get_num_free_blocks() * S - cached
        return out, 0.0, chk


class _OwnedPool:
    """A group's view of a block pool that groups of different payloads share:
    it records the payload of every slab the group takes."""

    def __init__(self, pool, payload: float, own_pay):
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_pay", payload)
        object.__setattr__(self, "_own_pay", own_pay)

    def __getattr__(self, name):
        return getattr(self._pool, name)

    def __setattr__(self, name, value):
        setattr(self._pool, name, value)

    # The coordinator keys per-pool demand by the pool: one key for all views.
    def __hash__(self):
        return hash(self._pool)

    def __eq__(self, other):
        return getattr(other, "_pool", other) is self._pool

    def get_new_blocks(self, *args, **kwargs):
        ret = self._pool.get_new_blocks(*args, **kwargs)
        if ret:
            k = self._pool.blocks_per_slab
            self._own_pay[[b.block_id // k for b in ret]] = self._pay
        return ret

    def allocate(self, *args, **kwargs):
        # f9f19f3fe8 to 08e21fce18 claim through one `allocate` call.
        ret = self._pool.allocate(*args, **kwargs)
        if ret[0]:
            k = self._pool.blocks_per_slab
            self._own_pay[[b.block_id // k for b in ret[0]]] = self._pay
        return ret

    def claim(self, block_ids, *args, **kwargs):
        pool = self._pool
        k, refs = pool.blocks_per_slab, pool.slab_pool.ref_counts
        fresh = {i // k for i in block_ids if not refs[i // k]}
        ret = pool.claim(block_ids, *args, **kwargs)
        if fresh:
            self._own_pay[list(fresh)] = self._pay
        return ret
