# KV cache replay

This tool replays a request trace through the v1 `Scheduler` and `KVCacheManager` of any vLLM source tree on a CPU-only machine.
It loads no weights and runs no model.
The model is built on the meta device from its `config.json`, so the KV cache groups, page sizes and block sizes are the ones the tree would build on the GPU it emulates.
The tree's own `get_kv_cache_configs` then sizes the pool.
Each step, a mock model output samples one token for every request whose scheduled tokens reach its end.

The question it answers is how a change to the KV cache manager, the block pool or the scheduler moves prefix cache hits, preemptions and pool use on a given model and workload.
Because two commits see the same trace, the same model and the same pool bytes, a difference between them comes from the code.
A replay of 1000 requests takes seconds to minutes, where the same comparison on GPUs takes a node and an hour.

## Quick start

Run these commands from the root of a vLLM checkout, in an environment that has vLLM's Python dependencies and a CPU build of PyTorch.

```bash
python -m tools.kv_cache_replay run \
    --model Qwen/Qwen3.8-Flash-Next --tp 2 --kv-cache-layout BLNHC \
    --trace agentx-longtail --kv-gib x1.5 --closed-loop 64 \
    --max-requests 1000 --out main.json
```

`--model` takes a Hugging Face id or a local directory.
Only the config files are downloaded.
`--vllm-src` picks the tree to replay and defaults to the checkout the tool is in.
The summary goes to `--out` as JSON, and a short version is printed.

To compare commits, give `compare` a checkout and one `--arm NAME=REF[+PATCH]` per arm.
Each arm gets a detached worktree with the patch applied by `git apply`, and the arguments after `--` go to `run` for every arm.

```bash
python -m tools.kv_cache_replay compare --repo ~/vllm \
    --arm main=eb8aff0a4b \
    --arm head=a38fc666c7 \
    --arm fix=a38fc666c7+tools/kv_cache_replay/examples/exclusive_policy_fixes.diff \
    -- --model Qwen/Qwen3.8-Flash-Next --tp 2 --kv-cache-layout BLNHC \
       --trace agentx-longtail --kv-gib x1.5 --closed-loop 64 --max-requests 1000
```

```text
arm   commit      hit %  preemptions  steps  steps/base  finished  refused  failed allocs
main  eb8aff0a4b   65.0            7  36636       1.000  968/1000     2059              7
head  a38fc666c7   85.0            0  37510       1.024  968/1000     6116              0
fix   a38fc666c7   88.3            0  35972       0.982  968/1000      536              0
```

The first arm is the base of the `steps/base` column.
The `head` and `fix` arms are #71224, which splits the KV cache pool into slabs: a slab is a fixed-size chunk of the pool that holds `blocks_per_slab` blocks of one KV cache group.
`examples/exclusive_policy_fixes.diff` changes the exclusive slab policy of `BlockPool` and `SlabPool`:
- the full-sequence check gives no credit for free blocks of slabs the group already holds;
- an uncached free block of a held slab is taken before a free slab with cached blocks is evicted;
- the request's next block in its own slab is evicted only if it was released before the next free slab;
- a cached block stranded in a held slab is evicted if it was released before the oldest cached free slab.

Both #71224 arms preempt no request here, and `fix` takes fewer steps than main; preemptions are what predict GPU throughput (see Metrics).
Over 3000 requests `fix` reaches 90.9% against main's 68.5%, and on models where the head preempts (deepseek-v4-flash, kimi-k3.1-pro, inkling-2-mini with the BLHNC layout) the patch takes preemptions to 0 or 1.
`examples/layout_choice.diff` changes how the engine core picks the KV cache layout when the backends accept more than one: it plans the model under each and keeps the layout whose `max_model_len` request holds the fewest bytes in whole slabs.
A layer-outer slab has one region per layer of the group with the most layers, so a group with few layers leaves most of its slab empty; on MiniMax-M3 at TP4 (3 dense layers next to groups of 19) the head picks LBHNC and holds 7.23M tokens, BLHNC holds 8.53M like main.
`run` applies the same choice when the tree has the patch and `--kv-cache-layout` is not given.
At 600 requests of agentx-longtail on MiniMax-M3 (`--tp 4`, no `--kv-cache-layout`), main gets 92.0% with 0 preemptions, the head 91.5% with 6, and the head with this patch 92.0% with 0 in main's step count.
`examples/full_context_hash_extension.diff` is for #73790 at 7f147ed374 and 42d0948b26. When a model has no limited-context groups (deepseek-v4.1-flash), `find_longest_cache_hit` stops at the last checkpoint, because the hash extension past it runs only next to a limited group; the patch extends every full-context group past the last checkpoint and trims to the shortest.
On deepseek-v4.1-flash at 7f147ed374 it takes agentx-longtail from 84.8% to 92.0% and weka-cc-s64 from 88.8% to 91.7%, both with 0 preemptions; main gets 92.4% and 91.9% with 149 and 18.
From f3c3d98d0e on, #73790 gets 92.6% and 91.9% without it, and the patch changes no step.

`finished` is 968 of 1000 because 32 requests of this trace are longer than the model's `max_model_len`; they are skipped and counted in `skipped_too_long`.

Arms run one at a time unless `--jobs` says otherwise.
Each arm writes `<arm>.json` and `<arm>.log` to `--out-dir`, and the table goes to `table.txt` there.
By default `--out-dir` is a new directory under `~/.cache/vllm/kv_cache_replay/compare/`, and the command prints its path.

The arm worktrees are registered in the repository given by `--repo` and live under `--work-dir` (by default `~/.cache/vllm/kv_cache_replay/worktrees`).
`compare` never touches the repository's own working tree.
A worktree is reused by later runs with the same commit and patch; the patch's SHA-256 is recorded in the worktree's git directory, and a worktree made with a different patch is refused.
If `git apply` fails, the worktree is removed and the run stops with git's message.
To remove the arm worktrees, run `compare --clean` with the same `--repo` and `--work-dir`, or run `git worktree remove <path>` for each one and then `git worktree prune`.

## Pool sizing

`--kv-gib G` gives every rank G GiB for the KV cache, as `gpu_memory_utilization` leaves it after the weights and activations.

`--kv-gib xF` sizes the pool from the trace instead, and needs `--closed-loop N`.
The tool slides a window of N consecutive requests over the trace, keeping only requests that fit `max_model_len`.
For each window it adds up the unique prompt tokens, where a segment that several requests share counts once, and every output token.
That sum is multiplied by the full attention bytes per token.
Each request's sliding window bytes are added, and so is one state per request for every Mamba group.
The peak over all windows is the need, and the pool gets F times the need.
With `--pp`, each stage counts only its own layers, and every rank gets F times the largest stage's need, since `get_kv_cache_configs` gives every worker the same memory.
Page sizes are taken without layout padding, so every tree gets the same number of bytes for the same model and trace.
The JSON records the need and its parts under `sizing`.

If the pool cannot hold one request of the model's `max_model_len`, the tool plans again at the next power of two at or above the trace's longest request (at least 8192), and says so in `notes`.
`--max-model-len auto` asks for that length from the start.

## Metrics

`preemptions` comes first because it is the number that tracks GPU throughput.
On GB300 (TP4, 64 requests in flight, the KV cache pool fixed at 16 to 24 GiB), the output tokens per second of five #71224 variants followed their preemption counts in this replay, while the replay's step counts ranked the plain exclusive variant best and it was the slowest on the GPU.
When a request is preempted, its KV cache is freed and its prefill is computed again later, in chunks next to other work.
A step of the replay costs the same whether it holds a recomputed prefill or not, so `steps` understates what a preemption costs on a GPU.
Two arms with close step counts and very different preemption counts will not run at the same speed.
`preempt_detail` says who asked for the blocks (a prefill chunk or a decode), how often a request preempted itself, how many victims were in prefill, and how many free slabs and spare blocks were left at each failed allocation.

`hit_pct` is the share of prompt tokens that came from the prefix cache, counted when each request was first scheduled.
A request that is preempted and scheduled again does not count its second hit.

`steps` counts steps that scheduled tokens, and `idle_steps` counts the ones that did not.
`refused_admissions` counts the times a waiting request could not get blocks, and `refused_distinct_requests` counts the requests this happened to.
`failed_allocations` counts the times a running request could not get blocks, which is what leads to a preemption.

`held_bytes` is the part of the pool in slabs that a request references, sampled after every step (on main a slab is one block).
On trees with slabs, `slab_use` samples the free blocks inside held slabs every `--check-every` steps.
`mamba_held` gives, for each Mamba group, the most blocks one request held at once against the planner's `max_allocated_blocks_per_request`, and where that happened.

`--account` adds the split of the pool into live, unwritten, internal, padding, mamba_over, cached, free and null bytes after every step, with `stranded` as the cached bytes inside held slabs.
`accounting.py` defines each part.
The parts add up to the pool bytes, which the tool asserts every step.
Every `--check-every` steps it also recounts the referenced blocks from the block tables, and any difference goes to `check_failures`.
On slab trees this costs about 10 ms a step.

The JSON also holds the KV cache groups, the pool geometry, the topology, the engine arguments, the timings, the tree's commit and the full command line.

## Traces

A trace is a JSON Lines file with one request per line, sorted by arrival time.

```json
{"t": 12.5, "sid": 3, "turn": 7, "segs": [[1001, 4096], [1002, 512]], "out": 250}
```

`t` is the arrival time in seconds.
`sid` and `turn` name the session and the request's place in it.
`segs` is the prompt as a list of `[seg_id, tokens]` segments, and `out` is the number of output tokens.
A segment's token ids depend only on its id and the position inside it, so two requests that share leading segments share a prefix, and prefix caching sees exactly the sharing the trace describes.
A `seg_id` must have the same length everywhere in a file.

`--closed-loop N` keeps N requests in flight and ignores `t`.
Without it, requests arrive at `t` on a clock that advances `--ms-per-step` milliseconds per step.

Built-in names are created in `--trace-dir` (by default `~/.cache/vllm/kv_cache_replay/traces`) the first time they are used, or ahead of time with `python -m tools.kv_cache_replay trace NAME`.
The `agentx-*` traces are synthetic coding agent sessions from a seeded generator in `agentx.py`, which writes the same bytes on every machine.
`agentx-base` is a mix of chat and agent sessions, `agentx-longtail` has long sessions on a 1M token window, `agentx-fanout` forks many child agents from a parent's prefix, `agentx-compaction` compacts the context often, and `agentx-adversarial` puts prompt lengths one token past a block boundary.
The `weka-cc-*` traces are converted from the public SemiAnalysis Claude Code traces in `semianalysisai/cc-traces-weka-062126` on Hugging Face (1.85 GB, downloaded once).
`weka-cc-s64` samples 64 sessions and `weka-cc-full` keeps all of them.
Each trace has a `.meta.json` next to it with its SHA-256, the generator parameters and statistics, including the hit rate of a cache with no size limit.

## Emulated device

`--device` picks the GPU that `current_platform` reports: `gb300` (the default), `gb200`, `b200` or `h100`.
The compute capability decides the attention backends and so the kernel block sizes and KV cache layouts.
The device memory is never used to size the pool.

`emulator.py` makes vLLM's CUDA platform import on a machine without CUDA.
CUDA-only packages such as `flashinfer`, `deep_gemm` and `vllm._C` resolve to stub modules, missing custom ops resolve to stubs, and the TP, PP, DP, EP, DCP and PCP groups are stand-ins for one rank, so model code sizes its shards as that rank would.
No stub computes a number that reaches a KV cache spec.

## Adding a model

Most models need nothing: if vLLM supports the architecture, `--model` with its Hugging Face id or a directory with its `config.json` is enough.

A model whose `__init__` calls into a multi-GPU or CUDA-only path, such as a fused all-reduce workspace or a kernel that is compiled at construction, fails while it is built on the meta device.
The traceback names the function.
Add an entry to `MODULE_PATCHES` in `emulator.py` that maps the module defining that function to the attribute to replace and its replacement, with a comment that says which model needs it.
The patch is applied when the module is first imported, so it holds for every tree that has the module and is skipped by trees that do not.
A replacement must not change anything a KV cache spec reads.

## Limitations

No model runs, so there is no GPU time.
Steps are scheduler iterations, and a step with a long prefill chunk costs the same as a step of decodes.
Steps understate the cost of a preemption, since the recomputed prefill shares steps with other work.

The sampled tokens are fixed, and every request produces exactly `out` tokens (`ignore_eos`).
Speculative decoding, structured output and KV connectors are not driven.

The emulation follows vLLM's own code for the KV cache configuration, but it is still an emulation.
A model that reads device properties the `Device` profile does not hold, or a backend that chooses its layout from a kernel probe, may plan differently from a real GPU.
`impl_failures` in the JSON lists the attention impl constructors that failed on the stubs; the tool keeps their partly built objects, and a failure there can hide a planning difference.
