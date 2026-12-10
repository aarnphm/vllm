# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Let a vLLM source tree plan KV caches on a CPU-only host as an NVIDIA GPU would.

`install()` must run before any other vllm import. It changes these things and
nothing else:

1. CUDA-only packages (`flashinfer`, `vllm._C`, `deep_gemm`, ...) resolve to
   stub packages, so the CUDA attention backends and `vllm.platforms.cuda`
   import. Planning reads only class-level metadata of the backends (kernel
   block sizes, layouts, `customize_spec`); no stub computes a number that
   reaches a KV cache spec.
2. `current_platform` is vLLM's own CUDA platform with the device queries
   answered from a `Device` profile. Backend priorities, kernel block sizes
   and KV cache layouts follow from its compute capability.
3. Missing custom ops in vLLM's op namespaces resolve to stubs, and attention
   impl constructors that fail on the stubs keep their partly built object.
4. `MODULE_PATCHES` replaces functions that model `__init__` code calls on
   multi-GPU or CUDA-only paths, as each module is imported.
5. `fake_parallel_groups()` installs stand-ins for the TP/PP/DP/EP/DCP/PCP
   groups of one rank, so model code sizes its shards as that rank would. No
   collective ever runs.

`meta_build()` then lets a model's real `__init__` run on the meta device.
"""

import contextlib
import functools
import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GiB = 1 << 30


@dataclass(frozen=True)
class Device:
    """The GPU the emulated platform reports. The KV pool size never comes from
    `memory_bytes`; the replay sets it."""

    name: str
    capability: int  # 103 = SM 10.3
    memory_bytes: int
    num_sms: int
    gpus_per_node: int
    nvlink_domain: int  # GPUs one NVLink fabric connects


DEVICES = {
    "gb300": Device("NVIDIA GB300", 103, 279 * GiB, 160, 4, 72),
    "gb200": Device("NVIDIA GB200", 100, 186 * GiB, 148, 4, 72),
    "b200": Device("NVIDIA B200", 100, 179 * GiB, 148, 8, 8),
    "h100": Device("NVIDIA H100 80GB HBM3", 90, 80 * GiB, 132, 8, 8),
}

STUBBED = (
    "flashinfer",
    "flashinfer_cubin",
    "tokenspeed_mla",
    "cutlass",
    "cuda",
    "tilelang",
    "quack",
    "deep_gemm",
    "vllm._C",
    "vllm._C_stable_libtorch",
    "vllm._moe_C",
    "vllm._moe_C_stable_libtorch",
    "vllm._flashmla_C",
    "vllm._flashmla_extension_C",
    "vllm._deepselect_C",
    "vllm._flashkda_C",
    "vllm.vllm_flash_attn._vllm_fa2_C",
    "vllm.vllm_flash_attn._vllm_fa3_C",
    "vllm.vllm_flash_attn.cute",
    "vllm.third_party.deep_gemm",
    "vllm.third_party.flashmla.flash_mla_interface",
)

# vLLM's custom op namespaces: a missing op there is a stub (see _OpStub).
_VLLM_OP_NAMESPACES = {
    "_C",
    "_C_cache_ops",
    "_C_custom_ar",
    "_moe_C",
    "_moe_C_stable_libtorch",
    "_rocm_C",
    "_vllm_fa2_C",
    "_vllm_fa3_C",
    "_flashmla_C",
    "_flashmla_extension_C",
    "_qutlass_C",
    "_flashkda_C",
    "_deepselect_C",
    "deep_select",
}

# Ops whose value a caller at model build time needs, as an SM100 GPU gives it.
OP_RETURNS: dict[str, Any] = {
    # (input, output) row-stride alignment in bytes of the DSA indexer logits
    "torch.ops.deep_select.get_alignment_requirement": (1024, 32),
}


def _returns(value: Any) -> Callable[[types.ModuleType], Callable[..., Any]]:
    return lambda module: lambda *args, **kwargs: value


def _classmethod_returns(value: Any) -> Callable[[types.ModuleType], classmethod]:
    return lambda module: classmethod(lambda cls, *args, **kwargs: value)


def _stub_getattr(self, name: str):
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    return _stub(f"{self.__name__}.{name}")


# (module, attribute path, module -> replacement), applied right after the
# module first runs. Every entry replaces a call into a multi-GPU or CUDA-only
# path that model `__init__` makes and that no KV cache spec reads.
MODULE_PATCHES: dict[str, list[tuple[str, Callable[[types.ModuleType], Any]]]] = {
    # FlashInfer artifacts are on a GPU node; the CUDA backends ask for them.
    "vllm.utils.flashinfer": [("has_nvidia_artifactory", _returns(True))],
    "vllm.model_executor.models.registry": [
        # The registry inspects models in a subprocess that would miss the stubs.
        ("_run_in_subprocess", lambda module: lambda fn: fn()),
    ],
    "vllm._custom_ops": [
        (f"cutlass_scaled_mm_supports_{x}", _returns(True))
        for x in ("fp8", "block_fp8", "fp4")
    ],
    # Triton is absent: every missing name of its placeholders is a stub.
    "vllm.triton_utils.importing": [
        ("TritonLanguagePlaceholder.__getattr__", lambda module: _stub_getattr),
    ],
    # GLM-5.3: FlashInfer fused mHC is unavailable, mHC keeps TileLang.
    "vllm.model_executor.kernels.mhc.flashinfer_mega": [
        ("_flashinfer_mega_mhc", _returns(None)),
    ],
    # DSA indexers register CuTe DSL top-k warmup kernels whose class bodies do
    # arithmetic on the stub `cutlass`.
    "vllm.model_executor.layers.sparse_attn_indexer": [
        ("has_cutedsl", _returns(False)),
    ],
    "vllm.models.glm5next.nvidia.sparse_indexer": [("has_cutedsl", _returns(False))],
    # MiniMax-M3 fused MoE finalize: every rank agrees with rank 0.
    "vllm.distributed.device_communicators.custom_all_reduce": [
        ("_all_ranks_true", lambda module: lambda group, value: bool(value)),
    ],
    # Kimi-K3 GEMM + all-reduce over NVLink symmetric memory.
    "vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar": [
        ("maybe_init_gemm_rs_ar", _returns(False)),
    ],
    # Kimi-K3 MLA and latent MoE ask for a symmetric-memory fabric: none, so
    # direct CP and the tail fusion stay off.
    "vllm.distributed.device_communicators.nvlink_fabric": [
        (
            "get_symmetric_memory_topology",
            lambda module: lambda *a, **k: module.SymmetricMemoryTopology.UNSUPPORTED,
        ),
    ],
    # Kimi-K3 DCP top-k merge rescue all-reduces at __init__: generic merge.
    "vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge": [("_init_rescue", _returns(0))],
    # Inkling-2: the MoE kernel list iterates the stub FlashInfer module
    # forever, and the fused all-reduce workspace needs peer GPUs.
    "vllm.models.inkling2.nvidia.ops.trtllm_bmm": [("load_kernels", _returns(None))],
    "vllm.models.inkling2.nvidia.ops.allreduce": [
        ("Inkling2AllReduceWorkspace.create", _classmethod_returns(None)),
    ],
    "vllm.models.beam.nvidia.allreduce": [
        ("BeamAllReduceWorkspace.create", _classmethod_returns(None)),
    ],
    # Muse-Spark: no fused CuTe DSL q/k norm, one node, no MNNVL workspace.
    "vllm.models.muse_spark.nvidia.ops.cute_dsl.qk_norm": [
        ("supports_qk_norm", _returns(False)),
    ],
    "vllm.models.muse_spark.nvidia.ops.mnnvl_fusions": [
        ("tp_group_spans_nodes", _returns(False)),
        ("_all_tp_ranks", _returns(False)),
    ],
    # The EP expert map lives on the meta device; only this log line reads it.
    "vllm.model_executor.layers.fused_moe.expert_map_manager": [
        ("ExpertMapManager.get_compressed_map_string", _returns("<meta>")),
    ],
}

DEVICE: Device = DEVICES["gb300"]
DEVICE_COUNT = DEVICE.gpus_per_node
# Attention impl constructors that failed on the stubs: class -> error.
IMPL_FAILURES: dict[str, str] = {}


class _StubMeta(type):
    """Stub objects are classes: callable, subclassable and `X | Y`-able."""

    def __getattr__(cls, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _stub(f"{cls.__name__}.{name}")

    def __call__(cls, *args, **kwargs):
        return _stub(f"{cls.__name__}()")

    def __getitem__(cls, item):
        return _stub(f"{cls.__name__}[]")


def _stub(name: str):
    return _StubMeta(name, (), {})


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__file__ = None
        module.__version__ = "0.6.99"

        def getattr_(name: str, prefix: str = spec.name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _stub(f"{prefix}.{name}")

        module.__getattr__ = getattr_
        return module

    def exec_module(self, module):
        pass


class _ImportHook(importlib.abc.MetaPathFinder):
    """Stubs the `STUBBED` packages and applies `MODULE_PATCHES` on import."""

    def find_spec(self, name, path=None, target=None):
        if any(name == p or name.startswith(p + ".") for p in STUBBED):
            return importlib.machinery.ModuleSpec(name, _StubLoader(), is_package=True)
        if name not in MODULE_PATCHES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


def _patch(module: types.ModuleType) -> None:
    for path, make in MODULE_PATCHES[module.__name__]:
        *owner, attr = path.split(".")
        obj = functools.reduce(getattr, owner, module)
        setattr(obj, attr, make(module))


class _PlatformProxy:
    target = None

    def __getattr__(self, name):
        if self.target is None:
            raise AttributeError(f"platform not ready ({name})")
        return getattr(self.target, name)


class _OpStub:
    """A missing custom op. `.default` gives another stub and a call gives 0:
    the only calls at model build time are size queries for scratch buffers."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _OpStub(f"{self._name}.{name}")

    def __call__(self, *args, **kwargs):
        return OP_RETURNS.get(self._name, 0)


def install(vllm_src: Path, device: Device, device_count: int) -> None:
    """Import vllm from `vllm_src` and set up the emulated `device`."""
    global DEVICE, DEVICE_COUNT
    DEVICE, DEVICE_COUNT = device, max(device_count, device.gpus_per_node)
    sys.path.insert(0, str(vllm_src))
    os.environ.setdefault("VLLM_HAS_FLASHINFER_CUBIN", "1")
    sys.meta_path.insert(0, _ImportHook())
    for name in MODULE_PATCHES.keys() & sys.modules.keys():
        _patch(sys.modules[name])

    import torch
    import torch._ops
    import torch.library

    register_fake = torch.library.register_fake

    def missing(e: Exception) -> bool:
        return "does not exist" in str(e) or "not find" in str(e)

    def register_fake_if_op_exists(op, *args, **kwargs):
        # `hasattr(torch.ops._C, op)` guards pass with the op stubs, so a fake
        # kernel for an op that was never registered must be a no-op.
        try:
            fake = register_fake(op, *args, **kwargs)
        except (RuntimeError, ValueError) as e:
            if not missing(e):
                raise
            return (lambda fn: fn) if not args and "func" not in kwargs else None
        if args or "func" in kwargs:
            return fake

        def decorate(fn):
            try:
                return fake(fn)
            except (RuntimeError, ValueError) as e:
                if not missing(e):
                    raise
                return fn

        return decorate

    torch.library.register_fake = register_fake_if_op_exists

    namespace_getattr = torch._ops._OpNamespace.__getattr__

    def op_or_stub(self, op_name):
        try:
            return namespace_getattr(self, op_name)
        except AttributeError:
            if self.name in _VLLM_OP_NAMESPACES and not op_name.startswith("__"):
                return _OpStub(f"torch.ops.{self.name}.{op_name}")
            raise

    torch._ops._OpNamespace.__getattr__ = op_or_stub
    if hasattr(torch, "accelerator"):
        torch.accelerator.current_device_index = lambda *args, **kwargs: 0
        torch.accelerator.empty_cache = lambda *args, **kwargs: None

    import vllm.platforms

    # Modules that bind `current_platform` while the CUDA platform imports get
    # this proxy, which forwards to the emulated platform once it exists.
    proxy = _PlatformProxy()
    vllm.platforms._current_platform = proxy
    import vllm.platforms.cuda
    from vllm.platforms.interface import DeviceCapability

    class EmulatedCudaPlatform(vllm.platforms.cuda.NonNvmlCudaPlatform):
        @classmethod
        def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
            return DeviceCapability(*divmod(DEVICE.capability, 10))

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return DEVICE.name

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return DEVICE.memory_bytes

        @classmethod
        def device_count(cls) -> int:
            return DEVICE_COUNT

        @classmethod
        def num_compute_units(cls, device_id: int = 0) -> int:
            return DEVICE.num_sms

    proxy.target = vllm.platforms._current_platform = EmulatedCudaPlatform()

    import vllm.utils.flashinfer as fi

    for name in dir(fi):
        cache_clear = getattr(getattr(fi, name), "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
    importlib.import_module("vllm.model_executor.models.registry")
    importlib.import_module("vllm._custom_ops")

    from vllm.v1.attention.backend import AttentionImplBase

    _wrap_impl_inits(AttentionImplBase)
    with contextlib.suppress(ImportError):
        from vllm.v1.worker import workspace

        workspace.init_workspace_manager(torch.device("meta"))


def _wrap_impl_inits(base: type) -> None:
    """Attention impls are built by the real layer `__init__`, and their
    constructors allocate CUDA workspaces. Run each one and, if it fails on the
    stubs, keep the partly built object."""

    def wrap(cls):
        init = cls.__dict__.get("__init__")
        if init is None or getattr(init, "_emulated", False):
            return

        def __init__(self, *args, **kwargs):
            try:
                init(self, *args, **kwargs)
            except Exception as e:
                IMPL_FAILURES.setdefault(cls.__qualname__, f"{type(e).__name__}: {e}")

        __init__._emulated = True
        cls.__init__ = __init__

    def wrap_tree(cls):
        wrap(cls)
        for sub in cls.__subclasses__():
            wrap_tree(sub)

    wrap_tree(base)

    def init_subclass(cls, **kwargs):
        super(base, cls).__init_subclass__(**kwargs)
        wrap(cls)

    base.__init_subclass__ = classmethod(init_subclass)


# ---- model build on the meta device ----------------------------------------
# Model `__init__` code creates CUDA streams and events and allocates buffers on
# the current CUDA device. Inside `meta_build()` every tensor bound for a CUDA
# device or pinned memory lands on the meta device, and streams are inert.


class _Inert:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _is_cuda(device) -> bool:
    if device is None:
        return False
    return isinstance(device, int) or "cuda" in str(device)


_FACTORIES = (
    "empty",
    "zeros",
    "ones",
    "full",
    "arange",
    "tensor",
    "randn",
    "rand",
    "randint",
    "eye",
    "linspace",
    "empty_strided",
    "as_tensor",
    "zeros_like",
    "ones_like",
    "empty_like",
    "full_like",
    "rand_like",
    "randn_like",
)


@contextlib.contextmanager
def meta_build():
    import torch

    def on_meta(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            # No device: meta, as `torch.device("meta")` would give. Some model
            # code leaves that context, and its tensors are sized for a GPU.
            pinned = kwargs.pop("pin_memory", False)
            if pinned or kwargs.get("device") is None or _is_cuda(kwargs["device"]):
                kwargs["device"] = "meta"
            return fn(*args, **kwargs)

        return wrapped

    def to_meta(to):
        def wrapped(self, *args, **kwargs):
            if args and _is_cuda(args[0]) and not isinstance(args[0], torch.dtype):
                args = ("meta",) + args[1:]
            if _is_cuda(kwargs.get("device")):
                kwargs["device"] = "meta"
            return to(self, *args, **kwargs)

        return wrapped

    props = types.SimpleNamespace(
        name=DEVICE.name,
        major=DEVICE.capability // 10,
        minor=DEVICE.capability % 10,
        total_memory=DEVICE.memory_bytes,
        multi_processor_count=DEVICE.num_sms,
        shared_memory_per_block_optin=232448,
        L2_cache_size=126 << 20,
        warp_size=32,
        uuid="GPU-00000000-0000-0000-0000-000000000000",
    )
    replaced = {(torch, name): on_meta(getattr(torch, name)) for name in _FACTORIES} | {
        (torch.Tensor, "to"): to_meta(torch.Tensor.to),
        (torch.Tensor, "cuda"): lambda self, *a, **k: self.to("meta"),
        (torch.nn.Module, "to"): to_meta(torch.nn.Module.to),
        (torch.nn.Module, "cuda"): lambda self, *a, **k: self.to("meta"),
        (torch.cuda, "Stream"): _Inert,
        (torch.cuda, "Event"): _Inert,
        (torch.cuda, "current_device"): lambda: 0,
        (torch.cuda, "get_device_properties"): lambda *a, **k: props,
        (torch.cuda, "get_device_capability"): lambda *a, **k: (
            props.major,
            props.minor,
        ),
        (torch.cuda, "device_count"): lambda: DEVICE_COUNT,
        (torch.cuda, "current_stream"): lambda *a, **k: _Inert(),
        (torch.cuda, "set_device"): lambda *a, **k: None,
        (torch.cuda, "stream"): lambda *a, **k: _Inert(),
        (torch.cuda, "synchronize"): lambda *a, **k: None,
        (torch.cuda, "mem_get_info"): lambda *a, **k: (
            DEVICE.memory_bytes,
            DEVICE.memory_bytes,
        ),
    }
    saved = {key: getattr(*key) for key in replaced}
    try:
        for (owner, name), value in replaced.items():
            setattr(owner, name, value)
        yield
    finally:
        for (owner, name), value in saved.items():
            setattr(owner, name, value)


# ---- parallel groups of one rank ---------------------------------------------
# Sizes follow `initialize_model_parallel` (rank layout ExternalDP x DP x PP x
# PCP x TP): EP = dp x pcp x tp, DCP reuses TP ranks, ETP = TP unless the model's
# engram config says otherwise. The rank is 0 in every group but PP, whose rank
# selects the stage `make_layers` builds.


class _FakeProcessGroup:
    def __init__(self, world_size: int, rank: int = 0):
        self._world_size, self._rank = world_size, rank

    def size(self) -> int:
        return self._world_size

    def rank(self) -> int:
        return self._rank


class _NoneAttrs:
    """A device communicator with no custom all-reduce or NVLink buffers."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


class FakeGroup:
    def __init__(self, name: str, world_size: int, rank: int = 0):
        assert 0 <= rank < world_size, (name, world_size, rank)
        self.unique_name = name
        self.world_size = world_size
        self.rank_in_group = self.rank = self.local_rank = rank
        self.ranks = list(range(world_size))
        self.device_group = _FakeProcessGroup(world_size, rank)
        self.cpu_group = _FakeProcessGroup(world_size, rank)
        self.use_device_communicator = False
        self.device_communicator = _NoneAttrs()
        self.mq_broadcaster = None

    is_first_rank = property(lambda self: self.rank_in_group == 0)
    is_last_rank = property(lambda self: self.rank_in_group == self.world_size - 1)
    first_rank = property(lambda self: 0)
    last_rank = property(lambda self: self.world_size - 1)
    next_rank = property(lambda self: (self.rank_in_group + 1) % self.world_size)
    prev_rank = property(lambda self: (self.rank_in_group - 1) % self.world_size)


def fake_parallel_groups(parallel_config, pp_rank: int = 0, etp: int | None = None):
    """Install the model-parallel groups of one rank of `parallel_config`."""
    import vllm.distributed.parallel_state as ps

    pc = parallel_config
    tp, pp = pc.tensor_parallel_size, pc.pipeline_parallel_size
    dp, pcp = pc.data_parallel_size, pc.prefill_context_parallel_size
    world = tp * pcp * pp * dp
    ps._WORLD = FakeGroup("world", world)
    ps._INNER_DP_WORLD = FakeGroup("inner_dp_world", world)
    ps._TP = FakeGroup("tp", tp)
    ps._PP = FakeGroup("pp", pp, pp_rank)
    ps._DP = FakeGroup("dp", dp)
    ps._EP = FakeGroup("ep", dp * pcp * tp)
    ps._DCP = FakeGroup("dcp", pc.decode_context_parallel_size)
    ps._PCP = FakeGroup("pcp", pcp)
    if hasattr(ps, "_ETP"):
        ps._ETP = ps._TP if etp in (None, tp) else FakeGroup("etp", etp)
    for name in ("_EPLB", "_ENGRAM_DP"):
        if hasattr(ps, name):
            setattr(ps, name, None)
    if hasattr(ps, "_PP_SINGLE_STAGE"):
        ps._PP_SINGLE_STAGE = FakeGroup("pp_single_stage", 1) if pp > 1 else None
    # A shared-memory collective on a real group. A fake group's ranks are one
    # node when they fit in the device's NVLink domain.
    same_node = getattr(ps.in_the_same_node_as, "_real", ps.in_the_same_node_as)

    def in_the_same_node_as(pg, source_rank=0):
        if isinstance(pg, _FakeProcessGroup):
            return [i < DEVICE.nvlink_domain for i in range(pg.size())]
        return same_node(pg, source_rank)

    in_the_same_node_as._real = same_node
    ps.in_the_same_node_as = in_the_same_node_as
    with contextlib.suppress(ImportError):
        import vllm.distributed.device_communicators.nvlink_fabric as nf

        nf.in_the_same_node_as = in_the_same_node_as


def rss_guard(limit_gib: float) -> None:
    """Exit with every thread's stack when RSS passes `limit_gib`: a tensor that
    escapes the meta device can be sized for a whole GPU."""
    import faulthandler
    import threading
    import time

    import psutil

    proc = psutil.Process()

    def watch():
        while proc.memory_info().rss <= limit_gib * GiB:
            time.sleep(0.05)
        sys.stderr.write(f"\nRSS over {limit_gib} GiB, stacks:\n")
        faulthandler.dump_traceback(all_threads=True)
        sys.stderr.flush()
        os._exit(3)

    threading.Thread(target=watch, daemon=True).start()
