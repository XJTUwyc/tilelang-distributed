"""One callable for distributed kernels, with a plan-selected launch adapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import prod
from operator import attrgetter
from typing import TYPE_CHECKING

from ._context import CommContext
from ._runtime import _check_blocks, _mesh_shape

if TYPE_CHECKING:
    from .codegen import DistributedSource

_MAX_PARAMS = 16
_DTYPES = {"float32", "int32", "float16", "bfloat16", "uint64"}


@dataclass(frozen=True, eq=False)
class DistributedKernel:
    source: DistributedSource
    # (name, shape, dtype) triples in DSL argument order.
    params: tuple
    invoke: Callable | None = field(default=None, repr=False)
    binary: bytes | None = field(default=None, repr=False)
    scalar_types: tuple = ()

    comm_plan = property(attrgetter("source.comm_plan"))
    blocks = property(attrgetter("source.blocks"))
    device_params = property(attrgetter("source.device_params"))
    protocols = property(attrgetter("source.protocols"))
    write_tasks = property(attrgetter("comm_plan.window_writes"))

    @property
    def uses_mc2(self):
        return self.comm_plan.launch.adapter == "mc2"

    def __call__(self, *args, ctx=None, stream=None):
        if not isinstance(ctx, CommContext):
            raise ValueError("Provide a context from dist.bind or dist.init")
        _mesh_shape(self.source.mesh_shape, ctx.size)
        _check_blocks(self.blocks, self.source.mixed, ctx._limits)
        for protocol in self.protocols:
            if protocol not in ctx.protocols:
                if not ctx.protocols:
                    raise ValueError("AIV communication requires an AIV group")
                raise ValueError(f"Context missing required protocol {protocol}")
        if "ub_ctp" in self.protocols and self.comm_plan.lanes > ctx.lanes:
            raise ValueError(f"Kernel needs {self.comm_plan.lanes} independent CommRW lanes per peer, context provides {ctx.lanes}")
        if len(args) != len(self.params):
            raise ValueError("Wrong number of kernel arguments")
        return ctx._launch(self, args, stream)


def build_distributed_kernel(func, source, invoke=None):
    """Map DSL arguments for an AIV host callable or an MC2 device image."""
    adapter = source.comm_plan.launch.adapter
    if adapter not in ("host", "mc2"):
        raise ValueError(f"Unsupported distributed launch adapter: {adapter}")
    mc2 = adapter == "mc2"
    specs = []
    for p in func.params:
        if p not in func.buffer_map:
            if mc2 and str(p.dtype) in ("int32", "uint32", "int64", "uint64"):
                specs.append((p.name, (), str(p.dtype)))
                continue
            raise ValueError("Only static buffer parameters are supported by AIV communication kernels")
        buf = func.buffer_map[p]
        name, dtype = buf.name, str(buf.dtype)
        try:
            shape = tuple(int(d) for d in buf.shape)
            strides = tuple(int(d) for d in buf.strides)
            offset = int(buf.elem_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("AIV communication kernels require static shapes and strides") from exc
        if offset or (strides and strides != tuple(prod(shape[i + 1 :]) for i in range(len(shape)))):
            raise ValueError("AIV communication kernels require zero-offset compact row-major buffers")
        if not shape or min(shape) < 1 or dtype not in _DTYPES:
            raise ValueError("Expected a supported buffer dtype with positive static dimensions")
        specs.append((name, shape, dtype))
    order = source.device_params
    if not 1 <= len(specs) <= _MAX_PARAMS or len(order) != len(specs) or source.comm_plan.params != tuple(p[0] for p in specs):
        raise ValueError("Cannot map the original buffers to the device ABI")
    if (not mc2 and not source.remote_params) or not set(source.remote_params).issubset(source.window_params):
        raise ValueError("Expected compiler-identified remote windows")
    if not mc2:
        if invoke is None:
            raise ValueError("AIV kernels require a host callable")
        return DistributedKernel(source, tuple(specs), invoke=invoke)

    from .codegen import compile_device

    scalars = {name: dtype for name, shape, dtype in specs if not shape}
    return DistributedKernel(
        source,
        tuple(specs),
        binary=bytes(compile_device(source)),
        scalar_types=tuple(scalars.get(name) for name in order) if scalars else (),
    )
