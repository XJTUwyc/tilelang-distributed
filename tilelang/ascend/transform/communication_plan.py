"""Static, rank-independent communication requirements for one distributed kernel."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property


@dataclass(frozen=True)
class Launch:
    """The adapter determines submission and argument packing, independently of the engine."""

    adapter: str
    engine: str | None = None


_LAUNCHES = {
    "aiv_comm": Launch("host"),
    "mc2_ccu": Launch("mc2", "ccu"),
    "mc2_aicpu_ts": Launch("mc2", "aicpu_ts"),
}


def resolve_launch(backend: str) -> Launch:
    """Use the same adapter for planning, compiler flags and launch."""
    launch = _LAUNCHES.get(backend)
    if launch is None:
        raise ValueError(f"Unknown distributed backend: {backend}")
    if launch.adapter not in ("host", "mc2"):
        raise ValueError(f"Unsupported distributed launch adapter: {launch.adapter}")
    return launch


@dataclass(frozen=True)
class Resource:
    """A logical communication domain, never a borrowed group or a device address."""

    implementation: str
    domain: str
    protocol: str | None = None


@dataclass(frozen=True)
class Operand:
    """A logical parameter in DSL order, or the group's implicit receive window."""

    param: int | None
    role: str
    remote: bool = False
    writes_zero: bool = False


@dataclass(frozen=True)
class Operation:
    """An explicit transfer/control site or a verified task with implementation-specific layout."""

    name: str
    resource: Resource
    operands: tuple[Operand, ...] = ()
    descriptor: object | None = None


@dataclass(frozen=True)
class ParameterBinding:
    """Precomputed once per device slot. A local GM use alone needs no window."""

    param: int
    uses: tuple[tuple[Operation, Operand], ...]
    mapped: bool
    registered: bool
    remote: bool
    signal: bool
    zero: bool

    @property
    def window(self):
        return self.mapped or self.registered

    def check_signal(self, name, signal):
        if self.signal and not signal:
            raise ValueError(f"{name}: incorrect signal binding, use signal=True")
        if self.zero and signal:
            raise ValueError(f"{name}: Signal epochs must be nonzero. Use signal=False for ordinary control values")


@dataclass(frozen=True)
class CommunicationPlan:
    """Parameter identity is independent of the order of any one device image.

    Operations describe static sites, not a replay schedule. Work ordering and
    repeat counts are checked before attaching task descriptors.
    """

    params: tuple[str, ...]
    device_order: tuple[int, ...]
    operations: tuple[Operation, ...]
    launch: Launch
    lanes: int = 1

    def __post_init__(self):
        # Device splitting can drop unused formals, e.g. the unused tables in a fixed collective.
        slots = set(self.device_order)
        if len(set(self.params)) != len(self.params) or len(slots) != len(self.device_order) or not slots.issubset(range(len(self.params))):
            raise ValueError("Cannot map the original buffers to the device ABI")
        for binding in self.bindings:
            if binding.signal and binding.zero:
                raise ValueError("Signal epochs must be nonzero")

    @cached_property
    def device_params(self):
        return tuple(self.params[i] for i in self.device_order)

    @cached_property
    def resources(self):
        return tuple(dict.fromkeys(op.resource for op in self.operations))

    @cached_property
    def protocols(self):
        used = {r.protocol for r in self.resources}
        return tuple(p for p in ("ub_mem", "ub_ctp") if p in used)

    @cached_property
    def tasks(self):
        # Do not deduplicate repeated preparations of the same operation.
        return tuple(op for op in self.operations if op.descriptor is not None)

    @cached_property
    def _requirements(self):
        by_param = [[] for _ in self.params]
        for op in self.operations:
            for arg in op.operands:
                if arg.param is not None:
                    if arg.param not in self.device_order:
                        raise ValueError(f"{op.name}: invalid parameter index {arg.param}")
                    by_param[arg.param].append((op, arg))

        def binding(i, uses):
            return ParameterBinding(
                param=i,
                uses=tuple(uses),
                mapped=any(op.resource.protocol == "ub_mem" for op, _ in uses),
                registered=any(op.resource.protocol == "ub_ctp" for op, _ in uses),
                remote=any(arg.remote for op, arg in uses if op.resource.implementation == "aiv"),
                signal=any(arg.role == "signal" for _, arg in uses),
                zero=any(arg.writes_zero for _, arg in uses),
            )

        return tuple(binding(i, uses) for i, uses in enumerate(by_param))

    def requirements(self, name: str) -> ParameterBinding:
        """Look up one DSL argument, retaining every use including MC2 payloads and tables."""
        return self._requirements[self.params.index(name)]

    @cached_property
    def bindings(self):
        """The same requirements in device ABI order."""
        return tuple(self._requirements[i] for i in self.device_order)

    @cached_property
    def windows(self):
        return tuple((i, b) for i, b in enumerate(self.bindings) if b.window)

    def slots(self, requirement):
        return tuple(i for i, b in enumerate(self.bindings) if getattr(b, requirement))

    @cached_property
    def window_writes(self):
        return sum(op.resource.implementation == "mc2" and op.resource.domain == "window" for op in self.tasks)

    def to_dict(self):
        """Only the host-wrapper path supports whole-kernel disk caching."""
        if self.launch.adapter != "host" or self.tasks:
            raise ValueError("Device image plans require the binary cache")
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        launch = Launch(**data["launch"])
        if launch.adapter != "host":
            raise ValueError("Expected a cached host-wrapper plan")
        ops = []
        for entry in data["operations"]:
            if entry["descriptor"] is not None:
                raise ValueError("Unexpected task in a cached host-wrapper plan")
            operands = tuple(Operand(**a) for a in entry["operands"])
            ops.append(Operation(entry["name"], Resource(**entry["resource"]), operands))
        return cls(tuple(data["params"]), tuple(data["device_order"]), tuple(ops), launch, data["lanes"])
