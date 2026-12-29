"""Collect distributed sites on one device IR, then verify before rewriting it."""

from dataclasses import dataclass, field
from itertools import count

from tvm import tirx

from tilelang.ascend.transform.communication_plan import CommunicationPlan
from tilelang.ascend.transform.distributed import _name
from tilelang.ascend.transform.distributed_mc2 import plan_mc2_tasks
from tilelang.ascend.transform.distributed_v3 import describe_aiv_op, prepare_aiv_comm


def _parameter_order(func, arguments):
    # Stable logical IDs are positions in the original signature. Only the device
    # record and the MC2 table ABI use slots in the split function's signature.
    names = tuple(func.buffer_map[p].name if p in func.buffer_map else p.name for p in func.params)
    # A buffer alias can rename the storage variable without renaming the DSL argument.
    ids = {(func.buffer_map[p].data.name if p in func.buffer_map else p.name): i for i, p in enumerate(func.params)}
    if len(ids) != len(names) or any(p.name not in ids for p in arguments):
        raise ValueError("Cannot map the original buffers to the device ABI")
    return names, {p: ids[p.name] for p in arguments}


@dataclass
class _Sites:
    """Transient references into the same device IR. Never stored in the compiled plan."""

    calls: list = field(default_factory=list)
    bindings: list = field(default_factory=list)
    sequences: list = field(default_factory=list)
    block_vars: list = field(default_factory=list)
    local_vars: set = field(default_factory=set)


def _collect(kernel):
    sites = _Sites()
    positions = count()  # Keep calls and Work bindings in the same static order.

    def visit(node):
        if isinstance(node, tirx.Call):
            name = _name(node)
            if name.startswith(("v3_", "mc2_")):
                sites.calls.append((next(positions), name, node))
        elif isinstance(node, tirx.SeqStmt):
            sites.sequences.append(node.seq)
        elif isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent":
            sites.local_vars.add(node.node.var)
            if node.node.thread_tag == "blockIdx.x":
                sites.block_vars.append(node.node.var)
        elif isinstance(node, tirx.For):
            sites.local_vars.add(node.loop_var)
        elif isinstance(node, tirx.Bind):
            sites.local_vars.add(node.var)
            if isinstance(node.value, tirx.Call) and _name(node.value).startswith("mc2_"):
                # Distinct Work bindings may reference the same loop-invariant Call.
                sites.bindings.append((next(positions), node.value))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    return sites


def plan_communication(func, kernel, launch, world, cann_version):
    """Collect once. Describe every task before the first protocol-specific rewrite."""
    arguments = kernel.params[:-1]  # Exclude the private launch record.
    names, params = _parameter_order(func, arguments)
    sites = _collect(kernel)
    operations = []
    aiv_calls = []
    for index, name, call in sites.calls:
        if name.startswith("v3_"):
            aiv_calls.append(call)
            operations.append((index, describe_aiv_op(call, name, params)))
        elif name.startswith("mc2_") and launch.adapter != "mc2":
            raise ValueError("MC2 operations require an explicit MC2 backend")

    if launch.adapter == "mc2":
        slots = {p: i for i, p in enumerate(arguments)}
        tasks = plan_mc2_tasks(kernel, sites, slots, params, func, world=world, engine=launch.engine, cann_version=cann_version)
        operations.extend(tasks)
        operations.sort(key=lambda item: item[0])
    elif not aiv_calls:
        raise ValueError("Expected an explicit AIV communication operation")

    lanes = 1
    if aiv_calls:
        kernel, lanes = prepare_aiv_comm(kernel, sites, aiv_calls)
    plan = CommunicationPlan(names, tuple(params[p] for p in arguments), tuple(op for _, op in operations), launch, lanes)
    return kernel, plan
