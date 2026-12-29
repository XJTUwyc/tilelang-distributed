"""Communication planning across direct AIV operations and host-prepared tasks."""

import json
from dataclasses import replace

import pytest

from examples.ascend.distributed_v3 import hybrid_gemm, mc2_collectives, mc2_mixed_all_reduce
from tilelang.ascend import language as T
from tilelang.ascend.distributed._kernel import build_distributed_kernel
from tilelang.ascend.distributed.codegen import export_source
from tilelang.ascend.transform.communication_plan import CommunicationPlan, Launch, Operand, Operation, Resource


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
def test_mixed_plan_binds_inbox_once(engine):
    source = export_source(mc2_mixed_all_reduce.mixed_all_reduce.get_tir(), backend=f"mc2_{engine}")
    plan = source.comm_plan
    assert plan.params == ("x", "inbox", "y")
    assert plan.launch.adapter == "mc2" and plan.launch.engine == engine
    assert [op.name for op in plan.operations] == ["pull", "read", "drain", "mc2_all_reduce"]
    assert source.aiv_plan == ("pull", "read", "drain")
    assert source.plan == ("mc2_all_reduce",)
    assert plan.requirements("x").mapped and plan.requirements("x").registered
    inbox = plan.requirements("inbox")
    assert inbox is plan.bindings[source.device_params.index("inbox")]
    assert inbox.registered and not inbox.mapped and not inbox.remote
    assert [(op.resource.domain, arg.role) for op, arg in inbox.uses] == [("window", "destination"), ("collective", "source")]
    (task,) = plan.tasks
    assert task.descriptor is source.mc2_tasks[0]
    assert task.operands == (Operand(inbox.param, "source"), Operand(plan.requirements("y").param, "destination"))
    assert not plan.requirements("y").window


@pytest.mark.parametrize("name", ["all_gather", "all_reduce", "reduce_scatter", "all_to_all"])
def test_fixed_collective_roles(name):
    plan = export_source(mc2_collectives.CASES[name], backend="mc2_ccu").comm_plan
    (task,) = plan.tasks
    assert task.resource.domain == "collective"
    assert task.operands == (Operand(0, "source"), Operand(1, "destination"))
    assert not task.descriptor.tables


def test_table_bindings_follow_device_order():
    source = export_source(mc2_collectives.all_to_all_varlen, backend="mc2_ccu")
    plan = source.comm_plan
    assert plan.protocols == source.window_params == ()
    (task,) = plan.tasks
    assert task.resource.domain == "collective"
    assert task.operands[:2] == (Operand(0, "source"), Operand(1, "destination"))
    assert [arg.role for arg in task.operands[2:]] == ["send_counts", "send_displs", "recv_counts", "recv_displs"]
    for arg, (slot, offset) in zip(task.operands[2:], task.descriptor.tables, strict=True):
        assert plan.device_order[slot] == arg.param
        assert plan.params[arg.param] == arg.role and offset == 0


def test_window_write_has_no_destination_parameter():
    source = export_source(mc2_collectives.all_to_all_v_write, backend="mc2_ccu")
    plan = source.comm_plan
    (task,) = plan.tasks
    assert plan.window_writes == 1 and task.resource.domain == "window"
    assert task.operands[-1] == Operand(None, "receive_window", remote=True)
    assert task.operands[:-1] == (Operand(0, "source"), Operand(1, "send_offsets"), Operand(2, "send_sizes"))
    assert [(plan.device_order[slot], offset) for slot, offset in task.descriptor.tables] == [(1, 0), (2, 0)]
    assert source.window_params == source.remote_params == ()
    assert not plan.requirements("x").registered


def test_window_write_and_ordinary_collective_require_separate_launches():
    @T.prim_func
    def combined(
        x: T.Tensor((64,), "float32"),
        y: T.Tensor((64,), "float32"),
        offsets: T.Tensor((2,), "uint64"),
        sizes: T.Tensor((2,), "uint64"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            write = T.mc2_all_to_all_v_write(x, send_offsets=offsets, send_sizes=sizes, remote_win_offset=rank * 128, local_data_size=128)
            T.mc2_commit(write)
            T.mc2_wait(write)
            reduce = T.mc2_all_reduce(x, y, op="sum", commit=True)
            T.mc2_wait(reduce)

    with pytest.raises(ValueError, match="window writes separately from ordinary collectives"):
        export_source(combined, backend="mc2_ccu")


def test_unused_formal_does_not_renumber_task_operands():
    @T.prim_func
    def fixed(x: T.Tensor((64,), "float32"), unused: T.Tensor((2,), "uint64"), y: T.Tensor((64,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_reduce(x, y, op="sum", commit=True)
            T.mc2_wait(work)

    plan = export_source(fixed, backend="mc2_ccu").comm_plan
    assert plan.params == ("x", "unused", "y") and not plan.requirements("unused").uses
    assert plan.device_order == (0, 2)
    assert plan.tasks[0].operands == (Operand(0, "source"), Operand(2, "destination"))


def test_repeated_preparations_keep_their_own_task_slots():
    @T.prim_func
    def twice(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            for _i in T.serial(2):
                work = T.mc2_all_reduce(x, y, op="sum", commit=True)
                T.mc2_wait(work)

    plan = export_source(twice, backend="mc2_ccu").comm_plan
    assert len(plan.tasks) == len(plan.requirements("x").uses) == 2
    assert [op.descriptor.repeat for op in plan.tasks] == [1, 1]
    repeated = export_source(mc2_collectives.all_gather, backend="mc2_ccu").comm_plan
    assert [op.descriptor.repeat for op in repeated.tasks] == [2]


def test_mixed_protocol_plan_round_trip():
    source = export_source(hybrid_gemm.sharded_linear)
    plan = CommunicationPlan.from_dict(json.loads(json.dumps(source.comm_plan.to_dict())))
    assert plan == source.comm_plan
    assert plan.launch.adapter == "host" and not plan.tasks
    assert not plan.requirements("W").uses and not plan.requirements("PeerX").uses
    assert plan.requirements("Send").registered and not plan.requirements("Send").remote
    assert plan.requirements("Ready").remote and plan.requirements("Ready").signal
    assert plan.requirements("X").mapped and not plan.requirements("X").registered
    assert tuple(plan.params[i] for i in plan.device_order) == source.device_params


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
def test_engine_does_not_imply_mc2_launch(engine):
    func = mc2_collectives.all_gather
    source = export_source(func, backend=f"mc2_{engine}")
    task = Operation("custom_reduce", Resource("custom", "collective"), descriptor=object())
    plan = replace(source.comm_plan, launch=Launch("custom", engine), operations=(task,))
    source = replace(source, backend=f"custom_{engine}", comm_plan=plan)
    assert plan.tasks == (task,) and not source.mc2_tasks
    with pytest.raises(ValueError, match="Unsupported distributed launch adapter: custom"):
        build_distributed_kernel(func, source)
