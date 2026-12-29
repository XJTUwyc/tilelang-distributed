"""Run hybrid_gemm on two torchrun workers with a mapped X and a separate CommRW arena."""

import argparse
import ctypes
import os

import numpy as np

import tilelang
from examples.ascend.distributed_v3.hybrid_gemm import K, M, N, sharded_linear
from tilelang.ascend import distributed as dist


def run(kernel, x_group, rw_group):
    """Borrow two framework buffers and submit one sharded linear layer per rank."""
    import torch
    import torch.distributed as distributed

    rank = rw_group.rank()
    mapped, x_bases, _ = _borrow_window(x_group, ctp=False)
    arena, bases, handles = _borrow_window(rw_group, ctp=True)
    if mapped.data_ptr() < arena.data_ptr() + arena.nbytes and arena.data_ptr() < mapped.data_ptr() + mapped.nbytes:
        raise RuntimeError("X and CommRW need separate buffers in this example")

    rw = dist.CommRW(arena=arena, peer_ptrs=bases, handles=handles)
    ctx = dist.bind(group=rw_group, commrw=rw)
    try:
        # UB_MEM only. Each rank puts X in a different slot of its own buffer.
        x = mapped.view(torch.float32)[: 2 * M * K].view(2, M, K)[rank]
        x_peer_ptrs = tuple(base + i * x.nbytes for i, base in enumerate(x_bases))
        xw = dist.bind_window(ctx, x, peer_ptrs=x_peer_ptrs, owner=x_group)

        # CommRW only. Both ranks use the same offsets. Reserve one cache line for Ready.
        ready = arena[:8].view(torch.uint64)
        blocks = arena[64:].view(torch.float32)[: 3 * M * N].view(3, M, N)
        send, y = blocks[0], blocks[1:].view(2 * M, N)
        sw = dist.bind_window(ctx, send)
        yw = dist.bind_window(ctx, y)
        ready_w = dist.bind_window(ctx, ready, signal=True)

        # W and PeerX stay local. Pass both directly to the kernel.
        rng = np.random.default_rng(2)
        inputs = rng.standard_normal((2, M, K), dtype=np.float32)
        weights = rng.standard_normal((2, N, K), dtype=np.float32)
        w = torch.from_numpy(weights[rank]).to(x.device)
        peer_x = torch.empty_like(x)
        x.copy_(torch.from_numpy(inputs[rank]))
        ready.view(torch.int64).zero_()

        # Use the Gloo world group for barriers so HCCL never reuses either buffer.
        torch.npu.current_stream().synchronize()
        distributed.barrier()
        dist.wait(kernel(xw, w, peer_x, sw, yw, ready_w, ctx=ctx))
        distributed.barrier()  # Both ranks have finished reading their peer's X.

        expected = np.vstack([inputs[rank] @ shard.T for shard in weights])
        np.testing.assert_array_equal(peer_x.cpu().numpy(), inputs[1 - rank])
        np.testing.assert_allclose(y.cpu().numpy(), expected, rtol=1e-4, atol=2e-5)
        np.testing.assert_array_equal(ready.view(torch.int64).cpu().numpy(), [1])
    finally:
        dist.finalize(ctx=ctx)


def _borrow_window(group, *, ctp):
    """Wrap a dedicated HCCL buffer without taking ownership of its storage."""
    import torch
    import torch_npu
    from tilelang.ascend.distributed._runtime import _Native

    rank, size = group.rank(), group.size()
    device = torch.device("npu", torch.npu.current_device())
    name = group._get_backend(device).get_hccl_comm_name(device.index)
    comm = ctypes.c_void_p()
    get_comm = ctypes.CDLL("libhccl.so").HcclCommGetHandleWithName
    get_comm.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))
    if get_comm(name.encode(), ctypes.byref(comm)) or not comm.value:
        raise RuntimeError("Failed to borrow the HCCL group")

    native = _Native(None)
    if ctp:
        local, capacity, bases, handles = native.ctp_windows(comm, rank, size, lanes=1)
    else:
        local, capacity, bases = native.windows(comm, rank, size)
        handles = ()
    storage = torch_npu._C._construct_storage_from_data_pointer(local, device, capacity)
    buffer = torch.empty(0, device=device, dtype=torch.uint8).set_(storage, 0, (capacity,), (1,))
    bases = tuple(local if i == rank else ptr for i, ptr in enumerate(bases))
    return buffer, bases, handles


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()

    import torch
    import torch.distributed as distributed
    import torch_npu  # noqa: F401  Register NPU and HCCL.

    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 2 or int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("Run with torchrun --standalone --nproc-per-node=2")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    distributed.init_process_group("gloo")
    try:
        kernel = tilelang.compile(sharded_linear, target="ascend", execution_backend="tvm_ffi")
        if distributed.get_rank() == 0:
            plan = kernel.artifact.communication
            print("mapped_params =", [plan.device_params[i] for i in plan.mapped_params])
            print("registered_params =", [plan.device_params[i] for i in plan.registered_params])

        # Keep both groups alive and exclusive to these windows until dist.finalize.
        x_group = distributed.new_group(backend="hccl")
        rw_group = distributed.new_group(backend="hccl")
        run(kernel, x_group, rw_group)
        print(f"rank {rw_group.rank()}: framework_hybrid_gemm passed")
    finally:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
