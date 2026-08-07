"""
Adapted from
https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/distributed/__init__.py
"""

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import os
import random
import sys
import time

import torch
import torch.distributed as dist


def is_enabled() -> bool:
    """
    Returns:
        True if distributed training is enabled
    """
    return dist.is_available() and dist.is_initialized()


def get_global_size() -> int:
    """
    Returns:
        The number of processes in the process group
    """
    return dist.get_world_size() if is_enabled() else 1


def get_world_size() -> int:
    """
    Returns:
        The number of processes in the process group
    """
    return get_global_size()


def get_global_rank() -> int:
    """
    Returns:
        The rank of the current process within the global process group.
    """
    return dist.get_rank() if is_enabled() else 0


def is_main_process() -> bool:
    """
    Returns:
        True if the current process is the main one.
    """
    return get_global_rank() == 0


def init_distributed_mode(args):
    # launched with torch.distributed.launch
    if "WORLD_SIZE" in os.environ:
        args.world_size = int(os.environ["WORLD_SIZE"])

        if "RANK" in os.environ:
            args.rank = int(os.environ["RANK"])
        elif "SLURM_PROCID" in os.environ:
            args.rank = int(os.environ["SLURM_PROCID"])
        else:
            print("Cannot find rank in environment variables")
            sys.exit(-1)

        n_gpus_per_node = torch.cuda.device_count()
        assert n_gpus_per_node > 0, "No GPU device detected"

        args.gpu = args.rank - n_gpus_per_node * (args.rank // n_gpus_per_node)

    else:
        args.rank, args.gpu, args.world_size = 0, 0, 1

        # launched naively with "python main.py"
        if torch.cuda.is_available():
            print("==> Will run the code on one GPU.")
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = "12345"

        else:
            print("==> No GPU available, using CPU")
            args.device = "cpu"

    # randomly wait up to 1 seconds to avoid print mixing
    time.sleep(random.random())
    print(
        "=> WORLD_SIZE={}, RANK={}, GPU={}, MASTER_ADDR={}, MASTER_PORT={}".format(
            args.world_size,
            args.rank,
            args.gpu,
            os.environ["MASTER_ADDR"],
            os.environ["MASTER_PORT"],
        ),
        flush=True,
    )

    dist.init_process_group(
        backend="nccl",
        world_size=args.world_size,
        rank=args.rank,
    )
    dist.barrier()
    torch.cuda.set_device(args.gpu)
    setup_for_distributed(args.rank == 0)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__

    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print
