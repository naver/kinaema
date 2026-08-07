# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import logging
import os

import roma
import torch
from torch.utils.data import DataLoader

from ..datasets.jit_render_data import OfflineNavDataset
from ..datasets.samplers import (LastNFakeEpochSampler, LastNSubsetSampler,
                                 RandomIntervalsFakeEpochSampler)
from ..datasets.transforms import LastNToTensor
from . import distributed


logger = logging.getLogger(__name__)


SENSOR_CONFIGS = {
    "hsim_def": {
        "rndr_size": (112, 112),
        "pos": torch.FloatTensor([0, 1.25, 0]),
        "ornt": torch.FloatTensor([0, 0, 0, 1.0]),
    },
}

DATASET_CONFIGS = {
    "v0.1": {
        "rgb_key": "rgb",
        "alt_rgb_key": "alt_rgb",
        "sensors": {"rgb": "hsim_def"},
        # subdirectories of DATA_ROOT_DIR holding each split
        "splits_dirs": {
            "train": "train",
            "val": "train-val",
        },
        "scenes_dirs": {
            "train": "hm3d/train",
            "val": "hm3d/val",
            "final-val": "gibson",
            "test": "hm3d/val",
        },
        "img_size": (112, 112),
        "transform": {
            "train": LastNToTensor(rrc_size=112),
            "val": LastNToTensor(resize_size=(112, 112)),
        },
    },
}


def get_data_split_loader(args, split):
    assert args.dataset in DATASET_CONFIGS, "Unknown dataset '{}'".format(args.dataset)
    assert split in ["train", "val"], "Split must be 'train' or 'val'"
    logger.info("Loading dataset '{}', split '{}' ...".format(args.dataset, split))

    # these attributes are used later
    args.rgb_key = DATASET_CONFIGS[args.dataset]["rgb_key"]
    args.alt_rgb_key = DATASET_CONFIGS[args.dataset]["alt_rgb_key"]
    args.img_size = DATASET_CONFIGS[args.dataset]["img_size"]

    data_root_dir = os.environ.get("DATA_ROOT_DIR", "data/datasets/kinaema")
    scn_root_dir = os.environ.get("SCENES_ROOT_DIR", "data/scene_datasets")

    sensor_conf_key = DATASET_CONFIGS[args.dataset]["sensors"][args.rgb_key]
    sensor_conf = SENSOR_CONFIGS.get(sensor_conf_key)
    assert sensor_conf, "Unknown sensor '{}' for dataset/rgb_key: '{}/{}'".format(
        sensor_conf_key, args.dataset, args.rgb_key
    )

    dset = OfflineNavDataset(
        os.path.join(data_root_dir, DATASET_CONFIGS[args.dataset]["splits_dirs"][split]),
        os.path.join(scn_root_dir, DATASET_CONFIGS[args.dataset]["scenes_dirs"][split]),
        render_size=sensor_conf["rndr_size"],
        transform=DATASET_CONFIGS[args.dataset]["transform"][split],
    )
    dset.RGB_POS = sensor_conf["pos"]
    dset.RGB_ORNT = sensor_conf["ornt"]

    logger.info(f"  Number of samples: {len(dset):,d}")

    if split == "train":
        T = getattr(args, "T", 1)
        if args.contiguous_frames:
            sampler = LastNFakeEpochSampler(
                dset,
                fake_epoch_len=args.fake_epoch_len,
                last_n=T,
                seed=args.seed,
                shuffle=True,
                rank=distributed.get_global_rank(),
                num_ranks=distributed.get_world_size(),
            )
        elif T > 1:
            logger.info(
                "Data sampler will use random intervals, with max interval '{}'".format(
                    args.max_sampling_interval
                )
            )
            sampler = RandomIntervalsFakeEpochSampler(
                dset,
                fake_epoch_len=args.fake_epoch_len,
                num_intervals=T - 1,
                max_interval=args.max_sampling_interval,
                seed=args.seed,
                shuffle=True,
                rank=distributed.get_global_rank(),
                num_ranks=distributed.get_world_size(),
            )
        else:
            raise ValueError(
                "Cannot use intervals sampler (non-contiguous frames) with T=1"
            )
        persistent_workers = True
    else:
        # always use LastNSubsetSampler for validation
        T = getattr(args, "Teval", getattr(args, "T", 1))
        sampler = LastNSubsetSampler(
            dset,
            last_n=T,
            num_samples=args.val_nsamples,
            rank=distributed.get_global_rank(),
            num_ranks=distributed.get_world_size(),
        )
        persistent_workers = False

    logger.info("  Using T: {}".format(T))

    dataloader = DataLoader(
        dset,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=persistent_workers,
        multiprocessing_context="forkserver",
        worker_init_fn=_worker_init_fn,
    )

    return dataloader


def get_data_loaders(args):
    dl_train = get_data_split_loader(args, split="train")
    dl_val = get_data_split_loader(args, split="val")

    return dl_train, dl_val


def make_delta_pose(pos: torch.Tensor, ornt: torch.Tensor) -> torch.Tensor:
    ornt = roma.quat_wxyz_to_xyzw(ornt).float()
    ornt_conj = roma.quat_conjugation(ornt)
    delta_pos = roma.quat_action(ornt_conj[:, :-1], pos[:, 1:] - pos[:, :-1])
    delta_ornt = roma.quat_product(ornt_conj[:, :-1], ornt[:, 1:])
    delta_pose = torch.cat((delta_pos, delta_ornt), -1)

    B, _, D = delta_pose.shape
    delta_pose = torch.cat(
        (
            torch.zeros(B, 1, D, dtype=delta_pose.dtype, device=delta_pose.device),
            delta_pose,
        ),
        dim=1,
    )

    return delta_pose


def _worker_init_fn(worker_id: int) -> None:
    os.dup2(os.open("/dev/null", os.O_WRONLY), 2)
