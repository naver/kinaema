# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import logging
import os
import warnings
from argparse import ArgumentParser, Namespace
from pathlib import Path


warnings.filterwarnings("ignore", ".*(not)? (available|found).*", UserWarning)

import numpy as np
import quaternion as Q
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..datasets.jit_render_data import (OfflineNavDataset,
                                        ValidSequenceSampler,
                                        WholeContentSampler)
from ..datasets.transforms import LastNToTensor
from ..models.model import load_model
from ..utils.data import make_delta_pose
from ..utils.logger import setup_logging


logger = logging.getLogger()


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--ckpt-path", "-K", type=Path)
    parser.add_argument("--data-path", "-d", type=Path)
    parser.add_argument("--scn-dir", type=Path)
    parser.add_argument("--rndr-size", type=int, nargs=2)
    parser.add_argument("--output-dir", "-o", type=Path)
    parser.add_argument("--dev", default="cuda:0")
    parser.add_argument("--num-samples", "-n", type=int)
    parser.add_argument("--batch-size", "-b", type=int, default=4)
    parser.add_argument("--seq-len", "-l", type=int)
    parser.add_argument("--mask-ratio", "-r", type=float, default=0.0)
    parser.add_argument("--dist-thresh", type=float, nargs="+", default=[1, 2])
    parser.add_argument("--ang-thresh", type=float, nargs="+", default=[10, 90, 361])
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--seed", "-s", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir = args.ckpt_path.parent / args.output_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(
        output=args.output_dir / "log.txt",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    logger.info(
        "Script arguments:\n"
        + "\n".join(f" - {k:<30} : {v}" for k, v in vars(args).items())
    )

    logger.info(f"Loading checkpoint from '{args.ckpt_path}'")
    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)

    loader, rgb_id, alt_id, rgb_pos, rgb_ornt = setup_data(args, ckpt["args"])
    model, criterion = setup_model(args, ckpt)

    errors = []
    err_avg, cnt = [0, 0, 0, 0], 0
    tmpl = "cam_pos±{:.2f}m cam_ornt±{:.0f}° alt_pos±{:.2f}m alt_ornt±{:.0f}°"

    with torch.inference_mode(), tqdm(loader, disable=None) as batch_it:
        for ix, batch in enumerate(batch_it):
            images = batch[rgb_id].to(args.dev, non_blocking=True)
            alt_images = batch[alt_id].to(args.dev, non_blocking=True)
            B, T = images.shape[:2]

            pos = Q.from_vector_part(batch["position"])
            ornt = Q.from_float_array(batch["orientation"])
            cam_pos = pos + ornt * rgb_pos * ornt.conj()
            cam_ornt = np.normalized(ornt * rgb_ornt)

            delta_pose = make_delta_pose(batch["position"], batch["orientation"]).to(
                args.dev, non_blocking=True
            )
            alt_t = Q.from_vector_part(batch["alt_rgb_position"])
            alt_R = Q.from_float_array(batch["alt_rgb_orientation"])
            alt_pos = pos + ornt * alt_t * ornt.conj()
            alt_ornt = np.normalized(ornt * alt_R)

            mim_preds, mim_mask, mim_target, rpe_preds = model(
                images,
                alt_images,
                delta_pose=delta_pose,
                masking_seed=ix,
            )

            pred_t, pred_R = rpe_preds[T]
            pred_t = Q.from_vector_part(pred_t.cpu().numpy()).reshape(2, B, T)
            pred_R = Q.from_rotation_matrix(pred_R.cpu().numpy()).reshape(2, B, T)
            pred_pos = (
                cam_pos[:, -1:] + cam_ornt[:, -1:] * pred_t * cam_ornt[:, -1:].conj()
            )
            pred_ornt = np.normalized(cam_ornt[:, -1:] * pred_R)

            cam_pos_err = pos_err(cam_pos, pred_pos[0])
            cam_ornt_err = ornt_err(cam_ornt, pred_ornt[0])
            alt_pos_err = pos_err(alt_pos, pred_pos[1])
            alt_ornt_err = ornt_err(alt_ornt, pred_ornt[1])
            errs = [cam_pos_err, cam_ornt_err, alt_pos_err, alt_ornt_err]

            errors.append(errs)
            err_avg = [
                (cnt * avg + B * err.mean()) / (cnt + B)
                for avg, err in zip(err_avg, errs)
            ]
            cnt += B
            batch_it.set_postfix_str(tmpl.format(*err_avg))

    cam_pos_err, cam_ornt_err, alt_pos_err, alt_ornt_err = (
        np.concat(arys, axis=None) for arys in zip(*errors)
    )
    d_thresh = np.array(args.dist_thresh)
    a_thresh = np.array(args.ang_thresh)
    cam_acc_tab = draw_acc_tab(cam_pos_err, cam_ornt_err, d_thresh, a_thresh)
    alt_acc_tab = draw_acc_tab(alt_pos_err, alt_ornt_err, d_thresh, a_thresh)
    acc_disp = "## CAM\n\n" + cam_acc_tab + "\n\n## ALT\n\n" + alt_acc_tab + "\n"
    (args.output_dir / "accuracy.md").write_text(acc_disp)
    print(acc_disp)
    print("CAM-", end="")
    print(draw_acc_tab(cam_pos_err, cam_ornt_err, d_thresh, a_thresh, short=True))
    print("ALT-", end="")
    print(draw_acc_tab(alt_pos_err, alt_ornt_err, d_thresh, a_thresh, short=True))
    return 0


def setup_data(
    args: Namespace, ckpt_args: Namespace
) -> tuple[DataLoader, str, str, Q.quaternion, Q.quaternion]:
    rgb_id = "rgb"
    alt_id = "alt_rgb"
    rgb_pos = Q.quaternion(0.0, 0.0, 1.25, 0.0)
    rgb_ornt = Q.quaternion(1.0, 0.0, 0.0, 0.0)
    logger.info(f"Loading data from '{args.data_path}'")
    if args.scn_dir is None:
        *_, split = args.data_path.parts
        scn_dir = Path(
            os.environ.get("SCENES_ROOT_DIR", "data/scene_datasets"),
            {
                "train": "hm3d/train",
                "val": "hm3d/val",
                "final-val": "gibson",
                "test": "hm3d/val",
            }.get(split, ""),
        )
    else:
        scn_dir = args.scn_dir
    data = OfflineNavDataset(
        args.data_path,
        scn_dir,
        render_size=args.rndr_size or ckpt_args.img_size,
        transform=LastNToTensor(resize_size=ckpt_args.img_size),
    )
    rng = torch.Generator()
    if args.seed:
        rng.manual_seed(args.seed)
    if args.seq_len:
        sampler = ValidSequenceSampler(
            data, args.seq_len, num_samples=args.num_samples, generator=rng
        )
    else:
        sampler = WholeContentSampler(data)
        args.batch_size = 1
        args.num_samples = len(sampler)
    loader = DataLoader(data, sampler=sampler, batch_size=args.batch_size)
    logger.info(f"Data:\n  {data.features=}\n  {len(data)=}\n  {len(loader)=}")
    return loader, rgb_id, alt_id, rgb_pos, rgb_ornt


def setup_model(args: Namespace, ckpt: dict[str, object]) -> tuple[nn.Module, object]:
    logger.info("Setting up model")
    override_mod_args(ckpt, "mim_encoder", mask_ratio=args.mask_ratio)
    model, criterion = load_model(ckpt["args"], ckpt["model"])
    model.requires_grad_(False)
    model.eval()
    model.to(args.dev)
    if args.mask_ratio > 0:
        logger.info("Mask generator of the mim_encoder will always apply the mask.")
        model.mim_encoder.mask_generator.always_apply = True

    logger.info("\nModel:\n" + str(model))
    logger.info("\nCriterion:\n" + str(criterion))

    return model, criterion


def override_mod_args(ckpt: dict, mod_name: str, **overrides) -> None:
    mod_desc = getattr(ckpt["args"], mod_name, None)
    if mod_desc is None or mod_desc == "" or mod_desc.lower() == "none":
        logger.info(
            "No module description to override with name '{}'.".format(mod_name)
        )
        return
    op = mod_desc.rfind("(")
    cp = mod_desc.rfind(")")
    mod_args = {}
    prv_k = ""
    for item in mod_desc[op + 1 : cp].split(","):
        k, *v = item.split("=")
        if v:
            mod_args[k] = v[0]
        elif prv_k:
            mod_args[prv_k] = mod_args[prv_k] + "," + k
        else:
            raise ValueError(f"Failed to parse module arguments '{mod_desc}'")
        prv_k = k
    mod_args.update(overrides)
    setattr(
        ckpt["args"],
        mod_name,
        mod_desc[: op + 1]
        + ",".join(f"{k}={v}" for k, v in mod_args.items())
        + mod_desc[cp:],
    )


def pos_err(
    q1: np.ndarray[object, Q.quaternion],
    q2: np.ndarray[object, Q.quaternion],
) -> np.ndarray[object, np.float64]:
    return np.absolute(q1 - q2)


def ornt_err(
    q1: np.ndarray[object, Q.quaternion],
    q2: np.ndarray[object, Q.quaternion],
) -> np.ndarray[object, np.float64]:
    inner = np.sum(Q.as_float_array(q1) * Q.as_float_array(q2), axis=-1)
    return np.rad2deg(np.arccos(2 * inner**2 - 1))


def draw_acc_tab(
    pos_err: np.ndarray,
    ornt_err: np.ndarray,
    d_thresh: np.ndarray,
    a_thresh: np.ndarray,
    short: bool = False,
) -> str:
    pos_ind = pos_err.reshape(-1, 1, 1) < d_thresh.reshape(1, -1, 1)
    ornt_ind = ornt_err.reshape(-1, 1, 1) < a_thresh.reshape(1, 1, -1)
    acc = np.mean(pos_ind & ornt_ind, 0)
    if short:
        return f"SHORT: {acc[0][0]:.0%} {acc[0][1]:.0%} {acc[1][1]:.0%} {acc[1][2]:.0%}"
    else:
        tab = [[r"d \\ a"] + [f"{a}°" for a in a_thresh]] + [
            [f"{d}m"] + [f"{a:.0%}" for a in acc_row]
            for d, acc_row in zip(d_thresh, acc)
        ]
        ws = [max(len(c) for c in col) for col in zip(*tab)]
        tab.insert(1, ["-" * w for w in ws])
        return "\n".join(
            "| " + " | ".join(f"{c: ^{w}}" for c, w in zip(row, ws)) + " |"
            for row in tab
        )


if __name__ == "__main__":
    main()
