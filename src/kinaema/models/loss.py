# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

from typing import Optional, List

import torch
import roma


agg_names = [
    "past",
    "present",
    "near",
    "far",
    "alt_past",
    "alt_present",
    "alt_near",
    "alt_far",
]


def compute_recon_losses(preds, mask, target, criterion, T):
    loss_dict = {}
    recon_agg_keys = {k: [] for k in agg_names}
    for tmemory in preds.keys():
        l_per_image, l_per_alt_image = criterion(preds[tmemory], mask, target)
        for t in range(1, T + 1):
            rgb_key = f"_recon/mem_{tmemory}_im_{t}"
            alt_rgb_key = f"_recon/mem_{tmemory}_im_alt_{t}"

            loss_dict[rgb_key] = l_per_image[t - 1]
            loss_dict[alt_rgb_key] = l_per_alt_image[t - 1]

            kk = (
                "past"
                if t < tmemory
                else (
                    "present"
                    if t == tmemory
                    else ("near" if t < tmemory + 4 else "far")
                )
            )
            recon_agg_keys[kk].append(rgb_key)
            recon_agg_keys["alt_" + kk].append(alt_rgb_key)

    agg_loss_dict = {
        "recon/agg/"
        + k: sum(loss_dict[kk] for kk in recon_agg_keys[k]) / len(recon_agg_keys[k])
        for k in agg_names
        if len(recon_agg_keys[k]) > 0
    }
    recon_loss = sum(agg_loss_dict.values())

    loss_dict.update(agg_loss_dict)

    return recon_loss, loss_dict


def compute_rpe_losses(
    rp_preds,
    batch,
    device,
    RGB_POS,
    RGB_ORNT,
    # hacks to return the accumulated ground truth and predictions
    gt_trans_accum: Optional[List[torch.Tensor]] = None,
    gt_rot_accum: Optional[List[torch.Tensor]] = None,
    pred_trans_accum: Optional[List[torch.Tensor]] = None,
    pred_rot_accum: Optional[List[torch.Tensor]] = None,
):
    """
    Computes Relative Pose Estimation (RPE) losses.
    Returns:
    - loss (torch.Tensor): The total loss value.
    - rpe_losses (dict): A dictionary containing individual RPE losses for translation and rotation,
      as well as their averages (for logging).
    - gt_labels (dict or None): Ground-truth translations and rotations per prediction step.
    """
    loss_dict = {}
    total_loss = 0.0

    if rp_preds is None or len(rp_preds) == 0:
        return total_loss, loss_dict, None

    pos = batch["position"].to(device, non_blocking=True).float()
    ornt = (
        roma.quat_wxyz_to_xyzw(batch["orientation"])
        .to(device, non_blocking=True)
        .float()
    )
    alt_pos = batch["alt_rgb_position"].to(device, non_blocking=True).float()
    alt_ornt = (
        roma.quat_wxyz_to_xyzw(batch["alt_rgb_orientation"])
        .to(device, non_blocking=True)
        .float()
    )

    abs_alt_pos = pos + roma.quat_action(ornt, alt_pos, True)
    abs_alt_ornt = roma.quat_product(ornt, alt_ornt)

    rgb_pos = RGB_POS.expand_as(abs_alt_pos).to(device, non_blocking=True)
    rgb_ornt = RGB_ORNT.expand_as(abs_alt_ornt).to(device, non_blocking=True)

    abs_rgb_pos = pos + roma.quat_action(ornt, rgb_pos, True)
    abs_rgb_ornt = roma.quat_product(ornt, rgb_ornt)
    abs_rgb_ornt_conj = roma.quat_conjugation(abs_rgb_ornt)

    rel_tra = roma.quat_action(
        abs_rgb_ornt_conj.unsqueeze(1),
        abs_alt_pos.unsqueeze(2) - abs_rgb_pos.unsqueeze(1),
        True,
    )
    rel_rot = roma.unitquat_to_rotmat(
        roma.quat_product(abs_rgb_ornt_conj.unsqueeze(1), abs_alt_ornt.unsqueeze(2))
    )
    rgb_rel_tra = roma.quat_action(
        abs_rgb_ornt_conj.unsqueeze(1),
        abs_rgb_pos.unsqueeze(2) - abs_rgb_pos.unsqueeze(1),
        True,
    )
    rgb_rel_rot = roma.unitquat_to_rotmat(
        roma.quat_product(abs_rgb_ornt_conj.unsqueeze(1), abs_rgb_ornt.unsqueeze(2))
    )

    all_rel_tra = torch.cat((rgb_rel_tra, rel_tra), dim=0)
    all_rel_rot = torch.cat((rgb_rel_rot, rel_rot), dim=0)
    gt_labels = (all_rel_tra, all_rel_rot)

    for tmemory in rp_preds.keys():
        pred_trans, pred_rot = rp_preds[tmemory]

        gt_trans = all_rel_tra[:, :, tmemory - 1].reshape(-1, 3)
        gt_rot = all_rel_rot[:, :, tmemory - 1].reshape(-1, 3, 3)

        loss_dict[f"_rpe/trans_mem_{tmemory}"] = torch.abs(pred_trans - gt_trans).mean()
        loss_dict[f"_rpe/rot_mem_{tmemory}"] = torch.abs(pred_rot - gt_rot).mean()

        if (
            gt_trans_accum is not None
            and pred_trans_accum is not None
            and gt_rot_accum is not None
            and pred_rot_accum is not None
        ):
            gt_trans_accum.append(gt_trans.detach())
            gt_rot_accum.append(gt_rot.detach())
            pred_trans_accum.append(pred_trans.detach())
            pred_rot_accum.append(pred_rot.detach())

    total_loss = sum(loss_dict.values()) / len(rp_preds)

    trans_avg = [loss for key, loss in loss_dict.items() if "trans_" in key]
    rot_avg = [loss for key, loss in loss_dict.items() if "rot_" in key]
    loss_dict["rpe/agg/trans"] = sum(trans_avg) / len(trans_avg)
    loss_dict["rpe/agg/rot"] = sum(rot_avg) / len(rot_avg)

    return total_loss, loss_dict, gt_labels
