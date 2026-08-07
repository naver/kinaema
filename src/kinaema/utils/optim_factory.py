# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

"""
parameter groups
when layer_decay==1.0, inspired a lot by add_weight_decay function from timm.optim.optim_factory
otherwise, inspired a lot by https://github.com/facebookresearch/mae/blob/efb2a8062c206524e35e47d04501ed4f544c0ae8/util/lr_decay.py#L15
"""

import json


def _get_num_layer_for_vit(var_name, enc_depth, dec_depth):
    if var_name.startswith("encoder.patchembed") or var_name.startswith(
        "encoder.cls_token"
    ):
        return 0
    elif var_name.startswith("encoder.blocks"):
        layer_id = int(var_name.split(".")[2])
        return layer_id + 1
    elif var_name.startswith("decoder.enc_to_dec") or var_name.startswith(
        "encoder.norm"
    ):  # part of the last black
        return enc_depth
    elif var_name.startswith("decoder.blocks"):
        layer_id = int(var_name.split(".")[2])
        return enc_depth + layer_id + 1
    elif var_name.startswith("decoder.norm"):  # part of the last block
        return enc_depth + dec_depth
    elif any(var_name.startswith(k) for k in ["head", "prediction_head"]):
        return enc_depth + dec_depth + 1
    else:
        raise NotImplementedError(var_name)


def get_parameter_groups(
    model,
    weight_decay,
    layer_decay=1.0,
    skip_list=(),
    no_lr_scale_list=[],
    save_path=None,
):
    parameter_group_names = {}
    parameter_group_vars = {}
    enc_depth, dec_depth = None, None
    # prepare layer decay values
    assert layer_decay == 1.0 or 0.0 < layer_decay < 1.0
    if layer_decay < 1.0:
        enc_depth = len(model.encoder.blocks)
        dec_depth = len(model.decoder.blocks) if hasattr(model, "decoder") else 0
        num_layers = enc_depth + dec_depth
        layer_decay_values = list(
            layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)
        )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights

        # Assign weight decay values
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            group_name = "no_decay"
            this_weight_decay = 0.0
        else:
            group_name = "decay"
            this_weight_decay = weight_decay

        # Assign layer ID for LR scaling
        if layer_decay < 1.0:
            skip_scale = False
            layer_id = _get_num_layer_for_vit(name, enc_depth, dec_depth)
            group_name = "layer_%d_%s" % (layer_id, group_name)
            if name in no_lr_scale_list:
                skip_scale = True
                group_name = f"{group_name}_no_lr_scale"
        else:
            layer_id = 0
            skip_scale = True

        if group_name not in parameter_group_names:
            if not skip_scale:
                scale = layer_decay_values[layer_id]
            else:
                scale = 1.0

            parameter_group_names[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }
            parameter_group_vars[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }

        parameter_group_vars[group_name]["params"].append(param)
        parameter_group_names[group_name]["params"].append(name)

    if save_path is not None:
        with open(save_path, "w") as fid:
            json.dumps(parameter_group_names, indent=4)

    return list(parameter_group_vars.values())


"""
lr schedule
inspired by https://github.com/facebookresearch/mae/blob/efb2a8062c206524e35e47d04501ed4f544c0ae8/util/lr_sched.py#L9
"""

import math


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs
    else:
        scheduler = getattr(args, "scheduler", "cosinewarmup")
        min_lr = getattr(args, "min_lr", 0.0)
        if scheduler == "cosinewarmup":
            lr = min_lr + (args.lr - min_lr) * 0.5 * (
                1.0
                + math.cos(
                    math.pi
                    * (epoch - args.warmup_epochs)
                    / (args.epochs - args.warmup_epochs)
                )
            )
        elif scheduler == "constantwarmup":
            lr = args.lr
        else:
            raise NotImplementedError
    adjust_learning_rate_by_lr(optimizer, lr)
    return lr


def adjust_learning_rate_by_lr(optimizer, lr):
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
