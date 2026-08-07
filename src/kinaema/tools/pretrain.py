# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import argparse
import datetime
import json
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Iterable


warnings.filterwarnings("ignore", ".*not (available|found).*", UserWarning)

import torch
from torch.utils.tensorboard import SummaryWriter


torch.multiprocessing.set_sharing_strategy("file_system")
logger = logging.getLogger()

from ..models.loss import compute_recon_losses, compute_rpe_losses
from ..models.model import MaskedMSE, build_model_from_args
from ..utils import data, distributed, misc, optim_factory, vis
from ..utils.logger import setup_logging


os.umask(0x0002)


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image_encoder",
        default="DINO2Encoder(output_dim=64,pretrained='dino2')",
        type=str,
        help="encoder",
    )
    parser.add_argument(
        "--memory_decoder",
        default="TokenCLGruMemory(inp_tr_layers=3,inp_tr_heads=24,gru_hid_dim=8*384,num_tokens=20,num_out_tokens=160,out_emb_dim=384)",
        type=str,
        help="decoder",
    )
    parser.add_argument(
        "--mim_encoder",
        default="MaskedDINO2Encoder(mask_ratio=[0.1,0.9],pretrained='dino2')",
        type=str,
        help="query encoder for mim",
    )
    parser.add_argument(
        "--mim_decoder",
        default="XattnSepDecoders(depth=4)",
        type=str,
        help="decoder for mim",
    )

    parser.add_argument(
        "--mim_criterion",
        type=str,
        default="MaskedMSE(norm_pix_loss=False,masked=True)",
        help="Reconstruction loss during training",
    )
    parser.add_argument(
        "--w_recon",
        type=float,
        default=1.0,
        help="Weight for the reconstruction loss",
    )
    parser.add_argument(
        "--w_rpe",
        type=float,
        default=1.0,
        help="Weight for the relative pose estimation loss",
    )
    parser.add_argument(
        "--optim_args",
        type=str,
        default="{'betas':(0.9,0.99),'eps':1e-15,'fused':True}",
        help="Dictionary of keyword arguments for the optimizer.",
    )

    parser.add_argument(
        "--pretrained", type=str, default="", help="path to pretrained model"
    )
    parser.add_argument(
        "--pretrained_optim",
        type=int,
        choices=[0, 1],
        default=0,
        help="also load optim/loss_scaler",
    )

    parser.add_argument(
        "--dataset",
        default="v0.1",
        type=str,
        help="training set",
    )
    parser.add_argument(
        "--T",
        default=100,
        type=int,
        help="Number of steps while training the memory",
    )
    parser.add_argument(
        "--Tsub",
        default=50,
        type=int,
        help="Number of steps to sample from the batch",
    )
    parser.add_argument(
        "--Teval",
        default=100,
        type=int,
        help="Number of steps while evaluating the memory",
    )
    parser.add_argument(
        "--no_contiguous_frames",
        dest="contiguous_frames",
        action="store_false",
        help="Whether to sample contiguous frames to build a trajectory",
    )
    parser.add_argument(
        "--max_sampling_interval",
        type=int,
        default=8,
        help="Max internal between sampled frames when not using contiguous frames",
    )

    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument(
        "--batch_size",
        default=32,
        type=int,
        help="Total batch size (batch size per gpu = total batch size / accum_iter / #gpu",
    )
    parser.add_argument(
        "--fake_epoch_len",
        default=10_000,
        type=int,
        help="Data number of elements of a fake training epoch",
    )
    parser.add_argument(
        "--val_nsamples",
        default=500,
        type=int,
        help="Number of samples from the validation set to use for validation",
    )
    parser.add_argument(
        "--epochs",
        default=200,
        type=int,
        help="Total number of iterations (iterations of total batch size)",
    )
    parser.add_argument(
        "--warmup_epochs",
        default=40,
        type=int,
        help="Warmup iterations (iterations of total batch size)",
    )
    parser.add_argument(
        "--accum_iter",
        default=8,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.05, help="weight decay (default: 0.05)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        metavar="LR",
        help="learning rate (absolute lr)",
    )
    parser.add_argument(
        "--blr",
        type=float,
        default=1.5e-4,
        metavar="LR",
        help="base learning rate: absolute_lr = base_lr * total_batch_size / 256",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-8,
        metavar="LR",
        help="minimum learning rate (absolute lr)",
    )
    parser.add_argument(
        "--amp",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use Automatic Mixed Precision for pretraining",
    )
    parser.add_argument(
        "--clip_grad",
        type=float,
        default=1.0,
        help="Gradient clipping on norm of grad norms",
    )

    parser.add_argument(
        "--device", default="cuda", help="device to use for training / testing"
    )
    parser.add_argument(
        "--save_images",
        action="store_true",
        help="Save batch of images to disk (for debugging purposes)",
    )
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--save_freq", default=25, type=int)

    parser.add_argument(
        "--output_dir",
        default="./output",
        help="path where to save, if empty, automatically created",
    )
    parser.add_argument(
        "--print_freq",
        default=10,
        type=int,
        help="Frequency of logging",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable DEBUG log")

    args = parser.parse_args()

    return args


def main():
    args = get_args()

    args.job_dir = os.path.dirname(os.path.realpath(__file__))
    if args.lr is None:
        args.lr = args.blr * args.batch_size / 256

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    distributed.init_distributed_mode(args)
    setup_logging(
        os.path.join(args.output_dir, "log.txt"),
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    misc.set_random_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch._C._set_print_stack_traces_on_fatal_signal(True)

    assert args.batch_size % (args.accum_iter * args.world_size) == 0
    args.batch_size_per_gpu = args.batch_size // (args.accum_iter * args.world_size)

    if args.warmup_epochs < 0:
        args.warmup_epochs = int(0.2 * args.epochs)
        logger.info(
            "warmup_epochs automatically set to {} epochs".format(args.warmup_epochs)
        )

    misc.print_program_info(args)

    dataloader_train, dataloader_val = data.get_data_loaders(args)

    model = build_model_from_args(args).to(args.device)
    misc.save_model_defn(model, os.path.join(args.output_dir, "model_defn.txt"))

    if args.pretrained != "":
        pretrained_ckpt = misc.load_modules(args.pretrained, model)

    if args.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True, static_graph=True
        )
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    param_groups = optim_factory.get_parameter_groups(
        model_without_ddp,
        args.weight_decay,
        save_path=os.path.join(args.output_dir, "parameter_groups.json"),
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        **eval(args.optim_args),
    )
    loss_scaler = misc.NativeScalerWithGradNormCount()
    if args.pretrained != "" and args.pretrained_optim:
        optimizer.load_state_dict(pretrained_ckpt["optimizer"])
        if "scaler" in pretrained_ckpt:
            loss_scaler.load_state_dict(pretrained_ckpt["scaler"])

    last_ckpt_fname = os.path.join(args.output_dir, "checkpoint-last.pth")
    args.resume = last_ckpt_fname if os.path.isfile(last_ckpt_fname) else None
    misc.load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
    )

    tb_writer = (
        SummaryWriter(log_dir=args.output_dir)
        if distributed.is_main_process()
        else None
    )

    logger.info(f"Start training for {args.epochs} epochs")

    for epoch in range(args.start_epoch, args.epochs):
        dataloader_train.sampler.set_fake_epoch_number(epoch)

        train_stats = one_epoch(
            model,
            dataloader_train,
            args,
            epoch,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            tb_writer=tb_writer,
            train=True,
            print_freq=args.print_freq,
        )
        with torch.inference_mode():
            val_stats = one_epoch(
                model,
                dataloader_val,
                args,
                epoch,
                tb_writer=tb_writer,
                train=False,
                print_freq=args.print_freq,
            )

        if distributed.is_main_process():
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch=epoch,
                fname="last",
            )
            if (epoch % args.save_freq == 0 or epoch + 1 == args.epochs) and (
                epoch > 0 or args.epochs == 1
            ):
                misc.save_model(
                    args=args,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    loss_scaler=loss_scaler,
                    epoch=epoch,
                )

        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
            "epoch": epoch,
        }

        if distributed.is_main_process():
            with open(
                os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")


def one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    args: argparse.ArgumentParser,
    epoch: int,
    optimizer: torch.optim.Optimizer = None,
    loss_scaler: misc.NativeScalerWithGradNormCount = None,
    tb_writer: SummaryWriter = None,
    train: bool = True,
    print_freq: int = 20,
):
    metric_logger = misc.MetricLogger(delimiter="  ")
    if train:
        metric_logger.add_meter(
            "lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}")
        )
    log_prefix = "train" if train else "val"
    header = "{} Epoch: [{}]".format(log_prefix, epoch)

    model.train(train)

    if optimizer is not None:
        optimizer.zero_grad()

    mim_criterion = eval(args.mim_criterion).to(args.device)
    if not train:
        mim_criterion.masked = False
    logger.info("MIM loss criterion: {}".format(mim_criterion))

    t0 = time.time()

    for epoch_step, batch in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        if train:
            _sgd_this_epoch = (epoch_step + 1) // args.accum_iter
            _sgd_prev = epoch * (len(data_loader) // args.accum_iter + 1)
            args.sgd_step = _sgd_this_epoch + _sgd_prev

            if epoch_step % args.accum_iter == 0:
                optim_factory.adjust_learning_rate(
                    optimizer, epoch_step / len(data_loader) + epoch, args
                )
                lr = optimizer.param_groups[0]["lr"]
                metric_logger.update(lr=lr)

        T = args.T if train else args.Teval
        if train and args.Tsub > 0:
            T = make_random_batch_subsets(batch, args.T, args.Tsub)

        if args.save_images and epoch_step < 10:
            for rgb_key in [args.rgb_key, args.alt_rgb_key]:
                vis.save_batched_image(
                    batch[rgb_key].view(-1, *batch[rgb_key].shape[2:]),
                    os.path.join(
                        args.output_dir,
                        "images",
                        "batch_{}_{}_{}_{}_{}.png".format(
                            train,
                            epoch,
                            epoch_step,
                            rgb_key,
                            distributed.get_global_rank(),
                        ),
                    ),
                    nrow=T,
                    padding=2,
                )

        images = batch[args.rgb_key].to(args.device, non_blocking=True)
        alt_images = batch[args.alt_rgb_key].to(args.device, non_blocking=True)
        pos = batch["position"].to(args.device, non_blocking=True)
        ornt = batch["orientation"].to(args.device, non_blocking=True)
        delta_pose = data.make_delta_pose(pos, ornt)

        with torch.amp.autocast("cuda", enabled=bool(args.amp)):
            mim_preds, mim_mask, mim_target, rp_preds = model(
                images,
                alt_images,
                delta_pose=delta_pose,
                masking_seed=None if train else epoch_step,
            )

        recon_loss, recon_loss_dict = compute_recon_losses(
            mim_preds, mim_mask, mim_target, mim_criterion, T
        )
        rpe_loss, rpe_loss_dict, _ = compute_rpe_losses(
            rp_preds,
            batch,
            args.device,
            data_loader.dataset.RGB_POS,
            data_loader.dataset.RGB_ORNT,
        )
        loss = args.w_recon * recon_loss + args.w_rpe * rpe_loss

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        if train:
            grad_norms = loss_scaler(
                loss / args.accum_iter,
                optimizer,
                named_parameters_dict={p: n for p, n in model.named_parameters()},
                update_grad=(
                    ((epoch_step + 1) % args.accum_iter == 0)
                    or (epoch_step + 1 == len(data_loader))
                ),
                clip_grad=args.clip_grad,
            )
            if (epoch_step + 1) % args.accum_iter == 0:
                optimizer.zero_grad()

            if grad_norms is not None:
                grad_norms = torch.tensor(
                    [v for v in grad_norms.values() if torch.isfinite(v)]
                )

                if grad_norms.numel() > 0:
                    grad_norms_top10 = torch.sort(grad_norms, descending=True)[0][:10]
                    metric_logger.update(
                        **{
                            "grad_norm/max": grad_norms.max(),
                            "grad_norm/min": grad_norms.min(),
                            "grad_norm/mean": grad_norms.mean(),
                            "grad_norm/std": grad_norms.std(),
                            "grad_norm/top10_mean": grad_norms_top10.mean().item(),
                            "grad_norm/top10_std": grad_norms_top10.std().item(),
                            "grad_norm/top10_min": grad_norms_top10.min().item(),
                        }
                    )

        metric_logger.update(
            **{
                "loss/recon": recon_loss.item(),
                "loss/rpe": rpe_loss.item(),
                "loss/total": loss.item(),
            }
        )
        for k, v in recon_loss_dict.items():
            metric_logger.update(**{k: v.item()})
        for k, v in rpe_loss_dict.items():
            metric_logger.update(**{k: v.item()})
        if (
            tb_writer is not None
            and train
            and ((epoch_step + 1) % (args.accum_iter * print_freq)) == 0
        ):
            tb_writer.add_scalar("lr", lr, args.sgd_step)
            for k in ["iter_time", "data_time", "mem"]:
                meter = getattr(metric_logger, k)
                tb_writer.add_scalar(
                    "{}/step/{}".format(log_prefix, k), meter.avg, args.sgd_step
                )
            for k, meter in metric_logger.meters.items():
                tb_writer.add_scalar(
                    "{}/step/{}".format(log_prefix, k), meter.avg, args.sgd_step
                )

    logger.info("Averaged stats:")
    metric_logger.synchronize_between_processes()
    for k, meter in metric_logger.meters.items():
        logger.info(f" - {k}: {meter.global_avg:.6f}")

    if tb_writer is not None:
        for k, meter in metric_logger.meters.items():
            tb_writer.add_scalar(
                "{}/epoch/{}".format(log_prefix, k), meter.global_avg, args.sgd_step
            )
        tb_writer.flush()

    t1 = time.time()
    logger.info(
        "{} epoch {} finished in {}".format(
            log_prefix, epoch, str(datetime.timedelta(seconds=int(t1 - t0)))
        )
    )

    return {
        log_prefix + "_" + k: meter.global_avg
        for k, meter in metric_logger.meters.items()
    }


def make_random_batch_subsets(batch: dict, T: int, Tsub: int) -> int:
    """
    In-place update of `batch`, where each entry is assumed to have shape (B, T, ...).
    We pick two random sequential subsets of length Tsub along dim=1 for each entry,
    and concatenate those two subsets along dim=0.
    """
    Tsub = torch.randint(Tsub, T, (1,)).item()

    start1 = 0
    start2 = torch.randint(1, T - Tsub + 1, (1,)).item()

    for k, v in batch.items():
        assert v.size(1) == T, (
            f"Batch key '{k}' has time dimension {v.size(1)}, but expected {T}."
        )

        subset1 = v[:, start1 : start1 + Tsub]
        subset2 = v[:, start2 : start2 + Tsub]
        batch[k] = torch.cat([subset1, subset2], dim=0)

    return Tsub


if __name__ == "__main__":
    main()
