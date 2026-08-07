# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import os
import subprocess
import datetime
import time
import random
import collections.abc
import getpass
import logging
import json
import sys
from typing import Dict, Callable, List, Tuple
from collections import defaultdict, deque
from itertools import repeat

import numpy as np
import torch
import torch.distributed as dist

from . import distributed


logger = logging.getLogger()


def to_2tuple(x):
    if isinstance(x, str):
        return (x, x)
    try:
        x0, x1, *_ = x
        return (x0, x1)
    except TypeError:  # not iterable
        return (x, x)


# eg to use torch random generator for doing just random.randint
def randint(*args, size=1, rng=None):
    if isinstance(size, int):
        size = (size,)
    res = torch.randint(*args, size=size, generator=rng)
    if size == (1,):
        res = res.item()
    return res


# get stdout/stderr from command execution
def exec_shell(cmd_line, raise_on_err=False):
    """Execute a shell statement (as a string 'cmd_line')
    in a subprocess and return (stdout, stderr) results

    if 'raise_on_err': raise AssertionError if something was dumped to stderr
    """
    out, err = subprocess.Popen(
        cmd_line, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ).communicate()
    assert not (raise_on_err and err), "Error: cmd=%s, stderr=%s" % (cmd_line, err)
    return out.decode().strip(), err.decode().strip()


# generate filenames from complex strings
def filename(obj):
    """transform a python obj or cmd into a proper filename.
    - \1 gets replaced by slash '/'
    - \2 gets replaced by comma ','
    """
    if not isinstance(obj, str):
        obj = repr(obj)
    obj = str(obj).replace("()", "")
    obj = replace(obj, "_,(*/\1\2", "-__x%/,", rm=" )'\"")
    assert all(len(s) < 256 for s in obj.split(os.sep)), (
        "filename too long (>256 characters):\n" + obj
    )
    return obj


# get user name
def get_user():
    return getpass.getuser()


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{avg:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not distributed.is_enabled():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device="cuda")
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return (self.total / self.count) if self.count > 0 else float(np.nan)

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value,
        )


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError(
            "'{}' object has no attribute '{}'".format(type(self).__name__, attr)
        )

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            if name.startswith("_"):
                continue
            loss_str.append("{}: {}".format(name, str(meter)))
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None, max_iter=None):
        i = 0
        if not header:
            header = ""
        start_time = time.time()
        end = time.time()
        self.iter_time = SmoothedValue(fmt="{avg:.4f}")
        self.data_time = SmoothedValue(fmt="{avg:.4f}")
        self.mem = SmoothedValue(fmt="{avg:.4f}")
        len_iterable = min(len(iterable), max_iter) if max_iter else len(iterable)
        space_fmt = ":" + str(len(str(len_iterable))) + "d"
        log_msg = [
            header,
            "[{0" + space_fmt + "}/{1}]",
            "eta: {eta}",
            "{meters}",
            "time: {time}",
            "data: {data}",
        ]
        if torch.cuda.is_available():
            log_msg.append("max mem: {memory:.0f}")
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for it, obj in enumerate(iterable):
            self.data_time.update(time.time() - end)
            yield obj
            self.iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len_iterable - 1:
                eta_seconds = self.iter_time.global_avg * (len_iterable - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    self.mem.update(torch.cuda.max_memory_allocated() / MB)
                    logger.info(
                        log_msg.format(
                            i,
                            len_iterable,
                            eta=eta_string,
                            meters=str(self),
                            time=str(self.iter_time),
                            data=str(self.data_time),
                            memory=self.mem.avg,
                        )
                    )
                else:
                    logger.info(
                        log_msg.format(
                            i,
                            len_iterable,
                            eta=eta_string,
                            meters=str(self),
                            time=str(self.iter_time),
                            data=str(self.data_time),
                        )
                    )
            i += 1
            end = time.time()
            if max_iter and it >= max_iter:
                break
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        logger.info(
            "{} Total time: {} ({:.4f} s / it)".format(
                header, total_time_str, total_time / len_iterable
            )
        )


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self, enabled=True):
        self._scaler = torch.amp.GradScaler(
            enabled=enabled, init_scale=2**8, growth_interval=100
        )

    def __call__(
        self,
        loss,
        optimizer,
        clip_grad=None,
        named_parameters_dict=None,
        create_graph=False,
        update_grad=True,
    ) -> Dict[str, torch.Tensor]:
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            self._scaler.unscale_(
                optimizer
            )  # unscale the gradients of optimizer's assigned params in-place
            norms = get_grad_norms_(named_parameters_dict)
            if clip_grad is not None:
                assert named_parameters_dict is not None
                _ = torch.nn.utils.clip_grad_norm_(
                    list(named_parameters_dict.values()), clip_grad
                )
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norms = None

        return norms

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norms_(
    named_parameters_dict, norm_type: float = 2.0
) -> Dict[str, torch.Tensor]:
    if len(named_parameters_dict) == 0:
        return {}

    norm_type = float(norm_type)

    return {
        n: torch.norm(p.grad.detach(), norm_type)
        for n, p in named_parameters_dict.items()
        if p.grad is not None
    }


def get_topk_values(
    tensor_dict: Dict[str, torch.Tensor],
    value_fn: Callable[[torch.Tensor], float],
    topk: int = 10,
) -> List[Tuple[str, float]]:
    """
    Returns the top-k values from a dictionary of tensors based on a scalar value computed from each tensor.
    """
    value_list = []

    for name, tensor in tensor_dict.items():
        # Ensure the tensor is valid
        if tensor is None:
            continue
        # Compute the scalar value using the provided function
        value = value_fn(tensor)
        value_list.append((name, value))

    # Sort the list by the computed scalar value in descending order
    value_list.sort(key=lambda x: x[1], reverse=True)

    return value_list[:topk]


def _get_model_state_dict(model, ss_only_learnable_params=False):
    state_dict = model.state_dict()
    if ss_only_learnable_params:
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                del state_dict[name]
        for name, _ in model.named_buffers():
            del state_dict[name]
    return state_dict


def save_model(
    args,
    epoch,
    model_without_ddp,
    optimizer,
    loss_scaler,
    fname=None,
    best_so_far=None,
    ss_only_learnable_params=False,
):
    if distributed.is_main_process():
        if fname is None:
            fname = str(epoch)
        checkpoint_path = os.path.join(args.output_dir, "checkpoint-%s.pth" % fname)
        model_ss = _get_model_state_dict(
            model_without_ddp, ss_only_learnable_params=ss_only_learnable_params
        )
        to_save = {
            "model": model_ss,
            "optimizer": optimizer.state_dict(),
            "scaler": loss_scaler.state_dict(),
            "args": args,
            "epoch": epoch,
        }
        if best_so_far is not None:
            to_save["best_so_far"] = best_so_far
        logger.info(f">> Saving model to {checkpoint_path} ...")
        torch.save(
            to_save, checkpoint_path + "__"
        )  # first save to checkpoint_path+'_' then move the file, this avoids bad file
        os.rename(checkpoint_path + "__", checkpoint_path)


def load_model(args, model_without_ddp, optimizer, loss_scaler):
    args.start_epoch = 0
    best_so_far = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        msg = model_without_ddp.load_state_dict(checkpoint["model"], strict=False)
        logger.info(msg)
        if "epoch" in checkpoint:
            args.start_epoch = checkpoint["epoch"] + 1
        logger.info("Resume checkpoint %s" % args.resume)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            loss_scaler.load_state_dict(checkpoint["scaler"])
        logger.info("With optim & sched! start_epoch={:d}".format(args.start_epoch))
        if "best_so_far" in checkpoint:
            best_so_far = checkpoint["best_so_far"]
            logger.info(" & best_so_far={:g}".format(best_so_far))
        else:
            logger.info("")
    return best_so_far


def load_modules(
    ckpt_path: str,
    model: torch.nn.Module,
    module_list: List[str] = ["all"],
    sd_key="model",
) -> Dict:
    ckpt = torch.load(ckpt_path, "cpu", weights_only=False)
    ckpt_sd = ckpt[sd_key]

    for mname in module_list:
        module = model
        tgt_sd = ckpt_sd

        src_mname = mname
        tgt_mname = mname
        if mname != "all":
            if ">" in mname:
                src_mname, tgt_mname = mname.split(">")

            module = getattr(model, tgt_mname)
            tgt_sd = {
                k.replace("{}.".format(src_mname), ""): v
                for k, v in ckpt_sd.items()
                if src_mname in k
            }

        logger.info(
            "=> Loading the following keys from '{}' into '{}':".format(
                src_mname, tgt_mname
            )
        )
        # remove keys whose size do not match
        src_sd = module.state_dict()
        k_to_remove = []
        for k in tgt_sd:
            if src_sd[k].size() != tgt_sd[k].size():
                logger.info(
                    "   - Size of {} does not match in checkpoint file {} and model {}".format(
                        k,
                        tgt_sd[k].size(),
                        src_sd[k].size(),
                    )
                )
                k_to_remove.append(k)
        tgt_sd = {k: v for k, v in tgt_sd.items() if k not in k_to_remove}

        for k, v in tgt_sd.items():
            logger.info("   - {} | {}".format(k, list(v.shape)))

        msg = module.load_state_dict(tgt_sd, strict=False)
        logger.info(
            "=> Module '{}' is loaded from {} into {} with the following message:".format(
                src_mname,
                ckpt_path,
                tgt_mname,
            )
        )
        logger.info(" - Missing keys   : {}".format(msg.missing_keys))
        logger.info(" - Unexpected keys: {}".format(msg.unexpected_keys))

    return ckpt


def print_program_info(args):
    logger.info("Args:")
    for k, v in sorted(dict(vars(args)).items()):
        logger.info("\t{}: {}".format(k, str(v)))

    with open(os.path.join(args.output_dir, "args.json"), "w") as fp:
        json.dump(
            dict(vars(args)),
            fp,
            indent=4,
            sort_keys=True,
        )

    logger.info("Env vars:")
    for env_var in [
        "ONEDAL_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "KMP_AFFINITY",
        "KMP_BLOCKTIME",
    ]:
        logger.info("\t{}={}".format(env_var, os.environ.get(env_var, "(unset)")))

    logger.info("Script caller: {}".format(sys.argv[0]))
    for parg in sys.argv[1:]:
        logger.info("\t{}".format(parg))


def save_model_defn(
    model,
    save_path,
    modules=[
        "image_encoder",
        "memory",
        "mim_encoder",
        "mim_decoder",
        "rpe_encoder",
        "rpe_decoder",
        "rp_predictor",
    ],
):
    fp = open(os.path.join(save_path), "w")
    fp.write("{}".format(model))
    fp.write("\n")

    # total number of parameters
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fp.write("Total number of trainable parameters : {:,}\n".format(total_trainable))

    for mname in modules:
        if not hasattr(model, mname):
            logger.info("Model does not have module: {}".format(mname))
            continue

        module = getattr(model, mname)
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in module.parameters() if not p.requires_grad)
        fp.write(
            "Number of trainable parameters in {} : {:,}\n".format(mname, trainable)
        )
        fp.write("Number of frozen parameters in {} : {:,}\n".format(mname, frozen))

    fp.flush()
    fp.close()


def set_random_seed(seed=22):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
