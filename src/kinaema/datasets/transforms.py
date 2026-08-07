# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import warnings

import torch
import torch.nn.functional
from torchvision.transforms import (RandomResizedCrop, Resize, CenterCrop,
                                    Compose)


in1k_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
in1k_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def multiframes_to_tensor(t, norm_mean=in1k_mean, norm_std=in1k_std):
    """
    convert a numpy array of uint8 with multiple image (NxHxWx3) into a float tensor of Nx3xHxW with mean/std from imagenet applied
    """
    t = torch.from_numpy(t).float() / 255.0
    t = t.permute(0, 3, 1, 2)
    t = (t - norm_mean) / norm_std
    return t


def frame_to_tensor(t):
    """
    convert a numpy array of uint8 with multiple image (NxHxWx3) into a float tensor of Nx3xHxW with mean/std from imagenet applied
    """
    t = torch.from_numpy(t).float() / 255.0
    t = t.permute(2, 0, 1)
    t = (t - in1k_mean[0]) / in1k_std[0]
    return t


def tensor_multiframes_resize_center_crop(t, resize_factor, patch_size=16):
    assert t.ndim == 4
    t = torch.nn.functional.interpolate(
        t, scale_factor=resize_factor, mode="bicubic", antialias=True
    )
    _, _, h, w = t.size()
    if h % patch_size != 16:
        hh = h - h % patch_size
        sh = (h - hh) // 2
        t = t[:, :, sh : sh + hh, :]
    if w % patch_size != 16:
        ww = w - w % patch_size
        sw = (w - ww) // 2
        t = t[:, :, :, sw : sw + ww]
    return t


def undo_in1k_meanstd(t):
    """
    undo the in1k mean/std given a tensor image (either one image 3xHxW, batched images Bx3xHxW, or batched multi-images BxTx3xHxW
    """
    if t.ndim == 3:
        assert t.size(0) == 3
        return t * in1k_std[0].to(t.device) + in1k_mean[0].to(t.device)
    elif t.ndim == 4:
        assert t.size(1) == 3
        return t * in1k_std.to(t.device) + in1k_mean.to(t.device)
    elif t.ndim == 5:
        assert t.size(2) == 3
        return t * in1k_std[None, ...].to(t.device) + in1k_mean[None, ...].to(t.device)


class LastNToTensor(object):

    def __init__(
        self,
        resize_factor=None,
        rrc_size=None,
        resize_size=None,
        norm_mean=in1k_mean,
        norm_std=in1k_std,
    ):
        self.resize_factor = resize_factor

        assert norm_mean.numel() == 3 and norm_std.numel() == 3
        if norm_mean.ndim != 4:
            norm_mean = norm_mean.view(1, 3, 1, 1)
            norm_std = norm_std.view(1, 3, 1, 1)
        self.norm_mean = norm_mean
        self.norm_std = norm_std

        self.rrc_op = None
        if rrc_size is not None:
            self.rrc_op = RandomResizedCrop(rrc_size)

        self.resize_op = None
        if resize_size is not None:
            self.resize_op = Resize(resize_size)

    def __call__(self, data):
        for k in data:
            if k in ["rgb", "rgb2", "alt_rgb", "alt_rgb2", "rgb_hsim_def"]:
                data[k] = multiframes_to_tensor(
                    data[k], norm_mean=self.norm_mean, norm_std=self.norm_std
                )
                if self.resize_factor is not None:
                    data[k] = tensor_multiframes_resize_center_crop(
                        data[k], self.resize_factor
                    )
                elif self.rrc_op is not None:
                    data[k] = self.rrc_op(data[k])
                elif self.resize_op is not None:
                    data[k] = self.resize_op(data[k])
            elif k == "imggoal":
                data[k] = multiframes_to_tensor(
                    data[k], norm_mean=self.norm_mean, norm_std=self.norm_std
                )
            elif k == "ptgoal":
                assert data[k].ndim == 2 and data[k].shape[1] == 2
                data[k] = torch.from_numpy(data[k])
                data[k] = torch.cat(
                    (
                        data[k][:, 0:1],
                        torch.cos(data[k][:, 1:2]),
                        torch.sin(data[k][:, 1:2]),
                    ),
                    dim=1,
                )
            elif k == "odometry":
                assert data[k].ndim == 2 and data[k].shape[1] == 3
                data[k] = torch.from_numpy(data[k])
                data[k] = torch.cat(
                    (
                        data[k][:, 0:2],
                        torch.cos(data[k][:, 2:3]),
                        torch.sin(data[k][:, 2:3]),
                    ),
                    dim=1,
                )
            elif isinstance(data[k], list):
                warnings.warn(f"weird: there is a list in the dataset item ({k})")
                data[k] = torch.tensor(data[k])
            else:
                data[k] = torch.from_numpy(data[k])
        return data
