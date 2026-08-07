# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import warnings
from functools import partial
from itertools import chain
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.misc import to_2tuple
from .dino2.layers.drop_path import DropPath


class InputMaskGenerator(nn.Module):
    def __init__(self, mask_ratio: float | list[float], always_apply: bool = False):
        super().__init__()
        self.always_apply = always_apply

        if isinstance(mask_ratio, (int, float)):
            # Use the same ratio each time
            self.min_mask_ratio = mask_ratio
            self.max_mask_ratio = mask_ratio
        elif isinstance(mask_ratio, (tuple, list)) and len(mask_ratio) == 2:
            self.min_mask_ratio, self.max_mask_ratio = mask_ratio
        else:
            raise ValueError("mask_ratio must be a float or a tuple/list of length 2.")

    def extra_repr(self) -> str:
        return "min_mask_ratio={}, max_mask_ratio={}".format(
            self.min_mask_ratio, self.max_mask_ratio
        )

    @torch.no_grad()
    def forward(
        self, x, seed: Optional[int] = None, mask_shape: Optional[list[int]] = None
    ):
        """
        If mask_shape provided, it is expected to be [B, N], where
            B: batch_size and N: number of tokens
        """
        if mask_shape is None:
            # Infer the mask shape from input
            # N: the number of tokens
            mask_shape = list(x.shape[:-1])

        if not self.always_apply and not self.training:
            # no masking, return all False
            return torch.zeros(mask_shape, dtype=torch.bool, device=x.device)

        if seed is not None:
            g = torch.Generator(device=x.device)
            g.manual_seed(seed)
        else:
            g = None

        # Sample the actual mask_ratio
        if self.min_mask_ratio == self.max_mask_ratio:
            ratio = self.min_mask_ratio
        else:
            # Sample a single ratio for the entire batch
            ratio = (
                torch.rand(1, generator=g).item()
                * (self.max_mask_ratio - self.min_mask_ratio)
                + self.min_mask_ratio
            )

        N = mask_shape[-1]
        num_mask = int(ratio * N)

        # Generate mask
        noise = torch.empty(mask_shape, dtype=x.dtype, device=x.device).normal_(
            0, 1, generator=g
        )
        argsort = torch.argsort(noise, dim=-1)
        mask = argsort < num_mask

        return mask


def get_act_layer(act_layer_name):
    if act_layer_name == "GELU":
        return nn.GELU
    elif act_layer_name == "SwiGLU":
        return SwiGLU
    else:
        raise NotImplementedError("Unknown activation layer name " + act_layer_name)


def get_norm_layer(norm_layer_name):
    if norm_layer_name == "LN_1e-6":
        try:
            from apex.normalization.fused_layer_norm import FusedLayerNorm

            return partial(FusedLayerNorm, eps=1e-6)
        except ImportError:
            warnings.warn(
                "Apex FusedLayerNorm not found, using the pytorch LayerNorm; you can increase speed by installing apex with their FusedLayerNorm"
            )
            return partial(nn.LayerNorm, eps=1e-6)
    elif norm_layer_name == "none":
        return nn.Identity
    else:
        raise NotImplementedError("Unknown normalization layer name " + norm_layer_name)


class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        bias=True,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)
        if isinstance(act_layer, str):
            act_layer = get_act_layer(act_layer)

        if (
            act_layer is SwiGLU
        ):  # to keep parameters similar to standard activation, we go to 2/3 (*2), see EVA-02
            hidden_features_in = (int(hidden_features * 2 / 3) + 7) // 8 * 8
            hidden_features_out = hidden_features_in // 2
        else:
            hidden_features_out = hidden_features
            hidden_features_in = hidden_features

        self.fc1 = nn.Linear(in_features, hidden_features_in, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.fc2 = nn.Linear(hidden_features_out, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class Attention(nn.Module):
    """compared to timm.models.vision_transformer Attention class, just add pos embedding that acts within the attention"""

    def __init__(
        self, dim, rope=None, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # self.scale = head_dim ** -0.5

        self.rope = rope

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, xpos):
        B, N, C = x.shape

        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .transpose(1, 3)
        )

        q, k, v = qkv.unbind(2)
        # in case we use torchscript, we should change it to:
        # q, k, v = [qkv[:,:,i] for i in range(3)]

        if self.rope is not None:
            q, _ = self.rope.apply_after_qkv(q, xpos)
            k, _ = self.rope.apply_after_qkv(k, xpos)

        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop, is_causal=False
        )
        x = (
            x.reshape(B, self.num_heads, N, C // self.num_heads)
            .transpose(1, 2)
            .reshape(B, N, C)
        )

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    def __init__(
        self, dim, rope=None, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        self.num_heads = num_heads

        self.projq = nn.Linear(dim, dim, bias=qkv_bias)
        self.projk = nn.Linear(dim, dim, bias=qkv_bias)
        self.projv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope = rope

    def forward(self, query, key, value, qpos=None, kpos=None):
        B, Nq, C = query.shape
        Nk = key.shape[1]
        Nv = value.shape[1]

        q = (
            self.projq(query)
            .reshape(B, Nq, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.projk(key)
            .reshape(B, Nk, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.projv(value)
            .reshape(B, Nv, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )

        if self.rope is not None:
            assert qpos is not None and kpos is not None
            q, _ = self.rope.apply_after_qkv(q, qpos)
            k, _ = self.rope.apply_after_qkv(k, kpos)

        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop, is_causal=False
        )
        x = (
            x.reshape(B, self.num_heads, Nq, C // self.num_heads)
            .transpose(1, 2)
            .reshape(B, Nq, C)
        )

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SaMlp(nn.Module):
    """compared to timm.models.vision_transformer Block class, just add pos embedding that acts within the attention"""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        rope=None,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer="GELU",
        norm_layer="LN_1e-6",
    ):
        super().__init__()
        act_layer = get_act_layer(act_layer)
        norm_layer = get_norm_layer(norm_layer)
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            rope=rope,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, xpos=None):
        x = x + self.drop_path(self.attn(self.norm1(x), xpos))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ParallelMLPs(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        num_mlps: int,
        norm: Callable = nn.LayerNorm,
        act: Callable = nn.GELU,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_mlps = num_mlps
        self.mlps = nn.ModuleList(
            [
                self._make_mlp(in_dim, hidden_dims, out_dim, norm=norm, act=act)
                for _ in range(num_mlps)
            ]
        )

    def _make_mlp(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        norm: Callable,
        act: Callable,
    ) -> nn.Module:
        layers = nn.Sequential(
            *chain.from_iterable(
                (nn.Linear(i, o), norm(o), act())
                for i, o in zip([in_dim] + hidden_dims, hidden_dims)
            )
        )
        layers.append(nn.Linear(hidden_dims[-1], out_dim))
        return layers

    def forward(self, x):
        outputs = torch.cat([mlp(x) for mlp in self.mlps], dim=-1)
        return outputs
