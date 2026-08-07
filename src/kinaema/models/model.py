# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import logging
from typing import Callable, Optional

import torch
import torch.nn as nn
from roma import special_procrustes

from .blocks import (CrossAttention, InputMaskGenerator, Mlp, ParallelMLPs,
                     SaMlp, get_norm_layer)
from .dino2.vision_transformer import vit_base as dino2_vit_base
from .dino2.vision_transformer import vit_small as dino2_vit_small
from .downloader import MODEL_URL_DICT, get_model_checkpoint_path
from .pos_embed import get_pos_embed


logger = logging.getLogger(__name__)


class DINO2Encoder(nn.Module):
    """DINOv2 image encoder with an optional linear projection of the patch tokens."""

    def __init__(
        self,
        arch="vit_small",
        patch_size=14,
        output_dim=0,
        pretrained=None,
        attn_drop: float = 0.0,
        frozen=False,
    ):
        assert arch in [
            "vit_small",
            "vit_base",
        ], "Architecture {} is not implemented for {}".format(arch, __class__.__name__)
        assert output_dim >= 0, "output_dim should be >= 0, provided {}".format(
            output_dim
        )
        super().__init__()
        self.arch = arch
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.attn_drop = attn_drop

        assert not pretrained or (
            pretrained in MODEL_URL_DICT and arch in MODEL_URL_DICT[pretrained]
        ), "Pretrained model checkpoint for '{} - {}' is not available".format(
            pretrained, arch
        )
        self.pretrained = pretrained
        self.frozen = frozen

    def setup(self, img_size):
        func = dino2_vit_small if self.arch == "vit_small" else dino2_vit_base
        _img_size = 518 if self.pretrained == "dino2" else img_size
        self.encoder = func(
            img_size=_img_size, patch_size=self.patch_size, attn_drop=self.attn_drop
        )
        self.img_size = img_size

        if self.output_dim == 0:
            self.proj = nn.Identity()
            self.output_dim = self.encoder.embed_dim
        else:
            self.proj = nn.Linear(self.encoder.embed_dim, self.output_dim)

        self.dim = self.encoder.embed_dim
        self.ncls = 1
        self.grid_size = (
            self.img_size[0] // self.patch_size,
            self.img_size[1] // self.patch_size,
        )

        self.apply(init_weights)

        if self.pretrained:
            self._load_pretrained_encoder()
        self.encoder.requires_grad_(not self.frozen)

    def _load_pretrained_encoder(self):
        ckpt_path = get_model_checkpoint_path(self.pretrained, self.arch)
        ckpt = torch.load(ckpt_path, "cpu")

        ckpt_sd = ckpt
        for model_key in ["model", "state_dict"]:
            if model_key in ckpt:
                ckpt_sd = ckpt_sd[model_key]

        if self.pretrained == "dino2":
            ckpt_sd = {k.replace("blocks.", "blocks.0."): v for k, v in ckpt_sd.items()}

        enc_sd = self.encoder.state_dict()
        ckpt_sd = {
            k.replace("module.", "").replace("encoder.", ""): v
            for k, v in ckpt_sd.items()
        }
        ckpt_sd = {
            k: v
            for k, v in ckpt_sd.items()
            if k in enc_sd and v.size() == enc_sd[k].size()
        }

        msg = self.encoder.load_state_dict(ckpt_sd, strict=False)
        logger.info(
            "{} loaded {} - {} weights with the following message:".format(
                self.__class__.__name__, self.pretrained, self.arch
            )
        )
        logger.info(" - missing keys: {}".format(msg.missing_keys))
        logger.info(" - unexpected keys: {}".format(msg.unexpected_keys))

    def forward(self, x):
        x = self.encoder(x)
        x = x["x_norm_patchtokens"]
        x = self.proj(x)
        return x, None, None


class MaskedDINO2Encoder(DINO2Encoder):
    """DINO2Encoder that randomly masks input patch tokens (for masked image modeling)."""

    def __init__(self, mask_ratio: float | list[float] = 0.9, **kwargs):
        super().__init__(**kwargs)
        self.mask_ratio = mask_ratio

    def extra_repr(self):
        return "mask_ratio={}".format(self.mask_ratio)

    def setup(self, img_size):
        super().setup(img_size)
        self.mask_generator = InputMaskGenerator(self.mask_ratio)

    def forward(self, x, masking_seed=None):
        num_patch_tokens = (x.shape[2] * x.shape[3]) // (self.encoder.patch_size**2)
        mask = self.mask_generator(
            x, seed=masking_seed, mask_shape=[x.size(0), num_patch_tokens]
        )
        x = self.encoder(x, masks=mask)
        x = x["x_norm_patchtokens"]
        x = self.proj(x)
        return x, None, mask


class XattnSepDecoders(nn.Module):
    """Cross-attends query tokens to the memory tokens, then applies two separate
    decoders: one for relative pose estimation (RPE) and one for reconstruction."""

    def __init__(
        self,
        pos_embed="learned",
        depth=8,
        dim=384,
        heads=6,
        mlp_ratio=4.0,
        act_layer="GELU",
        norm_layer="LN_1e-6",
        qkv_bias=True,
    ):
        super().__init__()
        assert pos_embed != "rope", "ROPE not implemented for {}".format(
            self.__class__.__name__
        )
        self.pos_embed = pos_embed
        self.depth = depth
        self.dim = dim
        self.heads = heads
        self.mlp_ratio = mlp_ratio
        self.act_layer = act_layer
        self.norm_layer = norm_layer
        self.qkv_bias = qkv_bias

    def make_pos_embeds(self, name, grid_size):
        ncls = 0  # we expect no CLS token
        pos_embed, rope, learned = get_pos_embed(
            self.pos_embed, self.dim, self.heads, grid_size, ncls
        )
        if pos_embed is not None:
            if learned:
                self.register_parameter(name, nn.Parameter(pos_embed))
            else:
                self.register_buffer(name, torch.from_numpy(pos_embed).float())
        else:
            setattr(self, name, None)

    def setup(
        self,
        input_dim: int,
        query_grid_size: tuple[int, int],
        memory_grid_size: tuple[int, int],
    ):
        self.rpe_cls_token = nn.Parameter(torch.empty(self.dim))
        torch.nn.init.normal_(self.rpe_cls_token, std=0.02)

        self.embed = nn.Linear(input_dim, self.dim, bias=True)

        self.make_pos_embeds("q_pos_embed", query_grid_size)
        self.make_pos_embeds("memory_pos_embed", memory_grid_size)

        self.xattn_norm = get_norm_layer(self.norm_layer)(self.dim)
        self.xattn = CrossAttention(
            self.dim, num_heads=self.heads, qkv_bias=self.qkv_bias
        )
        self.xattn_mlp_norm = get_norm_layer(self.norm_layer)(self.dim)
        self.xattn_mlp = Mlp(
            in_features=self.dim,
            hidden_features=int(self.dim * self.mlp_ratio),
            act_layer=self.act_layer,
        )

        for dec_type in ["rpe", "recon"]:
            self.register_module(
                "{}_blocks".format(dec_type),
                nn.ModuleList(
                    (
                        SaMlp(
                            dim=self.dim,
                            num_heads=self.heads,
                            mlp_ratio=self.mlp_ratio,
                            act_layer=self.act_layer,
                            norm_layer=self.norm_layer,
                            qkv_bias=self.qkv_bias,
                        )
                        for _ in range(self.depth)
                    )
                ),
            )
            self.register_module(
                "{}_norm".format(dec_type), get_norm_layer(self.norm_layer)(self.dim)
            )

        self.apply(init_weights)

    def query_memory(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        assert query.ndim == 5, "query should have shape (2, B, T, N, D)"
        assert memory.ndim == 3, "memory should have shape (B, O, D)"

        query = query + self.q_pos_embed
        memory = memory + self.memory_pos_embed

        _, B, T, N, D = query.size()
        O = memory.size(1)

        query = self.xattn_norm(query).reshape([2 * B * T, N, D])
        memory = (
            self.xattn_norm(memory)
            .view(1, B, 1, O, D)
            .expand(2, B, T, O, D)
            .reshape([2 * B * T, O, D])
        )
        x = self.xattn_mlp(self.xattn_mlp_norm(self.xattn(query, memory, memory)))
        assert x.ndim == 3, "return value should have shape (2 * B * T, N, D)"

        return x

    def forward(
        self, query: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (2, B, T, M, D) Embeddings of the unmasked query tokens
            memory: (B, O, D) Embeddings of memory tokens
        """
        query = self.embed(query)
        memory = self.embed(memory)
        _, B, T, M, D = query.size()

        x = self.query_memory(query, memory)

        x_rpe = torch.cat([self.rpe_cls_token.expand(2 * B * T, 1, D), x], dim=1)
        for _blk in self.rpe_blocks:
            x_rpe = _blk(x_rpe)
        x_rpe = self.rpe_norm(x_rpe)
        x_rpe = x_rpe[:, 0, :]

        x_recon = x
        for _blk in self.recon_blocks:
            x_recon = _blk(x_recon)
        x_recon = self.recon_norm(x_recon)

        return x_rpe, x_recon


class RelposePredictor(nn.Module):
    """Predicts a relative translation and rotation from a decoder CLS embedding;
    rotation predictions are projected onto SO(3) via special Procrustes."""

    def __init__(
        self,
        mlp_sizes=[1024],
        postprocessing="special_procrustes_reg0.001",
    ):
        super().__init__()
        self.mlp_sizes = mlp_sizes
        self.postprocessing_fun = self.get_postprocessing_fun(postprocessing)
        assert len(mlp_sizes) > 0

    def get_postprocessing_fun(self, postprocessing):
        if postprocessing.startswith("special_procrustes_reg"):
            reg = float(postprocessing[len("special_procrustes_reg") :])
            postprocessing_fun = lambda x: special_procrustes(x, regularization=reg)
        else:
            raise NotImplementedError
        return postprocessing_fun

    def setup(self, dim):
        in_dim = dim
        layers = []
        for s in self.mlp_sizes:
            layers.append(torch.nn.Linear(in_dim, s))
            layers.append(torch.nn.ReLU())
            in_dim = s
        self.mlp = torch.nn.Sequential(*layers)
        self.linear_reltrans = torch.nn.Linear(in_dim, 3)
        self.linear_relrot = torch.nn.Linear(in_dim, 9)
        return self

    def forward(self, x):
        B = x.size(0)
        x = self.mlp(x)
        relative_translation = self.linear_reltrans(x)
        relative_rotation = self.linear_relrot(x).view(B, 3, 3)
        with torch.autocast("cuda", enabled=False):
            relative_rotation = self.postprocessing_fun(
                relative_rotation.to(dtype=torch.float32)
            )
        return relative_translation, relative_rotation


class TokenCLGruMemory(nn.Module):
    """Recurrent latent memory: a set of latent tokens that, at every time step,
    are mixed with the current observation by a transformer and updated by a GRU."""

    def __init__(
        self,
        gru_hid_dim: int = 384,
        num_tokens: int = 100,
        gru_num_layers: int = 2,
        num_out_tokens: int = 100,
        out_emb_dim: int = 384,
        proj_type: str = "id",
        limit_backprop: int = -1,
        ##########
        # MLP layers for projecting observations to GRU input
        inp_mlp_sizes: Optional[list[int]] = None,
        inp_mlp_norm: Callable = nn.LayerNorm,
        inp_mlp_activ: Callable = nn.GELU,
        inp_tr_layers: int = 2,
        inp_tr_heads: int = 4,
        inp_tr_mlp_ratio: float = 4.0,
        ##########
        # delta pose encoder
        dpose_inp_size: int = 7,
        dpose_emb_size: int = 64,
        dpose_mlp_sizes: Optional[list[int]] = None,
        dpose_mlp_norm: Callable = nn.LayerNorm,
        dpose_activ: Callable = nn.GELU,
        # MLP layers for projecting hidden to output, optional
        mlp_sizes: Optional[list[int]] = [384],
        mlp_norm: Callable = nn.LayerNorm,
        mlp_activ: Callable = nn.GELU,
    ):
        super().__init__()
        self.gru_hid_dim = gru_hid_dim
        self.output_dim = out_emb_dim
        self.num_tokens = num_tokens
        self.num_out_tokens = num_out_tokens
        self.proj_type = proj_type
        self.inp_tr_layers = inp_tr_layers
        self.inp_tr_heads = inp_tr_heads
        self.inp_tr_mlp_ratio = inp_tr_mlp_ratio
        self.gru_num_layers = gru_num_layers
        self.inp_mlp_sizes = inp_mlp_sizes
        self.inp_mlp_norm = inp_mlp_norm
        self.inp_mlp_activ = inp_mlp_activ
        self.dpose_inp_size = dpose_inp_size
        self.dpose_emb_size = dpose_emb_size
        self.dpose_mlp_sizes = dpose_mlp_sizes
        self.dpose_mlp_norm = dpose_mlp_norm
        self.dpose_activ = dpose_activ
        self.mlp_sizes = mlp_sizes
        self.mlp_activ = mlp_activ
        self.mlp_norm = mlp_norm
        self.limit_backprop = limit_backprop

    def setup(self, input_dim):
        self.input_dim = input_dim

        self.dpose_mlp = make_mlp_chain(
            in_dim=self.dpose_inp_size,
            hidden_dims=self.dpose_mlp_sizes,
            out_dim=self.dpose_emb_size,
            norm=self.dpose_mlp_norm,
            activ=self.dpose_activ,
        )

        self.full_feat_dim = self.input_dim + self.dpose_emb_size
        self.token_lemb = nn.Parameter(
            torch.randn(1, self.num_tokens, self.gru_hid_dim)
        )
        self.input_proj = make_mlp_chain(
            in_dim=self.full_feat_dim + self.gru_hid_dim,
            hidden_dims=self.inp_mlp_sizes,
            out_dim=self.gru_hid_dim,
            norm=self.inp_mlp_norm,
            activ=self.inp_mlp_activ,
        )

        if self.gru_num_layers <= 0:
            self.gru_cell = [lambda x, _x: x]
        else:
            self.gru_cell = nn.ModuleList(
                [
                    nn.GRUCell(
                        input_size=self.gru_hid_dim,
                        hidden_size=self.gru_hid_dim,
                    )
                    for _ in range(self.gru_num_layers)
                ]
            )

        self.tr_att = nn.ModuleList(
            [
                SaMlp(
                    dim=self.gru_hid_dim,
                    num_heads=self.inp_tr_heads,
                    mlp_ratio=self.inp_tr_mlp_ratio,
                )
                for _ in range(self.inp_tr_layers)
            ]
        )

        # Output projections: from the latent memory to the decoder tokens
        if self.proj_type == "id":
            self.output_proj = lambda x: x
            if (
                self.gru_hid_dim * self.num_tokens
                != self.num_out_tokens * self.output_dim
            ):
                raise ValueError(
                    "The identity output projection requires matching sizes, but got "
                    "gru_hid_dim * num_tokens = {} and num_out_tokens * out_emb_dim = {}".format(
                        self.gru_hid_dim * self.num_tokens,
                        self.num_out_tokens * self.output_dim,
                    )
                )
        elif self.proj_type == "mlp":
            assert self.num_out_tokens % self.num_tokens == 0, (
                "For MLP proj, num out tokens must be a multiple of num memory tokens!"
            )
            assert self.mlp_sizes is not None, "MLP chosen, but nr. layers is None"
            self.num_out_tokens_per_mem_token = self.num_out_tokens // self.num_tokens
            self.output_proj = ParallelMLPs(
                in_dim=self.gru_hid_dim,
                hidden_dims=self.mlp_sizes,
                out_dim=self.output_dim,
                num_mlps=self.num_out_tokens_per_mem_token,
                norm=self.mlp_norm,
                act=self.mlp_activ,
            )
        else:
            raise ValueError(f"Unknown proj type: {self.proj_type}")

        self.apply(init_weights)

    def forward(self, xf, delta_pose):
        B = xf.size(0)
        T = xf.size(1)
        NTOK = self.num_tokens
        BTOK = B * self.num_tokens
        HID = self.gru_hid_dim

        detach_t = T - self.limit_backprop if self.limit_backprop > 0 else -1

        xf = torch.cat((xf, self.dpose_mlp(delta_pose)), dim=2)

        h = [
            xf.new_zeros(BTOK, self.gru_hid_dim)
            for _ in range(max(1, self.gru_num_layers))
        ]

        for t in range(T):
            h_inp = h[-1] + self.token_lemb.expand(B, -1, -1).reshape(BTOK, HID)

            xft = xf[:, t, :].unsqueeze(1)
            xft = xft.expand(-1, NTOK, -1)
            xft = xft.reshape(BTOK, self.full_feat_dim)
            xft = torch.cat((h_inp, xft), dim=1)
            xft = self.input_proj(xft)
            xft = xft.view(B, NTOK, HID)

            for i in range(self.inp_tr_layers):
                xft = self.tr_att[i](xft)
            xft = xft.view(BTOK, HID)

            h[0] = self.gru_cell[0](xft, h[0])
            for i in range(1, self.gru_num_layers):
                h[i] = self.gru_cell[i](h[i - 1], h[i])

            if t == detach_t:
                h[0] = h[0].detach()
                for i in range(1, self.gru_num_layers):
                    h[i] = h[i].detach()

        return self.output_proj(h[-1]).view(B, self.num_out_tokens, self.output_dim)


class Kinaema(nn.Module):
    """The full Kinaema model: observations are encoded by `image_encoder` and
    integrated into the recurrent latent `memory`; query images are encoded by
    `mim_encoder` and decoded against the memory by `mim_decoder`, which feeds
    the masked-image-modeling and relative-pose prediction heads."""

    def __init__(
        self,
        img_size: tuple[int, int],
        image_encoder,
        memory,
        mim_encoder,
        mim_decoder,
    ):
        super().__init__()

        self.image_encoder = image_encoder
        self.image_encoder.setup(img_size)

        self.memory = memory
        _num_patch_tokens = (
            img_size[0] * img_size[1] // self.image_encoder.patch_size**2
        )
        self.memory.setup(self.image_encoder.output_dim * _num_patch_tokens)

        self.mim_encoder = mim_encoder
        self.mim_encoder.setup(img_size)

        self.mim_decoder = mim_decoder
        self.mim_decoder.setup(
            self.mim_encoder.output_dim,
            self.mim_encoder.grid_size,
            (1, self.memory.num_out_tokens),
        )

        output_dim = 3 * self.mim_encoder.patch_size**2
        self.mim_prediction_head = nn.Linear(self.mim_decoder.dim, output_dim)

        self.rp_predictor = RelposePredictor().setup(self.mim_decoder.dim)

    def get_target(self, all_images):
        assert all_images.ndim == 4
        return patchify(all_images, self.mim_encoder.patch_size)

    def forward(
        self,
        images,
        alt_images,
        delta_pose=None,
        masking_seed=None,
    ):
        """
        Returns:
            mim_preds: {T: (2 * B, T, N, 3 * patch_size ** 2)} Dictionary of masked image modeling predictions
            mim_mask: (2 * B, T, N) Boolean tensor denoting masked patches
            mim_target: (2 * B, T, N, 3 * patch_size ** 2)
            rp_preds: {T: ((2 * B * T, 3), (2 * B * T, 3, 3))}, Dictionary of relative pose predictions
        """
        B, T, C, H, W = images.size()
        obs_emb = self.image_encoder(images.view(B * T, C, H, W))[0].view(B, T, -1)

        memory = self.memory(
            obs_emb,
            delta_pose=delta_pose,
        )

        all_images = torch.cat((images, alt_images), dim=0).view(2 * B * T, C, H, W)
        mim_emb, mim_pos, mim_mask = self.mim_encoder(
            all_images, masking_seed=masking_seed
        )

        N = mim_mask.size(-1)  # number of tokens in the unmasked image
        M = mim_emb.size(-2)  # number of unmasked tokens in the masked image
        mim_emb = mim_emb.view(2, B, T, M, -1)
        mim_mask = mim_mask.view(2, B, T, N)

        dec_cls_emb, dec_patch_emb = self.mim_decoder(mim_emb, memory)

        mim_preds = {T: self.mim_prediction_head(dec_patch_emb).view(2 * B, T, N, -1)}
        mim_mask = mim_mask.view(2 * B, T, N)
        mim_target = self.get_target(all_images).view(2 * B, T, N, -1)

        rp_preds = {T: self.rp_predictor(dec_cls_emb)}

        return mim_preds, mim_mask, mim_target, rp_preds


class MaskedMSE(torch.nn.Module):
    """
    class for the criterion of masked image modeling
    """

    def __init__(self, norm_pix_loss=False, masked=True, loss="L2"):
        super().__init__()
        self.norm_pix_loss = norm_pix_loss
        self.masked = masked
        self.loss_type = loss

        if loss == "L2":
            self.loss_fun = lambda x, y: (x - y) ** 2
        elif loss == "L1":
            self.loss_fun = lambda x, y: torch.abs(x - y)
        elif loss.startswith("SmoothL1_beta"):
            beta = float(loss[len("SmoothL1_beta") :])
            self.loss_fun = lambda x, y: torch.nn.functional.smooth_l1_loss(
                x, y, reduction="none", beta=beta
            )
        else:
            raise NotImplementedError("Unknown loss type " + loss)

    def extra_repr(self):
        return "norm_pix_loss={}, masked={}, loss={}".format(
            self.norm_pix_loss, self.masked, self.loss_type
        )

    def forward(self, pred, mask, target, chunk_nonalt_alt=True):
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5

        loss = self.loss_fun(pred, target)
        if loss.ndim == 4:
            loss = loss.mean(dim=-1)

        _dim = 1 if loss.ndim == 2 else 2
        if self.masked:
            loss = (loss * mask).sum(dim=_dim) / mask.sum(dim=_dim)
        else:
            loss = loss.mean(dim=_dim)

        if chunk_nonalt_alt:
            loss, alt_loss = loss.chunk(2, dim=0)
            return loss.mean(dim=0), alt_loss.mean(dim=0)
        else:
            return loss.mean(dim=0)


def patchify(imgs, patch_size):
    if isinstance(patch_size, int):
        p = q = patch_size
    else:
        p, q = patch_size

    h = imgs.shape[2] // p
    w = imgs.shape[3] // q

    x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, q))
    x = torch.einsum("nchpwq->nhwpqc", x)
    x = x.reshape(shape=(imgs.shape[0], h * w, p * q * 3))

    return x


def init_weights(m):
    # Weight initialization following MAE
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        torch.nn.init.xavier_uniform_(m.weight)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)) and m.elementwise_affine:
        nn.init.constant_(m.weight, 1.0)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.constant_(m.bias, 0)


def make_mlp_chain(
    in_dim: int,
    hidden_dims: Optional[list[int]] = None,
    out_dim: int = 0,
    norm: Callable = nn.LayerNorm,
    activ: Callable = nn.GELU,
) -> nn.Sequential:
    if hidden_dims is None:
        hidden_dims = []

    layers = []
    for s in hidden_dims:
        layers.append(nn.Linear(in_dim, s))
        layers.append(norm(s))
        layers.append(activ())
        in_dim = s

    if out_dim > 0:
        layers.append(nn.Linear(in_dim, out_dim))

    return nn.Sequential(*layers)


def build_model_from_args(args):
    model = Kinaema(
        args.img_size,
        eval(args.image_encoder),
        eval(args.memory_decoder),
        eval(args.mim_encoder),
        eval(args.mim_decoder),
    )
    return model


def load_model(args, state_dict):
    _print_args(args)

    model = build_model_from_args(args)
    model.load_state_dict(state_dict, strict=True)
    model = model.eval()

    criterion = eval(args.mim_criterion)

    return model, criterion


def _print_args(args):
    logger.info(
        "Arguments of the pretrained model:\n"
        + "\n".join(f" - {arg_k}: {arg_v}" for arg_k, arg_v in vars(args).items())
    )
