# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from fractions import Fraction
from functools import cached_property
from itertools import islice
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import attrs
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Generator, Tensor
from torch.utils.data import Dataset, Sampler


os.environ.update(HABITAT_SIM_LOG="Quiet", MAGNUM_LOG="quiet")

import habitat_sim as hsim
import magnum as mn


if TYPE_CHECKING:
    TransformType = Callable[[Mapping[str, NDArray]], Mapping[str, Tensor]]

logger = logging.getLogger(__name__)


def _default_transform(x: Mapping[str, NDArray]) -> dict[str, Tensor]:
    return {ft_id: torch.from_numpy(np.atleast_1d(ary)) for ft_id, ary in x.items()}


class OfflineNavDataset(Dataset):
    def __init__(
        self,
        path: PathLike | str,
        scn_dir: PathLike | str,
        num_preload_scenes: int = 1,
        render_size: int | tuple[int, int] = (112, 112),
        gpu_id: int = 0,
        transform: TransformType = _default_transform,
    ) -> None:
        path = Path(path)
        if path.is_file():
            path = path.parent
        cont_paths = sorted(path.glob("*/*/data.npz"))
        self._scn_names = [p.relative_to(path).parts[0] for p in cont_paths]
        logger.debug(f"Found {len(cont_paths):_} numpy archive files")
        self._data = [_load_data(npz_path) for npz_path in cont_paths]
        logger.debug(f"Loaded {len(self._data):_} data files")
        self._splits = np.r_[0, np.cumsum([d["position"].shape[0] for d in self._data])]
        scn_dir = Path(scn_dir)
        self._scn_paths = {
            scn_name: next(
                scn_dir.glob(f"?????-{scn_name}/{scn_name}.basis.glb"),  # hm3d
                scn_dir / f"{scn_name}.glb",  # others
            )
            for scn_name in set(self._scn_names)
        }
        missing = {n for n, p in self._scn_paths.items() if not p.exists()}
        if missing:
            raise FileNotFoundError(str(missing))
        self._num_preload = num_preload_scenes
        self._rndr_size = _to_2tuple(render_size)
        self._gpu_id = gpu_id
        self.transform = transform
        if not self._data:
            raise FileNotFoundError(
                f"No data found under '{path}'. Check that the path points to a "
                "split directory of the extracted kinaema data (see DATA_ROOT_DIR "
                "in the README)."
            )
        feats = (set(dat.keys()) for dat in self._data)
        self._feats = next(feats).intersection(*feats) | {"rgb", "alt_rgb"}
        logger.info(
            "Initialized dataset:\n"
            + f"  #scn={len(self._scn_paths)} #isl={len(self._data)} #frm={len(self)}\n"
            + f"  available features={self.features}"
        )

    @cached_property
    def sim(self):
        # NOTE: use a cached property to only init sim in DataLoader workers
        scn_iter = islice(self._scn_paths.values(), self._num_preload)
        sim = SimulatorWorker(
            next(scn_iter), self._rndr_size, self._gpu_id, self._num_preload
        )
        for scn_path in scn_iter:
            sim.switch_scene(scn_path)
        return sim

    @property
    def features(self) -> set[str]:
        return self._feats

    def splits(self) -> Iterator[tuple[int, int]]:
        yield from zip(self._splits, self._splits[1:])

    def groupby_splits(self) -> Iterator[Iterator[dict[str, Tensor]]]:
        yield from (
            (self.__getitem__(i) for i in range(start, stop))
            for start, stop in self.splits()
        )

    def __len__(self) -> int:
        return int(self._splits[-1])

    def __getitem__(self, indices: int | Sequence[int] | slice) -> dict[str, Tensor]:
        if isinstance(indices, slice):
            indices = np.arange(
                indices.start or 0,
                indices.stop or len(self) - 1,
                indices.step or 1,
            )
        else:
            indices = np.asarray(indices)
        L = len(self)
        invalid = (indices < -L) | (indices >= L)
        if invalid.any():
            i = indices[invalid]
            raise IndexError(f"data indices {i} out of range [{-L:_}, {L - 1:_}]")

        splits_i = np.searchsorted(self._splits, indices, "right") - 1
        indices -= self._splits[splits_i]
        if indices.ndim == 0:
            items = self._get_single_item(splits_i, indices)
        else:
            items = [self._get_single_item(s, i) for s, i in zip(splits_i, indices)]
            items = {ft_id: np.stack([it[ft_id] for it in items]) for ft_id in items[0]}
        return self.transform(items)

    def _get_single_item(self, s: np.integer, i: np.integer) -> dict[str, NDArray]:
        item = {ft_id: ary[i] for ft_id, ary in self._data[s].items()}
        scn_name = self._scn_names[s]
        self.sim.switch_scene(self._scn_paths[scn_name].as_posix())
        item.update(
            self.sim.render(
                item["position"],
                item["orientation"],
                item["alt_rgb_position"],
                item["alt_rgb_orientation"],
                item.get("alt_rgb_fov"),
                item.get("alt_rgb_aspect"),
            )
        )
        return item


class LastNSampler(Sampler[slice]):
    def __init__(
        self,
        data_source: Sized,
        last_n: int = 8,
        *,
        seq_len: int | None = None,
        **kwargs,
    ) -> None:
        super(LastNSampler, self).__init__(data_source, **kwargs)
        self.last_n = seq_len or last_n

    def __iter__(self) -> Iterator[slice | list[int]]:
        for end in super(LastNSampler, self).__iter__():
            start = end - self.last_n + 1
            yield slice(max(0, start), end + 1)


class IntervalsSampler(Sampler["list[int]"]):
    def __init__(
        self,
        data_source: Sized,
        num_intervals: int = 1,
        min_interval: int = 1,
        max_interval: int = 8,
        *,
        seq_len: int | None = None,
        **kwargs,
    ) -> None:
        super(IntervalsSampler, self).__init__(data_source, **kwargs)
        self.num_intervals = seq_len - 1 if seq_len else num_intervals
        self.min_interval = max(1, min_interval)
        self.max_interval = max(min_interval, max_interval)

    def __iter__(self) -> Iterator[list[int]]:
        for end, intervals in zip(
            super(IntervalsSampler, self).__iter__(),
            self._iter_intervals(),
        ):
            indices = [end - d for d in reversed(intervals)] + [end]
            yield [max(i, 0) for i in indices]

    def _iter_intervals(self) -> Iterator[list[int]]:
        if self.min_interval == self.max_interval:
            intervals = [(n + 1) * self.min_interval for n in range(self.num_intervals)]
            while True:
                yield intervals
        else:
            generator = getattr(self, "generator", None) or Generator()
            while True:
                intv = torch.randint(
                    self.min_interval,
                    self.max_interval + 1,
                    (32, self.num_intervals),
                    generator=generator,
                )
                yield from intv.cumsum(1).tolist()


class ValidSequenceSampler(Sampler[slice]):
    def __init__(
        self,
        data_source: OfflineNavDataset,
        seq_len: int,
        overlap: int | None = None,
        num_samples: int | None = None,
        generator: Generator | None = None,
    ) -> None:
        self._data_source = data_source
        self._seq_len = seq_len
        self._overlap = overlap
        self._num_samples = num_samples
        self.generator = generator
        self._reinit()

    def _reinit(self) -> None:
        step = 1 if self._overlap is None else max(0, self._seq_len - self._overlap)
        self._start_indices = torch.cat(
            [
                torch.arange(start, stop - self._seq_len, step)
                for start, stop in self._data_source.splits()
                if stop - self._seq_len > start
            ]
        )
        self._max_samples = self._start_indices.numel()

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @seq_len.setter
    def seq_len(self, l_: int) -> None:
        self._seq_len = l_
        self._reinit()

    @property
    def overlap(self) -> int:
        return self._overlap or self._seq_len - 1

    @overlap.setter
    def overlap(self, ov: int | None) -> None:
        self._overlap = ov
        self._reinit()

    @property
    def num_samples(self) -> int:
        return (
            self._max_samples
            if self._num_samples is None
            else min(self._num_samples, self._max_samples)
        )

    @num_samples.setter
    def num_samples(self, n: int | None) -> None:
        self._num_samples = n

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[slice]:
        if self.generator is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
            rng = Generator()
            rng.manual_seed(seed)
        else:
            rng = self.generator
        perm = torch.randperm(self._max_samples, generator=rng)[: self._num_samples]
        starts = self._start_indices[perm].tolist()
        yield from (slice(start, start + self._seq_len) for start in starts)


class WholeContentSampler(Sampler[slice]):
    def __init__(
        self,
        data_source: OfflineNavDataset,
        num_samples: int | None = None,
        generator: Generator | None = None,
    ) -> None:
        self._data_source = data_source
        self._num_samples = num_samples
        self.generator = generator
        self._slices = [slice(start, stop) for start, stop in data_source.splits()]
        self._max_samples = len(self._slices)

    def __len__(self) -> int:
        return (
            self._max_samples
            if self._num_samples is None
            else min(self._num_samples, self._max_samples)
        )

    def __iter__(self) -> Iterator[slice]:
        if self.generator is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
            rng = Generator()
            rng.manual_seed(seed)
        else:
            rng = self.generator
        perm = torch.randperm(self._max_samples, generator=rng)[: self._num_samples]
        yield from (self._slices[i] for i in perm.tolist())


class SimulatorWorker:
    def __init__(
        self,
        init_scn_path: PathLike | str,
        img_size: tuple[int, int],
        gpu_id: int = 0,
        max_loaded_scenes: int = 1,
    ) -> None:
        h, w = img_size
        self.obs_buf = np.ndarray((2, h, w, 3), np.uint8)
        sim_cfg = hsim.SimulatorConfiguration()
        sim_cfg.scene_id = Path(init_scn_path).as_posix()
        sim_cfg.gpu_device_id = gpu_id
        rgb_spec = hsim.CameraSensorSpec()
        rgb_spec.uuid = "rgb"
        rgb_spec.resolution = img_size
        alt_spec = hsim.CameraSensorSpec()
        alt_spec.uuid = "alt_rgb"
        alt_spec.resolution = img_size
        ag_cfg = hsim.AgentConfiguration(sensor_specifications=[rgb_spec, alt_spec])
        self.cfg = hsim.Configuration(sim_cfg, [ag_cfg])
        self.sim = hsim.Simulator(self.cfg)
        self.sim.reset()
        self._num_loaded = 1
        self._max_loaded = max_loaded_scenes

    def close(self):
        self.sim.close(destroy=True)

    def switch_scene(self, scn_path: str):
        if scn_path == self.cfg.sim_cfg.scene_id:
            return
        sim_cfg = hsim.SimulatorConfiguration()
        sim_cfg.scene_id = scn_path
        self.cfg = attrs.evolve(self.cfg, sim_cfg=sim_cfg)
        if self._num_loaded == self._max_loaded:
            self.sim.close(destroy=False)
            self._num_loaded = 0
        self._num_loaded += 1
        self.sim.reconfigure(self.cfg)

    def render(
        self,
        base_pos: NDArray[np.float32],
        base_ornt: NDArray[np.float32],
        alt_pos: NDArray[np.float32],
        alt_ornt: NDArray[np.float32],
        alt_fov: float | None = None,
        alt_aspect: Fraction | None = None,
    ) -> dict[str, NDArray[np.uint8]]:
        ag = self.sim.get_agent(0)
        ag.scene_node.transformation = mn.Matrix4.from_(
            mn.Quaternion(base_ornt[1:], base_ornt[0]).to_matrix(),
            mn.Vector3(base_pos),
        )
        alt_sens = self.sim._sensors["alt_rgb"]._sensor_object
        alt_sens.node.transformation = mn.Matrix4.from_(
            mn.Quaternion(alt_ornt[1:], alt_ornt[0]).to_matrix(),
            mn.Vector3(alt_pos),
        )
        if alt_fov is not None:
            alt_sens.fov = mn.Deg(alt_fov)
        sim_obs = self.sim.get_sensor_observations()
        rgb = sim_obs["rgb"][:, :, :3]
        alt_rgb = sim_obs["alt_rgb"][:, :, :3]
        if alt_aspect is not None:
            h, w, _ = alt_rgb.shape
            obs_aspect = Fraction(w, h)
            if obs_aspect > alt_aspect:
                # wider than desired => mask l,r
                w_dif = w - int(alt_aspect * h)
                mask_l = w_dif // 2
                mask_r = w_dif - mask_l
                alt_rgb[:, :mask_l] = 0
                alt_rgb[:, -mask_r:] = 0
            elif obs_aspect < alt_aspect:
                # taller than desired => mask t,b
                h_dif = h - int(w / alt_aspect)
                mask_t = h_dif // 2
                mask_b = h_dif - mask_t
                alt_rgb[:mask_t] = 0
                alt_rgb[-mask_b:] = 0
        return {"rgb": rgb, "alt_rgb": alt_rgb}


def _load_data(data_path: PathLike | str) -> dict[str, NDArray[np.float32]]:
    data = np.load(data_path)
    L, _3 = data["position"].shape
    ret = {}
    for ft_id, ary in data.items():
        if ft_id.startswith("_") or not np.issubdtype(ary.dtype, np.number):
            continue
        if (sparse_idx := data.get("_" + ft_id + "_indices")) is not None:
            reps = np.diff(sparse_idx, append=L)
            ary = np.repeat(ary, reps, axis=0)
        ret[ft_id] = ary.astype(np.float32)
    return ret


def _to_2tuple(size: int | Sequence[int]) -> tuple[int, int]:
    return (size, size) if isinstance(size, int) else tuple(size[:2])
