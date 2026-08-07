# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import itertools
from typing import Any, Iterator, Optional, Sized

import torch
from torch.utils.data import Sampler

from .jit_render_data import IntervalsSampler, LastNSampler


class SubsetSampler(Sampler):
    """
    Sampler for obtaining a regularly spread subset of <num_samples> in a data source
    """

    data_source: Sized
    num_samples: int
    rank: Optional[int]
    num_ranks: Optional[int]

    def __init__(
        self,
        data_source: Sized,
        num_samples: Optional[int] = None,
        rank: Optional[int] = 0,
        num_ranks: Optional[int] = 1,
    ):
        self.data_source = data_source
        self._num_samples = num_samples
        self.rank = rank
        self.num_ranks = num_ranks
        assert self.num_samples % self.num_ranks == 0

    @property
    def num_samples(self) -> int:
        # dataset size might change at runtime
        if self._num_samples is None:
            return len(self.data_source)
        return self._num_samples

    def __iter__(self) -> Iterator[int]:
        if self._num_samples is None:
            _iter = iter(range(len(self.data_source)))
        else:
            N = len(self.data_source)
            step = N // self._num_samples
            start = step // 2
            _iter = iter(range(start, N, step))
        yield from itertools.islice(_iter, self.rank, None, self.num_ranks)

    def __len__(self) -> int:
        return self.num_samples // self.num_ranks


class LastNSubsetSampler(LastNSampler, SubsetSampler): ...


class RandomIntervalsSubsetSampler(IntervalsSampler, SubsetSampler): ...


def _get_torch_dtype(size: int) -> Any:
    return torch.int32 if size <= 2**31 else torch.int64


class FakeEpochSampler(Sampler):
    """
    Sampler to generate from a given data source, fake epochs as if the dataset had length <fake_epoch_len>
    """

    data_source: Sized
    fake_epoch_len: int
    seed: Optional[int]
    shuffle: Optional[bool]
    rank: Optional[int]
    num_ranks: Optional[int]

    def __init__(
        self,
        data_source: Sized,
        fake_epoch_len: int,
        seed: Optional[int] = 0,
        shuffle: Optional[bool] = True,
        rank: Optional[int] = 0,
        num_ranks: Optional[int] = 1,
    ):
        self.data_source = data_source
        self.dataset_len = len(data_source)
        self.fake_epoch_len = fake_epoch_len
        self.seed = seed
        self.rank = rank
        self.num_ranks = num_ranks
        self.shuffle = shuffle
        assert fake_epoch_len % num_ranks == 0

        self.fake_epoch_number = None

    def set_fake_epoch_number(self, fake_epoch_number):
        self.fake_epoch_number = fake_epoch_number

    def _get_indices_of_real_epoch(self, real_epoch_number):
        if not self.shuffle:
            return torch.arange(self.dataset_len)
        generator = torch.Generator()
        generator.manual_seed(self.seed + real_epoch_number)
        dtype = _get_torch_dtype(self.dataset_len)
        perm = torch.randperm(self.dataset_len, dtype=dtype, generator=generator)
        return perm

    def _generate_indices_for_fake_epoch(self, fake_epoch_number):
        self.fake_epoch_number = None
        real_epoch_number = (
            self.fake_epoch_len * fake_epoch_number
        ) // self.dataset_len
        start_ind = (self.fake_epoch_len * fake_epoch_number) % self.dataset_len
        indices_of_real_epoch = self._get_indices_of_real_epoch(real_epoch_number)
        indices = indices_of_real_epoch[start_ind:]
        if len(indices) > self.fake_epoch_len:
            return indices[: self.fake_epoch_len]
        else:
            indices_of_next_real_epoch = self._get_indices_of_real_epoch(
                real_epoch_number + 1
            )
            return torch.cat(
                (
                    indices,
                    indices_of_next_real_epoch[: self.fake_epoch_len - len(indices)],
                ),
                dim=0,
            )

    def __iter__(self) -> Iterator[int]:
        assert self.fake_epoch_number is not None
        indices = self._generate_indices_for_fake_epoch(self.fake_epoch_number)
        yield from indices[self.rank :: self.num_ranks].tolist()

    def __len__(self) -> int:
        return self.fake_epoch_len // self.num_ranks


class LastNFakeEpochSampler(LastNSampler, FakeEpochSampler): ...


class RandomIntervalsFakeEpochSampler(IntervalsSampler, FakeEpochSampler): ...
