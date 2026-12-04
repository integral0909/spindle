"""Datasets and a batching loader with seeded shuffling."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from spindle import random as _random
from spindle._tensor import Tensor


class Dataset:
    """Anything with ``__getitem__`` and ``__len__``."""

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class TensorDataset(Dataset):
    """Rows of one or more tensors with the same first dimension."""

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise ValueError("TensorDataset needs at least one tensor")
        n = tensors[0].shape[0]
        if any(t.shape[0] != n for t in tensors):
            raise ValueError("all tensors must have the same first dimension")
        self.tensors = tensors

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return tuple(Tensor._wrap(t._data[index]) for t in self.tensors)

    def __len__(self) -> int:
        return self.tensors[0].shape[0]


class Subset(Dataset):
    def __init__(self, dataset: Any, indices: Sequence[int]) -> None:
        self.dataset, self.indices = dataset, list(indices)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[self.indices[index]]

    def __len__(self) -> int:
        return len(self.indices)


def random_split(
    dataset: Any, lengths: Sequence[int], generator: _random.Generator | None = None
) -> list[Subset]:
    """Split into non-overlapping random subsets of the given lengths."""
    if sum(lengths) != len(dataset):
        raise ValueError("lengths must add up to the dataset size")
    perm = (generator or _random.default_generator).np.permutation(len(dataset))
    out = []
    start = 0
    for n in lengths:
        out.append(Subset(dataset, perm[start : start + n].tolist()))
        start += n
    return out


def default_collate(batch: list[Any]) -> Any:
    """Stack a list of samples into a batch, recursing into tuples and dicts."""
    first = batch[0]
    if isinstance(first, Tensor):
        return Tensor._wrap(np.stack([b._data for b in batch]))
    if isinstance(first, np.ndarray):
        return Tensor._wrap(np.stack(batch))
    if isinstance(first, bool | int | float | np.number):
        return Tensor(np.asarray(batch))
    if isinstance(first, tuple | list):
        return type(first)(default_collate([b[i] for b in batch]) for i in range(len(first)))
    if isinstance(first, dict):
        return {k: default_collate([b[k] for b in batch]) for k in first}
    return batch


class DataLoader:
    """Iterate over a dataset in batches.

    With ``shuffle=True`` the order for epoch ``e`` comes from a generator
    seeded with ``seed + e``, so runs are reproducible and each epoch differs.
    The epoch counter advances each time iteration starts; use
    :meth:`set_epoch` to set it.
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        seed: int | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn or default_collate
        self.seed = int(_random.default_generator.np.integers(2**31)) if seed is None else seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def indices(self, epoch: int) -> list[int]:
        n = len(self.dataset)
        if not self.shuffle:
            return list(range(n))
        rng = np.random.Generator(np.random.PCG64(self.seed + epoch))
        return [int(i) for i in rng.permutation(n)]

    def __iter__(self) -> Iterator[Any]:
        order = self.indices(self.epoch)
        self.epoch += 1
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            if len(idx) < self.batch_size and self.drop_last:
                return
            if isinstance(self.dataset, TensorDataset) and self.collate_fn is default_collate:
                arr = np.asarray(idx)
                yield tuple(Tensor._wrap(t._data[arr]) for t in self.dataset.tensors)
            else:
                yield self.collate_fn([self.dataset[i] for i in idx])

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)
