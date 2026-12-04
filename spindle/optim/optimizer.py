"""Optimizer base class."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Array


class Optimizer:
    """Holds parameter groups and per-parameter state.

    Subclasses implement :meth:`step`. Updates are applied to the parameter
    arrays in place (outside of autograd) and bump the version counters.
    """

    def __init__(self, params: Iterable[Any], defaults: dict[str, Any]) -> None:
        self.defaults = dict(defaults)
        self.param_groups: list[dict[str, Any]] = []
        self.state: dict[int, dict[str, Any]] = {}
        items = list(params)
        if not items:
            raise ValueError("optimizer got an empty parameter list")
        groups = items if isinstance(items[0], dict) else [{"params": items}]
        for g in groups:
            self.add_param_group(dict(g))

    def add_param_group(self, group: dict[str, Any]) -> None:
        params = group["params"]
        group["params"] = [params] if isinstance(params, Tensor) else list(params)
        for p in group["params"]:
            if not isinstance(p, Tensor) or not p.dtype.is_floating:
                raise TypeError("optimizers can only update floating point tensors")
        seen = {id(p) for g in self.param_groups for p in g["params"]}
        ids = [id(p) for p in group["params"]]
        if len(set(ids)) != len(ids) or any(i in seen for i in ids):
            raise ValueError("a parameter appears in more than one group")
        for k, v in self.defaults.items():
            group.setdefault(k, v)
        group.setdefault("initial_lr", group.get("lr"))
        self.param_groups.append(group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                if set_to_none:
                    p.grad = None
                else:
                    p.grad._data[...] = 0

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        raise NotImplementedError

    def _state(self, p: Tensor) -> dict[str, Any]:
        return self.state.setdefault(id(p), {})

    @staticmethod
    def _update(p: Tensor, new: Array) -> None:
        np.copyto(p._data, new, casting="unsafe")
        p._version.value += 1

    @staticmethod
    def _grad(p: Tensor, maximize: bool = False) -> Array | None:
        if p.grad is None:
            return None
        g = p.grad._data
        return -g if maximize else g

    def state_dict(self) -> dict[str, Any]:
        """State with parameters replaced by their position across groups."""
        index: dict[int, int] = {}
        groups = []
        for g in self.param_groups:
            ids = []
            for p in g["params"]:
                index.setdefault(id(p), len(index))
                ids.append(index[id(p)])
            pg = {k: v for k, v in g.items() if k != "params"}
            pg["params"] = ids
            groups.append(pg)
        state = {}
        for g in self.param_groups:
            for p in g["params"]:
                if id(p) in self.state:
                    st = {}
                    for k, v in self.state[id(p)].items():
                        st[k] = Tensor._wrap(v.copy()) if isinstance(v, np.ndarray) else v
                    state[index[id(p)]] = st
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("state dict has a different number of parameter groups")
        by_index: dict[int, Tensor] = {}
        for saved, own in zip(groups, self.param_groups):
            if len(saved["params"]) != len(own["params"]):
                raise ValueError("parameter group sizes do not match")
            for i, p in zip(saved["params"], own["params"]):
                by_index[int(i)] = p
            for k, v in saved.items():
                if k != "params":
                    own[k] = copy.deepcopy(v)
        self.state = {}
        for i, st in state_dict["state"].items():
            p = by_index[int(i)]
            self.state[id(p)] = {
                k: (np.array(v._data, dtype=p._data.dtype) if isinstance(v, Tensor) else v)
                for k, v in st.items()
            }
