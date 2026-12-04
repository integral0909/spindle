"""Gradient checks generated from the op database.

For every op and sample: first-order reverse mode, second-order reverse mode
and forward mode are compared with central finite differences in float64.
"""

from __future__ import annotations

import numpy as np
import pytest
from op_db import OPS, OpInfo, to_inputs

from spindle.testing import gradcheck, gradgradcheck, jvpcheck

CASES = [(op, i) for op in OPS for i in range(len(op.samples(np.random.default_rng(0))))]
IDS = [f"{op.name}-{i}" for op, i in CASES]


def _sample(op: OpInfo, i: int):
    rng = np.random.default_rng(1234 + i)
    args, kwargs = op.samples(rng)[i]
    inputs = to_inputs(args)

    def fn(*xs):
        return op.fn(*xs, **kwargs)

    return fn, inputs


@pytest.mark.parametrize(("op", "i"), CASES, ids=IDS)
def test_first_order(op: OpInfo, i: int) -> None:
    fn, inputs = _sample(op, i)
    assert gradcheck(fn, inputs, eps=op.eps, atol=op.atol, rtol=op.rtol)


@pytest.mark.parametrize(
    ("op", "i"),
    [c for c in CASES if c[0].second_order],
    ids=[f"{op.name}-{i}" for op, i in CASES if op.second_order],
)
def test_second_order(op: OpInfo, i: int) -> None:
    fn, inputs = _sample(op, i)
    assert gradgradcheck(fn, inputs, eps=op.eps, atol=max(op.atol, 1e-4), rtol=op.rtol)


@pytest.mark.parametrize(
    ("op", "i"), [c for c in CASES if c[0].jvp], ids=[f"{op.name}-{i}" for op, i in CASES if op.jvp]
)
def test_forward_mode(op: OpInfo, i: int) -> None:
    fn, inputs = _sample(op, i)
    assert jvpcheck(fn, inputs, eps=op.eps, atol=op.atol, rtol=op.rtol)
