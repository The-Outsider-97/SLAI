"""``require_transform`` and ``compose`` were rewritten for speed. They must stay exactly what they were: the same result, bit for bit
(including the sign of a zero, which reaches saved documents), or the same error with the same message and context.

The reference below is the earlier implementation, kept here verbatim as the oracle.
"""
from __future__ import annotations

import math
import random

import pytest
from hypothesis import given, settings, strategies as st

from src.utils.spatial_formats.common import transforms as T
from src.utils.spatial_formats.common.errors import ValidationError
from src.utils.spatial_formats.common.helpers import vector


def reference_require_transform(values):
    out = vector(values, 16, "transform")
    for index, target in ((12, 0.0), (13, 0.0), (14, 0.0), (15, 1.0)):
        if abs(out[index] - target) > 1e-10:
            raise ValidationError("only affine homogeneous transforms are supported", context={"index": index})
    scale = max(abs(out[4 * r + c]) for r in range(3) for c in range(3))
    if scale == 0.0:
        raise ValidationError("singular spatial transform")
    normalized = tuple(out[i] / scale if (i // 4 < 3 and i % 4 < 3) else out[i] for i in range(16))
    if not all(math.isfinite(x) for x in normalized):
        raise ValidationError("transform linear part overflows")
    if abs(T.det3(normalized)) < 1e-12:
        raise ValidationError("singular spatial transform")
    return out


def reference_compose(left, right):
    a, b = reference_require_transform(left), reference_require_transform(right)
    return reference_require_transform(tuple(
        sum(a[4 * r + k] * b[4 * k + c] for k in range(4)) for r in range(4) for c in range(4)))


def outcome(function, *args):
    try:
        return ("ok", function(*args))
    except ValidationError as error:
        return ("error", str(error), getattr(error, "context", None))


def same(first, second) -> bool:
    if first[0] != second[0]:
        return False
    if first[0] == "error":
        return first == second
    return (type(first[1]) is type(second[1]) and len(first[1]) == len(second[1]) and
            all(type(x) is type(y) and x == y and math.copysign(1.0, x) == math.copysign(1.0, y) for x, y in zip(first[1], second[1])))


components = st.one_of(
    st.floats(-1e3, 1e3), st.sampled_from([0.0, -0.0, 1.0, -1.0, 1e-12, -1e-12, 1e-300, 5e-324, 1e11, -1e12, 1e12, 1e13]),
    st.integers(-5, 5), st.just(float("nan")), st.just(float("inf")), st.just(True), st.just("1"), st.none())
affine_entries = st.floats(-50, 50, allow_nan=False, allow_infinity=False)


@st.composite
def affine(draw):
    entries = [draw(affine_entries) for _ in range(12)]
    if draw(st.booleans()):
        entries[draw(st.integers(0, 11))] = draw(st.sampled_from([0.0, -0.0]))
    return tuple(entries[0:4]) + tuple(entries[4:8]) + tuple(entries[8:12]) + (0.0, 0.0, 0.0, 1.0)


@settings(max_examples=400, deadline=None)
@given(st.lists(components, min_size=0, max_size=18))
def test_require_transform_matches_the_reference_on_arbitrary_input(values):
    for candidate in (values, tuple(values)):
        assert same(outcome(T.require_transform, candidate), outcome(reference_require_transform, candidate))


@settings(max_examples=400, deadline=None)
@given(affine())
def test_require_transform_matches_on_affine_matrices(matrix):
    assert same(outcome(T.require_transform, matrix), outcome(reference_require_transform, matrix))
    assert same(outcome(T.require_transform, list(matrix)), outcome(reference_require_transform, list(matrix)))


@settings(max_examples=500, deadline=None)
@given(affine(), affine())
def test_compose_matches_the_reference_bit_for_bit(left, right):
    assert same(outcome(T.compose, left, right), outcome(reference_compose, left, right))


@settings(max_examples=200, deadline=None)
@given(st.lists(components, min_size=16, max_size=16), affine())
def test_compose_reports_the_same_error_for_bad_operands(bad, good):
    for pair in ((bad, good), (good, bad)):
        assert same(outcome(T.compose, *pair), outcome(reference_compose, *pair))


@pytest.mark.parametrize("matrix", [
    (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.),
    (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),                       # integers are accepted and become floats
    (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1e-8, 0., 0., 0., 0., 1.),      # singular only after normalisation
    (1e-20, 0., 0., 0., 0., 1e-20, 0., 0., 0., 0., 1e-20, 0., 0., 0., 0., 1.),  # a valid uniform scale of 1e-20
    (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 1e-9, 1.),      # bottom row off by more than the tolerance
])
def test_documented_edge_cases_agree(matrix):
    assert same(outcome(T.require_transform, matrix), outcome(reference_require_transform, matrix))


def test_a_chain_of_compositions_agrees_with_the_reference():
    rng = random.Random(11)
    left = right = T.IDENTITY
    for _ in range(500):
        step = (rng.uniform(.5, 1.5), rng.uniform(-.2, .2), 0., rng.uniform(-5, 5), rng.uniform(-.2, .2), rng.uniform(.5, 1.5), 0.,
                rng.uniform(-5, 5), 0., 0., rng.uniform(.5, 1.5), rng.uniform(-5, 5), 0., 0., 0., 1.)
        first, second = outcome(T.compose, left, step), outcome(reference_compose, right, step)
        assert same(first, second)
        if first[0] == "error":      # a long random product can become singular; both implementations must say so at the same step
            break
        left, right = first[1], second[1]
