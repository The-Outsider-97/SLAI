"""``json_copy`` replaces ``copy.deepcopy`` for SGEO's detached scene copies. It must be an equal, independent copy of the same types."""
from __future__ import annotations

import copy
from collections import OrderedDict

from hypothesis import given, settings, strategies as st

from src.utils.spatial_formats.common.helpers import json_copy

plain = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False), st.text(max_size=8)),
    lambda children: st.one_of(st.lists(children, max_size=4), st.tuples(children, children),
                               st.dictionaries(st.text(max_size=4), children, max_size=4)),
    max_leaves=25)


def same_types(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            same_types(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same_types(x, y)
    else:
        assert a == b


@settings(max_examples=300, deadline=None)
@given(plain)
def test_the_copy_equals_deepcopy_with_the_same_types(value):
    same_types(json_copy(value), copy.deepcopy(value))


def test_containers_are_never_shared_with_the_original_or_between_copies():
    value = {"list": [1, [2, 3]], "dict": {"k": [4]}, "tuple": ([5],)}
    copied = json_copy(value)
    copied["list"][1].append(9)
    copied["dict"]["k"].append(9)
    copied["tuple"][0].append(9)
    assert value == {"list": [1, [2, 3]], "dict": {"k": [4]}, "tuple": ([5],)}
    shared = [0]
    twice = json_copy({"a": shared, "b": shared})
    assert twice["a"] is not shared and twice["b"] is not shared    # documented difference from deepcopy: no aliasing is carried over


def test_other_types_take_the_deepcopy_route():
    class Custom:
        def __init__(self):
            self.items = [1]
    custom, ordered, raw = Custom(), OrderedDict(a=[1]), bytearray(b"ab")
    copied = json_copy([custom, ordered, raw])
    assert copied[0] is not custom and copied[0].items == [1] and copied[0].items is not custom.items
    assert type(copied[1]) is OrderedDict and copied[1]["a"] is not ordered["a"]
    assert copied[2] == raw and copied[2] is not raw
