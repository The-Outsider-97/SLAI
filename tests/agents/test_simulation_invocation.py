"""``invoke_with_supported_kwargs`` reads each callable's signature once instead of on every transition. Which keywords reach the
callable must stay exactly what the uncached helper decided, for every kind of callable a model can be built from."""
from __future__ import annotations

import functools
import inspect

import pytest

from src.agents.simulation.utils import simulation_helpers as H
from src.agents.simulation.utils.simulation_errors import SimulationValidationError

KWARGS = dict(state=1, action=2, rng="r", dt=0.1, step=3, parameters={"k": 1})


def reference(function, /, **kwargs):
    """The helper as it was before the cache."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(**kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return function(**kwargs)
    accepted = {n: v for n, v in kwargs.items() if n in signature.parameters and
                signature.parameters[n].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    return function(**accepted)


def plain(state, action): return ("plain", state, action)
def keyword_only(*, dt, state): return ("kwonly", dt, state)
def everything(**kw): return ("var", tuple(sorted(kw)))
def defaults(state, scale=2.0, **ignored_not): return ("defaults", state, scale, tuple(sorted(ignored_not)))
def positional_only(state, /, action=0): return ("posonly", state)   # `state` cannot be passed by keyword, so the helper must raise


class Holder:
    def method(self, state, step): return ("method", state, step)
    @classmethod
    def klass(cls, state, dt): return ("class", state, dt)
    @staticmethod
    def static(action): return ("static", action)
    def __call__(self, state, parameters): return ("object", state, parameters)


CALLABLES = {
    "function": plain, "keyword-only": keyword_only, "var-keyword": everything, "defaults+var": defaults,
    "lambda": lambda state, dt: (state, dt), "bound method": Holder().method, "classmethod": Holder.klass,
    "staticmethod": Holder.static, "callable object": Holder(), "partial": functools.partial(plain, action=9),
    "wrapped": functools.wraps(plain)(lambda *a, **k: plain(*a, **k)), "builtin": dict,
}


@pytest.mark.parametrize("name", sorted(CALLABLES))
def test_the_same_keywords_reach_every_kind_of_callable(name):
    function = CALLABLES[name]
    for _ in range(3):      # the second and third calls come from the cache
        try:
            expected = ("ok", reference(function, **KWARGS))
        except TypeError as error:
            expected = ("error", type(error).__name__)
        try:
            actual = ("ok", H.invoke_with_supported_kwargs(function, **KWARGS))
        except TypeError as error:
            actual = ("error", type(error).__name__)
        assert actual == expected


def test_invoke_with_supported_kwargs(subtests):
    with subtests.test("a parameter that cannot be passed by keyword still fails as before"):
        with pytest.raises(TypeError):
            H.invoke_with_supported_kwargs(positional_only, **KWARGS)
    with subtests.test("a bound method and the same function called plainly do not share a plan"):
        holder = Holder()
        assert H.invoke_with_supported_kwargs(holder.method, **KWARGS) == ("method", 1, 3)
        with pytest.raises(TypeError):              # called as a plain function, `self` is a required parameter nobody supplies
            H.invoke_with_supported_kwargs(Holder.method, **KWARGS)
    with subtests.test("a non callable is refused with the documented error"):
        with pytest.raises(SimulationValidationError):
            H.invoke_with_supported_kwargs(42, **KWARGS)


def test_a_plain_function_is_inspected_once(monkeypatch):
    calls = []
    original = inspect.signature
    monkeypatch.setattr(H.inspect, "signature", lambda f, *a, **k: calls.append(f) or original(f, *a, **k))

    def transition(state, dt):
        return state + dt

    for _ in range(50):
        assert H.invoke_with_supported_kwargs(transition, **KWARGS) == pytest.approx(1.1)
    assert len(calls) == 1
    class Fresh:
        def method(self, state, step): return state + step

    holder = Fresh()
    for _ in range(50):
        H.invoke_with_supported_kwargs(holder.method, **KWARGS)
        H.invoke_with_supported_kwargs(Fresh().method, **KWARGS)         # a new bound method of the same function
    assert len(calls) == 2


def test_the_cache_does_not_keep_a_discarded_function_alive():
    import gc
    import weakref

    def transient(state): return state
    ref = weakref.ref(transient)
    H.invoke_with_supported_kwargs(transient, **KWARGS)
    del transient
    gc.collect()
    assert ref() is None
