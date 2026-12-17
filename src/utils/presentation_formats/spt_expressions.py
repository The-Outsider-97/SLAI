"""Closed scalar expression contract shared by session interactions and dataset arithmetic.

No expression strings, dynamic name lookup, coercion, or calls. All session numbers
are binary64, bounded to +/- 1e9; dataset arithmetic retains its own null/range policy.
"""
from __future__ import annotations

import math
import operator

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import require_id

MAX_NUMBER = 1_000_000_000
MAX_STRING = 1024
MAX_DEPTH = 12
MAX_NODES = 64
ARITHMETIC = {"add": operator.add, "subtract": operator.sub,
              "multiply": operator.mul, "divide": operator.truediv}
COMPARE = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}
KINDS = ("boolean", "number", "string")


def numeric_operation(op, a, b):
    """Pure arithmetic primitive; callers choose their domain's missing/error policy."""
    return ARITHMETIC[op](a, b)


def scalar_type(value):
    if type(value) is bool:
        return "boolean"
    if type(value) in (int, float) and abs(value) <= MAX_NUMBER and math.isfinite(value):
        return "number"
    # Count Unicode code points, as the browser does via Array.from.
    if isinstance(value, str) and len(value) <= MAX_STRING and not any(
            0xD800 <= ord(c) <= 0xDFFF for c in value):
        return "string"
    raise ValidationError("Expected a bounded boolean, finite number or string.")


def infer(expr, types=None):
    """Check exact AST fields, arity, complexity and (if supplied) variable types."""
    count = 0

    def walk(node, depth):
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_NODES:
            raise ValidationError("Interaction expression exceeds its complexity budget.")
        if not isinstance(node, dict):
            raise ValidationError("An expression is a literal, variable reference or operator record.")
        keys = set(node)
        if keys == {"literal"}:
            return scalar_type(node["literal"])
        if keys == {"var"}:
            key = require_id(node["var"], "variable id")
            if types is None:
                return None
            if key not in types:
                raise ValidationError("Expression references an unknown or later variable.")
            return types[key]
        if keys != {"op", "args"} or not isinstance(node["op"], str) or not isinstance(node["args"], list):
            raise ValidationError("An expression operator has op and args.")
        op = node["op"]
        if op not in (*ARITHMETIC, *COMPARE, "eq", "ne", "and", "or", "not"):
            raise ValidationError("Unsupported expression operator.")
        if len(node["args"]) != (1 if op == "not" else 2):
            raise ValidationError("Invalid expression operator arity.")
        args = [walk(a, depth + 1) for a in node["args"]]
        expected = "number" if op in ARITHMETIC or op in COMPARE else "boolean" if op in ("and", "or", "not") else None
        if expected and any(a not in (None, expected) for a in args):
            raise ValidationError("Expression operands have incompatible types.")
        if op in ("eq", "ne") and None not in args and args[0] != args[1]:
            raise ValidationError("Equality requires matching scalar types.")
        return "number" if op in ARITHMETIC else "boolean"

    return walk(expr, 1)


def evaluate(expr, values):
    """Evaluate an already checked AST with short-circuit boolean operators."""
    if "literal" in expr:
        value = expr["literal"]
        return float(value) if scalar_type(value) == "number" else value
    if "var" in expr:
        return values[expr["var"]]
    op, args = expr["op"], expr["args"]
    a = evaluate(args[0], values)
    if op == "not":
        return not a
    if op == "and":
        return a and evaluate(args[1], values)
    if op == "or":
        return a or evaluate(args[1], values)
    b = evaluate(args[1], values)
    if op in ARITHMETIC:
        if op == "divide" and b == 0:
            raise ValidationError("Division by zero in interaction expression.")
        value = numeric_operation(op, a, b)
        scalar_type(value)
        return value
    if op in COMPARE:
        return COMPARE[op](a, b)
    if op == "eq":
        return a == b
    if op == "ne":
        return a != b
    raise ValidationError("Unsupported expression operator.")


def display(value):
    """Deterministic display to six decimals, ties toward +infinity, no locale."""
    kind = scalar_type(value)
    if kind == "boolean":
        return "true" if value else "false"
    if kind == "string":
        return value
    scaled = math.floor(value * 1_000_000 + 0.5)
    sign = "-" if scaled < 0 else ""
    whole, fraction = divmod(abs(scaled), 1_000_000)
    return sign + str(whole) + (("." + f"{fraction:06d}".rstrip("0")) if fraction else "")
