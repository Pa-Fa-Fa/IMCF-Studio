"""Tests for AST-based safe mathematical expression parser and FreeFEM++ C++ emitter."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.safe_expr import ff_ccode, safe_parse_expr


@pytest.mark.parametrize(
    "malicious",
    [
        "__import__('os').system('echo pwned')",
        "eval('1+1')",
        "exec('x=1')",
        "(1).__class__.__base__",
        "[x for x in range(5)]",
        "lambda x: x + 1",
        "open('secret.txt').read()",
        "sin(g1, g2)",
        "sin(x=g1)",
        "unknown_var + g1",
        "1 / 0",
        "True + g1",
    ],
)
def test_rejects_unsafe_or_invalid_expressions(malicious: str) -> None:
    g1 = sp.Symbol("g1", real=True)
    with pytest.raises(ValueError):
        safe_parse_expr(malicious, {"g1": g1})


def test_accepts_valid_expressions_and_euler_e() -> None:
    g1, g2 = sp.symbols("g1 g2", real=True)
    expr = safe_parse_expr("sqrt(E * g1**2 + pi * g2**2)", {"g1": g1, "g2": g2})
    code = ff_ccode(expr)
    assert "M_E" not in code
    assert "M_PI" not in code
    assert "exp(1.0)" in code
    assert "pi" in code


def test_length_and_ast_node_limits() -> None:
    g1 = sp.Symbol("g1", real=True)
    with pytest.raises(ValueError):
        safe_parse_expr("g1 + " * 100 + "g1", {"g1": g1}, max_len=200)
    with pytest.raises(ValueError):
        safe_parse_expr(" + ".join(["g1"] * 90), {"g1": g1}, max_len=1000, max_nodes=80)
