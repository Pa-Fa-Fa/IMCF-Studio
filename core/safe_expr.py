"""Safe AST-based mathematical expression parser and FreeFEM++ C++ code emitter."""

from __future__ import annotations

import ast
import math
import re
from typing import Mapping

import sympy as sp

_ALLOWED_FUNCS: dict[str, object] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
}

_ALLOWED_CONSTS: dict[str, sp.Expr] = {
    "pi": sp.pi,
    "E": sp.E,
}

_FORBIDDEN_CCODE_RE = re.compile(r"\b(zoo|oo|nan|inf)\b", re.IGNORECASE)


def safe_parse_expr(
    expr_str: str,
    allowed_vars: Mapping[str, sp.Symbol],
    *,
    max_len: int = 400,
    max_nodes: int = 160,
) -> sp.Expr:
    """Parse a mathematical expression safely without eval/sympify.

    Only numeric literals, allowed variables/constants, arithmetic operators,
    and whitelisted unary math functions are permitted.
    """
    text = (expr_str or "").strip()
    if not text:
        raise ValueError("La expresión matemática está vacía.")
    if len(text) > max_len:
        raise ValueError(f"La expresión supera el máximo permitido ({max_len} caracteres).")

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Error de sintaxis en la expresión: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > max_nodes:
        raise ValueError(f"La expresión es demasiado compleja ({node_count} > {max_nodes} nodos AST).")

    def convert(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return convert(node.body)

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Literal no permitido: {val!r}")
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError("No se permiten valores no finitos en la expresión.")
            if isinstance(val, int):
                return sp.Integer(val)
            return sp.Float(val)

        if isinstance(node, ast.Name):
            if node.id in allowed_vars:
                return allowed_vars[node.id]
            if node.id in _ALLOWED_CONSTS:
                return _ALLOWED_CONSTS[node.id]
            raise ValueError(
                f"Identificador no permitido '{node.id}'. "
                f"Permitidos: {sorted(set(allowed_vars) | set(_ALLOWED_CONSTS))}"
            )

        if isinstance(node, ast.UnaryOp):
            operand = convert(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Operador unario no permitido: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = convert(node.left)
            right = convert(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ValueError("División por cero literal en la expresión.")
                if isinstance(left, sp.Integer) and isinstance(right, sp.Integer):
                    return sp.Rational(int(left), int(right))
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
            raise ValueError(f"Operador binario no permitido: {type(node.op).__name__}")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Solo se permiten llamadas directas a funciones matemáticas.")
            if node.keywords or len(node.args) != 1:
                raise ValueError(f"La función '{node.func.id}' requiere exactamente un argumento posicional.")
            fn = _ALLOWED_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(
                    f"Función no permitida '{node.func.id}'. "
                    f"Permitidas: {sorted(_ALLOWED_FUNCS)}"
                )
            return fn(convert(node.args[0]))

        raise ValueError(f"Construcción no permitida en la expresión: {type(node).__name__}")

    return convert(tree)


def ff_ccode(expr: sp.Expr) -> str:
    """Convert a SymPy expression to FreeFEM++-compatible C++ expression."""
    code = sp.ccode(expr)
    if "// Not supported" in code:
        raise ValueError("La expresión contiene operaciones no soportadas en FreeFEM++.")
    code = code.replace("fabs(", "abs(").replace("M_PI", "pi").replace("M_E", "exp(1.0)")
    if _FORBIDDEN_CCODE_RE.search(code):
        raise ValueError(f"La expresión generada contiene valores singulares o indefinidos: {code}")
    return code
