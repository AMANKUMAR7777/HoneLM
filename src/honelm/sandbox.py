"""Strictly sandboxed AST evaluator for mathematical and logical verification.

Small models frequently set up the correct formula/steps yet fail mental arithmetic.
This module evaluates extracted arithmetic/variable-assignment expressions safely
without ever exposing Python builtins, imports, or arbitrary code execution.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Any

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "int": int,
    "float": float,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
    "print": lambda *args: args[-1] if args else None,
}

_SAFE_CONSTS: dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "True": True,
    "False": False,
}

MAX_STEPS = 40
MAX_POWER = 1000


@dataclass
class EvalResult:
    ok: bool
    value: Any = None
    env: dict[str, Any] | None = None
    error: str | None = None


class SafeEvaluator:
    """Evaluates simple assignment sequences and math expressions via AST."""

    def __init__(self, max_steps: int = MAX_STEPS) -> None:
        self.max_steps = max_steps

    def eval_program(self, code: str) -> EvalResult:
        cleaned = self._normalize_code(code)
        if not cleaned:
            return EvalResult(ok=False, error="Empty expression")
        try:
            tree = ast.parse(cleaned, mode="exec")
        except SyntaxError as exc:
            return EvalResult(ok=False, error=f"SyntaxError: {exc}")

        if len(tree.body) > self.max_steps:
            return EvalResult(ok=False, error="Program exceeds step limit")

        env: dict[str, Any] = dict(_SAFE_CONSTS)
        last_val: Any = None

        try:
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                        return EvalResult(ok=False, error="Only simple variable assignments allowed")
                    var_name = stmt.targets[0].id
                    val = self._eval_node(stmt.value, env)
                    env[var_name] = val
                    last_val = val
                elif isinstance(stmt, ast.AugAssign):
                    if not isinstance(stmt.target, ast.Name):
                        return EvalResult(ok=False, error="Only simple variable augmented assignments allowed")
                    var_name = stmt.target.id
                    if var_name not in env:
                        return EvalResult(ok=False, error=f"Undefined symbol: {var_name}")
                    op = _BIN_OPS.get(type(stmt.op))
                    if op is None:
                        return EvalResult(ok=False, error=f"Unsupported augmented op: {type(stmt.op).__name__}")
                    rhs = self._eval_node(stmt.value, env)
                    val = op(env[var_name], rhs)
                    env[var_name] = val
                    last_val = val
                elif isinstance(stmt, ast.Expr):
                    last_val = self._eval_node(stmt.value, env)
                else:
                    return EvalResult(ok=False, error=f"Unsupported statement: {type(stmt).__name__}")
        except Exception as exc:  # noqa: BLE001
            return EvalResult(ok=False, error=str(exc))

        if "result" in env:
            last_val = env["result"]
        elif "answer" in env:
            last_val = env["answer"]

        return EvalResult(ok=True, value=last_val, env=env)

    def eval_expr(self, expr: str) -> EvalResult:
        cleaned = self._normalize_code(expr)
        try:
            tree = ast.parse(cleaned, mode="eval")
            val = self._eval_node(tree.body, dict(_SAFE_CONSTS))
            return EvalResult(ok=True, value=val)
        except Exception as exc:  # noqa: BLE001
            return EvalResult(ok=False, error=str(exc))

    @staticmethod
    def _normalize_code(code: str) -> str:
        lines: list[str] = []
        for raw in code.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # Strip common markdown/bullet prefixes or trailing inline comments
            line = re.sub(r"^[-*]\s+", "", line)
            line = line.replace("$", "").replace(",", "")
            # Convert ^ to ** only when between numeric/identifier tokens
            line = re.sub(r"(\w|\))\s*\^\s*(\w|\()", r"\1 ** \2", line)
            lines.append(line)
        return "\n".join(lines)

    def _eval_node(self, node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str)):
                return node.value
            raise ValueError("Unsupported constant type")

        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Undefined symbol: {node.id}")

        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.right, env)
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > MAX_POWER:
                raise ValueError("Exponent exceeds safe limit")
            return op(left, right)

        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
            return op(self._eval_node(node.operand, env))

        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, env)
            for op_node, comp_node in zip(node.ops, node.comparators):
                op = _CMP_OPS.get(type(op_node))
                if op is None:
                    raise ValueError(f"Unsupported comparison: {type(op_node).__name__}")
                right = self._eval_node(comp_node, env)
                if not op(left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.BoolOp):
            vals = [self._eval_node(v, env) for v in node.values]
            if isinstance(node.op, ast.And):
                return all(vals)
            if isinstance(node.op, ast.Or):
                return any(vals)
            raise ValueError("Unsupported bool op")

        if isinstance(node, (ast.List, ast.Tuple)):
            return [self._eval_node(elt, env) for elt in node.elts]

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("Disallowed function call")
            if node.keywords:
                raise ValueError("Keyword arguments disallowed")
            args = [self._eval_node(a, env) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)

        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test, env)
            return self._eval_node(node.body if cond else node.orelse, env)

        raise ValueError(f"Disallowed expression node: {type(node).__name__}")
