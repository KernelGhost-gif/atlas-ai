"""Safe deterministic tools available to the Atlas agent."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable

_BINARY_OPERATORS: dict[
    type[ast.operator], Callable[[int | float, int | float], int | float]
] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[
    type[ast.unaryop], Callable[[int | float], int | float]
] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MATH_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9_])[-+0-9(][-+0-9, .()*/%]*"
)


class ArithmeticError(ValueError):
    """An expression is invalid or exceeds the calculator's safe limits."""


class _ArithmeticEvaluator(ast.NodeVisitor):
    def visit_Expression(self, node: ast.Expression) -> int | float:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> int | float:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ArithmeticError("Only numeric constants are allowed.")
        return self._check(node.value)

    def visit_BinOp(self, node: ast.BinOp) -> int | float:
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ArithmeticError("That arithmetic operator is not supported.")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ArithmeticError("Powers are limited to an exponent magnitude of 12.")
        try:
            return self._check(operation(left, right))
        except (OverflowError, ZeroDivisionError, ValueError) as error:
            raise ArithmeticError(
                str(error) or "The expression cannot be evaluated."
            ) from error

    def visit_UnaryOp(self, node: ast.UnaryOp) -> int | float:
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ArithmeticError("That unary operator is not supported.")
        return self._check(operation(self.visit(node.operand)))

    def generic_visit(self, node: ast.AST) -> int | float:
        raise ArithmeticError(
            f"Unsupported expression element: {type(node).__name__}."
        )

    @staticmethod
    def _check(value: int | float) -> int | float:
        if isinstance(value, float) and not math.isfinite(value):
            raise ArithmeticError("The result is not finite.")
        if abs(value) > 1e100:
            raise ArithmeticError(
                "The result exceeds the calculator's safety limit."
            )
        return value


def calculate_expression(expression: str) -> int | float:
    """Evaluate arithmetic without eval(), imports, or arbitrary code."""
    if not expression or len(expression) > 256:
        raise ArithmeticError(
            "Expressions must contain between 1 and 256 characters."
        )
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ArithmeticError("The expression is not valid arithmetic.") from error
    if sum(1 for _ in ast.walk(parsed)) > 64:
        raise ArithmeticError("The expression is too complex.")
    return _ArithmeticEvaluator().visit(parsed)


def _extract_expressions(query: str) -> list[str]:
    candidates: list[str] = []
    for match in _MATH_CANDIDATE.finditer(query):
        candidate = match.group().strip().rstrip(" .").replace(",", "")
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", candidate):
            continue
        if re.fullmatch(r"\d{3}-\d{3}-\d{4}", candidate):
            continue
        if not any(symbol in candidate for symbol in "+-*/%"):
            continue
        try:
            ast.parse(candidate, mode="eval")
        except SyntaxError:
            continue
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _format_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    return format(value, ".12g")


def calculate_question(query: str) -> str | None:
    """Calculate arithmetic expressions embedded in a natural-language question."""
    expressions = _extract_expressions(query)
    if not expressions:
        return None

    results: list[str] = []
    for expression in expressions:
        try:
            result = calculate_expression(expression)
        except ArithmeticError as error:
            results.append(f"{expression} = Cannot calculate: {error}")
        else:
            results.append(f"{expression} = {_format_number(result)}")
    return "Calculated with Atlas's calculator:\n" + "\n".join(results)
