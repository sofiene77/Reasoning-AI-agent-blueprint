"""Deterministic arithmetic sample tool (AST-evaluated; never uses ``eval``)."""

from __future__ import annotations

import ast
import math

from pydantic import Field

from reasoning_agent.errors import ToolExecutionError
from reasoning_agent.schemas import StrictModel, ToolContext, ToolMetadata
from reasoning_agent.tools.base import BaseTool


class CalculatorInput(StrictModel):
    expression: str = Field(min_length=1, max_length=200)


class CalculatorOutput(StrictModel):
    value: float = Field(ge=-1e100, le=1e100)


class CalculatorTool(BaseTool[CalculatorInput, CalculatorOutput]):
    def __init__(self) -> None:
        super().__init__(
            name="calculator",
            description="Evaluate a basic arithmetic expression (+, -, *, /, //, %, bounded **).",
            input_model=CalculatorInput,
            output_model=CalculatorOutput,
            metadata=ToolMetadata(
                read_only=True,
                idempotent=True,
                requires_approval=False,
                timeout_seconds=2.0,
                max_retries=0,
            ),
        )

    async def _execute(self, arguments: CalculatorInput, context: ToolContext) -> CalculatorOutput:
        del context
        try:
            tree = ast.parse(arguments.expression, mode="eval")
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            raise ToolExecutionError(
                code="invalid_expression",
                message="Expression is not valid arithmetic syntax.",
            ) from None

        try:
            value = self._eval_node(tree.body, depth=0)
        except ToolExecutionError:
            raise
        except (ZeroDivisionError, ValueError, TypeError, OverflowError, RecursionError):
            raise ToolExecutionError(
                code="arithmetic_error",
                message="Expression could not be evaluated safely.",
                retryable=False,
            ) from None

        if not math.isfinite(value) or abs(value) > 1e100:
            raise ToolExecutionError(
                code="result_out_of_range",
                message="Expression result is non-finite or out of range.",
            )
        return CalculatorOutput(value=float(value))

    def _eval_node(self, node: ast.AST, *, depth: int) -> float:
        if depth > 12:
            raise ToolExecutionError(
                code="expression_too_complex",
                message="Expression nesting limit exceeded.",
            )
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise self._invalid_value_error()
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = self._eval_node(node.operand, depth=depth + 1)
            value = operand if isinstance(node.op, ast.UAdd) else -operand
        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, depth=depth + 1)
            right = self._eval_node(node.right, depth=depth + 1)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise self._domain_error("Division by zero is undefined.")
                value = left / right
            elif isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise self._domain_error("Floor division by zero is undefined.")
                value = float(left // right)
            elif isinstance(node.op, ast.Mod):
                if right == 0:
                    raise self._domain_error("Modulo by zero is undefined.")
                value = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > 20:
                    raise self._domain_error("Exponent magnitude exceeds the safe limit.")
                value = left**right
            else:
                raise self._domain_error("Operator is not supported.")
        else:
            raise self._domain_error("Only numeric literals and arithmetic operators are allowed.")

        if not math.isfinite(value) or abs(value) > 1e100:
            raise self._domain_error("Intermediate result exceeds the safe numeric range.")
        return value

    @staticmethod
    def _invalid_value_error() -> ToolExecutionError:
        return ToolExecutionError(
            code="invalid_constant",
            message="Only finite integer or float constants are allowed.",
        )

    @staticmethod
    def _domain_error(message: str) -> ToolExecutionError:
        return ToolExecutionError(code="domain_error", message=message)
