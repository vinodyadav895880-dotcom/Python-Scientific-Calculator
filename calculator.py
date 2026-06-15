
"""Scientific calculator module.

Supports arithmetic, trigonometry, conversions, and basic scientific functions.
"""

import argparse
import ast
import math
import operator
from typing import Any, Dict

PI = math.pi


# Basic arithmetic operations

def add(x: float, y: float) -> float:
    """Add two numbers."""
    return x + y


def subtract(x: float, y: float) -> float:
    """Subtract two numbers."""
    return x - y


def multiply(x: float, y: float) -> float:
    """Multiply two numbers."""
    return x * y


def divide(x: float, y: float) -> float:
    """Divide two numbers. Raises ValueError on division by zero."""
    if y == 0:
        raise ValueError("Division by zero is not allowed.")
    return x / y


# Angle conversion helpers

def degrees_to_radians(degrees: float) -> float:
    return math.radians(degrees)


def radians_to_degrees(radians: float) -> float:
    return math.degrees(radians)

# Trigonometric functions

def sin_radians(value: float) -> float:
    return math.sin(value)


def cos_radians(value: float) -> float:
    return math.cos(value)


def tan_radians(value: float) -> float:
    return math.tan(value)


def sin_degrees(value: float) -> float:
    return math.sin(degrees_to_radians(value))


def cos_degrees(value: float) -> float:
    return math.cos(degrees_to_radians(value))


def tan_degrees(value: float) -> float:
    return math.tan(degrees_to_radians(value))

# Additional scientific functions

def power(base: float, exponent: float) -> float:
    return math.pow(base, exponent)


def square_root(value: float) -> float:
    if value < 0:
        raise ValueError("Square root of a negative number is not allowed.")
    return math.sqrt(value)


def natural_log(value: float) -> float:
    if value <= 0:
        raise ValueError("Natural logarithm is defined for positive numbers only.")
    return math.log(value)


def log_base_10(value: float) -> float:
    if value <= 0:
        raise ValueError("Logarithm base 10 is defined for positive numbers only.")
    return math.log10(value)


def exponential(value: float) -> float:
    return math.exp(value)


def factorial(value: int) -> int:
    if value < 0:
        raise ValueError("Factorial is defined for non-negative integers only.")
    return math.factorial(value)


def reciprocal(value: float) -> float:
    if value == 0:
        raise ValueError("Reciprocal of zero is not defined.")
    return 1.0 / value


def absolute(value: float) -> float:
    return abs(value)


def round_value(value: float, ndigits: int = 0) -> float:
    return round(value, ndigits)

# Safe expression evaluation

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_ALLOWED_NAMES: Dict[str, Any] = {
    "pi": PI,
    "e": math.e,
    "sin": sin_radians,
    "cos": cos_radians,
    "tan": tan_radians,
    "sin_deg": sin_degrees,
    "cos_deg": cos_degrees,
    "tan_deg": tan_degrees,
    "deg2rad": degrees_to_radians,
    "rad2deg": radians_to_degrees,
    "sqrt": square_root,
    "pow": power,
    "exp": exponential,
    "ln": natural_log,
    "log": log_base_10,
    "abs": absolute,
    "fact": factorial,
    "recip": reciprocal,
    "round": round_value,
}


def _evaluate_node(node: ast.AST) -> float:
    if isinstance(node, ast.Num):
        return node.n

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_node(node.operand)
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](operand)

    if isinstance(node, ast.Name):
        if node.id not in _ALLOWED_NAMES:
            raise ValueError(f"Unknown identifier: {node.id}")
        return _ALLOWED_NAMES[node.id]

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are allowed.")
        func_name = node.func.id
        if func_name not in _ALLOWED_NAMES:
            raise ValueError(f"Function '{func_name}' is not allowed.")
        func = _ALLOWED_NAMES[func_name]
        args = [_evaluate_node(arg) for arg in node.args]
        return func(*args)

    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def evaluate_expression(expression: str) -> float:
    """Evaluate a calculator expression safely."""
    expression = expression.strip()
    if not expression:
        raise ValueError("Expression cannot be empty.")
    parsed = ast.parse(expression, mode="eval")
    return _evaluate_node(parsed.body)

# Command-line interface

def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scientific calculator supporting arithmetic, trigonometry, and conversions."
    )
    parser.add_argument(
        "expression",
        nargs="*",
        help="Mathematical expression to evaluate, for example: 2 + 2, sin(pi / 2), cos_deg(180).",
    )
    parser.add_argument(
        "--mode",
        choices=["rad", "deg"],
        default="rad",
        help="Choose the default angle mode for trigonometric functions when using sin/cos/tan.",
    )
    return parser


def format_result(result: Any) -> str:
    if isinstance(result, float):
        return f"{result:.12g}"
    return str(result)


def interactive_prompt(default_mode: str = "rad") -> None:
    print("Scientific Python Calculator")
    print("Type 'exit' or 'quit' to end.")
    print("Use pi, e, sin, cos, tan, sin_deg, cos_deg, tan_deg, sqrt, ln, log, pow, fact.")
    while True:
        expression = input(f"[{default_mode}] > ").strip()
        if expression.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not expression:
            continue

        if default_mode == "deg":
            expression = expression.replace("sin(", "sin_deg(")
            expression = expression.replace("cos(", "cos_deg(")
            expression = expression.replace("tan(", "tan_deg(")

        try:
            result = evaluate_expression(expression)
            print(format_result(result))
        except Exception as exc:
            print(f"Error: {exc}")


def main() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args()

    if not args.expression:
        interactive_prompt(args.mode)
        return

    expression = " ".join(args.expression)
    if args.mode == "deg":
        expression = expression.replace("sin(", "sin_deg(")
        expression = expression.replace("cos(", "cos_deg(")
        expression = expression.replace("tan(", "tan_deg(")

    try:
        result = evaluate_expression(expression)
        print(format_result(result))
    except Exception as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

