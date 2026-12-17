import ast
import builtins
import re
from pathlib import Path
import matplotlib
import pandas as pd

# Use a non-interactive backend because we are saving chart images
matplotlib.use("Agg")

ALLOWED_IMPORTS = {
    "pandas",
    "matplotlib.pyplot",
}

FORBIDDEN_NAMES = {
    "open",
    "eval",
    "exec",
    "compile",
    "input",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "vars",
    "breakpoint",
    "__import__",
    "subprocess",
    "socket",
    "os",
    "sys",
}

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "ValueError": ValueError,
    "zip": zip,
}


class ChartCodeValidator(ast.NodeVisitor):
    """AST visitor that enforces import and symbol restrictions."""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS:
                raise ValueError(
                    f"Disallowed import: '{alias.name}'. "
                    f"Allowed imports: {sorted(ALLOWED_IMPORTS)}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            raise ValueError("Relative or empty imports are not allowed.")

        if node.module == "matplotlib":
            for alias in node.names:
                if alias.name != "pyplot":
                    raise ValueError(
                        f"Disallowed import: 'from matplotlib import {alias.name}'."
                    )
        elif node.module not in ALLOWED_IMPORTS:
            raise ValueError(
                f"Disallowed import from '{node.module}'. "
                f"Allowed imports: {sorted(ALLOWED_IMPORTS)}"
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            raise ValueError(f"Disallowed identifier: '{node.id}'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in FORBIDDEN_NAMES or node.attr.startswith("__"):
            raise ValueError(f"Disallowed attribute access: '{node.attr}'")
        self.generic_visit(node)


def restricted_import(
    name: str,
    globals: dict | None = None,
    locals: dict | None = None,
    fromlist: tuple = (),
    level: int = 0,
):
    """Allow importing only pandas and matplotlib.pyplot."""
    if level != 0:
        raise ImportError("Relative imports are not allowed.")

    if name == "matplotlib" and fromlist and all(item == "pyplot" for item in fromlist):
        return builtins.__import__(name, globals, locals, fromlist, level)

    if name in ALLOWED_IMPORTS:
        return builtins.__import__(name, globals, locals, fromlist, level)

    raise ImportError(
        f"Import of '{name}' is blocked. Allowed imports: {sorted(ALLOWED_IMPORTS)}"
    )


def extract_python_code(response: str) -> str:
    """
    Extract Python code from <execute_python> tags if present,
    or fall back to markdown code fences / raw code.
    """
    match = re.search(
        r"<execute_python>([\s\S]*?)</execute_python>",
        response,
    )
    if match:
        return match.group(1).strip()

    fence_match = re.search(
        r"```(?:python)?\s*([\s\S]*?)```",
        response,
    )
    if fence_match:
        return fence_match.group(1).strip()

    return response.strip()


def validate_chart_code(code: str) -> ast.Module:
    """Parse Python code into an AST and validate it against safety rules."""
    tree = ast.parse(code)
    validator = ChartCodeValidator()
    validator.visit(tree)
    return tree


def execute_generated_code(
    code: str,
    df: pd.DataFrame,
    output_path: str,
) -> Path:
    """
    Validate and execute generated Matplotlib code in a restricted context,
    then verify that the output chart image exists.
    """
    tree = validate_chart_code(code)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    restricted_builtins = dict(SAFE_BUILTINS)
    restricted_builtins["__import__"] = restricted_import

    execution_context = {
        "__builtins__": restricted_builtins,
        "df": df.copy(),
    }

    try:
        exec(
            compile(tree, "<generated_chart>", "exec"),
            execution_context,
            execution_context,
        )
    finally:
        import matplotlib.pyplot as plt
        plt.close("all")

    if not output_file.exists():
        raise RuntimeError(
            f"Chart execution finished, but output file was not created: {output_file}"
        )

    return output_file
