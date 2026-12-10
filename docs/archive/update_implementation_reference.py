"""Refresh or check the source-derived portion of IMPLEMENTATION.md."""

import argparse
import ast
from hashlib import sha256
from os.path import relpath
from pathlib import Path


DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
REFERENCE = DOCS / "IMPLEMENTATION.md"
BEGIN = "<!-- BEGIN GENERATED SOURCE INVENTORY -->"
END = "<!-- END GENERATED SOURCE INVENTORY -->"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def markdown_cell(value):
    return value.replace("|", r"\|").replace("\n", " ")


def inline_code(value):
    delimiter = "``" if "`" in value else "`"
    return f"{delimiter}{markdown_cell(value)}{delimiter}"


def declarations(node, prefix=""):
    """Yield qualified class and function names, including local helpers."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, *FUNCTIONS)):
            name = prefix + child.name
            yield name, child
            yield from declarations(child, name + ".")
        elif isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
            yield from declarations(child, prefix)


def signature(name, node):
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(base) for base in node.bases]
        return f"class {name}({', '.join(bases)})" if bases else f"class {name}"
    text = f"{name}({ast.unparse(node.args)})"
    if node.returns is not None:
        text += " -> " + ast.unparse(node.returns)
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id in {"property", "classmethod", "staticmethod"}:
            text = f"@{decorator.id} {text}"
    return f"async {text}" if isinstance(node, ast.AsyncFunctionDef) else text


def first_line(node):
    doc = ast.get_docstring(node)
    return markdown_cell(doc.splitlines()[0]) if doc else ""


def module_section(path, level):
    relative = path.relative_to(ROOT).as_posix()
    source = path.read_bytes()
    tree = ast.parse(source, filename=relative)
    link = relpath(path, DOCS).replace(" ", "%20")
    version = sha256(source).hexdigest()[:12]
    parts = [f"{'#' * level} [{inline_code(relative)}]({link})", "",
             f"Source fingerprint `{version}`."]
    if summary := first_line(tree):
        parts.extend(("", summary))
    rows = sorted(declarations(tree), key=lambda member: member[1].lineno)
    if rows:
        parts.extend(("", "| Declaration | Source | Summary |", "| --- | --- | --- |"))
        for name, node in rows:
            line = node.lineno
            parts.append(f"| {inline_code(signature(name, node))} | [L{line}]({link}#L{line}) | {first_line(node)} |")
    else:
        parts.extend(("", "This module declares no functions or classes."))
    return "\n".join(parts)


def inventory():
    """Group maintained and historical Python sources for navigation."""
    benchmarks = ROOT / "benchmarks"
    current = sorted((benchmarks / "v85").glob("*.py"))
    shared = sorted(benchmarks.glob("*.py")) + sorted((benchmarks / "mnist").glob("*.py"))
    historic = sorted(set(benchmarks.rglob("*.py")) - set(current) - set(shared))
    sections = ["### Learner, execution and language"]
    sections.extend(module_section(path, 4) for path in sorted((ROOT / "archive" / "rca").glob("*.py")))
    for label, paths in (
        ("Current v8.5 benchmark scripts", current),
        ("Shared and older standard benchmark tools", shared),
        ("Historical versioned benchmark scripts", historic),
    ):
        sections.append(f"### {label}\n\n<details>\n<summary>Show {len(paths)} Python modules</summary>")
        sections.extend(module_section(path, 4) for path in paths)
        sections.append("</details>")
    return "\n\n".join(sections)


def render(document):
    if document.count(BEGIN) != 1 or document.count(END) != 1:
        raise ValueError("Expected one generated source inventory block")
    before, rest = document.split(BEGIN, 1)
    _, after = rest.split(END, 1)
    return f"{before}{BEGIN}\n\n{inventory()}\n\n{END}{after}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report stale content without writing")
    args = parser.parse_args()
    current = REFERENCE.read_text(encoding="utf-8")
    expected = render(current)
    if args.check:
        if expected != current:
            parser.exit(1, f"{REFERENCE.name} is stale. Run python docs/update_implementation_reference.py.\n")
        print(f"{REFERENCE.name} matches the source tree.")
    elif expected != current:
        REFERENCE.write_text(expected, encoding="utf-8")


if __name__ == "__main__":
    main()
