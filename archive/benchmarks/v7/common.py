"""Native program structure accounting retained by the v8 study."""

from pathlib import Path

from rca.representation import subterms

COST = Path("results/v6/cost_model.json")


def structure(node):
    nodes = subterms(node)
    branches = [n for n in nodes if n.op == "choose"]
    return {"nodes": len(nodes), "conditional_count": len(branches),
            "predicates": len({n.args[0] for n in branches}),
            "nested_conditionals": sum(any(child.op == "choose" for branch in n.args[1:] for child in subterms(branch))
                                       for n in branches),
            "lookup_count": sum(n.op == "lookup" for n in nodes),
            "affine_count": sum(n.op == "affine" for n in nodes),
            "operator_counts": {op: sum(n.op == op for n in nodes) for op in sorted({n.op for n in nodes})}}

