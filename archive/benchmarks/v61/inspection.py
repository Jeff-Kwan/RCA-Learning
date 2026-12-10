"""Inspect actual learned expressions and the native programs they lower to."""

from collections import Counter, defaultdict
from statistics import median
from time import perf_counter
from pathlib import Path

import numpy as np

from benchmarks.records import digest, read_json, write_json
from rca import native
from rca.representation import Expr, evaluate, from_data, replace, subterms, term, to_data


def walk(node, depth=1):
    yield node, depth
    for arg in node.args:
        if isinstance(arg, Expr):
            yield from walk(arg, depth + 1)


def additive(node):
    if node.op != "combine":
        return [node]
    return additive(node.args[0]) + additive(node.args[1])


def skeleton(node):
    return (node.op, *(skeleton(arg) for arg in node.args if isinstance(arg, Expr)))


def named_shape(node):
    children = ", ".join(named_shape(arg) for arg in node.args if isinstance(arg, Expr))
    return f"{node.op}({children})" if children else node.op


def storage(plan):
    slots = defaultdict(set)
    for op, dst, a, b, c, _ in plan.instructions:
        width = plan.widths[dst] or 1
        if op == native.LOOKUP:
            slots["lookup"].update(range(b, b + width * (c + 1)))
        elif op == native.CONSTANT:
            slots["constant"].update(range(a, a + width))
        elif op in (native.KEY, native.THRESHOLD):
            slots["key_edges"].update(range(b, b + (c if op == native.KEY else 1)))
    uses = Counter(i for ids in slots.values() for i in ids)
    storage_bytes = {key: 8 * sum(uses[i] == 1 for i in ids) for key, ids in slots.items()}
    storage_bytes["shared_pool"] = 8 * sum(n > 1 for n in uses.values())
    storage_bytes["other_pool"] = 8 * (len(plan.pool) - len(uses))
    return {**storage_bytes, "instructions": plan.instructions.nbytes,
            "register_widths": plan.widths.nbytes, "plan_metadata": 16}


def structure(node):
    plan = native.compile_native(node)
    occurrences = list(walk(node))
    unique = subterms(node)
    tables = [n for n in unique if n.op == "lookup"]
    key_patterns = Counter(named_shape(table.args[0]) for table in tables)
    rects = [n.args for n in unique if n.op == "rect"]
    terms = additive(node)
    return {"root": node.op, "unique_nodes": len(unique), "occurrences": len(occurrences),
            "ops_unique": Counter(n.op for n in unique), "ops_occurrences": Counter(n.op for n, _ in occurrences),
            "shared_top": [{"op": n.op, "occurrences": count} for n, count in
                           Counter(n for n, _ in occurrences).most_common(12) if count > 1],
            "expression_depth_max": max(d for _, d in occurrences),
            "expression_depth_median_occurrence": median(d for _, d in occurrences),
            "component_depth_median": median(max(d for _, d in walk(n)) for n in terms),
            "conditional_occurrences": sum(n.op in ("choose", "both", "either", "select") for n, _ in occurrences),
            "nested_lookup_count": sum(any(n.op == "lookup" for n in subterms(t.args[0])) for t in tables),
            "tables": [{"kind": t.kind, "width": t.width, "fitted_rows": len(t.args[1]), "default_rows": 1,
                        "key_shape": named_shape(t.args[0])} for t in tables],
            "key_shapes": key_patterns, "rectangles": rects, "additive_terms": len(terms),
            "unique_lookup_terms": len(set(terms) & set(tables)),
            "native_instruction_count": len(plan.instructions), "native_registers": len(plan.widths),
            "native_working_width": plan.working_width,
            "native_op_counts": Counter(native.OPS[op] for op in plan.instructions[:, 0]),
            "native_bytes": int(plan.size_bytes), "storage_bytes": storage(plan)}


def active(node, image):
    """One-row explanation with native-equivalent lazy routes."""
    result = []
    values = {}

    def visit(part):
        if part in values:
            return
        if part.op in ("choose", "select", "both", "either"):
            guard = part.args[0]
            visit(guard)
            yes = bool(values[guard][0])
            if part.op in ("choose", "select"):
                visit(part.args[1 if yes else 2])
            elif yes == (part.op == "both"):
                visit(part.args[1])
        else:
            for arg in part.args:
                if isinstance(arg, Expr):
                    visit(arg)
        value = evaluate(part, image)
        values[part] = value
        row = value[0].tolist()
        key = int(values[part.args[0]][0]) if part.op == "lookup" else None
        if part.op in ("lookup", "choose", "select", "threshold", "rect", "key", "pair_key", "at",
                       "lt", "add", "absdiff", "minimum", "sub", "both", "either", "xor"):
            result.append({"operator": part.op, "key_or_table_row": key, "value": row, "expression": to_data(part)})
        return row

    visit(node)
    return result


def trace_predictions(root, observations, teacher):
    images, ground = observations.images, observations.labels
    plan = native.compile_native(root)
    baseline = plan.run(images)
    predicted = baseline.argmax(axis=1)
    m = teacher.argmax(axis=1)
    examples = {}
    for name, condition in (("correct_both", (predicted == ground) & (m == ground)),
                            ("rca_error", (predicted != ground) & (m == ground)),
                            ("teacher_error", (predicted == ground) & (m != ground)),
                            ("both_wrong", (predicted != ground) & (m != ground))):
        candidates = np.flatnonzero(condition)
        if len(candidates):
            examples[name] = int(candidates[0])
    terms = additive(root)
    details = []
    for description, index in examples.items():
        image = images[index:index + 1]
        cumulative = np.zeros(baseline.shape[1])
        contributions = []
        truth, pred = int(ground[index]), int(predicted[index])
        alternative = pred
        if truth == pred:
            alternative = int(np.argsort(baseline[index])[-2])
        for i, node in enumerate(terms):
            scores = evaluate(node, image)[0]
            cumulative += scores
            contributions.append({"term": i, "score_contribution": scores.tolist(),
                                  "margin_contribution": float(scores[truth] - scores[alternative]),
                                  "running_scores": cumulative.tolist(), "active_computations": active(node, image)})
        details.append({"case": description, "index": index, "truth": truth, "prediction": pred,
                        "teacher": int(m[index]), "margin_class": alternative, "scores": baseline[index].tolist(),
                        "teacher_probabilities": teacher[index].tolist(), "contributions": contributions})
    interventions = []
    targets = np.eye(baseline.shape[1])[ground]

    def correct_and_loss(logits):
        centered = logits - logits.max(axis=1, keepdims=True)
        loss = np.mean(np.log(np.exp(centered).sum(axis=1)) - np.sum(targets * centered, axis=1))
        return np.mean(logits.argmax(axis=1) == ground), float(loss)

    base_accuracy, base_loss = correct_and_loss(baseline)
    for i, node in enumerate(terms):
        dropped = baseline - native.compile_native(node).run(images)
        accuracy, loss = correct_and_loss(dropped)
        interventions.append({"component": i, "op": node.op, "delta_accuracy": float(accuracy - base_accuracy),
                              "delta_loss": loss - base_loss})
    return details, interventions, [to_data(t) for t in terms]


def native_timing(plan, images, count):
    """Median warm timing of the wrapper and kernel on the same input."""
    images = images[:count].copy()
    readonly = images.view()
    readonly.flags.writeable = False
    stride = images.shape[-1]
    x = images.reshape(count, -1)
    repeats = 120 if count == 1 else 12
    kernel = lambda softmax: native._execute(x, stride, plan.instructions, plan.pool, plan.widths,
                                            plan.result, plan.working_width, native._costs, False, softmax)
    segments = {"full_prediction": lambda: plan.predict(images), "read_only_input": lambda: plan.predict(readonly),
                "kernel_with_softmax": lambda: kernel(True), "kernel_scores": lambda: kernel(False),
                "zero_row_kernel_call": lambda: native._execute(x[:0], stride, plan.instructions, plan.pool,
                    plan.widths, plan.result, plan.working_width, native._costs, False, False),
                "input_view_and_copy": lambda: np.ascontiguousarray(readonly.reshape(count, -1)).copy()}
    record = {}
    for name, fn in segments.items():
        fn()
        estimates = []
        for _ in range(5):
            start = perf_counter()
            for _ in range(repeats):
                fn()
            estimates.append(1e6 * (perf_counter() - start) / (repeats * count))
        record[name] = median(estimates)
    _, record["estimated"] = plan.run(images, profile=True)
    return record


def calibration(output, images):
    records = []
    for arm in ("baseline", "direct", "no-corrections", "direct60"):
        for h in read_json(output / arm / "history.json"):
            root = from_data(h["program"])
            if h["scheduled"] not in (0., 2., 5., 10., 20., 30., 60.):
                continue
            plan = native.compile_native(root)
            records.append({"program": f"{arm}/{h['scheduled']}", "bytes": plan.size_bytes,
                            "single": native_timing(plan, images, 1),
                            "batch_128": native_timing(plan, images, 128)})
    # A real split that the family contest refitted on the training partition.
    for case in read_json(output / "competition.json")[:2]:
        splits = case["families"]["split"]["finalists"]
        if splits:
            original = from_data(case["program"])
            expression = from_data(splits[0]["replacement"])
            plan = native.compile_native(replace(original, tuple(case["site"]), expression))
            records.append({"program": f"fair_split/{case['scheduled']}/{case['site']}", "bytes": plan.size_bytes,
                            "single": native_timing(plan, images, 1), "batch_128": native_timing(plan, images, 128)})
    return records



def segmented_cost(output, images):
    """Microbench paired plans and route cohorts on development observations."""
    model = from_data(read_json(output / "direct" / "model.json")["program"])
    first = additive(model)[0]
    # The arithmetic identity preserves the observed key but keeps the two
    # computation paths structurally distinct in the lowered plan.
    key, table, default = first.args
    source, edges = key.args
    duplicate = term("lookup", term("key", term("add", source, term("const", 0)), edges), table, default)
    cases = {
        "constant": term("scores", (0.,) * model.width),
        "one_fitted_lookup": first,
        "shared_lookup_twice": term("combine", first, first),
        "two_equivalent_lookup_paths": term("combine", first, duplicate),
        "direct_full": model,
    }
    records = {name: {str(n): native_timing(native.compile_native(expr), images, n) for n in (1, 128)}
               for name, expr in cases.items()}
    first_case = read_json(output / "competition.json")[0]
    split = from_data(first_case["families"]["split"]["finalists"][0]["replacement"])
    predicate = evaluate(split.args[0], images)
    plan = native.compile_native(split)
    records["learned_split_routes"] = {str(side): {
        "rows": int(np.sum(predicate == side)),
        **native_timing(plan, images[predicate == side], 128),
    } for side in (False, True)}
    return records


def archived_model(arm):
    directory = Path("results/v6") / arm
    manifest = read_json(directory / "frozen.json")
    for name, checksum in manifest["files"].items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Historical record checksum changed at {directory / name}")
    return from_data(read_json(directory / "model.json")["program"])


def acquired_analysis(output, history):
    archive = read_json(output / "acquisition" / "library.json")
    profiles = {item["unit"]: item["metrics"]["validation"] for item in (
        record["training"] | {"unit": record["unit"]} for record in history)}
    transfer = from_data(read_json(output / "transfer" / "model.json")["program"])
    active_counts = Counter(n for n, _ in walk(transfer))
    plan_nodes = set(subterms(transfer))
    transfer_edits = read_json(output / "transfer" / "edits.json")
    used = Counter(from_data(e["term"]) for edit in transfer_edits for e in edit["cross_task_reuse"])
    result = []
    for entry in archive:
        node = from_data(entry["term"])
        unit = int(entry["task"].split("_")[-1])
        result.append(entry | {"operator": node.op, "originating_validation": profiles[unit],
                              "standalone_native_bytes": native.compile_native(node).size_bytes,
                              "accepted_edit_reuse_events": used[node],
                              "retained_occurrences": active_counts[node], "retained_in_final": node in plan_nodes})
    return result


def abstraction(models, archive):
    rows = {}
    for name, roots in models.items():
        unique, occurrences = set(), Counter()
        for root in roots:
            occurrences.update(n for n, _ in walk(root))
            unique.update(subterms(root))
        shapes = defaultdict(list)
        for n in unique:
            if n.op in ("key", "rect", "lookup", "threshold", "combine"):
                shapes[skeleton(n)].append(n)
        sizes = Counter((n.args[2] - n.args[0], n.args[3] - n.args[1]) for n in unique if n.op == "rect")
        rows[name] = {"duplicate_occurrences": sum(occurrences.values()) - len(unique),
                      "shape_counts": {named_shape(nodes[0]): len(nodes) for nodes in shapes.values() if len(nodes) > 1},
                      "extent_counts": {f"{h}x{w}": n for (h, w), n in sizes.most_common()},
                      "paired_key_strides": Counter(n.args[2] for n in unique if n.op == "pair_key")}
    rows["cost_model"] = {"existing_instruction_bytes": 24, "rectangle_four_operand_bytes": 16,
                          "proposed_call_bytes_lower_bound_with_four_native_operands": 24,
                          "minimum_definition_bytes_at_same_instruction_width": 24,
                          "parameterized_calls_can_share_execution_only_with_equal_arguments": True}
    return rows


def inspect(output, observations, probabilities):
    all_structure, developmental, traces, components, deletions = {}, {}, {}, {}, {}
    models = {}
    for arm in ("direct", "distill", "transfer"):
        learned = from_data(read_json(output / arm / "model.json")["program"])
        models[arm] = [learned]
        archival = archived_model(arm)
        all_structure[arm] = {"v61": structure(learned), "archived_v6": structure(archival)}
        developmental[arm] = [{"time": h["wall_seconds"], "scheduled": h["scheduled"], "score": h["score"],
                               "validation": h["validation"], "accepted": h["accepted"],
                               "architecture": structure(from_data(h["program"]))}
                              for h in read_json(output / arm / "history.json")]
        traces[arm], deletions[arm], components[arm] = trace_predictions(learned, observations, probabilities)
    acquired = acquired_analysis(output, read_json(output / "acquisition" / "history.json"))
    models["acquired_library"] = [from_data(item["term"]) for item in acquired]
    records = {"structure": all_structure, "development": developmental, "prediction_traces": traces,
               "components": components, "component_removals": deletions, "acquired_functions": acquired,
               "abstraction": abstraction(models, acquired), "cost_calibration": calibration(output, observations.images)}
    for name, payload in records.items():
        write_json(output / f"{name}.json", payload)
