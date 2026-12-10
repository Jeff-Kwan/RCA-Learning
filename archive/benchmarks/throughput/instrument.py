"""Opt-in instrumentation in the benchmark process, never imported by the learner."""

from collections import Counter, defaultdict
from contextlib import contextmanager
import cProfile
from functools import wraps
import os
from pathlib import Path
import pstats
from time import process_time

from rca import approximate as approx, context, fitting, incremental, native
from rca.construction import family


class Monitor:
    def __init__(self):
        self.profiler = cProfile.Profile(timer=process_time)
        self.stack = []
        self.exclusive, self.inclusive, self.calls = Counter(), Counter(), Counter()
        self.origins = defaultdict(Counter)
        self.operations = defaultdict(Counter)
        self.native = defaultdict(Counter)
        self.memory = []
        self.undos = []
        self.origin = "unassigned"
        self.sketches, self.outputs = set(), set()
        self.promotion_trace = []
        self.previous = None

    @contextmanager
    def span(self, name):
        frame = [name, process_time(), 0.]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = process_time() - frame[1]
            self.stack.pop()
            self.inclusive[name] += elapsed
            self.exclusive[name] += elapsed - frame[2]
            self.calls[name] += 1
            if self.stack:
                self.stack[-1][2] += elapsed

    def patch(self, obj, name, replacement):
        original = getattr(obj, name)
        setattr(obj, name, replacement(original))
        self.undos.append((obj, name, original))

    def timed(self, obj, name, label):
        def wrap(original):
            @wraps(original)
            def wrapped(*args, **kwargs):
                with self.span(label):
                    return original(*args, **kwargs)
            return wrapped
        self.patch(obj, name, wrap)

    def install(self):
        mon = self

        def phase(original):
            @contextmanager
            def wrapped(budget, name):
                # Keep the clean counters intact. Exclusive aggregation uses a
                # separate stack so nested routines are attributed once.
                with original(budget, name), mon.span(name):
                    yield
            return wrapped

        def investigate(original):
            def wrapped(search, item):
                previous, mon.origin = mon.origin, item.kind
                t = process_time()
                try:
                    gain, outcome = original(search, item)
                    mon.origins[item.kind]["service_gain"] += gain
                    return gain, outcome
                finally:
                    mon.origins[item.kind]["services"] += 1
                    mon.origins[item.kind]["service_cpu"] += process_time() - t
                    mon.origin = previous
            return wrapped

        def fit(original):
            def wrapped(ctx, move):
                key = (mon.origin, family(move), move.method)
                stats = mon.operations[key]
                stage = "progressive" if any(frame[0] == "progressive_fitting" for frame in mon.stack) else "pilot"
                stats[stage + "_fit_calls"] += 1
                stats[stage + "_fit_rows"] += len(ctx.y)
                if stage == "pilot":
                    mon.sketches.add(move)
                now = process_time()
                try:
                    with mon.span(stage + "_fit_body"):
                        result = original(ctx, move)
                    if result is not None:
                        stats[stage + "_fit_returned_expression"] += 1
                        if stage == "pilot":
                            mon.outputs.add(result)
                    return result
                finally:
                    stats[stage + "_fit_cpu"] += process_time() - now
            return wrapped

        def compare(original):
            def wrapped(search, member, site, move, expression):
                stats = mon.operations[mon.origin, family(move), move.method]
                t = process_time()
                stats["verification_calls"] += 1
                mon.previous = None
                result = original(search, member, site, move, expression)
                stats["verification_cpu"] += process_time() - t
                checked = mon.previous
                if checked is not None:
                    stats["paired_comparisons"] += 1
                    stats["complete"] += int(checked.complete)
                    stats["comparative_rows"] += checked.observations
                    if not checked.complete:
                        stats["early_" + checked.decision] += 1
                if result is not None:
                    stats["beneficial_proposals"] += 1
                    stats["beneficial_delta_sum"] -= result.comparison.mean
                return result
            return wrapped

        def paired(original):
            def wrapped(*args, **kwargs):
                mon.previous = result = original(*args, **kwargs)
                return result
            return wrapped

        def observe(original):
            def wrapped(search, member, child, site, proposal, item):
                stats = mon.operations[item.kind, family(proposal.move), proposal.move.method]
                stats["accepted"] += 1
                stats["accepted_paired_objective_gain"] -= proposal.comparison.mean
                with mon.span("development_records"):
                    return original(search, member, child, site, proposal, item)
            return wrapped

        def execution(original):
            def wrapped(plan, observations, profile, probabilities):
                phase = mon.stack[-1][0] if mon.stack else "outside_phase"
                variant = "cost_profiled_native" if profile else "plain_native"
                with mon.span(variant):
                    result = original(plan, observations, profile, probabilities)
                stats = mon.native[phase + "/" + variant]
                result_values = result[0] if profile else result
                stats["calls"] += 1
                stats["input_rows"] += len(observations)
                stats["output_payload_bytes"] += result_values.nbytes
                return result
            return wrapped

        def lower(original):
            def wrapped(expr):
                phase = mon.stack[-1][0] if mon.stack else "outside_phase"
                mon.native[phase + "/lowering"]["calls"] += 1
                with mon.span("native_lowering"):
                    return original(expr)
            return wrapped

        def checkpoint(original):
            def wrapped(search, scheduled, *args, **kwargs):
                result = original(search, scheduled, *args, **kwargs)
                stats = {}
                for label, partition in [*(("fit", pair[0]) for pair in search.fit_partitions.values()),
                                         *(("comparison", part) for part in search.comparison_partitions.values())]:
                    stats[label] = stats.get(label, 0) + partition.payload
                pages = Path("/proc/self/statm")
                rss = int(pages.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") if pages.exists() else None
                mon.memory.append({"scheduled": scheduled, "cpu_seconds": search.cpu(),
                                   "program_bytes": result["score"]["size_bytes"], "rss_bytes": rss,
                                   "peak_rss_mib": approx.peak_rss(), "live_cache_payload": stats,
                                   "exclusive": dict(mon.exclusive), "calls": dict(mon.calls)})
                return result
            return wrapped

        self.patch(approx.SearchBudget, "phase", phase)
        self.patch(approx.ApproximateSearch, "investigate", investigate)
        self.patch(context.LocalRequirement, "fit", fit)
        self.patch(approx.ApproximateSearch, "compare", compare)
        self.patch(approx, "paired_compare", paired)
        self.patch(approx.ApproximateSearch, "observe", observe)
        self.patch(native.NativeProgram, "_call", execution)
        self.patch(approx.ApproximateSearch, "checkpoint", checkpoint)
        self.patch(native, "compile_native", lower)
        self.patch(approx, "compile_native", lower)
        self.timed(context.LocalRequirement, "quality", "ranking_prediction")
        self.timed(incremental._Scope, "signature", "signature_acquisition")
        self.timed(incremental.SemanticSignature, "fingerprint", "signature_fingerprint")
        self.timed(context.LocalRequirement, "key", "key_preparation")
        self.timed(context.LocalRequirement, "add_grouped", "grouped_statistics")
        self.timed(incremental.Partition, "estimated_cost", "static_cost_model")
        self.timed(approx.ApproximateSearch, "rotate", "cache_rotation")
        for name, label in (("softmax", "softmax"), ("categorical_loss", "cross_entropy"),
                            ("grouped_newton", "compiled_grouped_newton"), ("grouped_sums", "compiled_grouped_sums"),
                            ("fit_bins", "quantile_binning")):
            self.timed(fitting, name, label)
        self.started = process_time()
        self.profiler.enable()

    def stop(self):
        self.profiler.disable()
        self.elapsed = process_time() - self.started
        for obj, name, method in reversed(self.undos):
            setattr(obj, name, method)

    def record(self):
        stats = pstats.Stats(self.profiler)
        by_function = [
            {"path": path, "line": line, "function": function, "calls": calls,
             "self_cpu": own, "cumulative_cpu": cumulative}
            for (path, line, function), (_, calls, own, cumulative, _) in stats.stats.items()
        ]
        return {"cpu_seconds": self.elapsed, "exclusive": dict(self.exclusive),
                "inclusive": dict(self.inclusive), "calls": dict(self.calls), "checkpoints": self.memory,
                "unattributed_cpu": self.elapsed - sum(self.exclusive.values()),
                "native_dispatch": dict(self.native), "origins": dict(self.origins),
                "operations": {"/".join(key): dict(row) for key, row in self.operations.items()},
                "unique_sketches": len(self.sketches), "unique_fitted_expressions": len(self.outputs),
                "python_top_self": sorted(by_function, key=lambda row: -row["self_cpu"])[:45],
                "python_top_cumulative": sorted(by_function, key=lambda row: -row["cumulative_cpu"])[:45]}
