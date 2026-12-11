import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.objectives.categorical import CategoricalRequirement, cross_entropy
from v9_py.src.plugins import Argument, Definition, PrimitivePlugin
from v9_py.src.primitives.image import COORDINATE, IMAGE, PIXEL, PIXEL_READ, RECTANGLE, RECT_SUM, SIDE, directed_rectangles
from v9_py.src.primitives.scores import (
    ADD, BIN, CLASSES, CORRECTION, EDGES, KEY, LOOKUP, SCORES, TABLE, bin_codes, fit_bins,
)
from v9_py.src.policies import LearningPolicies
from v9_py.src.representation import (
    Application, Assessment, Context, Hypothesis, Input, Observations, ObservationScope, Pullback,
    RequirementEvidence, Value,
)
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.tasks.mnist import LANGUAGE, declare_task, load_model, predict, save_model


class MnistPluginTests(unittest.TestCase):
    def setUp(self):
        self.costs = json.loads(
            Path(__file__).resolve().parents[1].joinpath("tasks/mnist-costs.json").read_bytes())

    def test_pixel_read_aligns_routed_rows_and_rejects_bad_coordinates(self):
        x = np.zeros((4, SIDE, SIDE), dtype=np.uint8)
        x[:, 27, 3] = [6, 9, 2, 4]
        data = Observations(ObservationScope("fit", (10, 15, 20, 25)), x, None)
        computation = Computation(Language.assemble(LANGUAGE), IMAGE)
        read = Application(PIXEL_READ, (Input(IMAGE), Value(COORDINATE, (27, 3))), PIXEL)
        out = computation.evaluate(read, data, ObservationScope("fit", (25, 15)))
        self.assertEqual(out.scope.rows, (25, 15))
        np.testing.assert_array_equal(out.values, [4, 9])
        invalid = Application(PIXEL_READ, (Input(IMAGE), Value(COORDINATE, (28, 3))), PIXEL)
        with self.assertRaises(ValueError):
            computation.validate(invalid)

    def test_quantile_boundary_and_lookup_fallback(self):
        pixels = np.array([0] * 25 + [20] * 7, dtype=np.uint8)
        edges, codes = fit_bins(pixels)
        self.assertEqual(edges[0], 10.)
        np.testing.assert_array_equal(codes, bin_codes(pixels, edges))
        np.testing.assert_array_equal(bin_codes(np.array([9, 10, 11], dtype=np.uint8), (10.,)), [0, 1, 1])
        computation = Computation(Language.assemble(LANGUAGE), KEY)
        row, fallback = (2.,) * CLASSES, (-1.,) * CLASSES
        lookup = Application(LOOKUP, (Input(KEY), Value(TABLE, (row,)), Value(SCORES, fallback)), CORRECTION)
        data = Observations(ObservationScope("fit"), np.array([-1, 0, 1], dtype=np.int8), None)
        np.testing.assert_array_equal(computation.evaluate(lookup, data).values, [fallback, row, fallback])

    def test_stable_loss_and_centered_supported_corrections(self):
        q = np.eye(CLASSES)[[0, 1]]
        logits = np.vstack((np.full(CLASSES, 1e9), np.arange(CLASSES) * 1e3))
        np.testing.assert_allclose(cross_entropy(logits, q), [np.log(CLASSES), 8000.])
        targets = np.eye(CLASSES)[[0] * 8 + [1]]
        requirement = CategoricalRequirement(ObservationScope("fit"), targets)
        keys = np.array([0] * 8 + [1])
        offsets = np.zeros_like(targets)
        rows = requirement.correction_fitter(offsets)(keys, 2, min_support=8)
        np.testing.assert_allclose(rows.sum(axis=1), 0., atol=1e-14)
        np.testing.assert_array_equal(rows[1], np.zeros(CLASSES))
        self.assertLess(requirement.loss(offsets + rows[keys]).mean(), requirement.loss(offsets).mean())

    def _learn(self, reverse=False):
        x = np.zeros((32, SIDE, SIDE), dtype=np.uint8)
        labels = np.arange(len(x)) % 2
        x[:, 0, 0] = labels * 255
        one_hot = np.eye(CLASSES, dtype=np.float32)
        task = declare_task((x, x.copy()),
            (one_hot[labels], one_hot[1 - labels if reverse else labels]), Budget(work=8), self.costs)
        engine = RCA(task)
        return x, task, engine, engine.run()

    def test_verified_correction_commits_and_model_reloads(self):
        x, task, engine, state = self._learn()
        self.assertGreater(state.revision, 0)
        self.assertEqual(state.program.definition, ADD)
        before = predict(engine.computation, task.initial_program, x)
        after = predict(engine.computation, state.program, x)
        self.assertLess(cross_entropy(after, task.verification.targets).mean(),
                        cross_entropy(before, task.verification.targets).mean())
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.json"
            save_model(model, state.program, engine.computation)
            computation, program = load_model(model)
            np.testing.assert_array_equal(predict(computation, program, x), after)

    def test_fit_improvement_can_lose_whole_program_verification(self):
        x, task, engine, state = self._learn(reverse=True)
        before = predict(engine.computation, task.initial_program, x)
        np.testing.assert_array_equal(predict(engine.computation, state.program, x), before)
        assessment = next(item for item in state.evidence if isinstance(item, Assessment)
                          and isinstance(item.root, Application) and item.root.definition == ADD)
        self.assertGreater(assessment.rank, assessment.incumbent_rank)
        fitted = predict(engine.computation, assessment.root, x)
        self.assertLess(cross_entropy(fitted, task.fit.targets).mean(),
                        cross_entropy(before, task.fit.targets).mean())

    def test_contextual_priority_replays_on_aligned_pilot_rows(self):
        x, task, _, learned = self._learn()
        fit_x = np.tile(x, (20, 1, 1))
        fit_x[:, 0, 1] = 255 - fit_x[:, 0, 0]
        fit_y = np.tile(task.fit.targets, (20, 1))
        fit = Observations(ObservationScope("fit", tuple(range(5, 5 + 3 * len(fit_x), 3))), fit_x, fit_y)

        class InitializeOnly(LearningPolicies):
            def investigations(self, state, task):
                return ()

        task = replace(task, fit=fit, initial_program=learned.program)
        engine = RCA(task, policies=InitializeOnly())
        state = engine.run()
        pixel = Application(PIXEL_READ, (Input(IMAGE), Value(COORDINATE, (0, 1))), PIXEL)

        def check_rank(path, replacement):
            source = engine.task.fit
            context = Context(state.revision, path)
            requirement = engine.derive_requirement(context, source.scope)
            behavior = engine.observe(replacement, source.scope)
            evidence = RequirementEvidence(requirement, (context, source), behavior)
            sample, positions = engine.sample_priority(evidence, context)
            self.assertEqual(len(positions), 512)
            self.assertEqual(tuple(source.scope.rows[i] for i in positions), sample.behavior.scope.rows)
            program = engine.computation.substitute(state.program, path, replacement)
            full = engine.computation.evaluate(program, source).values
            expected = cross_entropy(full[list(positions)], source.targets[list(positions)]).mean()
            self.assertAlmostEqual(sample.requirement.priority_rank(sample.behavior)[0], expected)
            return sample.behavior.scope

        computation = engine.computation
        with patch.object(computation, "select_observations", wraps=computation.select_observations) as select:
            scope = check_rank((1, 0, 0), pixel)
            check_rank((0,), task.initial_program)
            state.program = computation.substitute(state.program, (0,), Value(SCORES, (0.,) * CLASSES))
            state.revision += 1
            check_rank((1, 0, 0), pixel)

            new_fit = replace(fit, targets=fit.targets[::-1].copy())
            engine.task = replace(engine.task, fit=new_fit)
            check_rank((1, 0, 0), pixel)
            reversed_scope = ObservationScope(scope.partition, scope.rows[::-1])
            with patch.object(task.objective, "priority_scope", return_value=reversed_scope):
                self.assertEqual(check_rank((1, 0, 0), pixel), reversed_scope)

        selections = [call.args[:2] for call in select.call_args_list if call.args[0] in (fit, new_fit)
                      and call.args[1] != fit.scope]
        self.assertEqual(selections, [(fit, scope), (new_fit, scope), (new_fit, reversed_scope)])

    def key_task(self, reverse=False, *, key_docking=False, local_extensions=False):
        size = 640
        labels = np.arange(size) % 2
        images = np.zeros((size, SIDE, SIDE), dtype=np.uint8)
        images[:, 0, 0] = labels * 255
        one_hot = np.eye(CLASSES, dtype=np.float32)
        task = declare_task((images, images.copy()),
            (one_hot[labels], one_hot[1 - labels if reverse else labels]), Budget(work=20), self.costs,
            key_docking=key_docking, local_extensions=local_extensions)
        pixel = Application(PIXEL_READ, (Input(IMAGE), Value(COORDINATE, (0, 1))), PIXEL)
        key = Application(BIN, (pixel, Value(EDGES, (127.5,))), KEY)
        rows = tuple(map(tuple, (2. * one_hot[:2]).tolist()))
        correction = Application(LOOKUP, (key, Value(TABLE, rows), Value(SCORES, (0.,) * CLASSES)), CORRECTION)
        program = Application(ADD, (task.initial_program, correction), SCORES)
        fit = replace(task.fit, scope=ObservationScope("fit", tuple(range(1, 2 * size, 2))))
        return replace(task, initial_program=program, fit=fit)

    def test_default_language_disables_dedicated_lookup_key_proposals(self):
        task = self.key_task()
        language = Language.assemble(task.language)
        self.assertIsNone(language.definition(BIN).propose_batch)
        self.assertIsNotNone(language.definition(ADD).propose_batch)
        self.assertIsNotNone(language.definition(LOOKUP).pullback)

    def test_local_extension_fits_the_whole_incumbent_at_each_scope(self):
        class LocalOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task)
                        if work.purpose == "complete" and work.subject.path == (0,))

        task = self.key_task(local_extensions=True)
        fitted = {}
        original = CategoricalRequirement.correction_fitter

        def record(requirement, offsets):
            fitted.setdefault(requirement.scope, offsets.copy())
            return original(requirement, offsets)

        engine = RCA(task, policies=LocalOnly(capability_work=1))
        with patch.object(CategoricalRequirement, "correction_fitter", record):
            state = engine.run()
        pilot = task.objective.priority_scope(task.fit.scope, len(task.fit.inputs))
        for scope in (pilot, task.fit.scope):
            expected = engine.computation.evaluate(task.initial_program, task.fit, scope).values
            np.testing.assert_array_equal(fitted[scope], expected)
        self.assertTrue(any(key == ("propose", "contextual") for key, *_ in state.contributions))
        self.assertEqual(state.program.arguments[0].definition, ADD)

    def test_rectangle_has_aligned_integer_sums_and_fits_a_correction(self):
        coordinate = next(directed_rectangles())
        self.assertEqual(coordinate.type, RECTANGLE)
        top, left, bottom, right = coordinate.value
        labels = np.arange(32) % 2
        x = np.zeros((32, SIDE, SIDE), dtype=np.uint8)
        x[:, top:bottom, left:right] = (labels * 255)[:, None, None]
        targets = np.eye(CLASSES, dtype=np.float32)[labels]
        task = declare_task((x, x.copy()), (targets, targets), Budget(work=12), self.costs,
                            local_extensions=False)
        engine = RCA(task, policies=LearningPolicies(capability_work=2))
        state = engine.run()
        rect = Application(RECT_SUM, (Input(IMAGE), coordinate), RECT_SUM)
        scope = ObservationScope(task.fit.scope.partition, (3, 0, 1))
        expect = np.array([1, 0, 1], dtype=np.int32) * (255 * (bottom - top) * (right - left))
        np.testing.assert_array_equal(engine.computation.evaluate(rect, task.fit, scope).values, expect)
        self.assertTrue(any(isinstance(node, Application) and node.definition == RECT_SUM
                            for _, node in engine.computation.occurrences(state.program)))

    def test_lookup_key_pullback_preserves_reordered_rows_and_fallback_loss(self):
        task = self.key_task()
        computation = Computation(Language.assemble(LANGUAGE), IMAGE)
        scope = ObservationScope("fit", (19, 3, 7, 17))
        part = computation.select_observations(task.fit, scope, SCORES)
        root = task.objective.requirement(part, SCORES)
        local = computation.derive_requirement(task.initial_program, (1, 0), root, part)
        keys = np.array([1, -1, 5, 0], dtype=np.int8)
        self.assertEqual(local.specialization.guarantee, "loss")
        self.assertEqual(local.specialization.requirement.scope, scope)
        np.testing.assert_array_equal(local.specialization.requirement.loss(keys), local.loss(keys))

    def test_pilot_candidate_evidence_uses_aligned_rows_even_after_root_revision(self):
        task = self.key_task()

        class InitializeOnly(LearningPolicies):
            def investigations(self, state, task):
                return ()

        engine = RCA(task, policies=InitializeOnly(pilot_candidates=True))
        state = engine.run()
        root = Context(state.revision)
        demand = engine.derive_requirement(root, task.fit.scope)
        state.revision += 1
        trial = task.initial_program.arguments[0]
        discovery, = engine.complete(Hypothesis(trial, root), demand)
        behavior, = discovery.evidence
        pilot = task.objective.priority_scope(task.fit.scope, len(task.fit.inputs))
        self.assertEqual(behavior.scope, pilot)
        self.assertEqual(discovery.priority_evidence.requirement.scope, pilot)
        self.assertNotIn((engine.computation.structural_key(trial), task.fit.scope, task.fit), engine._behaviors)
        np.testing.assert_array_equal(behavior.values, engine.computation.evaluate(trial, task.fit, pilot).values)

    def test_lookup_key_pullback_respects_a_lazy_route(self):
        task = self.key_task()

        def execute(invocation):
            gate = invocation.argument(0).values != 0
            result = np.empty((invocation.size, CLASSES), dtype=np.float32)
            for index, mask in ((1, gate), (2, ~gate)):
                positions = np.flatnonzero(mask)
                if len(positions):
                    result[positions] = invocation.argument(index, invocation.subset(positions)).values
            return result

        def pullback(requirement, operand, known):
            if operand == 1:
                positions = np.flatnonzero(known[0].values)
                scope = ObservationScope(requirement.scope.partition,
                                         tuple(requirement.scope.rows[i] for i in positions))
                return Pullback(requirement.restricted(scope, positions), "loss")

        choice = Definition("choose_scores", (Argument(PIXEL), Argument(SCORES), Argument(SCORES)),
                            SCORES, execute=execute, pullback=pullback, row_local=True)
        computation = Computation(Language.assemble((*LANGUAGE, PrimitivePlugin("choice", definitions=(choice,)))),
                                  IMAGE)
        gate = Application(PIXEL_READ, (Input(IMAGE), Value(COORDINATE, (0, 0))), PIXEL)
        model = Application(choice.name, (gate, task.initial_program, task.initial_program.arguments[0]), SCORES)
        root = task.objective.requirement(task.fit, SCORES)
        cache = {}
        computation.evaluate(model, task.fit, cache=cache)
        local = computation.derive_requirement(model, (1, 1, 0), root, task.fit, cache=cache)
        active = task.fit.inputs[:, 0, 0] != 0
        keys = np.resize(np.array([0, -1, 5, 1], dtype=np.int8), len(active))
        pulled = local.specialization.requirement
        self.assertEqual(pulled.scope.rows, tuple(row for row, use in zip(task.fit.scope.rows, active) if use))
        sibling = computation.structural_key(task.initial_program.arguments[0])
        self.assertIs(pulled.parent.sibling, cache[pulled.scope][sibling].values)
        np.testing.assert_array_equal(pulled.loss(keys[active]), local.loss(keys)[active])

    def test_lookup_key_docking_uses_fit_pilot_and_whole_program_verification(self):
        class KeyOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task)
                        if work.purpose == "complete" and work.subject.path == (1, 0))

        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                task = self.key_task(reverse, key_docking=True)
                engine = RCA(task, policies=KeyOnly(capability_work=4))
                state = engine.run()
                assessment = next(item for item in state.evidence if isinstance(item, Assessment)
                                  and item.modification is not None)
                self.assertEqual(assessment.modification.context.path, (1, 0))
                self.assertEqual(assessment.scope, task.verification.scope)
                key = assessment.modification.replacement
                self.assertEqual(key.arguments[0].arguments[1].value, (0, 0))
                pilot = task.objective.priority_scope(task.fit.scope, len(task.fit.inputs))
                self.assertIn(pilot, {item.requirement.scope for record in state.evidence
                                     for item in getattr(record, "evidence", ())
                                     if isinstance(item, RequirementEvidence)})
                if reverse:
                    self.assertGreater(assessment.rank, assessment.incumbent_rank)
                    self.assertIs(state.program, task.initial_program)
                else:
                    self.assertLess(assessment.rank, assessment.incumbent_rank)
                    self.assertIs(state.program.arguments[1].arguments[0], key)
