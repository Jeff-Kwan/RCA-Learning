from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from v9_py.src.objectives.exact_match import integer_loss
from v9_py.src.objectives.squared_error import SquaredErrorRequirement, _squared_errors
from v9_py.src.primitives.boolean import (
    BOOLEAN, BooleanLossRequirement, complementary_matches, xor_matches,
)
from v9_py.src.primitives.real import REAL, _affine, _fit_affine
from v9_py.src.representation import Application, Behavior, Discovery, Input, ObservationScope, Slot, Value


class NumpyPluginTests(TestCase):
    def test_affine_preserves_promotions_and_never_mutates_input(self):
        for dtype in (np.float16, np.float32, np.float64):
            base = np.linspace(-2, 2, 32, dtype=dtype)
            for values in (base[::2], base[::-1], base[:0], np.broadcast_to(base[0], 9)):
                values.setflags(write=False)
                before = values.tobytes()
                for slope, intercept in ((1.25, -.5), (np.float32(1.25), np.float64(-.5)),
                                         (np.float64(1.25), np.float32(-.5))):
                    args = (SimpleNamespace(values=values), Value(REAL, slope), Value(REAL, intercept))
                    call = SimpleNamespace(argument=args.__getitem__, size=len(values))
                    expected = values * slope + intercept
                    actual = _affine(call)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertFalse(np.shares_memory(actual, values))
                    self.assertEqual(values.tobytes(), before)
        args = (Value(REAL, 2.), Value(REAL, 3.), Value(REAL, 4.))
        np.testing.assert_array_equal(_affine(SimpleNamespace(argument=args.__getitem__, size=3)), [10.] * 3)

    def test_losses_preserve_precision_and_shared_readonly_inputs(self):
        base = np.linspace(-3, 3, 40, dtype=np.float32)
        base.setflags(write=False)
        left, right = base[:-2:2], base[2::2]
        before = base.tobytes()
        expected = np.square(np.subtract(left, right, dtype=np.float64))
        actual = _squared_errors(left, right)
        self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertFalse(np.shares_memory(actual, base))
        self.assertEqual(base.tobytes(), before)
        low, high = -(2**31), 2**31 - 1
        integers = np.array([[low, high, 0], [high, low, -1]], dtype=np.int32)
        integers.setflags(write=False)
        for left, right in ((integers, integers[::-1]), (integers[:, 0], integers[:, 1])):
            expected = np.abs(left.astype(np.int64) - right.astype(np.int64))
            if expected.ndim == 2:
                expected = expected.mean(axis=1)
            np.testing.assert_array_equal(integer_loss(left, right), expected)

    def test_affine_fitting_keeps_original_reductions(self):
        rng = np.random.default_rng(59)
        for values in (rng.normal(size=513), np.ones(32), 1e12 + rng.normal(0, .01, 513)):
            target = 1.25 * (values - values.mean()) + rng.normal(0, .0001, len(values))
            centered = values - values.mean()
            variance = float(centered @ centered)
            slope = float(centered @ (target - target.mean())) / variance if variance else 0.
            expected = slope, float(target.mean() - slope * values.mean())
            requirement = SquaredErrorRequirement(ObservationScope('fit'), target)
            self.assertEqual(requirement.fit_affine(values), expected)

    def test_scalar_fitting_stops_if_source_evaluation_exhausts_budget(self):
        available = True
        def evaluate(*args):
            nonlocal available
            available = False
            return SimpleNamespace(values=np.ones(3))
        fit = Mock(side_effect=AssertionError('Fitting must not run after expiry'))
        term = Application('affine', (Input(REAL), Slot(0, REAL, 'parameter'),
                                      Slot(1, REAL, 'parameter')), REAL)
        request = SimpleNamespace(requirement=SimpleNamespace(fit_affine=fit, fit_linear=fit),
            pullback=None, available=lambda: available, hypothesis=SimpleNamespace(structure=term),
            observations=None, computation=SimpleNamespace(unresolved=lambda term: (), evaluate=evaluate))
        self.assertEqual(list(_fit_affine(request)), [])
        fit.assert_not_called()

    def matching_request(self, size, active=True):
        rng = np.random.default_rng(59)
        bank = rng.integers(0, 2, (12, size * 2), dtype=np.int8).astype(bool)[:, ::2]
        bank[-1] = bank[0]  # Same behavior, distinct structural discoveries.
        bank.setflags(write=False)
        scope = ObservationScope('fit', tuple(range(size - 1, -1, -1)))
        false_loss = rng.random(size)
        true_loss = rng.random(size) if active else false_loss.copy()
        true_loss[::3] = false_loss[::3]
        requirement = BooleanLossRequirement(scope, false_loss, true_loss)
        operands = [Behavior(Application(f'source{i}', (), BOOLEAN), scope, row)
                    for i, row in enumerate(bank)]
        wrong_scope = Behavior(Application('verification', (), BOOLEAN), ObservationScope('verify'), bank[0])
        request = SimpleNamespace(requirement=requirement, size=size, hypothesis=None, available=lambda: True,
            computation=SimpleNamespace(structural_key=lambda term: term.definition),
            evidence=(Discovery(evidence=tuple(operands) + (wrong_scope,)),))
        return request, operands

    def test_batched_complements_preserve_stable_loss_order(self):
        for size in (0, 1, 17, 513):
            for active in (False, True):
                request, operands = self.matching_request(size, active)
                req = request.requirement
                expected = sorted(operands, key=lambda item:
                    float(np.where(item.values, req.false_loss, req.true_loss).sum()))
                with patch('v9_py.src.primitives.boolean._MATCH_BATCH_BYTES', max(1, size * 2)):
                    actual = list(complementary_matches(request))
                self.assertEqual([item.hypotheses[0].structure.arguments[0] for item in actual],
                                 [item.structure for item in expected])

    def test_packed_xor_matches_exhaustive_pairs_and_preserves_demands(self):
        for size in (0, 1, 9, 17, 513):
            for active in (False, True):
                request, operands = self.matching_request(size, active)
                req = request.requirement
                constrained = req.false_loss != req.true_loss
                target = req.true_loss < req.false_loss
                expected = []
                for operand in operands:
                    partners = [item for item in operands if np.array_equal(
                        np.logical_xor(operand.values, item.values)[constrained], target[constrained])]
                    expected.extend((operand, partner) for partner in partners or [None])
                with patch('v9_py.src.primitives.boolean._MATCH_BATCH_BYTES', max(1, size * 3)):
                    actual = list(xor_matches(request))
                self.assertEqual(len(actual), len(expected))
                for discovery, (operand, partner) in zip(actual, expected):
                    hypothesis = discovery.hypotheses[0]
                    left, right = hypothesis.structure.arguments
                    self.assertEqual(left, operand.structure)
                    if partner is not None:
                        self.assertEqual(right, partner.structure)
                    else:
                        self.assertIsInstance(right, Slot)
                        demand = hypothesis.requirements[0][1]
                        for value in (False, True):
                            output = np.full(size, value)
                            np.testing.assert_array_equal(demand.loss(output),
                                req.loss(np.logical_xor(operand.values, output)))

    def test_matching_stops_after_budget_expires_during_a_batch(self):
        stack = np.stack
        for method in (complementary_matches, xor_matches):
            request, _ = self.matching_request(17)
            available = True
            calls = []
            def bounded_stack(values):
                nonlocal available
                calls.append(len(values))
                available = False
                return stack(values)
            request.available = lambda: available
            with patch('v9_py.src.primitives.boolean._MATCH_BATCH_BYTES', 34), \
                    patch('v9_py.src.primitives.boolean.np.stack', side_effect=bounded_stack):
                self.assertEqual(list(method(request)), [])
            self.assertEqual(calls, [2])
