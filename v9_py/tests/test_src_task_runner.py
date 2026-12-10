from io import StringIO
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v9_py.src.scheduler import Budget
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task, run_exact, train_batch


class TaskRunnerTests(TestCase):
    def rows(self, suite="standalone"):
        seed, group, _, tasks = next(protocol.groups("historical", suite, (401,)))
        return protocol.data(suite, seed, group, tasks, range(4))

    def test_observations_preserve_fit_and_equal_score_validation_weights(self):
        row = self.rows()[0]
        task = declare_task((row,), .52)
        self.assertIs(task.fit.inputs, row[1][0])
        np.testing.assert_array_equal(task.verification.inputs, np.concatenate(row[1][1:3]))
        np.testing.assert_array_equal(task.verification.targets, np.concatenate(row[2][1:3]))
        self.assertEqual(len(task.verification.inputs), 208)
        weights = task.objective.verification_weights
        self.assertAlmostEqual(sum(weights[:96]), .5)
        self.assertAlmostEqual(sum(weights[96:]), .5)
        self.assertEqual(task.budget, Budget(cpu=.52, wall=12 * .52))

    def test_overlap_is_one_product_task_and_one_batch_timing(self):
        rows = self.rows("overlap")
        task = declare_task(rows, .01)
        self.assertEqual(task.output_type[0], "product")
        self.assertEqual(len(task.initial_program.arguments), 3)
        self.assertEqual(len(task.fit.targets), 3)
        records, _ = train_batch(rows, 0.)
        self.assertEqual(len(records), 3)
        self.assertEqual({record["cpu_seconds"] for record in records}, {records[0]["cpu_seconds"]})
        self.assertEqual([record["output_index"] for record in records], [0, 1, 2])
        for record in records:
            self.assertEqual(record["batch_outputs"], 3)
            self.assertEqual(record["heldout"]["values"], 512)
            self.assertIs(record["telemetry"], records[0]["telemetry"])
            self.assertEqual(record["telemetry"]["run"]["completed_services"], 0)
        json.dumps(records)

    def test_evaluation_catches_heldout_errors_separately(self):
        row = next(row for row in self.rows() if row[3] == "seq")
        name, inputs, _, kind, index = row
        targets = (*inputs[:3], inputs[3] + 1)
        records, _ = train_batch(((name, inputs, targets, kind, index),), 0.)
        record, = records
        self.assertTrue(record["fit_validation_exact"])
        self.assertFalse(record["all_partitions_exact"])
        self.assertFalse(record["heldout"]["exact"])
        self.assertEqual(record["program"]["input"], ("sequence", "int32", 16))

    def test_stop_reason_is_captured_before_post_training_evaluation(self):
        row = next(row for row in self.rows() if row[3] == "seq")
        task = declare_task((row,), 1.)
        evaluated = False

        def evaluate(program, observations):
            nonlocal evaluated
            evaluated = True  # Post-training prediction uses up the remaining allowance.
            return SimpleNamespace(values=observations.inputs)

        state = SimpleNamespace(program=task.initial_program, rank=(1, 1.), revision=0,
                                language=SimpleNamespace(acquired=[]))
        engine = SimpleNamespace(run=lambda: state,
            budget=SimpleNamespace(available=lambda: not evaluated, services=0),
            computation=SimpleNamespace(evaluate=evaluate))
        with patch("v9_py.tasks.__main__.RCA", return_value=engine), \
                patch("v9_py.tasks.__main__.Telemetry") as collector:
            collector.return_value.report.return_value = {}
            records, _ = train_batch((row,), 1.)
        self.assertTrue(evaluated)
        self.assertEqual(records[0]["stop"], "exhausted")

    def test_streams_pass_language_forward_and_standalone_resets(self):
        for suite in ("streams", "standalone"):
            calls, languages = [], []

            def train(batch, seconds, inherited):
                calls.append(inherited)
                language = object()
                languages.append(language)
                return [{"case": row[0], "all_partitions_exact": True} for row in batch], language

            with patch("v9_py.tasks.__main__.train_batch", side_effect=train):
                failures = run_exact(StringIO(), (suite,), ("historical",), 401, max_batches=2)
            self.assertEqual(failures, [])
            self.assertIsNone(calls[0])
            self.assertIs(calls[1], languages[0] if suite == "streams" else None)

    def test_all_477_outputs_and_overlap_filter_preserve_groups(self):
        def train(batch, seconds, inherited):
            return [{"case": row[0], "all_partitions_exact": True} for row in batch], inherited

        with patch("v9_py.tasks.__main__.train_batch", side_effect=train):
            output = StringIO()
            run_exact(output, protocol.SUITES, tuple(protocol.SEEDS), cpu=.001)
            self.assertEqual(len(output.getvalue().splitlines()), 477)
            output = StringIO()
            run_exact(output, ("overlap",), ("historical",), 401, cases=("root_1",), max_batches=1)
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([record["case"] for record in records], ["root_0", "root_1", "root_2"])
            self.assertEqual(len({record["batch_id"] for record in records}), 1)
