from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.primitives.real import REAL
from v9_py.src.representation import Application, Assessment, Discovery, Input, LanguageModification, Value, Witness
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.reuse import DevelopUntilReuse, reuse_task
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_structure import mul


class AbstractionTests(TestCase):
    def test_full_discovery_abstraction_and_reuse_cycle(self):
        task = reuse_task()
        engine = RCA(task, policies=DevelopUntilReuse())
        state = engine.run()
        self.assertTrue(engine.policies.should_stop(state, task))
        self.assertTrue(state.language.acquired)
        self.assertEqual(state.rank, (0., 4.))
        admitted = {definition.name for definition in state.language.acquired}
        self.assertIn(state.program.definition, admitted)
        candidate = next(item for item in state.evidence if isinstance(item, Assessment)
                         and item.root is state.program)
        self.assertLess(candidate.rank, candidate.incumbent_rank)
        language_checks = [item for item in state.evidence if isinstance(item, Assessment)
                           and isinstance(item.modification, LanguageModification)]
        self.assertTrue(any(item.valid and item.utility > 0 for item in language_checks))
        inherited = Language.assemble((), inherited=state.language)
        c = Computation(inherited, REAL)
        np.testing.assert_array_equal(c.evaluate(state.program, task.verification).values,
                                      task.verification.targets)
        inherited.set_retained(())
        self.assertFalse(any(item.name in admitted for item in inherited.definitions()))
        np.testing.assert_array_equal(c.evaluate(state.program, task.verification).values,
                                      task.verification.targets)
        self.assertTrue(any(item.name in admitted for item in state.language.definitions()))
        # Inherited knowledge is also constructed and verified in a fresh run.
        inherited.set_retained(admitted)
        fresh = RCA(replace(task, inherited_language=inherited), policies=DevelopUntilReuse())
        result = fresh.run()
        self.assertTrue(fresh.policies.should_stop(result, task))

    def test_repeated_parameter_witnesses_reconstruct_and_invalid_bindings_fail(self):
        task = replace(squaring_task(), budget=Budget(work=20))
        engine = RCA(task)
        engine.run()
        terms = tuple(Application("affine", (Input(REAL), Value(REAL, value), Value(REAL, value)), REAL)
                      for value in (2., 3., 4., 5., 6.))
        schema, witnesses = engine.computation.generalize(terms)
        slots = sorted(engine.computation.unresolved(schema), key=lambda slot: slot.index)
        self.assertEqual([slot.role for slot in slots], ["operand", "parameter"])
        self.assertIs(schema.arguments[1], schema.arguments[2])
        definition = Definition("shared_parameter", tuple(Argument(slot.type, slot.role) for slot in slots),
                                REAL, schema=schema)
        modification = LanguageModification(definition, witnesses)
        assessment, = engine.verify(Discovery(modifications=(modification,)))
        engine.admit(assessment)
        instance = Application(definition.name, (Input(REAL), Value(REAL, 2.)), REAL)
        np.testing.assert_allclose(engine.observe(instance, task.fit.scope).values, task.fit.inputs * 2 + 2)
        wrong = Witness(terms[0], ((0, Input(REAL)), (1, Value(REAL, 9.))))
        self.assertEqual(tuple(engine.verify(Discovery(modifications=(
            LanguageModification(definition, (wrong,)),)))), ())
        with self.assertRaisesRegex(ValueError, "rebind"):
            engine.state.language.retain(replace(definition, schema=Value(REAL, 2.)))

    def test_structural_validity_does_not_imply_retention_utility(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=20)))
        engine.run()
        witnesses = tuple(Witness(mul(Input(REAL), Value(REAL, value)), ()) for value in (2., 3.))
        modification, = engine.abstract(witnesses)
        assessment, = engine.verify(Discovery(modifications=(modification,)))
        self.assertTrue(assessment.valid)
        self.assertLess(assessment.utility, 0)
        self.assertFalse(engine.policies.admit_definition(engine.state, assessment))
        with self.assertRaises(ValueError):
            engine.admit(assessment)
