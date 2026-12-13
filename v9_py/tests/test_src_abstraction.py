from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import KnowledgeUse, Language
from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.plugins import Argument, Definition
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL
from v9_py.src.representation import (
    Application, Assessment, Discovery, DiscoveryOrigin, Input, LanguageModification, Value, Witness,
)
from v9_py.src.scheduler import Budget
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.reuse import DevelopUntilReuse, reuse_task
from v9_py.task.squaring import squaring_task
from v9_py.tasks.__main__ import inherited_knowledge
from v9_py.tests.test_src_structure import mul


class AbstractionTests(TestCase):
    def test_independent_early_commits_support_noncompressive_abstraction(self):
        for relational in (False, True):
            with self.subTest(relational=relational), patch('v9_py.src.workflow.process_time', return_value=0.):
                base = replace(squaring_task(), objective=SquaredError(0), budget=Budget(work=70))
                x, v = np.array([-2., -1., 0., 1., 2.]), np.array([-3., -1., 0., 1., 3.])
                inherited = None
                for slope in (2., 3., 4., 5.):
                    offset = 3. + (slope if relational else 0.)
                    noise = np.array([0., 0., .125, 0., 0.]) if slope == 5. else 0.
                    task = replace(base, inherited_language=inherited_knowledge(inherited, "abstract"),
                        fit=replace(base.fit, inputs=x, targets=slope*x + offset),
                        verification=replace(base.verification, inputs=v, targets=slope*v + offset + noise))
                    engine = RCA(task, telemetry=Telemetry())
                    state = engine.run()
                    inherited = state.language
                    if slope < 5.:
                        self.assertEqual(engine.telemetry.report()['run']['termination'], 'policy')
                        self.assertEqual(state.rank[0], 0.)
                        self.assertTrue(inherited.concrete)
                admitted = {definition.name for definition in inherited.acquired}
                checks = [a for a in state.evidence if isinstance(a, Assessment)
                          and isinstance(a.modification, LanguageModification)
                          and a.modification.definition.name in admitted]
                self.assertTrue(any(a.utility <= 0 and len({w.origin.task for w in a.modification.witnesses}) >= 3
                                    for a in checks))
                self.assertTrue(any(len(group) >= 4 for group in inherited.support.values()))
                if relational:
                    self.assertIn(state.program.definition, admitted)
                    self.assertTrue(inherited.definition(state.program.definition).relations)
                    self.assertEqual(state.rank, (0.125**2/5, 3.))
                else:
                    self.assertTrue(any(item.services for key, item in engine.agenda.entries.items()
                                        if isinstance(key, tuple) and key[0] == 'retrieve'))

    def test_concrete_transfer_rechecks_the_same_computation_on_new_observations(self):
        def power(task):
            return replace(task, budget=Budget(work=100),
                           fit=replace(task.fit, targets=task.fit.inputs**8),
                           verification=replace(task.verification, targets=task.verification.inputs**8))

        with patch('v9_py.src.workflow.process_time', return_value=0.):
            task = power(reuse_task())
            learned = RCA(task).run()
            task = power(replace(task, fit=replace(task.fit, inputs=task.fit.inputs+.0625),
                                 verification=replace(task.verification, inputs=task.verification.inputs-.0625)))
            fresh, inherited = RCA(task), RCA(replace(task, inherited_language=learned.language),
                                               telemetry=Telemetry())
            self.assertEqual(fresh.run().rank[0], 0.)
            state = inherited.run()
            self.assertEqual(state.rank[0], 0.)
            self.assertLess(inherited.budget.services, fresh.budget.services)
            use = inherited.telemetry.report()['language']['concrete']
            self.assertGreater(use['retrieval_work'], 0)
            self.assertGreater(use['final_program_terms'], 0)
            self.assertGreater(use['verified_improving_revisions'], 0)
            self.assertEqual(state.contributions[-1][0], ("retrieve", None))

    def test_trial_retirement_preserves_semantics_and_experience(self):
        source = Language.assemble(squaring_task().language)
        x = Input(REAL)
        template, _ = Computation(source, REAL).generalize((mul(x, x), mul(mul(x, x), mul(x, x))))
        for name in ("proven", "spent", "untested"):
            source.retain(Definition(name, (Argument(REAL),), REAL, schema=template))

        source.usage["proven"] = KnowledgeUse(expenditure=20)
        source.usage["proven"].credit("prior-task", 1)
        source.usage["spent"] = KnowledgeUse(expenditure=12, last_trial=1)
        task = replace(squaring_task(), budget=Budget(work=0), inherited_language=source)
        engine = RCA(task)
        state = engine.run()
        self.assertEqual(state.language.retained, {"proven", "untested"})
        state.language.usage["proven"].credit("new-task", 1)
        self.assertEqual(source.usage["proven"].improvements, 1)
        program = Application("spent", (Input(REAL),), REAL)
        np.testing.assert_array_equal(engine.computation.evaluate(program, task.fit).values, task.fit.inputs**2)

    def test_dormant_definition_gets_a_new_trial_in_a_related_task(self):
        from v9_py.src.representation import Slot

        base = squaring_task()
        source = Language.assemble(base.language)
        slot = Slot(0, REAL, "operand")
        source.retain(Definition("prior_square", (Argument(REAL),), REAL, schema=mul(slot, slot)))
        source.set_retained(())
        source.usage["prior_square"] = KnowledgeUse(expenditure=100)

        class RetrievalOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task)
                        if work.purpose == "retrieve")

        task = replace(base, inherited_language=source, budget=Budget(work=12),
                       fit=replace(base.fit, targets=base.fit.inputs**2),
                       verification=replace(base.verification, targets=base.verification.inputs**2))
        state = RCA(task, policies=RetrievalOnly()).run()
        self.assertFalse(source.retained)
        self.assertEqual(state.program.definition, "prior_square")
        self.assertEqual(state.rank[0], 0.)
        self.assertEqual(state.language.usage["prior_square"].improvements, 1)

    def test_concrete_retrieval_supplies_type_absent_from_incumbent(self):
        from v9_py.src.objectives.exact_boolean import ExactBoolean
        from v9_py.src.primitives.boolean import BOOLEAN, boolean
        from v9_py.src.primitives.real import real

        base = squaring_task()
        base = replace(base, objective=SquaredError(0.), budget=Budget(work=10),
                       fit=replace(base.fit, targets=2*base.fit.inputs + 1.),
                       verification=replace(base.verification, targets=2*base.verification.inputs + 1.))
        learned = RCA(base).run()
        positive = Definition("positive", (Argument(REAL),), BOOLEAN,
            execute=lambda call: call.argument(0).values > 0, row_local=True)
        gates = replace(boolean, definitions=(positive,))
        task = replace(base, language=(real, gates), inherited_language=learned.language,
            target_type=BOOLEAN, output_type=BOOLEAN, objective=ExactBoolean(),
            initial_program=Value(BOOLEAN, False), budget=Budget(work=25),
            fit=replace(base.fit, targets=base.fit.targets > 0),
            verification=replace(base.verification, targets=base.verification.targets > 0))
        engine = RCA(task)
        state = engine.run()
        self.assertEqual(state.rank[0], 0.)
        self.assertTrue(state.activated_concrete)
        self.assertTrue(engine.computation.structural_equal(state.program.arguments[0], learned.program))

    def test_structural_rejection_does_not_merge_distinct_parameter_relations(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=32)
        x = Input(REAL)
        witnesses = tuple(
            Witness(Application("affine", (x, Value(REAL, slope), Value(REAL, slope + offset)), REAL),
                    (), DiscoveryOrigin(f"{slope}:{offset}", "explore", (0, 0)))
            for offset in (3., 7.) for slope in (2., 3., 4.))
        proposals = tuple(engine.abstract(witnesses))
        structural = next(candidate for candidate in proposals if not candidate.definition.relations)
        self.assertFalse(engine.policies.admit_definition(engine.state, engine.verify_abstraction(structural)))
        related = {candidate.definition.relations[0].identity: candidate for candidate in proposals
                   if candidate.definition.relations and len(candidate.witnesses) == 3}
        self.assertEqual(set(related), {("real.offset", 3.), ("real.offset", 7.)})
        a, b = (candidate.definition for candidate in related.values())
        self.assertTrue(engine.computation.structural_equal(a.schema, b.schema))
        self.assertNotEqual(engine.computation.definition_key(a), engine.computation.definition_key(b))
        for candidate in related.values():
            assessment = engine.verify_abstraction(candidate)
            self.assertTrue(assessment.valid)
            self.assertLess(assessment.utility, 0.)
            self.assertTrue(engine.policies.admit_definition(engine.state, assessment))
            same_discovery = replace(candidate, witnesses=tuple(
                replace(witness, origin=candidate.witnesses[0].origin) for witness in candidate.witnesses))
            self.assertFalse(engine.policies.admit_definition(engine.state, engine.verify_abstraction(same_discovery)))

    def test_known_witness_supplies_a_bound_abstraction_at_its_occurrence(self):
        source = RCA(reuse_task(), policies=DevelopUntilReuse()).run()
        task = reuse_task()
        x = Input(REAL)
        square = mul(x, x)
        known = mul(square, square)
        task = replace(task, inherited_language=source.language, initial_program=known,
            objective=SquaredError(0.), budget=Budget(work=2),
            fit=replace(task.fit, targets=task.fit.targets + 1.),
            verification=replace(task.verification, targets=task.verification.targets + 1.))

        class RetrievalOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task)
                        if work.purpose == "retrieve" and isinstance(work.subject, str))

        collector = Telemetry()
        engine = RCA(task, policies=RetrievalOnly(), telemetry=collector)
        result = engine.run()
        self.assertEqual(result.rank, (1., 4.))
        self.assertIn(result.program.definition, {definition.name for definition in source.language.acquired})
        self.assertEqual(collector.report()["language"]["witness_instance_proposals"], 1)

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

    def test_plugin_offset_relation_reconstructs_and_transfers(self):
        from v9_py.src.primitives.real import real
        task = replace(squaring_task(), budget=Budget(work=20))
        engine = RCA(task)
        engine.run()
        terms = tuple(Application('affine', (Input(REAL), Value(REAL, value), Value(REAL, value + 3)), REAL)
                      for value in (2., 3., 4., 5., 6., 7.))
        schema, witnesses = engine.computation.generalize(terms)
        slots = sorted(engine.computation.unresolved(schema), key=lambda slot: slot.index)
        definition = Definition('offset', tuple(Argument(slot.type, slot.role) for slot in slots), REAL, schema=schema)
        modification, = real.definitions[1].generalize(definition, witnesses, engine.computation)
        assessment = engine.verify_abstraction(modification)
        self.assertTrue(assessment.valid)
        self.assertGreater(assessment.utility, 0)
        engine.admit(assessment)
        application = Application(modification.definition.name, (Input(REAL), Value(REAL, 8.)), REAL)
        np.testing.assert_allclose(engine.observe(application, task.verification.scope).values,
                                   8*task.verification.inputs + 11)
        inherited = Language.assemble((), inherited=engine.state.language)
        inherited.set_retained(())
        np.testing.assert_allclose(Computation(inherited, REAL).evaluate(application, task.verification).values,
                                   8*task.verification.inputs + 11)
        wrong = replace(modification, witnesses=(Witness(terms[0], ((0, Input(REAL)), (1, Value(REAL, 99.)))),))
        self.assertIsNone(engine.verify_abstraction(wrong))

    def test_explicit_retrieval_transfers_and_credits_each_improvement_once(self):
        from v9_py.src.policies import LearningPolicies
        source=RCA(reuse_task(),policies=DevelopUntilReuse())
        learned=source.run()
        task=reuse_task()
        task=replace(task,inherited_language=learned.language,budget=Budget(work=40),
                     fit=replace(task.fit,targets=task.fit.inputs**8),
                     verification=replace(task.verification,targets=task.verification.inputs**8))
        class RetrievalOnly(LearningPolicies):
            def investigations(self,state,task):
                return ((key,work) for key,work in super().investigations(state,task) if work.purpose=='retrieve')
        engine=RCA(task,policies=RetrievalOnly())
        state=engine.run()
        self.assertEqual(state.rank[0],0.)
        self.assertEqual(len(state.contributions),state.revision)
        self.assertTrue(any(key[0]=='retrieve' and item.services for key,item in engine.agenda.entries.items()))
        self.assertTrue(any(use.contributions for name,use in state.language.usage.items()
                            if name in {definition.name for definition in learned.language.acquired}))
