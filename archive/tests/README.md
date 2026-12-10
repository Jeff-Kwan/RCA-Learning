# Tests

[Semantic signature](test_semantic_signatures.py), [operand](test_operands.py) and [docking](test_docking.py) tests cover aligned behavior and coordinated completion. [Agenda](test_agenda.py) and [persistent binding](test_persistent_bindings.py) exercise identity, starvation, and evidence invalidation. [Hypothesis](test_hypotheses.py), [evidence](test_evidence.py), and [frontier](test_frontier.py) tests cover typed binding, paired screening and continuing enumeration. [Requirements](test_requirements.py), [consolidation](test_consolidation.py), and [indexed activation](test_indexed_language.py) cover weighted backward fitting, program organization, and language lookup.

The lightweight checks cover exact synthesis and executable reuse, grouped fitting and local structural edits, native execution, and portable teacher weights.

Run `python -m unittest discover -s tests -q` from the repository root. The [MNIST benchmarks](../benchmarks/mnist/README.md) separately test held-out performance.

[Incremental execution tests](test_incremental.py) cover additive insertion, replacement, deletion, shared occurrences, lazy branch and predicate edits, and exact native fallback.

[Local optimization checks](test_local_learning.py) cover contextual fitting and cache invalidation. [Abstraction checks](test_abstraction.py) cover typed generalization and valid instantiation.

[Session checks](test_session.py) replay a split work budget, compare the continuing frontiers, and verify that only fitting rows can be appended.
