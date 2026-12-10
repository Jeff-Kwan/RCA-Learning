use rca::evidence::Evidence;
use rca::execution::Executor;
use rca::language::Language;
use rca::objective;
use rca::program::{Arena, Traversal};
use rca::requirement::Requirement;

#[test]
fn dag_interns_identical_nodes_and_counts_shared_operations_once() {
    let language = Language::new();
    let mut arena = Arena::new();
    let x = arena.input(0);
    let y = arena.input(1);
    let one = arena.constant(true);
    assert_eq!(arena.input(0), x);
    assert_eq!(arena.constant(true), one);

    let shared = language.apply(&mut arena, Language::AND, &[x, y]);
    assert_eq!(language.apply(&mut arena, Language::AND, &[x, y]), shared);
    assert_ne!(language.apply(&mut arena, Language::AND, &[y, x]), shared);
    let root = language.apply(&mut arena, Language::OR, &[shared, shared]);
    assert_eq!(objective::cost(&arena, root, &mut Traversal::default()), 2);
}

#[test]
fn substitution_rewrites_shared_paths_and_preserves_the_inserted_subgraph() {
    let language = Language::new();
    let mut arena = Arena::new();
    let x = arena.input(0);
    let y = arena.input(1);
    let selected = language.apply(&mut arena, Language::NOT, &[x]);
    let unaffected = language.apply(&mut arena, Language::NOT, &[y]);
    let left = language.apply(&mut arena, Language::AND, &[selected, unaffected]);
    let root = language.apply(&mut arena, Language::XOR, &[selected, left]);
    let replacement = language.apply(&mut arena, Language::OR, &[selected, y]);

    let rewritten = arena.substitute(root, selected, replacement);
    let expected_left = language.apply(&mut arena, Language::AND, &[replacement, unaffected]);
    let expected = language.apply(&mut arena, Language::XOR, &[replacement, expected_left]);
    assert_eq!(rewritten, expected);
    assert_eq!(arena.substitute(root, selected, selected), root);
    assert_eq!(arena.substitute(root, root, replacement), replacement);
    assert_eq!(arena.substitute(root, replacement, y), root);
}

#[test]
fn contextual_screen_agrees_with_execution_after_substitution() {
    let language = Language::new();
    let mut arena = Arena::new();
    let x = arena.input(0);
    let y = arena.input(1);
    let z = arena.input(2);
    let site = language.apply(&mut arena, Language::NOT, &[x]);
    let left = language.apply(&mut arena, Language::AND, &[site, y]);
    let right = language.apply(&mut arena, Language::XOR, &[site, z]);
    let root = language.apply(&mut arena, Language::OR, &[left, right]);
    let candidate = language.apply(&mut arena, Language::OR, &[site, y]);
    let mut evidence = Evidence::new(
        vec![vec![0b1100], vec![0b1010], vec![0b0110]],
        vec![0b0111],
        4,
    )
    .unwrap();
    evidence.sync(&arena, &language);

    let mut executor = Executor::default();
    let requirement = Requirement::derive(&mut executor, &arena, &language, &evidence, root, site);
    assert_eq!(requirement.prediction(&[0]).collect::<Vec<_>>(), [0b0110]);
    assert_eq!(requirement.prediction(&[15]).collect::<Vec<_>>(), [0b1011]);
    let signature = evidence.signature(candidate);
    let rewritten = arena.substitute(root, site, candidate);
    let output = executor.evaluate(&arena, &language, &evidence, rewritten, None);
    assert_eq!(output, &[0b1111]);
    assert!(requirement.prediction(signature).eq(output.iter().copied()));
    assert_eq!(requirement.error(signature, evidence.target()), 1);

    let root_requirement =
        Requirement::derive(&mut executor, &arena, &language, &evidence, root, root);
    assert!(root_requirement
        .prediction(signature)
        .eq(signature.iter().copied()));
}
