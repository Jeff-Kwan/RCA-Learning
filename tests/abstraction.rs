use rca::language::Language;
use rca::program::Arena;
use rca::r#abstract::{generalize, Abstraction};

#[test]
fn generalization_preserves_fixed_constants_and_reuses_ordered_pairs() {
    let mut language = Language::new();
    let mut arena = Arena::new();
    let x = arena.input(0);
    let y = arena.input(1);
    let one = arena.constant(true);
    let xx = language.apply(&mut arena, Language::OR, &[x, x]);
    let yy = language.apply(&mut arena, Language::OR, &[y, y]);
    let first = language.apply(&mut arena, Language::AND, &[xx, one]);
    let second = language.apply(&mut arena, Language::AND, &[yy, one]);

    let definition = generalize(&arena, first, second);
    assert_eq!(definition.arity(), 1);
    assert!(language.register_definition(definition).is_none());
}

#[test]
fn repeated_disagreements_reuse_parameters_only_for_the_same_pair() {
    let mut language = Language::new();
    let mut arena = Arena::new();
    let x = arena.input(0);
    let y = arena.input(1);
    let left = language.apply(&mut arena, Language::NOT, &[x]);
    let right = language.apply(&mut arena, Language::AND, &[x, y]);
    let one = arena.constant(true);
    let first = language.apply(&mut arena, Language::SELECT, &[left, left, left]);
    let second = language.apply(&mut arena, Language::SELECT, &[right, right, one]);

    let definition = generalize(&arena, first, second);
    assert_eq!(definition.arity(), 2);
    // SELECT(p0, p0, p1) is OR under all formal assignments.
    assert!(language.register_definition(definition).is_none());
}

#[test]
fn abstraction_compares_new_discoveries_and_rejects_primitive_aliases() {
    let mut language = Language::new();
    let mut arena = Arena::new();
    let x = arena.input(0);
    let y = arena.input(1);
    let primitive_count = language.len();
    language.apply(&mut arena, Language::AND, &[x, y]);
    let mut abstraction = Abstraction::default();
    assert!(!abstraction.step(&arena, &mut language));

    language.apply(&mut arena, Language::AND, &[y, x]);
    assert!(abstraction.step(&arena, &mut language));
    assert_eq!(language.len(), primitive_count);
    assert!(!abstraction.step(&arena, &mut language));

    let one = arena.constant(true);
    let first = language.apply(&mut arena, Language::OR, &[x, one]);
    let second = language.apply(&mut arena, Language::OR, &[y, one]);
    assert!(abstraction.step(&arena, &mut language));
    assert!(!abstraction.step(&arena, &mut language));
    assert_eq!(language.len(), primitive_count);
    let definition = generalize(&arena, first, second);
    assert!(language.register_definition(definition).is_none());
}

#[test]
fn admission_reduces_parameters_and_compares_mathematical_truth_tables() {
    let mut language = Language::new();
    let mut arena = Arena::new();
    let unused = arena.input(0);
    let a = arena.input(1);
    let b = arena.input(2);
    let c = arena.input(3);
    let pair = language.apply(&mut arena, Language::XOR, &[a, b]);
    let parity = language.apply(&mut arena, Language::XOR, &[pair, c]);
    let wrapped = language.apply(&mut arena, Language::SELECT, &[unused, parity, parity]);

    let operation = language
        .register_definition(generalize(&arena, wrapped, wrapped))
        .unwrap();
    assert_eq!(language.arity(operation), 3);
    assert!(language
        .register_definition(generalize(&arena, parity, parity))
        .is_none());

    let mut with_lut = Language::new();
    with_lut.register_lut3(0x96);
    assert!(with_lut
        .register_definition(generalize(&arena, parity, parity))
        .is_none());
}

#[test]
fn admission_checks_parameters_across_packed_blocks() {
    let mut language = Language::new();
    let mut arena = Arena::new();
    let unused = arena.input(0);
    let mut parity = arena.input(1);
    for index in 2..=7 {
        let operand = arena.input(index);
        parity = language.apply(&mut arena, Language::XOR, &[parity, operand]);
    }
    let wrapped = language.apply(&mut arena, Language::SELECT, &[unused, parity, parity]);
    let definition = language
        .register_definition(generalize(&arena, wrapped, wrapped))
        .unwrap();
    assert_eq!(language.arity(definition), 7);
    assert!(language
        .register_definition(generalize(&arena, parity, parity))
        .is_none());
}
