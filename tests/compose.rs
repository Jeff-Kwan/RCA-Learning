use rca::{
    compose::Composition, evidence::Evidence, language::Language, program::Arena,
    r#abstract::generalize,
};

#[test]
fn construction_keeps_its_operand_position_as_the_arena_grows() {
    let language = Language::new();
    let mut arena = Arena::default();
    let input = arena.input(0);
    let zero = arena.constant(false);
    arena.constant(true);
    let mut evidence = Evidence::new(vec![vec![0b101]], vec![0], 3).unwrap();
    let mut composition = Composition::default();

    for _ in 0..5 {
        let before = arena.len();
        for _ in 0..language.len() {
            assert!(composition.step(&mut arena, &language, &mut evidence));
        }
        assert_eq!(arena.len() - before, language.len());
    }

    let before = arena.len();
    for (operands, expected) in [
        ([input, input], 0),
        ([zero, input], 0b101),
        ([zero, zero], 0),
        ([input, zero], 0b101),
    ] {
        let result = language.apply(&mut arena, Language::XOR, &operands);
        assert_eq!(arena.len(), before);
        assert_eq!(evidence.signature(result), &[expected]);
    }
}

#[test]
fn new_operations_use_existing_nodes_and_register_intermediates() {
    let mut language = Language::new();
    let mut arena = Arena::default();
    let input = arena.input(0);
    arena.constant(false);
    let one = arena.constant(true);
    let mut evidence = Evidence::new(vec![vec![0b101]], vec![0], 3).unwrap();
    let mut composition = Composition::default();

    for _ in 0..language.len() {
        assert!(composition.step(&mut arena, &language, &mut evidence));
    }

    let mut templates = Arena::default();
    let x = templates.input(0);
    let y = templates.input(1);
    let z = templates.input(2);
    let fixed = templates.constant(true);
    let and = language.apply(&mut templates, Language::AND, &[x, fixed]);
    let inverted = language.apply(&mut templates, Language::NOT, &[and]);
    let pair = language.apply(&mut templates, Language::XOR, &[y, z]);
    let root = language.apply(&mut templates, Language::XOR, &[inverted, pair]);
    let acquired = language
        .register_definition(generalize(&templates, root, root))
        .unwrap();

    for _ in 0..language.len() {
        assert!(composition.step(&mut arena, &language, &mut evidence));
    }

    let before = arena.len();
    let intermediate = language.apply(&mut arena, Language::AND, &[input, one]);
    let result = language.apply(&mut arena, acquired, &[input, input, input]);
    assert_eq!(arena.len(), before);
    assert_eq!(evidence.signature(intermediate), &[0b101]);
    assert_eq!(evidence.signature(result), &[0b010]);
}
