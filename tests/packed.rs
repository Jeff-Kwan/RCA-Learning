use rca::evidence::{Evidence, PackingError};
use rca::execution::Executor;
use rca::language::{Language, Primitive};
use rca::program::Arena;

fn repeated_rows(table: u8) -> [u64; 2] {
    [u64::from_le_bytes([table; 8]), u64::from(table & 0x3f)]
}

#[test]
fn packed_observations_validate_lengths_and_mask_the_tail() {
    assert_eq!(
        Evidence::new(vec![vec![0]], vec![0, 0], 65).err(),
        Some(PackingError::InputLength {
            column: 0,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        Evidence::new(Vec::new(), vec![], 1).err(),
        Some(PackingError::TargetLength {
            expected: 1,
            actual: 0,
        })
    );

    let mut evidence = Evidence::new(vec![vec![1, u64::MAX]], vec![4, u64::MAX], 65).unwrap();
    assert_eq!(evidence.input(0), [1, 1]);
    assert_eq!(evidence.target(), [4, 1]);

    let mut arena = Arena::new();
    let input = arena.input(0);
    let one = arena.constant(true);
    let language = Language::new();
    let inverted = language.apply(&mut arena, Language::NOT, &[input]);
    evidence.sync(&arena, &language);
    assert_eq!(evidence.signature(one), [u64::MAX, 1]);
    assert_eq!(evidence.signature(inverted), [!1, 0]);
    let mut empty = Evidence::new(vec![vec![]], vec![], 0).unwrap();
    empty.sync(&arena, &language);
    assert!(empty.signature(one).is_empty());
    assert!(Executor::default()
        .evaluate(&arena, &language, &empty, inverted, None)
        .is_empty());
}

#[test]
fn primitive_operations_and_truth_tables_follow_row_order() {
    let mut arena = Arena::new();
    let a = arena.input(0);
    let b = arena.input(1);
    let c = arena.input(2);
    let mut language = Language::new();
    let mut evidence = Evidence::new(
        [0xf0, 0xcc, 0xaa]
            .map(|table| repeated_rows(table).to_vec())
            .into(),
        vec![0, 0],
        70,
    )
    .unwrap();
    let mut executor = Executor::default();

    let inverted = language.apply(&mut arena, Language::NOT, &[c]);
    let selected = language.apply(&mut arena, Language::SELECT, &[a, b, inverted]);
    assert_eq!(
        executor.evaluate(&arena, &language, &evidence, selected, None),
        repeated_rows(0xc5)
    );

    assert_eq!(language.primitive(Language::AND), Some(Primitive::Lut2(8)));
    assert_eq!(language.primitive(Language::OR), Some(Primitive::Lut2(14)));
    assert_eq!(language.primitive(Language::XOR), Some(Primitive::Lut2(6)));
    let mut binary_tables = Vec::new();
    let mut expected = Vec::new();
    for operation in language.operation_ids() {
        if let Some(Primitive::Lut2(table)) = language.primitive(operation) {
            let node = language.apply(&mut arena, operation, &[b, c]);
            binary_tables.push(table);
            expected.push((node, table | (table << 4)));
        }
    }
    binary_tables.sort_unstable();
    assert_eq!(binary_tables, [1, 2, 4, 6, 7, 8, 9, 11, 13, 14]);
    evidence.sync(&arena, &language);
    assert_eq!(evidence.signature(selected), repeated_rows(0xc5));

    for table in 0..=u8::MAX {
        let operation = language.register_lut3(table);
        let node = language.apply(&mut arena, operation, &[a, b, c]);
        expected.push((node, table));
    }
    evidence.sync(&arena, &language);
    for (node, table) in expected {
        assert_eq!(evidence.signature(node), repeated_rows(table));
        assert_eq!(
            executor.evaluate(&arena, &language, &evidence, node, None),
            repeated_rows(table)
        );
    }
}
