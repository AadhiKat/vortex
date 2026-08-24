// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::array_session;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::PrimitiveArray;
use crate::assert_arrays_eq;
use crate::builtins::ArrayBuiltins;
use crate::dtype::NativePType;
use crate::dtype::half::f16;
use crate::scalar::Scalar;
use crate::scalar_fn::fns::operators::Operator;

fn apply_reference<T: NativePType>(lhs: T, rhs: T, op: Operator) -> bool {
    match op {
        Operator::Eq => lhs.is_eq(rhs),
        Operator::NotEq => !lhs.is_eq(rhs),
        Operator::Gt => lhs.is_gt(rhs),
        Operator::Gte => lhs.is_ge(rhs),
        Operator::Lt => lhs.is_lt(rhs),
        Operator::Lte => lhs.is_le(rhs),
        _ => unreachable!("primitive comparison test requires a comparison operator"),
    }
}

fn assert_primitive_comparison<T>(
    len: usize,
    op: Operator,
    lhs_pattern: [T; 4],
    rhs_pattern: [T; 4],
) -> VortexResult<()>
where
    T: NativePType,
    Scalar: From<T>,
{
    let mut ctx = array_session().create_execution_ctx();
    let lhs_values = lhs_pattern
        .into_iter()
        .cycle()
        .take(len)
        .collect::<Vec<_>>();
    let rhs_values = rhs_pattern
        .into_iter()
        .cycle()
        .take(len)
        .collect::<Vec<_>>();

    let expected = lhs_values
        .iter()
        .copied()
        .zip(rhs_values.iter().copied())
        .map(|(lhs, rhs)| apply_reference(lhs, rhs, op))
        .collect::<Vec<_>>();
    let result = PrimitiveArray::from_iter(lhs_values.clone())
        .into_array()
        .binary(
            PrimitiveArray::from_iter(rhs_values.clone()).into_array(),
            op,
        )?;
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    let constant = lhs_pattern[1];
    let expected = lhs_values
        .iter()
        .copied()
        .map(|lhs| apply_reference(lhs, constant, op))
        .collect::<Vec<_>>();
    let result = PrimitiveArray::from_iter(lhs_values)
        .into_array()
        .binary(ConstantArray::new(constant, len).into_array(), op)?;
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    let expected = rhs_values
        .iter()
        .copied()
        .map(|rhs| apply_reference(constant, rhs, op))
        .collect::<Vec<_>>();
    let result = ConstantArray::new(constant, len)
        .into_array()
        .binary(PrimitiveArray::from_iter(rhs_values).into_array(), op)?;
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    Ok(())
}

#[test]
fn test_compare_primitive_type_operator_and_bitmap_boundaries() -> VortexResult<()> {
    const OPERATORS: [Operator; 6] = [
        Operator::Eq,
        Operator::NotEq,
        Operator::Gt,
        Operator::Gte,
        Operator::Lt,
        Operator::Lte,
    ];
    const LHS_FLOAT_PATTERN: [f32; 4] = [
        1.0, // Less than the right value.
        5.0, // Equal to the right value.
        9.0, // Greater than the right value.
        2.0, // Less than the right value.
    ];
    const RHS_FLOAT_PATTERN: [f32; 4] = [
        3.0, // Greater than the left value.
        5.0, // Equal to the left value.
        7.0, // Less than the left value.
        4.0, // Greater than the left value.
    ];

    macro_rules! assert_integer_types {
        ($len:expr, $op:expr, $($T:ty),+ $(,)?) => {
            $(assert_primitive_comparison::<$T>(
                $len,
                $op,
                [
                    1, // Less than the right value.
                    5, // Equal to the right value.
                    9, // Greater than the right value.
                    2, // Less than the right value.
                ],
                [
                    3, // Greater than the left value.
                    5, // Equal to the left value.
                    7, // Less than the left value.
                    4, // Greater than the left value.
                ],
            )?;)+
        };
    }

    for len in [
        63, // One row before a complete bitmap word.
        64, // One complete bitmap word.
        65, // One row after a complete bitmap word.
    ] {
        for op in OPERATORS {
            assert_integer_types!(len, op, u8, u16, u32, u64, i8, i16, i32, i64);
            assert_primitive_comparison::<f16>(
                len,
                op,
                LHS_FLOAT_PATTERN.map(f16::from_f32),
                RHS_FLOAT_PATTERN.map(f16::from_f32),
            )?;
            assert_primitive_comparison::<f32>(len, op, LHS_FLOAT_PATTERN, RHS_FLOAT_PATTERN)?;
            assert_primitive_comparison::<f64>(
                len,
                op,
                LHS_FLOAT_PATTERN.map(f64::from),
                RHS_FLOAT_PATTERN.map(f64::from),
            )?;
        }
    }

    Ok(())
}

#[test]
fn test_compare_primitive_empty() -> VortexResult<()> {
    let mut ctx = array_session().create_execution_ctx();
    let lhs = PrimitiveArray::from_iter(Vec::<i64>::new()).into_array();
    let rhs = PrimitiveArray::from_iter(Vec::<i64>::new()).into_array();

    let result = lhs.binary(rhs, Operator::Eq)?;

    assert_arrays_eq!(result, BoolArray::from_iter(Vec::<bool>::new()), &mut ctx);

    Ok(())
}

#[test]
fn test_compare_primitive_nullable_bitmap_boundary() -> VortexResult<()> {
    let mut ctx = array_session().create_execution_ctx();
    let lhs = (0..65)
        .map(|index| (!matches!(index, 0 | 63)).then_some(index as i64))
        .collect::<Vec<_>>();
    let rhs = (0..65)
        .map(|index| (!matches!(index, 1 | 64)).then_some((64 - index) as i64))
        .collect::<Vec<_>>();
    let expected = lhs
        .iter()
        .copied()
        .zip(rhs.iter().copied())
        .map(|(lhs, rhs)| lhs.zip(rhs).map(|(lhs, rhs)| lhs < rhs))
        .collect::<Vec<_>>();

    let result = PrimitiveArray::from_option_iter(lhs).into_array().binary(
        PrimitiveArray::from_option_iter(rhs).into_array(),
        Operator::Lt,
    )?;
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    Ok(())
}
