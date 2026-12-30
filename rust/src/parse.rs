use crate::{
    ast::{Expr, NaryOp},
    context::{Context, InputWithContext},
    real::Real,
};
use inari::dec_interval;
use nom::{
    branch::alt,
    bytes::complete::{tag, take, take_while},
    character::complete::{char, digit0, digit1, one_of, satisfy, space0},
    combinator::{
        all_consuming, consumed, cut, map, map_opt, not, opt, peek, recognize, value, verify,
    },
    error::{ErrorKind as NomErrorKind, ParseError},
    multi::{fold_many0, many0_count},
    sequence::{delimited, pair, preceded, separated_pair, terminated},
    Err, Finish, IResult, Input, Mode, OutputMode, PResult, Parser,
};
use rug::{Integer, Rational};
use std::{cell::RefCell, collections::HashMap, ops::Range};

#[derive(Clone, Debug)]
enum ErrorKind<'a> {
    ExpectedChar(char),
    ExpectedEof,
    ExpectedExpr,
    UnknownIdentifier(&'a str),
    /// Errors reported by nom's combinators that should not be exposed.
    OtherNomError,
}

#[derive(Clone, Debug)]
struct Error<'a, I> {
    input: I,
    kind: ErrorKind<'a>,
}

impl<'a, I> Error<'a, I> {
    fn expected_expr(input: I) -> Self {
        Self {
            input,
            kind: ErrorKind::ExpectedExpr,
        }
    }

    fn unknown_identifier(input: I, name: &'a str) -> Self {
        Self {
            input,
            kind: ErrorKind::UnknownIdentifier(name),
        }
    }
}

impl<'a, I> ParseError<I> for Error<'a, I> {
    fn from_error_kind(input: I, kind: NomErrorKind) -> Self {
        Self {
            input,
            kind: match kind {
                NomErrorKind::Eof => ErrorKind::ExpectedEof,
                _ => ErrorKind::OtherNomError,
            },
        }
    }

    fn append(_: I, _: NomErrorKind, other: Self) -> Self {
        // Only keep the first error.
        other
    }

    fn from_char(input: I, c: char) -> Self {
        Self {
            input,
            kind: ErrorKind::ExpectedChar(c),
        }
    }
}

type ParseResult<'a, O> = IResult<InputWithContext<'a>, O, Error<'a, InputWithContext<'a>>>;

/// The results of [`expr`] memoized by the input range.
///
/// Without memoization, parsing takes exponential time in the number of `|`s,
/// as an input such as `x = y || x = y || …` is reparsed for each possible pairing of the `|`s
/// as absolute value bars.
#[derive(Default)]
pub struct ParseMemo<'a>(RefCell<HashMap<Range<usize>, ParseResult<'a, Expr>>>);

// Based on `inari::parse::parse_dec_float`.
fn parse_decimal(mant: &str) -> Option<Rational> {
    fn pow(base: u32, exp: i32) -> Rational {
        let i = Integer::from(Integer::u_pow_u(base, exp.unsigned_abs()));
        let mut r = Rational::from(i);
        if exp < 0 {
            r.recip_mut();
        }
        r
    }

    let mut parts = mant.split('.');
    let int_part = parts.next().unwrap();
    let frac_part = parts.next().unwrap_or_default();

    // 123.456 -> 123456e-3 (ulp == 1e-3)
    let log_ulp = -(frac_part.len() as i32);
    let ulp = pow(10, log_ulp);

    let i_str = [int_part, frac_part].concat();
    let i = Integer::parse_radix(i_str, 10).unwrap();
    Some(Rational::from(i) * ulp)
}

fn decimal_literal(i: InputWithContext<'_>) -> ParseResult<'_, &str> {
    map(
        alt((
            // "12", "12." or "12.3"
            recognize(pair(digit1, opt(pair(char('.'), digit0)))),
            // ".3"
            recognize(pair(char('.'), digit1)),
        )),
        |i: InputWithContext| i.source,
    )
    .parse(i)
}

fn decimal_constant(i: InputWithContext) -> ParseResult<Expr> {
    map(decimal_literal, |s| {
        let x = if let Some(x_q) = parse_decimal(s) {
            Real::from(x_q)
        } else {
            let interval_literal = ["[", s, "]"].concat();
            Real::from(dec_interval!(&interval_literal).unwrap())
        };
        Expr::constant(x)
    })
    .parse(i)
}

fn identifier_head(i: InputWithContext) -> ParseResult<char> {
    satisfy(|c| c.is_alphabetic())(i)
}

fn identifier_tail(i: InputWithContext<'_>) -> ParseResult<'_, &str> {
    map(
        recognize(many0_count(satisfy(|c| {
            c.is_alphanumeric() || c == '\'' || c == '⁻'
        }))),
        |i: InputWithContext| i.source,
    )
    .parse(i)
}

fn identifier(i: InputWithContext<'_>) -> ParseResult<'_, &str> {
    map(
        alt((tag("√"), recognize(pair(identifier_head, identifier_tail)))),
        |i: InputWithContext| i.source,
    )
    .parse(i)
}

fn name_in_context(i: InputWithContext<'_>) -> ParseResult<'_, (&Context, &str)> {
    let context_stack = i.context_stack;

    map_opt(identifier, move |name| {
        context_stack
            .iter()
            .rfind(|c| c.has(name))
            .map(|&c| (c, name))
    })
    .parse(i)
}

fn named_constant(i: InputWithContext) -> ParseResult<Expr> {
    map_opt(name_in_context, |(ctx, name)| ctx.get_constant(name)).parse(i)
}

fn function_name(i: InputWithContext<'_>) -> ParseResult<'_, (&Context, &str)> {
    verify(name_in_context, |(ctx, name)| ctx.is_function(name)).parse(i)
}

/// Nonempty, comma-separated list of expressions.
fn expr_list(i: InputWithContext) -> ParseResult<Vec<Expr>> {
    let (i, mut x) = expr(i)?;

    fold_many0(
        preceded(delimited(space0, char(','), space0), cut(expr)),
        move || vec![std::mem::take(&mut x)],
        |mut xs, x| {
            xs.push(x);
            xs
        },
    )
    .parse(i)
}

fn function_application(i: InputWithContext) -> ParseResult<Expr> {
    let (i, (ctx, name)) = function_name(i)?;

    let (rest, args) = match delimited(
        delimited(space0, char('('), space0),
        cut(expr_list),
        preceded(space0, cut(char(')'))),
    )
    .parse(i.clone())
    {
        // Without '(', the name can only be a constant.
        Err(Err::Error(e)) if ctx.get_constant(name).is_none() => return Err(Err::Failure(e)),
        r => r?,
    };

    match args[..] {
        [_] if ctx.get_constant(name).is_some() && !ctx.is_function_of_arity(name, 1) => {
            Err(Err::Error(Error::expected_expr(i)))
        }
        _ => Ok((rest, ctx.apply(name, args))),
    }
}

/// If an identifier is found, [`cut`]s with [`ErrorKind::UnknownIdentifier`]
/// (the position where the identifier is found is reported);
/// otherwise, fails in the same manner as [`identifier`].
fn fail_unknown_identifier(i: InputWithContext) -> ParseResult<Expr> {
    let (i, name) = peek(identifier).parse(i)?;

    Err(Err::Failure(Error::unknown_identifier(i, name)))
}

/// Fails with [`ErrorKind::ExpectedExpr`].
fn fail_expr(i: InputWithContext) -> ParseResult<Expr> {
    Err(Err::Error(Error::expected_expr(i)))
}

/// Returns the byte offset of the first character in `s` that the content of absolute value bars
/// cannot contain, or `s.len()` if there is none.
///
/// Such characters are unmatched right brackets and the following ones outside brackets:
/// the first characters of relational operators, `&&`, `∧` and `∨`.
/// An expression that contains such an operator outside brackets is a relational expression
/// or a logical operation, which is not taken as the content of absolute value bars.
/// Nor can the operator be inside nested bars, as the content of those would then be such an expression.
fn content_barrier(s: &str) -> usize {
    let mut depth = 0;
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '⌈' | '⌊' => depth += 1,
            ')' | ']' | '⌉' | '⌋' => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
            }
            '=' | '<' | '>' | '≤' | '≥' | '&' | '∧' | '∨' if depth == 0 => return i,
            _ => (),
        }
    }
    s.len()
}

fn expr_within_bars_terminated_with_space0(i: InputWithContext) -> ParseResult<Expr> {
    use crate::{
        ast::{
            BinaryOp::{And, Eq, Ge, Gt, Le, Lt, Or},
            UnaryOp::Not,
        },
        binary, bool_constant, unary,
    };

    let barrier = content_barrier(i.source);
    let mut o = recognize(take_while(|c| c != '|')).parse(i.clone())?;
    let mut even_bars_taken = true;
    loop {
        let (rest, taken) = o;
        if taken.source.len() > barrier {
            // None of the remaining candidates is an absolute value.
            // Skipping them reduces the time to parse a long chain of `||` operators.
            return expr(i);
        }
        if even_bars_taken {
            if let Ok((_, x)) = all_consuming(terminated(expr, space0)).parse(taken.clone()) {
                match x {
                    bool_constant!(_)
                    | unary!(Not, _)
                    | binary!(And | Eq | Ge | Gt | Le | Lt | Or, _, _) => {
                        // Not an absolute value.
                    }
                    _ => return Ok((rest, x)),
                }
            }
        }
        if rest.input_len() == 0 {
            // Reached the end of input. All we can do is return a meaningful error.
            return expr(taken);
        }
        // Do not use `taken.input_len()`, which returns the number of bytes instead of chars.
        o = recognize(pair(
            take(taken.source.chars().count() + 1),
            take_while(|c| c != '|'),
        ))
        .parse(i.clone())?;
        even_bars_taken = !even_bars_taken;
    }
}

/// The inverse operation of [`cut`]; converts [`Err::Failure`] back to [`Err::Error`].
pub fn decut<I, F>(parser: F) -> impl Parser<I, Output = F::Output, Error = F::Error>
where
    F: Parser<I>,
{
    Decut { parser }
}

pub struct Decut<F> {
    parser: F,
}

impl<I, F> Parser<I> for Decut<F>
where
    F: Parser<I>,
{
    type Output = F::Output;
    type Error = F::Error;

    #[inline(always)]
    fn process<OM: OutputMode>(&mut self, input: I) -> PResult<OM, I, Self::Output, Self::Error> {
        match self.parser.process::<OM>(input) {
            Err(Err::Error(e)) => Err(Err::Error(e)),
            Err(Err::Failure(e)) => Err(Err::Error(OM::Error::bind(|| e))),
            Err(Err::Incomplete(i)) => Err(Err::Incomplete(i)),
            Ok((i, o)) => Ok((i, o)),
        }
    }
}

fn primary_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();

    map(
        consumed(alt((
            decimal_constant,
            function_application,
            named_constant,
            fail_unknown_identifier,
            delimited(
                terminated(char('('), space0),
                cut(expr),
                preceded(space0, cut(char(')'))),
            ),
            map(
                delimited(
                    terminated(char('['), space0),
                    cut(expr_list),
                    preceded(space0, cut(char(']'))),
                ),
                |xs| Expr::nary(NaryOp::List, xs),
            ),
            map(
                delimited(
                    delimited(char('|'), peek(not(char('|'))), space0),
                    // Not an OR expression (unless it's called from the case below).
                    // So we can cut when no expression is found.
                    cut(expr_within_bars_terminated_with_space0),
                    cut(char('|')),
                ),
                move |x| builtin.apply("abs", vec![x]),
            ),
            map(
                delimited(
                    terminated(char('|'), space0),
                    // Possibly an OR expression. We must not cut when no expression is found.
                    // The above case is called recursively, so we also need to cancel cut.
                    decut(expr_within_bars_terminated_with_space0),
                    cut(char('|')),
                ),
                move |x| builtin.apply("abs", vec![x]),
            ),
            map(
                delimited(
                    terminated(char('⌈'), space0),
                    cut(expr),
                    preceded(space0, cut(char('⌉'))),
                ),
                move |x| builtin.apply("ceil", vec![x]),
            ),
            map(
                delimited(
                    terminated(char('⌊'), space0),
                    cut(expr),
                    preceded(space0, cut(char('⌋'))),
                ),
                move |x| builtin.apply("floor", vec![x]),
            ),
            fail_expr,
        ))),
        |(i, x)| x.with_source_range(i.source_range),
    )
    .parse(i)
}

// ^ is right-associative; x^y^z is equivalent to x^(y^z).
fn power_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();

    map(
        pair(
            primary_expr,
            opt(pair(
                delimited(
                    space0,
                    alt((value("^^", tag("^^")), value("^", char('^')))),
                    space0,
                ),
                cut(unary_expr),
            )),
        ),
        move |(x, op_y)| match op_y {
            Some((op, y)) => {
                let range = x.source_range.start..y.source_range.end;
                builtin.apply(op, vec![x, y]).with_source_range(range)
            }
            _ => x,
        },
    )
    .parse(i)
}

fn unary_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();

    alt((
        preceded(pair(char('+'), space0), cut(unary_expr)),
        map(
            consumed(separated_pair(
                alt((
                    value("~", char('~')),
                    value("-", one_of("-−")), // a hyphen-minus or a minus sign
                    value("!", one_of("!¬")),
                )),
                space0,
                cut(unary_expr),
            )),
            move |(i, (op, x))| builtin.apply(op, vec![x]).with_source_range(i.source_range),
        ),
        power_expr,
    ))
    .parse(i)
}

fn multiplicative_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();
    let (i, mut x) = unary_expr(i)?;

    fold_many0(
        alt((
            // x * y
            // x / y
            pair(
                delimited(
                    space0,
                    alt((value("*", char('*')), value("/", char('/')))),
                    space0,
                ),
                cut(unary_expr),
            ),
            // 2x
            // x y
            pair(value("*", space0), power_expr),
        )),
        move || std::mem::take(&mut x),
        move |xs, (op, y)| {
            let range = xs.source_range.start..y.source_range.end;
            builtin.apply(op, vec![xs, y]).with_source_range(range)
        },
    )
    .parse(i)
}

fn additive_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();
    let (i, mut x) = multiplicative_expr(i)?;

    fold_many0(
        pair(
            delimited(
                space0,
                alt((
                    value("+", char('+')),
                    value("-", one_of("-−")), // a hyphen-minus or a minus sign
                )),
                space0,
            ),
            cut(multiplicative_expr),
        ),
        move || std::mem::take(&mut x),
        move |xs, (op, y)| {
            let range = xs.source_range.start..y.source_range.end;
            builtin.apply(op, vec![xs, y]).with_source_range(range)
        },
    )
    .parse(i)
}

// Relational operators can be chained: x op1 y op2 z is equivalent to x op1 y ∧ y op2 z.
fn relational_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();
    let (i, mut side) = additive_expr(i)?;

    map(
        fold_many0(
            pair(
                delimited(
                    space0,
                    alt((
                        value("=", char('=')),
                        value(">=", alt((tag(">="), tag("≥")))),
                        value(">", char('>')),
                        value("<=", alt((tag("<="), tag("≤")))),
                        value("<", char('<')),
                    )),
                    space0,
                ),
                cut(additive_expr),
            ),
            move || (vec![], vec![std::mem::take(&mut side)]),
            |(mut ops, mut sides), (op, side)| {
                ops.push(op);
                sides.push(side);
                (ops, sides)
            },
        ),
        move |(ops, sides)| {
            assert_eq!(sides.len(), ops.len() + 1);
            if sides.len() == 1 {
                sides.into_iter().next().unwrap()
            } else {
                ops.iter()
                    .zip(sides.windows(2))
                    .map(|(op, sides)| {
                        let range = sides[0].source_range.start..sides[1].source_range.end;
                        builtin.apply(op, sides.to_vec()).with_source_range(range)
                    })
                    .reduce(|xs, y| {
                        let range = xs.source_range.start..y.source_range.end;
                        builtin.apply("&&", vec![xs, y]).with_source_range(range)
                    })
                    .unwrap()
            }
        },
    )
    .parse(i)
}

fn and_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();
    let (i, mut x) = relational_expr(i)?;

    fold_many0(
        preceded(
            delimited(space0, alt((tag("&&"), tag("∧"))), space0),
            cut(relational_expr),
        ),
        move || std::mem::take(&mut x),
        move |xs, y| {
            let range = xs.source_range.start..y.source_range.end;
            builtin.apply("&&", vec![xs, y]).with_source_range(range)
        },
    )
    .parse(i)
}

fn or_expr(i: InputWithContext) -> ParseResult<Expr> {
    let builtin = i.context_stack.first().unwrap();
    let (i, mut x) = and_expr(i)?;

    fold_many0(
        preceded(
            delimited(space0, alt((tag("||"), tag("∨"))), space0),
            cut(and_expr),
        ),
        move || std::mem::take(&mut x),
        move |xs, y| {
            let range = xs.source_range.start..y.source_range.end;
            builtin.apply("||", vec![xs, y]).with_source_range(range)
        },
    )
    .parse(i)
}

fn expr(i: InputWithContext) -> ParseResult<Expr> {
    if let Some(r) = i.memo.0.borrow().get(&i.source_range) {
        return r.clone();
    }
    let r = or_expr(i.clone());
    i.memo.0.borrow_mut().insert(i.source_range, r.clone());
    r
}

/// Parses an expression.
pub fn parse_expr(source: &str, context_stack: &[&Context]) -> Result<Expr, String> {
    let memo = ParseMemo::default();
    let i = InputWithContext::new(source, context_stack, &memo);
    let r = all_consuming(delimited(space0, expr, space0))
        .parse(i.clone())
        .finish();
    match r {
        Ok((_, x)) => Ok(x),
        Err(e) => Err(convert_error(i, e)),
    }
}

pub fn format_error(source: &str, range: Range<usize>, message: &str) -> String {
    assert!(range.start <= range.end && range.end <= source.len());

    let offset = |substr: &str| {
        use nom::Offset;
        source.offset(substr)
    };

    let (line, source_line) = source
        .split('\n') // Do not use `.lines()` which ignores a final line ending.
        .enumerate()
        .take_while(|(_, line)| offset(line) <= range.start)
        .last()
        .unwrap();
    let start_in_line = range.start - offset(source_line);
    let end_in_line = (range.end - offset(source_line)).min(source_line.len());
    let col = source_line[..start_in_line].chars().count();
    let n_cols = source_line[start_in_line..end_in_line].chars().count();
    let decoration = match n_cols {
        0 => "^".to_owned(),
        _ => "~".repeat(n_cols),
    };

    format!(
        r"
input:{}:{}: error: {}
{}
{:col$}{}
",
        line + 1,
        col + 1,
        message,
        source_line,
        "",
        decoration
    )
}

fn convert_error(input: InputWithContext, e: Error<InputWithContext>) -> String {
    use nom::Offset;

    let source = input.source;
    let offset = source.offset(e.input.source);
    let len = match e.kind {
        ErrorKind::UnknownIdentifier(name) => name.len(),
        _ => 0,
    };

    let message = match e.kind {
        ErrorKind::ExpectedChar(c) => format!("expected '{}'", c),
        ErrorKind::ExpectedEof => "unexpected input".to_owned(),
        ErrorKind::ExpectedExpr => "expected expression".to_owned(),
        ErrorKind::UnknownIdentifier(name) => format!("'{}' is not defined", name),
        _ => panic!("unexpected error kind"),
    };

    format_error(source, offset..offset + len, &message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{Def, VarProps};

    #[test]
    fn parse_expr() {
        let ctx = Context::new()
            .def(["a"], Def::var("a", VarProps::default()))
            .def(["b"], Def::var("b", VarProps::default()))
            .def(["k"], Def::var("k", VarProps::default()))
            .def(["n"], Def::var("n", VarProps::default()))
            .def(["z"], Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let f = super::parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            assert_eq!(format!("{}", f.dump_short()), expected);
        };

        test("false", "False");
        test("true", "True");
        test("e", "E");
        test("gamma", "EulerGamma");
        test("γ", "EulerGamma");
        test("pi", "@");
        test("π", "@");
        test("i", "(Complex 0 1)");
        test("[x, y, z]", "(List x y z)");
        test("|x|", "(Abs x)");
        test("||x| + y|", "(Abs (Add (Abs x) y))");
        test("|x + |y||", "(Abs (Add x (Abs y)))");
        test(
            "y = ||x|| || |||x|| + |||y|||| = y",
            "(Or (Eq y (Abs (Abs x))) (Eq (Abs (Add (Abs (Abs x)) (Abs (Abs (Abs y))))) y))",
        );
        test("y = x || x || x", "(Eq y (Mul (Mul x (Abs (Abs x))) x))");
        test(
            "y = x || x || x = y",
            "(And (Eq y (Mul (Mul x (Abs (Abs x))) x)) (Eq (Mul (Mul x (Abs (Abs x))) x) y))",
        );
        test(
            // Parsed as "y = x ||x| x| = y" instead of "y = x || x |x| = y".
            "y = x || x | x | = y",
            "(And (Eq y (Mul x (Abs (Mul (Abs x) x)))) (Eq (Mul x (Abs (Mul (Abs x) x))) y))",
        );
        test("true || true || true", "(Or (Or True True) True)");
        test("⌈x⌉", "(Ceil x)");
        test("⌊x⌋", "(Floor x)");
        test("abs(x)", "(Abs x)");
        test("cos⁻¹(x)", "(Acos x)");
        test("sec⁻¹(x)", "(Acos (Div 1 x))");
        test("cosh⁻¹(x)", "(Acosh x)");
        test("sech⁻¹(x)", "(Acosh (Div 1 x))");
        test("Ai(x)", "(AiryAi x)");
        test("Ai'(x)", "(AiryAiPrime x)");
        test("Bi(x)", "(AiryBi x)");
        test("Bi'(x)", "(AiryBiPrime x)");
        test("arg(x)", "(Arg x)");
        test("sin⁻¹(x)", "(Asin x)");
        test("csc⁻¹(x)", "(Asin (Div 1 x))");
        test("sinh⁻¹(x)", "(Asinh x)");
        test("csch⁻¹(x)", "(Asinh (Div 1 x))");
        test("tan⁻¹(x)", "(Atan x)");
        test("cot⁻¹(x)", "(Atan (Div 1 x))");
        test("tanh⁻¹(x)", "(Atanh x)");
        test("coth⁻¹(x)", "(Atanh (Div 1 x))");
        test("ceil(x)", "(Ceil x)");
        test("Chi(x)", "(Chi x)");
        test("Ci(x)", "(Ci x)");
        test("~x", "(Conj x)");
        test("cos(x)", "(Cos x)");
        test("sec(x)", "(Div 1 (Cos x))");
        test("cosh(x)", "(Cosh x)");
        test("sech(x)", "(Div 1 (Cosh x))");
        test("psi(x)", "(Digamma x)");
        test("ψ(x)", "(Digamma x)");
        test("Ei(x)", "(Ei x)");
        test("E(x)", "(EllipticE x)");
        test("K(x)", "(EllipticK x)");
        test("erf(x)", "(Erf x)");
        test("erfc(x)", "(Erfc x)");
        test("erfi(x)", "(Erfi x)");
        test("exp(x)", "(Exp x)");
        test("floor(x)", "(Floor x)");
        test("C(x)", "(FresnelC x)");
        test("S(x)", "(FresnelS x)");
        test("Gamma(x)", "(Gamma x)");
        test("Γ(x)", "(Gamma x)");
        test("Im(x)", "(Im x)");
        test("erf⁻¹(x)", "(InverseErf x)");
        test("erfc⁻¹(x)", "(InverseErfc x)");
        assert!(super::parse_expr("x⁻¹", &[Context::builtin(), &ctx]).is_err());
        test("li(x)", "(Li x)");
        test("log(x)", "(Ln x)");
        test("logGamma(x)", "(LnGamma x)");
        test("logΓ(x)", "(LnGamma x)");
        test("-x", "(Neg x)"); // hyphen-minus
        test("−x", "(Neg x)"); // minus sign
        test("Re(x)", "(Re x)");
        test("Shi(x)", "(Shi x)");
        test("Si(x)", "(Si x)");
        test("sgn(x)", "(Sign x)");
        test("sin(x)", "(Sin x)");
        test("csc(x)", "(Div 1 (Sin x))");
        test("sinc(x)", "(Sinc x)");
        test("sinh(x)", "(Sinh x)");
        test("csch(x)", "(Div 1 (Sinh x))");
        test("sqrt(x)", "(Sqrt x)");
        test("√(x)", "(Sqrt x)");
        assert!(super::parse_expr("√x", &[Context::builtin(), &ctx]).is_err());
        test("tan(x)", "(Tan x)");
        test("cot(x)", "(Cot x)");
        test("tanh(x)", "(Tanh x)");
        test("coth(x)", "(Div 1 (Tanh x))");
        test("coth(i x)", "(Coth (Mul (Complex 0 1) x))");
        test("zeta(x)", "(Zeta x)");
        test("ζ(x)", "(Zeta x)");
        test("ζ(i x)", "(HurwitzZeta (Mul (Complex 0 1) x) 1)");
        test("atan2(y, x)", "(Atan2 y x)");
        test("I(n, x)", "(BesselI n x)");
        test("J(n, x)", "(BesselJ n x)");
        test("K(n, x)", "(BesselK n x)");
        test("Y(n, x)", "(BesselY n x)");
        test("Beta(a, b)", "(Beta a b)");
        test("Β(a, b)", "(Beta a b)");
        test("E(x, m)", "(EllipticEInc x m)");
        test("F(x, m)", "(EllipticFInc x m)");
        test("Pi(n, m)", "(EllipticPi n m)");
        test("Π(n, m)", "(EllipticPi n m)");
        test("En(n, x)", "(ExpIntegralE n x)");
        test("Gamma(a, x)", "(GammaInc a x)");
        test("Γ(a, x)", "(GammaInc a x)");
        test("gamma(a, x)", "(GammaIncLower a x)");
        test("γ(a, x)", "(GammaIncLower a x)");
        test("P(a, x)", "(GammaIncLowerRegularized a x)");
        test("Q(a, x)", "(GammaIncRegularized a x)");
        test("zeta(x, a)", "(HurwitzZeta x a)");
        test("ζ(x, a)", "(HurwitzZeta x a)");
        test("P⁻¹(a, y)", "(InverseGammaIncLowerRegularized a y)");
        test("Q⁻¹(a, y)", "(InverseGammaIncRegularized a y)");
        test("cd⁻¹(x, m)", "(InverseJacobiCD x m)");
        test("dc⁻¹(x, m)", "(InverseJacobiCD (Div 1 x) m)");
        test("cn⁻¹(x, m)", "(InverseJacobiCN x m)");
        test("nc⁻¹(x, m)", "(InverseJacobiCN (Div 1 x) m)");
        test("dn⁻¹(x, m)", "(InverseJacobiDN x m)");
        test("nd⁻¹(x, m)", "(InverseJacobiDN (Div 1 x) m)");
        test("sc⁻¹(x, m)", "(InverseJacobiSC x m)");
        test("cs⁻¹(x, m)", "(InverseJacobiSC (Div 1 x) m)");
        test("sd⁻¹(x, m)", "(InverseJacobiSD x m)");
        test("ds⁻¹(x, m)", "(InverseJacobiSD (Div 1 x) m)");
        test("sn⁻¹(x, m)", "(InverseJacobiSN x m)");
        test("ns⁻¹(x, m)", "(InverseJacobiSN (Div 1 x) m)");
        test("cd(x, m)", "(Jacobi(C, D) x m)");
        test("cn(x, m)", "(Jacobi(C, N) x m)");
        test("nc(x, m)", "(Div 1 (Jacobi(C, N) x m))");
        test("cs(x, m)", "(Jacobi(C, S) x m)");
        test("dc(x, m)", "(Jacobi(D, C) x m)");
        test("dn(x, m)", "(Jacobi(D, N) x m)");
        test("nd(x, m)", "(Div 1 (Jacobi(D, N) x m))");
        test("ds(x, m)", "(Jacobi(D, S) x m)");
        test("sc(x, m)", "(Jacobi(S, C) x m)");
        test("sd(x, m)", "(Jacobi(S, D) x m)");
        test("sn(x, m)", "(Jacobi(S, N) x m)");
        test("ns(x, m)", "(Div 1 (Jacobi(S, N) x m))");
        test("nc(i x, m)", "(Jacobi(N, C) (Mul (Complex 0 1) x) m)");
        test("nd(i x, m)", "(Jacobi(N, D) (Mul (Complex 0 1) x) m)");
        test("ns(i x, m)", "(Jacobi(N, S) (Mul (Complex 0 1) x) m)");
        test("W(x)", "(LambertW 0 x)");
        test("W(k, x)", "(LambertW k x)");
        test("log(b, x)", "(Log b x)");
        test("mod(x, y)", "(Mod x y)");
        test("psi(n, x)", "(PolyGamma n x)");
        test("ψ(n, x)", "(PolyGamma n x)");
        test("Li(n, x)", "(PolyLog n x)");
        test("gcd(x, y, z)", "(Gcd (Gcd x y) z)");
        test("lcm(x, y, z)", "(Lcm (Lcm x y) z)");
        test("max(x, y, z)", "(Max (Max x y) z)");
        test("min(x, y, z)", "(Min (Min x y) z)");
        test("Beta(x, a, b)", "(BetaInc x a b)");
        test("Β(x, a, b)", "(BetaInc x a b)");
        test("I(x, a, b)", "(BetaIncRegularized x a b)");
        test("I⁻¹(y, a, b)", "(InverseBetaIncRegularized y a b)");
        test("Pi(n, x, m)", "(EllipticPiInc n x m)");
        test("Π(n, x, m)", "(EllipticPiInc n x m)");
        test("if(x = 0, y)", "(IfThenElse (Boole (Eq x 0)) y ¿)");
        test("if(x = 0, y, z)", "(IfThenElse (Boole (Eq x 0)) y z)");
        test(
            "if(x = 0, y, x = 1, z)",
            "(IfThenElse (Boole (Eq x 0)) y (IfThenElse (Boole (Eq x 1)) z ¿))",
        );
        test(
            "if(x = 0, y, x = 1, z, k)",
            "(IfThenElse (Boole (Eq x 0)) y (IfThenElse (Boole (Eq x 1)) z k))",
        );
        test("largest([x, y, z], k)", "(RankedMax (List x y z) k)");
        test("smallest([x, y, z], k)", "(RankedMin (List x y z) k)");
        test("root([x, y, z], k)", "(Root (List x y z) k)");
        test("x ^ y ^ z", "(Pow x (Pow y z))");
        test("-x ^ -y", "(Neg (Pow x (Neg y)))");
        test("x ^^ y ^^ z", "(PowRational x (PowRational y z))");
        test("-x ^^ -y", "(Neg (PowRational x (Neg y)))");
        test("+x", "x");
        test("2x", "(Mul 2 x)");
        test("γ(x)", "(Mul EulerGamma x)");
        test("x y z", "(Mul (Mul x y) z)");
        test("x * y * z", "(Mul (Mul x y) z)");
        test("x / y / z", "(Div (Div x y) z)");
        test("x + y + z", "(Add (Add x y) z)");
        test("x - y - z", "(Sub (Sub x y) z)"); // hyphen-minus
        test("x − y − z", "(Sub (Sub x y) z)"); // minus sign
        test("x + y z", "(Add x (Mul y z))");
        test("(x + y) z", "(Mul (Add x y) z)");
        test("x = y", "(Eq x y)");
        test("x >= y", "(Ge x y)");
        test("x ≥ y", "(Ge x y)");
        test("x > y", "(Gt x y)");
        test("x <= y", "(Le x y)");
        test("x ≤ y", "(Le x y)");
        test("x < y", "(Lt x y)");
        test("x = y = z", "(And (Eq x y) (Eq y z))");
        test("!x", "(Not x)");
        test("¬x", "(Not x)");
        test("x && y", "(And x y)");
        test("x ∧ y", "(And x y)");
        test("x || y", "(Or x y)");
        test("x ∨ y", "(Or x y)");
        test("x = y && y = z", "(And (Eq x y) (Eq y z))");
        test("x = y || y = z", "(Or (Eq x y) (Eq y z))");
        test(
            "x = y || y = z && z = x",
            "(Or (Eq x y) (And (Eq y z) (Eq z x)))",
        );
        test(
            "(x = y || y = z) && z = x",
            "(And (Or (Eq x y) (Eq y z)) (Eq z x))",
        );
    }

    /// Checks the test cases for `findAbsoluteValueBars` in the renderer,
    /// which mimics how the parser pairs up absolute value bars.
    ///
    /// If the file does not exist, generates it instead.
    #[test]
    fn absolute_value_bars() {
        use crate::ast::{ExprKind, UnaryOp};
        use std::{
            collections::{BTreeSet, HashSet},
            fmt::Write,
            fs,
            path::Path,
        };

        fn trim_spaces(source: &str, r: Range<usize>) -> Range<usize> {
            let s = &source[r.clone()];
            let start = r.start + (s.len() - s.trim_start_matches([' ', '\t']).len());
            let end = r.end - (s.len() - s.trim_end_matches([' ', '\t']).len());
            start..end
        }

        fn collect_bars(source: &str, e: &Expr, bars: &mut BTreeSet<(usize, usize)>) {
            if matches!(e.kind, ExprKind::Unary(UnaryOp::Abs, _)) {
                let mut r = e.source_range.clone();
                // A parenthesized expression is given the source range that includes the parentheses,
                // along with the unary plus operators that the expression is preceded by.
                loop {
                    if source[r.clone()].starts_with('(') {
                        r = trim_spaces(source, r.start + 1..r.end - 1);
                    } else if source[r.clone()].starts_with('+') {
                        r = trim_spaces(source, r.start + 1..r.end);
                    } else {
                        break;
                    }
                }
                if source[r.clone()].starts_with('|') {
                    let char_offset = |i: usize| source[..i].chars().count();
                    bars.insert((char_offset(r.start), char_offset(r.end) - 1));
                }
            }
            match &e.kind {
                ExprKind::Unary(_, x) | ExprKind::Pown(x, _) | ExprKind::Rootn(x, _) => {
                    collect_bars(source, x, bars);
                }
                ExprKind::Binary(_, x, y) => {
                    collect_bars(source, x, bars);
                    collect_bars(source, y, bars);
                }
                ExprKind::Ternary(_, x, y, z) => {
                    collect_bars(source, x, bars);
                    collect_bars(source, y, bars);
                    collect_bars(source, z, bars);
                }
                ExprKind::Quaternary(_, x, y, z, w) => {
                    collect_bars(source, x, bars);
                    collect_bars(source, y, bars);
                    collect_bars(source, z, bars);
                    collect_bars(source, w, bars);
                }
                ExprKind::Nary(_, xs) => {
                    for x in xs {
                        collect_bars(source, x, bars);
                    }
                }
                _ => (),
            }
        }

        /// Returns all nonempty strings over `alphabet` of length up to `max_len`.
        fn strings(alphabet: &[char], max_len: usize) -> Vec<String> {
            let mut all = vec![];
            let mut ss = vec![String::new()];
            for _ in 0..max_len {
                ss = ss
                    .iter()
                    .flat_map(|s| alphabet.iter().map(move |c| format!("{s}{c}")))
                    .collect();
                all.extend(ss.iter().cloned());
            }
            all
        }

        let handpicked = [
            "|x|",
            "||x| + y|",
            "|x + |y||",
            "y = ||x|| || |||x|| + |||y|||| = y",
            "y = x || x || x",
            "y = x || x || x = y",
            "y = x || x | x | = y",
            "true || true || true",
            "x = y || |x| = 1",
            "x = y ∨ |x| = 1",
            "|x| = 1 || |y| = 1",
            "|x| = 1 && |y| = 1",
            "|x| = 1 ∧ ¬(|y| = 1)",
            "|x| < |y| < |x + y|",
            "(|x|)",
            "( |x| )",
            "((|x|))",
            "|(x)|",
            "|+x|",
            "|−x|",
            "|~x|",
            "|!x x|",
            "!|x|",
            "|x|^|y|",
            "|x^|y||",
            "|x|^^|y|",
            "|x||y|",
            "|x|\t|y|",
            "|x |y| x|",
            "|x|y|x|",
            "2|x|",
            "|x| ∨ |y| = 1",
            "atan2(|y|, |x|)",
            "abs(|x|)",
            "[|x|, |y|]",
            "⌊|x|⌋ = ⌈|y|⌉",
            "|⌊x⌋| + |⌈y⌉|",
            "|sin(|x|)|",
            "|if(x > 0, x, −x)|",
            "y = if(|x| < 1 || |x| > 2, |x|, 0)",
            "y = |if(x < 0 ∧ |y| < 1, x, y)|",
            "y = if(x = 1 || |y| = 1, |x|, 0) || x = |y|",
            "y = if(!(|x| < 1), ||x| − 1|, 0)",
        ];
        for input in handpicked {
            assert!(
                super::parse_expr(input, &[Context::builtin()]).is_ok(),
                "{input}"
            );
        }
        let inputs = handpicked
            .into_iter()
            .map(String::from)
            .chain(strings(&['x', '|', ' ', '='], 8))
            .chain(strings(&['x', '|', ' ', '=', '!', '+', '(', ')'], 6))
            .filter(|s| s.matches('|').count() >= 2);

        let mut seen = HashSet::new();
        let mut actual = String::new();
        for input in inputs {
            if !seen.insert(input.clone()) {
                continue;
            }
            let Ok(e) = super::parse_expr(&input, &[Context::builtin()]) else {
                continue;
            };
            let mut bars = BTreeSet::new();
            collect_bars(&input, &e, &mut bars);
            let bars = bars
                .into_iter()
                .map(|(l, r)| format!("[{l},{r}]"))
                .collect::<Vec<_>>()
                .join(",");
            writeln!(actual, "[{input:?},[{bars}]]").unwrap();
        }

        let path = Path::new("../src/renderer/absoluteValueBars.jsonl");
        if path.exists() {
            let expected = fs::read_to_string(path).unwrap();
            for (e, a) in expected.lines().zip(actual.lines()) {
                assert_eq!(e, a);
            }
            assert_eq!(expected.lines().count(), actual.lines().count());
        } else {
            fs::write(path, actual).unwrap();
        }
    }
}
