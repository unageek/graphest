import { Range } from "../common/range";
import { findAbsoluteValueBars } from "./absoluteValueBars";
import { getDecorations, Token, tokenize, TokenKind } from "./relationUtils";

test("getDecorations highlights the innermost brackets", () => {
  const highlighted = (rel: string, cursor: number) => {
    const tokens = [...tokenize(rel)];
    const decs = getDecorations(
      tokens,
      findAbsoluteValueBars(tokens),
      new Range(cursor, cursor),
    );
    return [
      ...decs.highlightedLeftBrackets,
      ...decs.highlightedRightBrackets,
    ].map((t) => t.range.start);
  };

  expect(highlighted("|x| + (|y|)", 1)).toStrictEqual([0, 2]);
  expect(highlighted("|x| + (|y|)", 7)).toStrictEqual([6, 10]);
  expect(highlighted("|x| + (|y|)", 8)).toStrictEqual([7, 9]);
  expect(highlighted("|x| + (|y|)", 10)).toStrictEqual([6, 10]);
  expect(highlighted("x = 1 || y = 1", 7)).toStrictEqual([]);
});

test("getDecorations highlights the function name with the parentheses", () => {
  const highlighted = (rel: string, cursor: number) => {
    const tokens = [...tokenize(rel)];
    const decs = getDecorations(
      tokens,
      findAbsoluteValueBars(tokens),
      new Range(cursor, cursor),
    );
    return decs.highlightedFunctionNames.map((t) => t.source);
  };

  expect(highlighted("sin(x)", 4)).toStrictEqual(["sin"]);
  expect(highlighted("sin (x)", 5)).toStrictEqual(["sin"]);
  expect(highlighted("sin()", 4)).toStrictEqual(["sin"]);
  expect(highlighted("√(x)", 2)).toStrictEqual(["√"]);
  expect(highlighted("sin(|x|)", 5)).toStrictEqual([]);
  expect(highlighted("sin(x, y)", 4)).toStrictEqual([]);
  expect(highlighted("x(x − 1)", 2)).toStrictEqual([]);
  expect(highlighted("γ(x)", 2)).toStrictEqual([]);
  expect(highlighted("γ(x, y)", 2)).toStrictEqual(["γ"]);
  expect(highlighted("max(x, y, 1)", 4)).toStrictEqual(["max"]);
  expect(highlighted("atan2(y, max(x, 1))", 6)).toStrictEqual(["atan2"]);
});

test("tokenize", () => {
  const tokens = [...tokenize("y = sin(x)")];
  const expected: Token[] = [
    new Token(TokenKind.Identifier, new Range(0, 1), "y"),
    new Token(TokenKind.Space, new Range(1, 2), " "),
    new Token(TokenKind.Equals, new Range(2, 3), "="),
    new Token(TokenKind.Space, new Range(3, 4), " "),
    new Token(TokenKind.Identifier, new Range(4, 7), "sin"),
    new Token(TokenKind.LParen, new Range(7, 8), "("),
    new Token(TokenKind.Identifier, new Range(8, 9), "x"),
    new Token(TokenKind.RParen, new Range(9, 10), ")"),
  ];

  expect(tokens).toStrictEqual(expected);
});
