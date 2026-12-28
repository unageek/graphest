import { Range } from "../common/range";
import { isFunctionApplication } from "./functions";

export enum TokenKind {
  /** `&&` or `∧`. */
  And = 1, // Start from 1 to make tokens truthy.
  /** `*`. */
  Asterisk,
  /** `|`. */
  Bar,
  /** `^`. */
  Caret,
  /** `,`. */
  Comma,
  /** `^^`. */
  DoubleCarets,
  /** `=`. */
  Equals,
  /** `>`. */
  GreaterThan,
  /** `>=` or `≥`. */
  GreaterThanOrEquals,
  /** An identifier. */
  Identifier,
  /** `[`. */
  LBracket,
  /** `⌈`. */
  LCeil,
  /** `<`. */
  LessThan,
  /** `<=` or `≤`. */
  LessThanOrEquals,
  /** `⌊`. */
  LFloor,
  /** `(`. */
  LParen,
  /** `-` (U+002D) or `−` (U+2212). */
  Minus,
  /** `!` or `¬`. */
  Not,
  /** A number literal. */
  Number,
  /** `∨`. Note that `||` is treated as two {@link Bar}s. */
  Or,
  /** `+`. */
  Plus,
  /** `]`. */
  RBracket,
  /** `⌉`. */
  RCeil,
  /** `⌋`. */
  RFloor,
  /** `)`. */
  RParen,
  /** `/`. */
  Slash,
  /** A space or a horizontal tab. */
  Space,
  /** `~`. */
  Tilde,
  /** An unknown token. */
  Unknown,
}

export class Token {
  constructor(
    readonly kind: TokenKind,
    readonly range: Range,
    readonly source: string,
  ) {}

  isLeftBracket(): boolean {
    return (
      this.kind === TokenKind.LBracket ||
      this.kind === TokenKind.LCeil ||
      this.kind === TokenKind.LFloor ||
      this.kind === TokenKind.LParen
    );
  }

  isMatchingLeftBracketWith(right: Token): boolean {
    return (
      (this.kind === TokenKind.LBracket && right.kind === TokenKind.RBracket) ||
      (this.kind === TokenKind.LCeil && right.kind === TokenKind.RCeil) ||
      (this.kind === TokenKind.LFloor && right.kind === TokenKind.RFloor) ||
      (this.kind === TokenKind.LParen && right.kind === TokenKind.RParen)
    );
  }

  isRightBracket(): boolean {
    return (
      this.kind === TokenKind.RBracket ||
      this.kind === TokenKind.RCeil ||
      this.kind === TokenKind.RFloor ||
      this.kind === TokenKind.RParen
    );
  }
}

const leftBracketToRight = new Map([
  ["(", ")"],
  ["[", "]"],
  ["⌈", "⌉"],
  ["⌊", "⌋"],
]);

const rightBracketToLeft = new Map([
  [")", "("],
  ["]", "["],
  ["⌉", "⌈"],
  ["⌋", "⌊"],
]);

export function areBracketsBalanced(tokens: Iterable<Token>): boolean {
  const leftBrackets: Token[] = [];

  for (const token of tokens) {
    if (token.isLeftBracket()) {
      leftBrackets.push(token);
    } else if (token.isRightBracket()) {
      const left = leftBrackets.pop();
      if (!left || !left.isMatchingLeftBracketWith(token)) {
        return false;
      }
    }
  }

  return leftBrackets.length === 0;
}

const EXPECTED_TOKENS_AFTER_LEFT_BRACKET = new Set([
  TokenKind.Bar,
  TokenKind.Identifier,
  TokenKind.LBracket,
  TokenKind.LCeil,
  TokenKind.LFloor,
  TokenKind.LParen,
  TokenKind.Minus,
  TokenKind.Not,
  TokenKind.Number,
  TokenKind.Plus,
  TokenKind.RBracket,
  TokenKind.RCeil,
  TokenKind.RFloor,
  TokenKind.RParen,
  TokenKind.Space,
  TokenKind.Tilde,
]);

const EXPECTED_TOKENS_BEFORE_RIGHT_BRACKETS = new Set([
  TokenKind.Bar,
  TokenKind.Identifier,
  TokenKind.LBracket,
  TokenKind.LCeil,
  TokenKind.LFloor,
  TokenKind.LParen,
  TokenKind.Number,
  TokenKind.RBracket,
  TokenKind.RCeil,
  TokenKind.RFloor,
  TokenKind.RParen,
  TokenKind.Space,
]);

export function getDecorations(
  tokens: Token[],
  absoluteValueBars: [Token, Token][],
  selection: Range | null,
): {
  highlightedFunctionNames: Token[];
  highlightedLeftBrackets: Token[];
  highlightedRightBrackets: Token[];
  multiplications: Token[];
  syntaxErrors: Token[];
} {
  let highlightedBrackets: [Token, Token] | undefined;
  const multiplications: Token[] = [];
  const syntaxErrors: Token[] = [];

  const leftBrackets: Token[] = [];

  const encloses = ([left, right]: [Token, Token]) =>
    selection !== null &&
    left.range.start < selection.start &&
    selection.end <= right.range.start;

  {
    const next = tokens[0];
    if (next && !EXPECTED_TOKENS_AFTER_LEFT_BRACKET.has(next.kind)) {
      syntaxErrors.push(next);
    }
  }

  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    const prev = tokens[i - 1];
    const next = tokens[i + 1];

    if (token.isLeftBracket()) {
      leftBrackets.push(token);

      if (next && !EXPECTED_TOKENS_AFTER_LEFT_BRACKET.has(next.kind)) {
        syntaxErrors.push(next);
      }
    } else if (token.isRightBracket()) {
      const left = leftBrackets.pop();
      if (!left || !left.isMatchingLeftBracketWith(token)) {
        syntaxErrors.push(...leftBrackets);
        if (left) {
          syntaxErrors.push(left);
        }
        syntaxErrors.push(token);
        leftBrackets.length = 0;
      } else if (!highlightedBrackets && encloses([left, token])) {
        highlightedBrackets = [left, token];
      }

      if (prev && !EXPECTED_TOKENS_BEFORE_RIGHT_BRACKETS.has(prev.kind)) {
        syntaxErrors.push(prev);
      }
    } else if (token.kind === TokenKind.Space) {
      if (prev?.kind === TokenKind.Number && next?.kind === TokenKind.Number) {
        multiplications.push(token);
      }
    } else if (token.kind === TokenKind.Unknown) {
      syntaxErrors.push(token);
    }
  }

  syntaxErrors.push(...leftBrackets);

  {
    const prev = tokens[tokens.length - 1];
    if (prev && !EXPECTED_TOKENS_BEFORE_RIGHT_BRACKETS.has(prev.kind)) {
      syntaxErrors.push(prev);
    }
  }

  for (const bars of absoluteValueBars) {
    if (
      encloses(bars) &&
      (!highlightedBrackets ||
        bars[0].range.start > highlightedBrackets[0].range.start)
    ) {
      highlightedBrackets = bars;
    }
  }

  const functionName =
    highlightedBrackets && getFunctionName(tokens, ...highlightedBrackets);

  return {
    highlightedFunctionNames: functionName ? [functionName] : [],
    highlightedLeftBrackets: highlightedBrackets
      ? [highlightedBrackets[0]]
      : [],
    highlightedRightBrackets: highlightedBrackets
      ? [highlightedBrackets[1]]
      : [],
    multiplications,
    syntaxErrors,
  };
}

/**
 * Returns the name of the function applied to the arguments enclosed in the brackets,
 * or `undefined` if they are not the arguments of a function application.
 */
function getFunctionName(
  tokens: Token[],
  left: Token,
  right: Token,
): Token | undefined {
  if (left.kind !== TokenKind.LParen) return undefined;

  const leftIndex = tokens.indexOf(left);
  let i = leftIndex - 1;
  while (tokens[i]?.kind === TokenKind.Space) {
    i--;
  }
  const name = tokens[i];
  if (name?.kind !== TokenKind.Identifier) return undefined;

  let argumentCount = 1;
  let depth = 0;
  for (const token of tokens.slice(leftIndex + 1, tokens.indexOf(right))) {
    if (token.isLeftBracket()) {
      depth++;
    } else if (token.isRightBracket()) {
      depth--;
    } else if (depth === 0 && token.kind === TokenKind.Comma) {
      argumentCount++;
    }
  }

  return isFunctionApplication(name.source, argumentCount) ? name : undefined;
}

export function getLeftBracket(rightBracket: string): string {
  const leftBracket = rightBracketToLeft.get(rightBracket);
  if (leftBracket === undefined) {
    throw new Error();
  }
  return leftBracket;
}

export function getRightBracket(leftBracket: string): string {
  const rightBracket = leftBracketToRight.get(leftBracket);
  if (rightBracket === undefined) {
    throw new Error();
  }
  return rightBracket;
}

export function isLeftBracket(ch: string): boolean {
  return leftBracketToRight.has(ch);
}

export function isRightBracket(ch: string): boolean {
  return rightBracketToLeft.has(ch);
}

const IDENTIFIER = /^(?:√|\p{Alphabetic}[\p{Alphabetic}\p{N}'⁻]*)/u;
const NUMBER_LITERAL = /^(?:\d+\.?\d*|\.\d+)/;

export function* tokenize(rel: string): Generator<Token, void> {
  let i = 0;
  while (i < rel.length) {
    let kind: TokenKind | undefined = undefined;

    switch (rel.slice(i, i + 2)) {
      case "&&":
        kind = TokenKind.And;
        break;
      case "^^":
        kind = TokenKind.DoubleCarets;
        break;
      case ">=":
        kind = TokenKind.GreaterThanOrEquals;
        break;
      case "<=":
        kind = TokenKind.LessThanOrEquals;
        break;
    }
    if (kind !== undefined) {
      yield new Token(kind, new Range(i, i + 2), rel.slice(i, i + 2));
      i += 2;
      continue;
    }

    switch (rel[i]) {
      case " ":
      case "\t":
        kind = TokenKind.Space;
        break;
      case "∧":
        kind = TokenKind.And;
        break;
      case "*":
        kind = TokenKind.Asterisk;
        break;
      case "|":
        kind = TokenKind.Bar;
        break;
      case "^":
        kind = TokenKind.Caret;
        break;
      case ",":
        kind = TokenKind.Comma;
        break;
      case "=":
        kind = TokenKind.Equals;
        break;
      case ">":
        kind = TokenKind.GreaterThan;
        break;
      case "≥":
        kind = TokenKind.GreaterThanOrEquals;
        break;
      case "[":
        kind = TokenKind.LBracket;
        break;
      case "⌈":
        kind = TokenKind.LCeil;
        break;
      case "<":
        kind = TokenKind.LessThan;
        break;
      case "≤":
        kind = TokenKind.LessThanOrEquals;
        break;
      case "⌊":
        kind = TokenKind.LFloor;
        break;
      case "(":
        kind = TokenKind.LParen;
        break;
      case "-":
      case "−":
        kind = TokenKind.Minus;
        break;
      case "!":
      case "¬":
        kind = TokenKind.Not;
        break;
      case "∨":
        kind = TokenKind.Or;
        break;
      case "+":
        kind = TokenKind.Plus;
        break;
      case "]":
        kind = TokenKind.RBracket;
        break;
      case "⌉":
        kind = TokenKind.RCeil;
        break;
      case "⌋":
        kind = TokenKind.RFloor;
        break;
      case ")":
        kind = TokenKind.RParen;
        break;
      case "/":
        kind = TokenKind.Slash;
        break;
      case "~":
        kind = TokenKind.Tilde;
        break;
    }
    if (kind !== undefined) {
      yield new Token(kind, new Range(i, i + 1), rel[i]);
      i++;
      continue;
    }

    const forward = rel.slice(i);

    const identifier = forward.match(IDENTIFIER);
    if (identifier) {
      const len = identifier[0].length;
      yield new Token(
        TokenKind.Identifier,
        new Range(i, i + len),
        identifier[0],
      );
      i += len;
      continue;
    }

    const numberLiteral = forward.match(NUMBER_LITERAL);
    if (numberLiteral) {
      const len = numberLiteral[0].length;
      yield new Token(
        TokenKind.Number,
        new Range(i, i + len),
        numberLiteral[0],
      );
      i += len;
      continue;
    }

    yield new Token(
      TokenKind.Unknown,
      new Range(i, i + 1),
      rel.slice(i, i + 1),
    );
    i++;
  }
}
