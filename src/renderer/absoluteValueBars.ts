import { Token, TokenKind } from "./relationUtils";

/** A successfully parsed expression. */
interface Parsed {
  /** The index of the token next to the expression. */
  end: number;
  /**
   * Whether the expression is a Boolean constant, a relational expression or a logical operation,
   * which the parser does not take as the content of absolute value bars.
   */
  isBoolean: boolean;
}

const ERROR = "error";
const FAILURE = "failure";

/**
 * Like nom's `Err::Error` and `Err::Failure`,
 * {@link ERROR} lets the caller try alternatives, whereas {@link FAILURE} does not.
 */
type ParseResult = Parsed | typeof ERROR | typeof FAILURE;

function cut(r: ParseResult): ParseResult {
  return r === ERROR ? FAILURE : r;
}

function isParsed(r: ParseResult): r is Parsed {
  return typeof r === "object";
}

function withIsBoolean(r: ParseResult, isBoolean: boolean): ParseResult {
  return isParsed(r) ? { end: r.end, isBoolean } : r;
}

/** Excludes `||`, which can also be a pair of absolute value bars. */
const BOOLEAN_OPERATORS = [
  TokenKind.And,
  TokenKind.Equals,
  TokenKind.GreaterThan,
  TokenKind.GreaterThanOrEquals,
  TokenKind.LessThan,
  TokenKind.LessThanOrEquals,
  TokenKind.Or,
];

const BINARY_OPERATORS = [
  ...BOOLEAN_OPERATORS,
  TokenKind.Asterisk,
  TokenKind.Minus,
  TokenKind.Plus,
  TokenKind.Slash,
];

/**
 * Pairs up absolute value bars in the same manner as the parser in `rust/src/parse.rs`,
 * with the following simplifications, which only make a difference on relations that are rejected anyway:
 *
 * - Binary operators are not distinguished by precedence,
 *   as it only matters whether the top-level operator is a Boolean one.
 * - Identifiers other than `true` and `false` are not resolved;
 *   a function application is parsed as a multiplication by a parenthesized list.
 *
 * Each method parses `tokens[i..end]`.
 * The pairs of bars found are added to {@link pairs} and removed on backtracking.
 */
class AbsoluteValueBarFinder {
  /** The indices of the opening and closing bars. */
  readonly pairs: [number, number][] = [];
  readonly #memo = new Map<
    number,
    { pairs: [number, number][]; result: ParseResult }
  >();
  readonly #tokens: Token[];

  constructor(tokens: Token[]) {
    this.#tokens = tokens;
  }

  parse(): void {
    const end = this.#tokens.length;
    this.#expr(this.#space0(0, end), end);
  }

  #kind(i: number, end: number): TokenKind | undefined {
    return i < end ? this.#tokens[i].kind : undefined;
  }

  #nextBar(i: number, end: number): number {
    while (i < end && this.#tokens[i].kind !== TokenKind.Bar) {
      i++;
    }
    return i;
  }

  #space0(i: number, end: number): number {
    while (this.#kind(i, end) === TokenKind.Space) {
      i++;
    }
    return i;
  }

  /**
   * Returns the index of the first token in `tokens[i..end]` that a content of absolute value bars
   * cannot contain, or `end` if there is none.
   *
   * Such tokens are unmatched right brackets and Boolean operators outside brackets.
   * A Boolean operator outside brackets makes the content Boolean,
   * unless it is inside nested bars, whose content is then Boolean.
   */
  #contentBarrier(i: number, end: number): number {
    let depth = 0;
    for (; i < end; i++) {
      const token = this.#tokens[i];
      if (token.isLeftBracket()) {
        depth++;
      } else if (token.isRightBracket()) {
        depth--;
        if (depth < 0) return i;
      } else if (depth === 0 && BOOLEAN_OPERATORS.includes(token.kind)) {
        return i;
      }
    }
    return end;
  }

  #exprWithinBarsTerminatedWithSpace0(i: number, end: number): ParseResult {
    // The candidates beyond the barrier are skipped, as they are never accepted.
    // This reduces the time complexity of parsing a chain of OR operators.
    const barrier = this.#contentBarrier(i, end);
    let barIndex = this.#nextBar(i, end);
    let evenBarsTaken = true;
    while (barIndex <= barrier) {
      if (evenBarsTaken) {
        const n = this.pairs.length;
        const x = this.#expr(i, barIndex);
        if (
          isParsed(x) &&
          !x.isBoolean &&
          this.#space0(x.end, barIndex) === barIndex
        ) {
          return { end: barIndex, isBoolean: false };
        }
        this.pairs.length = n;
      }
      if (barIndex === end) break;
      barIndex = this.#nextBar(barIndex + 1, end);
      evenBarsTaken = !evenBarsTaken;
    }
    return this.#expr(i, end);
  }

  #absoluteValue(i: number, end: number): ParseResult {
    let x: ParseResult;
    if (this.#kind(i + 1, end) !== TokenKind.Bar) {
      x = cut(
        this.#exprWithinBarsTerminatedWithSpace0(this.#space0(i + 1, end), end),
      );
    } else {
      // Possibly an OR operator.
      const n = this.pairs.length;
      x = this.#exprWithinBarsTerminatedWithSpace0(i + 1, end);
      if (!isParsed(x)) {
        this.pairs.length = n;
        return ERROR;
      }
    }
    if (!isParsed(x)) return x;
    if (this.#kind(x.end, end) !== TokenKind.Bar) return FAILURE;
    this.pairs.push([i, x.end]);
    return { end: x.end + 1, isBoolean: false };
  }

  /** Parses a comma-separated list of expressions enclosed in a pair of brackets. */
  #bracketed(i: number, end: number): ParseResult {
    const left = this.#tokens[i];
    let x = cut(this.#expr(this.#space0(i + 1, end), end));
    while (isParsed(x)) {
      const j = this.#space0(x.end, end);
      if (this.#kind(j, end) === TokenKind.Comma) {
        x = cut(this.#expr(this.#space0(j + 1, end), end));
      } else if (j < end && left.isMatchingLeftBracketWith(this.#tokens[j])) {
        return {
          end: j + 1,
          isBoolean: left.kind === TokenKind.LParen && x.isBoolean,
        };
      } else {
        return FAILURE;
      }
    }
    return x;
  }

  #primaryExpr(i: number, end: number): ParseResult {
    switch (this.#kind(i, end)) {
      case undefined:
        return ERROR;
      case TokenKind.Bar:
        return this.#absoluteValue(i, end);
      case TokenKind.Identifier: {
        const name = this.#tokens[i].source;
        return { end: i + 1, isBoolean: name === "false" || name === "true" };
      }
      case TokenKind.Number:
        return { end: i + 1, isBoolean: false };
      default:
        return this.#tokens[i].isLeftBracket()
          ? this.#bracketed(i, end)
          : ERROR;
    }
  }

  #powerExpr(i: number, end: number): ParseResult {
    const x = this.#primaryExpr(i, end);
    if (!isParsed(x)) return x;
    const j = this.#space0(x.end, end);
    const kind = this.#kind(j, end);
    if (kind !== TokenKind.Caret && kind !== TokenKind.DoubleCarets) return x;
    return withIsBoolean(
      cut(this.#unaryExpr(this.#space0(j + 1, end), end)),
      false,
    );
  }

  #unaryExpr(i: number, end: number): ParseResult {
    const kind = this.#kind(i, end);
    if (
      kind !== TokenKind.Minus &&
      kind !== TokenKind.Not &&
      kind !== TokenKind.Plus &&
      kind !== TokenKind.Tilde
    ) {
      return this.#powerExpr(i, end);
    }
    const x = cut(this.#unaryExpr(this.#space0(i + 1, end), end));
    return withIsBoolean(
      x,
      kind === TokenKind.Not ||
        (kind === TokenKind.Plus && isParsed(x) && x.isBoolean),
    );
  }

  /** Parses `unary (operator unary | power)*`, where `power` is a factor of implicit multiplication. */
  #binaryExpr(i: number, end: number): ParseResult {
    let x = this.#unaryExpr(i, end);
    let hasBooleanOperator = false;
    while (isParsed(x)) {
      const j = this.#space0(x.end, end);
      const kind = this.#kind(j, end);
      let y: ParseResult;
      if (kind !== undefined && BINARY_OPERATORS.includes(kind)) {
        hasBooleanOperator ||= BOOLEAN_OPERATORS.includes(kind);
        y = cut(this.#unaryExpr(this.#space0(j + 1, end), end));
      } else {
        const n = this.pairs.length;
        y = this.#powerExpr(j, end);
        if (y === ERROR) {
          this.pairs.length = n;
          if (
            kind !== TokenKind.Bar ||
            this.#kind(j + 1, end) !== TokenKind.Bar
          ) {
            break;
          }
          // An OR operator.
          hasBooleanOperator = true;
          y = cut(this.#unaryExpr(this.#space0(j + 2, end), end));
        }
      }
      x = withIsBoolean(y, hasBooleanOperator);
    }
    return x;
  }

  #expr(i: number, end: number): ParseResult {
    const key = i * (this.#tokens.length + 1) + end;
    const memo = this.#memo.get(key);
    if (memo) {
      this.pairs.push(...memo.pairs);
      return memo.result;
    }
    const n = this.pairs.length;
    const result = this.#binaryExpr(i, end);
    this.#memo.set(key, { pairs: this.pairs.slice(n), result });
    return result;
  }
}

/**
 * Returns the pairs of absolute value bars in the order of the opening bars.
 *
 * If the relation is invalid, returns the pairs found before the parser gives up.
 */
export function findAbsoluteValueBars(tokens: Token[]): [Token, Token][] {
  const finder = new AbsoluteValueBarFinder(tokens);
  try {
    finder.parse();
  } catch (e) {
    // The call stack can overflow if the relation is too long.
    if (e instanceof RangeError) return [];
    throw e;
  }
  return finder.pairs
    .sort(([a], [b]) => a - b)
    .map(([l, r]) => [tokens[l], tokens[r]]);
}
