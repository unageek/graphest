// Matches `name` as a whole identifier followed by an opening parenthesis.
const functionName = (name: string): RegExp =>
  new RegExp(
    String.raw`(?<!\p{Alphabetic}[\p{Alphabetic}\p{N}'⁻]*)${name}(?=\s*\()`,
    "u",
  );

export const NormalizationRules: [RegExp, string][] = [
  [/-/, "−"], // a hyphen-minus → a minus sign
  [/<=/, "≤"],
  [/>=/, "≥"],
  [/\u00a0/, " "], // a non-breaking space → a space
  [/\t/, "    "], // a horizontal tab → four spaces
  [/\r\n/, " "],
  [/\r/, " "],
  [/\n/, " "],
  [functionName("acos"), "cos⁻¹"],
  [functionName("acosh"), "cosh⁻¹"],
  [functionName("acot"), "cot⁻¹"],
  [functionName("acoth"), "coth⁻¹"],
  [functionName("acsc"), "csc⁻¹"],
  [functionName("acsch"), "csch⁻¹"],
  [functionName("asec"), "sec⁻¹"],
  [functionName("asech"), "sech⁻¹"],
  [functionName("asin"), "sin⁻¹"],
  [functionName("asinh"), "sinh⁻¹"],
  [functionName("atan"), "tan⁻¹"],
  [functionName("atanh"), "tanh⁻¹"],
  [functionName("erfcinv"), "erfc⁻¹"],
  [functionName("erfinv"), "erf⁻¹"],
  [functionName("ln"), "log"],
  [functionName("lnGamma"), "logGamma"],
  [functionName("lnΓ"), "logΓ"],
  [functionName("rankedMax"), "largest"],
  [functionName("rankedMin"), "smallest"],
];

export function normalizeRelation(rel: string): string {
  for (const [pat, replace] of NormalizationRules) {
    while (pat.test(rel)) {
      rel = rel.replace(pat, replace);
    }
  }
  return rel;
}
