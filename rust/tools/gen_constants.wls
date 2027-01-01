#!/usr/bin/env wolframscript

(* Generates the f64 constants in rust/src/arb_interval_set_ops/*.rs, rust/src/interval_set_ops.rs,
   and rust/src/interval_set_ops/complex/{bessel,gamma,polygamma,polylog/log_series,
   zeta/euler_maclaurin}.rs. *)

prec = 100;
maxF64 = SetPrecision[$MaxMachineNumber, Infinity];

ulp[x_] := 2^Max[Floor[Log2[Abs[x]]] - 52, -1074];
rd[x_] := Floor[x, ulp[x]];
ru[x_] := Ceiling[x, ulp[x]];
rn[x_] := Round[x, ulp[x]];

root[eq_, {x_, x0_}] := x /. FindRoot[eq, {x, x0}, WorkingPrecision -> prec];
overflowPoint[f_, x0_] := root[Log[f[x]] == Log[maxF64], {x, x0}];

(* Returns the shortest decimal representation of a finite f64 value `x` without an exponent,
   unless `x` is very large or small. *)
decimal[x_] :=
    Module[ {s, mantissa, exponent, sign, digits, point},
        s = ExportString[N[x], "JSON"];
        If[ !StringContainsQ[s, "e"],
            Return[s]
        ];
        {mantissa, exponent} = StringSplit[s, "e"];
        exponent = ToExpression[exponent];
        If[ exponent < -4 || exponent > 16,
            Return[s]
        ];
        sign = If[StringStartsQ[mantissa, "-"], "-", ""];
        digits = StringDelete[mantissa, {"-", "."}];
        point = 1 + exponent;
        If[ point <= 0,
            sign <> "0." <> StringRepeat["0", -point] <> digits,
            digits = digits <> StringRepeat["0", Max[0, point + 1 - StringLength[digits]]];
            sign <> StringTake[digits, point] <> "." <> StringDrop[digits, point]
        ]
    ];

f64Expression[x_] :=
    Switch[ x,
        Infinity, "f64::INFINITY",
        -Infinity, "f64::NEG_INFINITY",
        _?IntegerQ, ToString[x] <> ".0",
        _, decimal[x]
    ];

section[name_] := Print["\n// " <> name];
def[name_, x_] := Print["const " <> name <> ": f64 = " <> f64Expression[x] <> ";"];
range[a_, b_] := Print["const_interval!(" <> f64Expression[a] <> ", " <> f64Expression[b] <> ")"];

(* arb_interval_set_ops/*.rs *)

aiPrimeZero1 = root[AiryAiPrime[x] == 0, {x, -1.02}];
aiPrimeZero2 = root[AiryAiPrime[x] == 0, {x, -3.25}];
biPrimeZero1 = root[AiryBiPrime[x] == 0, {x, -2.29}];
gammaArgmin = root[PolyGamma[0, x] == 0, {x, 1.46}];
sincArgmin = root[x Cos[x] - Sin[x] == 0, {x, 4.49}];
sincArgmax2 = root[x Cos[x] - Sin[x] == 0, {x, 7.73}];

section["airy_ai"];
def["ARGMAX_RU", ru[aiPrimeZero1]];

section["airy_ai_prime"];
def["ZERO_RU", ru[AiryAiZero[1]]];

section["airy_bi"];
def["ARGMIN_RU", ru[biPrimeZero1]];
def["OVERFLOW_X", Ceiling[overflowPoint[AiryBi, 104]]];

section["airy_bi_prime"];
def["ZERO_RU", ru[AiryBiZero[1]]];
def["OVERFLOW_X", Ceiling[overflowPoint[AiryBiPrime, 104]]];

section["bessel_j_nonneg"];
def["J_1_1_RD", rd[BesselJZero[1, 1]]];

section["bessel_jy_ge_one"];
def["M_1_1_RU", ru[Sqrt[BesselJ[1, 1]^2 + BesselY[1, 1]^2]]];

section["chi, shi"];
def["OVERFLOW_X", Ceiling[Max[overflowPoint[CoshIntegral, 717], overflowPoint[SinhIntegral, 717]]]];

section["ei"];
def["OVERFLOW_X_RU", ru[overflowPoint[ExpIntegralEi, 716]]];

section["elliptic_e_inc, elliptic_f"];
def["FRAC_PI_2_RD", rd[Pi/2]];

section["erfi"];
def["OVERFLOW_X", Ceiling[overflowPoint[Erfi, 26.7]]];

section["exp, cosh, sinh"];
def["EXP_OVERFLOW_X", Ceiling[Log[maxF64]]];
def["EXP_UNDERFLOW_X", Floor[Log[2^-1074]]];
def["SINH_OVERFLOW_X", Ceiling[ArcSinh[maxF64]]];

section["lambert_w"];
def["FRAC_M_ONE_E_RD", rd[-1/E]];
def["FRAC_M_ONE_E_RU", ru[-1/E]];
def["FRAC_TWO_E_SQR_RD", rd[2/E^2]];
def["FRAC_TWO_E_SQR_RU", ru[2/E^2]];

section["ln_gamma, arb_ln_gamma"];
def["LN_GAMMA_MIN_RD", rd[LogGamma[gammaArgmin]]];

section["zeta_pieces"];
def["ARGMAX_RU", ru[root[Zeta'[x] == 0, {x, -2.72}]]];

section["arb_acos: [0, pi]"];
range[0, ru[Pi]];

section["AI_RANGE: [Ai(a'_2), Ai(a'_1)]"];
range[rd[AiryAi[aiPrimeZero2]], ru[AiryAi[aiPrimeZero1]]];

section["BI_RANGE: [Bi(b'_1), +inf]"];
range[rd[AiryBi[biPrimeZero1]], Infinity];

section["arb_asin, arb_atan: [-pi/2, pi/2]"];
range[rd[-Pi/2], ru[Pi/2]];

section["arb_atan2: [-pi, pi]"];
range[rd[-Pi], ru[Pi]];

section["CI_RANGE: [-inf, Ci(pi/2)]"];
range[-Infinity, ru[CosIntegral[Pi/2]]];

section["FRESNEL_C_RANGE: [C(-1), C(1)]"];
range[rd[FresnelC[-1]], ru[FresnelC[1]]];

section["FRESNEL_S_RANGE: [S(-sqrt(2)), S(sqrt(2))]"];
range[rd[FresnelS[-Sqrt[2]]], ru[FresnelS[Sqrt[2]]]];

section["SI_RANGE: [Si(-pi), Si(pi)]"];
range[rd[SinIntegral[-Pi]], ru[SinIntegral[Pi]]];

(* interval_set_ops.rs *)

section["gamma_nonneg, ln_gamma"];
def["GAMMA_ARGMIN_RD", rd[gammaArgmin]];
def["GAMMA_ARGMIN_RU", ru[gammaArgmin]];

section["gamma_nonneg"];
def["MIN_RD", rd[Gamma[gammaArgmin]]];
def["OVERFLOW_X_RU", ru[overflowPoint[Gamma, 171.6]]];

section["sinc"];
def["SINC_ARGMIN_RD", rd[sincArgmin]];
def["SINC_MIN_RD", rd[Sin[sincArgmin]/sincArgmin]];
def["SINC_ARGMAX2_RD", rd[sincArgmax2]];
def["SINC_MAX2_RU", ru[Sin[sincArgmax2]/sincArgmax2]];

(* interval_set_ops/complex/bessel.rs *)

section["real_range"];
def["Y_PRIME_0_1_RD", rd[BesselYZero[1, 1]]];

(* interval_set_ops/complex/{gamma,polygamma}.rs *)

section["HALF_LN_TAU: ln(2 pi) / 2"];
range[rd[Log[2 Pi] / 2], ru[Log[2 Pi] / 2]];

section["LN_PI: ln(pi)"];
range[rd[Log[Pi]], ru[Log[Pi]]];

(* interval_set_ops/complex/polylog/log_series.rs *)

section["LN_GAMMA_COEFFICIENTS: gamma, zeta(k) / k for k = 2, ..., 24"];
Scan[Print[f64Expression[rn[#]]] &, Join[{EulerGamma}, Table[Zeta[k] / k, {k, 2, 24}]]];

(* interval_set_ops/complex/zeta/euler_maclaurin.rs *)

section["C: B_2j / (2 j)! for j = 1, ..., 24"];
Scan[Print[f64Expression[rn[#]]] &, Table[BernoulliB[2 j] / (2 j)!, {j, 1, 24}]];
