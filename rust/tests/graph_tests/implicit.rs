t!(t_7a39ab5463814093913a2ab0ae8ba0bc, "1 < gcd(x, y) < 2");

t!(t_84a2738be35745da97a9b120c563b4b3, "y = t");

t!(
    t_7f25b9f2bd3746b3ae8f95a82921de2b,
    "mod(cos(n/12 π) x + sin(n/12 π) y, 3) = 0",
);

t!(
    t_37b042e4a46346fda37c9af4b71fb404,
    "⌊16/(2π) log(r)⌋ = ⌊16/(2π) θ⌋ + n ∧ mod(n, 2) = 0 ∧ 0 ≤ n < 16",
);

t!(
    t_7f564d75d3de45faa732ffdcec3f7ea5,
    "θ = 2π n/12 ∧ 0 ≤ n < 12",
);

// Check if `mod(…, 4 m) = 0` can be disproved for a range of `m`.
t!(
    t_84db6105618d4b2094f99106d0ccabf7,
    "(2 m x - n)^2 + (2 m y)^2 = 1 ∧ mod(n^2 - 1, 4 m) = 0 ∧ m > 0",
    @bounds(-2, 2, -2, 2),
    @size(256, 256),
);

// Non-square
t!(
    t_3d0c421d8fed4ea58e286d3bf1b1fb3a,
    "r = 8 ∧ 1 < θ < 5",
    @size(456, 789)
);
t!(
    t_4cf5b14b6b0946ff80ac77ce5c4cb165,
    "r = 8 ∧ 1 < θ < 5",
    @size(789, 456)
);

// Check if MPFR's sin/cos is used instead of the Arb's functions around extrema.
t!(
    t_250a7184c7444a3a928fdcb92bc75bf9,
    "sin(x) = cos(y)",
    @bounds(4.712, 4.713, 3.141, 3.142)
);

// Check if the jump of |f(x + i y)| on the branch cut is not taken for a solution.
t!(
    t_e0721a6eed5249aabae6e0574f2bac3a,
    "|1/√(x + i y) + i| = 1",
    @bounds(-1.1, 4.9, -3.1, 2.9),
);

// Huge coordinates
t!(
    t_2ccd8bdd9d2840bfbaee9b34138011fd,
    "2 y = 2 sin(x)",
    @bounds(1000000000000000, 1000000000000004, -2, 2)
);
