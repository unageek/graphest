t!(t_9141185741e3473bafdd4fbd69daacb0, "y = abs(x)");
t!(t_3424e84276854880bfbaf722a55f4083, "y = cos⁻¹(x)");
t!(t_37f5ce66894a4b94a578df440066cf19, "y = cosh⁻¹(x)");
t!(t_38eec1c4b37442ce82c57cca99f36e81, "y = Ai(x)");
t!(t_df6c0b5de0cb45beb1dfe37e25b5c3ba, "y = Ai'(x)");
t!(t_4a7327bae15f487e92618570bf23a35c, "Re(Ai(x + i y)) = 0");
t!(
    t_c4f707c77e8745958f663eb333891a27,
    "|Ai(x + i y)| + Re(Ai'(x + i y)) = Im(Bi(x + i y))",
    @bounds(-5, 5, -5, 5),
);
t!(t_e46074d3fb3d4876aa7cde273ded0a34, "y = sin⁻¹(x)");
t!(t_9301c82b5f894f16b9b5122c09221aee, "y = sinh⁻¹(x)");
t!(t_0444c061f4974171a76c9726967ecdd4, "y = tan⁻¹(x)");
t!(t_d0cb560e76f64a2c96b51cc659192105, "y = tanh⁻¹(x)");
t!(t_0d53cc86a4df40bf9561b9d19fcc844c, "y = Β(x, 1/2)");
t!(t_f1938e72e8cd460fa870ae51e9c80b5d, "y = Β(x, -1/3)");
t!(
    t_aee433953f304e7c9a0c86981dcb96a3,
    "Β(x, y) = 1",
    @bounds(-4.013, 3.987, -4.021, 3.979),
);
t!(t_753bd5341efe4961a8100b996391df03, "y = Β(x, 3, -5/2)");
t!(t_c7d2be78621641c39eed65aa2e1d76a9, "y = Β(x, -3/2, 4)");
t!(
    t_d6691e8925d34bcab09c20a0c64a8584,
    "x + i y = Β(t + i n, 1 + i) ∧ 1 ≤ |n| ≤ 4",
    @bounds(-1.013, 0.987, -1.021, 0.979),
);
t!(t_0dd58ad0988349c3bf70719d5db1b195, "y = Bi(x)");
t!(t_99d818f7f192402a9c7579b1e3bda62b, "y = Bi'(x)");
t!(t_e488523bd8644587926822d6bd4a6129, "|Bi'(x + i y)| = 1");
t!(t_a5daa83f3ba6452694b8dc31989e49a5, "y = C(x)");
t!(
    t_e7e7a216e5994bc49ee3baa807596fb8,
    "x + i y = C(t + i n/4) ∧ |t| ≤ 3/2 ∧ |n| ≤ 4",
    @bounds(-2.013, 1.987, -2.021, 1.979),
);
t!(t_8601af661d7b48d5941f662bf5b757d9, "y = cd⁻¹(x, 2)");
t!(t_e2432ca1dca74defb99c089a7d232eeb, "y = ceil(x)");
t!(t_3c8809b76d304630b6bb047ed44c3c84, "y = Chi(x)");
t!(t_2f00a24bfa8c4d4ab2f74382299d1029, "y = Ci(x)");
t!(
    t_d84e7661be694c76a35307248b2e6140,
    "x + i y = Ci(m/4 + i t) ∧ |m| ≤ 16",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_67059959dbb94e4db6d7d57d99c843e4, "y = cn(x, 2)");
t!(t_4e6cef6277de458aa116679f52721b31, "y = cos(x)");
t!(t_ed14cf332fd64c8398d072b14dd93d54, "y = cosh(x)");
t!(t_7668bb86efc0485682512ba03201a81b, "cot(x) = 0");
t!(t_87374034bfb340f9a39ef8c270f652e2, "dc(x, 2) = 0");
t!(t_b01c59324d564e17a4bf0c674264ef94, "y = dn(x, -1)");
t!(t_975dc4c793f844abaa428cfb9cefe43f, "y = dn(2, x)");
t!(t_4fed9a7b92894bdd97447e5686cab5fe, "dn⁻¹(x, y) = 1");
t!(t_627f51aa56d14309b527f2a37b6368e5, "y = E(x)");
t!(t_2b942e80222e4aaca1939e5cbdeeb249, "y = E(x, 1/2)");
t!(t_2d9056d6e315417f8ca8c7933b60398b, "y = E(x, 1)");
t!(
    t_91add2f08bfd413ebb19b66ef6fecd36,
    "y = E(x, 2)",
    @bounds(-1, 1, -1.5, 1.5),
);
t!(t_112860d06058472a874953bb188d5cc2, "y = E(2, x)");
t!(t_db337020ebbb4d4f82d930d38c09ee7c, "y = Ei(x)");
t!(
    t_5379fc92e17b422daf2c5386400f9179,
    "x + i y = Ei(t + i n π/8) ∧ |n| ≤ 8",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_5dcc09e13c7f4c2fb51d8b8c77d816d2, "y = En(-1, x)");
t!(t_e9ffca0c24054ec49b3eda439b0352f7, "y = En(0, x)");
t!(t_8498a48a2d9844ecb4262a9c41fc8b97, "y = En(1/2, x)");
t!(t_cc5f0a9a4fa845c08b8501f3602e8b30, "y = En(2, x)");
t!(
    t_6cc11a8183ef4d9ba0b77ff8f3ea0210,
    "Im(En(1/2 + i, x + i y)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_74b536bcf614411daa87ec1cb5c50fce,
    "Re(En(200 - 20 i, x + i y)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_97796cb264af44afb484251aa937a5b2,
    "|En(x + i y, x + i y)| = 1",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(t_ae7ed0eb236e4e579b04aadf26a2d767, "y = erf(x)");
t!(
    t_f6fc94690625429e93f941473a460ba8,
    "x + i y = erf(t + i n/8) ∧ |n| ≤ 12",
    @bounds(-2.013, 1.987, -2.021, 1.979),
);
t!(t_93156a90660c43ce987d0cab7316cba3, "y = erfc(x)");
t!(
    t_8f6289fcfa9d4de3925d01b00fb75075,
    "|erfc(x + i y)| = 1",
    @bounds(-4.013, 3.987, -4.021, 3.979),
);
t!(t_1cc0b236a5c34d2a81bc5dc6f3152fcf, "y = erfc⁻¹(x)");
t!(t_99de97a06c824edfbccd3e425633a290, "y = erfi(x)");
t!(t_41c51c4052894908ad252aa1f45f30ac, "y = erf⁻¹(x)");
t!(t_944c89064a004af9bcda883f98785d4c, "y = exp(x)");
t!(t_0dbe026f9d984fbb88b9a8bb379e426c, "y = F(x, 1/2)");
t!(t_8c2db2d8fd214d8fa5e937a513581060, "y = F(x, 1)");
t!(
    t_900a246cacf64e4eb36977d84598f1e4,
    "y = F(x, 2)",
    @bounds(-1, 1, -1.5, 1.5),
);
t!(t_ad480329e44e4b139377d7a8f4be8aef, "y = F(2, x)");
t!(t_ad654707c95042cdb7aba7df243c46c9, "F(x, y) = 1");
t!(
    t_322e93b8f67e45ee811652a4815c519f,
    "x + i y = F(t + i n/4, 4/5)",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_6ac648fa37a14f1da314dc785b6b5858, "y = Π(1/2, x)");
t!(t_224a20d46a4642eaafeb19859491e8d7, "y = Π(2, x)");
t!(t_cf75757d4d4a416f9e9e254531e874fd, "y = Π(1/2, x, 3/10)");
t!(
    t_c68164e8e3c04e9996c2f66364c0f378,
    "y = Π(2, x, 3/10)",
    @bounds(-4.013, 3.987, -4.021, 3.979),
);
t!(t_95fab6b0037c42dfa707d8dc9f4372f4, "y = Π(2, x, 1)");
t!(t_2a322c0d25a14ff4ae01e021dafa99d5, "Π(1/2, x, y) = 1");
t!(t_0f5f5dbcb72f4e658f833cb20294bc7c, "y = Π(x, 4, 3/10)");
t!(
    t_ebba9ec05d6c450cb8389aa518e164ad,
    "x + i y = Π(1/2, t + i n/4, 4/5)",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_0d3db3fb75604b85893ef6935b6f6ce8, "y = floor(x)");
t!(t_4e62c6b2dc704f47a8275b5f412b6f6c, "y = Γ(x)");
t!(
    t_05325b0e0bc24a77a415202fa0a3ed74,
    "x + i y = Γ(t + i n/4) ∧ |n| ≤ 8",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(
    t_ca63e0a8edcc473aaccd6219d25833b9,
    "y = Im(1/Γ(x + i x))",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_50f32698582b4c4da21202d71998a54b, "y = logΓ(x)");
t!(
    t_81e1e0d49fa84de6bfc2cc302788dbbd,
    "x + i y = logΓ(n/2 + i t)",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_9903294009524c4aa671b035804cd213, "y = Γ(-1, x)");
t!(t_7ba9b50587f64182a5fb7130232843f6, "y = Γ(0, x)");
t!(t_3d165e6f280540cf88da4b1ececeb299, "y = Γ(1, x)");
t!(t_eafdf80bfc1d45f6a244dfa827b389f9, "y = Γ(2, x)");
t!(t_a089245548a24aadb547e03a84539795, "y = γ(-1/2, x)");
t!(t_b16b269937424aca8986591e0c886ce2, "y = γ(1/2, x)");
t!(t_225764a0232240f3a1c79fa849cad560, "y = γ(1, x)");
t!(t_c04f2a14e92840b3abfed6807c2cef65, "y = γ(2, x)");
t!(t_7077f3a5058d4f95a0b4ea0aaa2f6f42, "y = P(2, x)");
t!(t_f5d1774cc3f74797a84de3f5e1129006, "y = P(-1/2, x)");
t!(
    t_0ee08888ac714a6cbfd660f920b785eb,
    "|P(x + i y, 1 - x - i y)| = 1",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_618da278466b4533973f44bdf3ff6d81,
    "y = P⁻¹(2, x)",
    @bounds(-0.5, 1.5, -1, 7),
);
t!(
    t_6a941fa4658845b6afdb3a9c85ec2be2,
    "y = P⁻¹(x, 1/2)",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(t_cb3de8842ed54bb8a902f87a828ecbba, "y = Q(1/3, x)");
t!(t_6b9796421c084547b737b0b844976a86, "y = Q(-3/2, x)");
t!(
    t_74070a998d52428991fa59ff189a3e3b,
    "y = Q(n, x)",
    @bounds(-5.013, 14.987, -0.521, 1.479),
);
t!(
    t_1050e7f20004418c825c1d015d4185b0,
    "Im(Q(-3 + i, x + i y)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_8361e21a861f42a5a33feaa02ff00917,
    "y = Q⁻¹(1/3, x)",
    @bounds(-0.5, 1.5, -1, 7),
);
t!(
    t_65adba7ff731477f8bb63a35ab340bb7,
    "y = I(x, 1/2, 1/2)",
    @bounds(-0.5, 1.5, -0.5, 1.5),
);
t!(t_0c69e53d96de4143a94180d3a014b480, "y = I(x, 3, -5/2)");
t!(t_ba19706322494f4193df1124ae499c16, "y = I(x, -3/2, 4)");
t!(
    t_bdabd2b92cb64f388cc87648ab897830,
    "y = I(x, n, 2)",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_6cae9bb5ad044c3bb882159c782cdf51,
    "Im(I(x + i y, 1/2 + i, 2/3 - i)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_3f5fe23fff34498a96591a163fb07fca,
    "|I(x + i y, x - i y, 1/2)| = 1",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_d53bfe2825e74b8fb2e752639e23279f,
    "y = I⁻¹(x, 1/2, 1/2)",
    @bounds(-0.5, 1.5, -0.5, 1.5),
);
t!(
    t_aeae3927ed8243ff97b0b4dfb91eb703,
    "y = I⁻¹(x, 2, 3)",
    @bounds(-0.5, 1.5, -0.5, 1.5),
);
t!(
    t_691faca60e054e708f8aed039003d4b3,
    "I⁻¹(1/2, x, y) = 1/3",
    @bounds(-1.013, 18.987, -1.021, 18.979),
);
t!(t_4f6d9c9c7b8d484993cb265a88322897, "y = K(x)");
t!(t_a1781b46eb8c45f58d656f455677c84c, "y = li(x)");
t!(
    t_116de024b4ed468f82abc0d65f916a05,
    "x + i y = li(t + i n/4)",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_084fa3d6b68a49ef9c8e5180c6470242, "y = Li(-21/2, x)");
t!(t_142e2c12e2c6430c870c7fb8e91ae805, "y = Li(-2, x)");
t!(t_257da47601a140f6818f2d9514330694, "y = Li(-1, x)");
t!(t_3b86f5b8a6a84190b98336f2325d54e2, "y = Li(-1, 1/x)");
t!(t_8fddbbc316b64928a76a1f8532bceb9a, "y = Li(-1/2, x)");
t!(t_1e8ca87a255f46319b7d61e466c3971e, "y = Li(-1/2, 1/x)");
t!(t_648d1929c53a4699a14a6f6f4a9fb967, "y = Li(1/2, x)");
t!(t_3b5604b212254c55bcf3750b8e699839, "y = Li(1, x)");
t!(t_9d4f48252d744ed3944bda0fc12ced2b, "y = Li(2, x)");
t!(t_31e64fb446bb4ffeb7f4d1ba73749ae6, "y = Li(3, x)");
t!(
    t_faa33b13121d42d495f84c8b9e1b6353,
    "Li(x, y) = 1",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_a0494187ec994d869a756870d1649bec,
    "Re(Li(x + i y, 1/2)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_607b5fadf449407d9178ae541ab2a131,
    "Re(Li(1/2 + 3 i, x + i y)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(t_6c486f3c2aef49dead6acd55f3848433, "y = log(x)");
t!(t_09177d1cf2fb44af91b5e47a7213019d, "y = log(10, x)");
t!(t_0e998089005f4afda4752098d63cd55a, "y = ψ(x)");
t!(
    t_6cf0679960ca4635b5908e063113338a,
    "Re(ψ(x + i y)) = 0",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_cb7125604dd44fe2a6b619d66246d0f6, "y = ψ(1, x)");
t!(
    t_478d67a97c6c464495fac97e1500ff65,
    "y = ψ(1, x)",
    @bounds(-4.013, 0.987, -0.021, 24.979),
);
t!(
    t_f937d831d3174c4b8ec48ad7502d0143,
    "|ψ(1, x + i y)| = 1",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_1eb02c731fa6446185c5944bd87d5097, "y = ψ(2, x)");
t!(
    t_a0626cc369de40858cb20b2d447d4ddc,
    "Im(ψ(2, x + i y)) = 0",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(
    t_5b78dde18b11449eac37877f7a3583b2,
    "y = root([x, -3, 0, 1], 1) ∨ y = root([x, -3, 0, 1], 2) ∨ y = root([x, -3, 0, 1], 3)",
    @bounds(-4.013, 3.987, -4.021, 3.979),
);
t!(
    t_6bbf9c592bf54d4ea289cf88ce66c775,
    "y = root([-1, 0, x], 1) ∨ y = root([-1, 0, x], 2)",
    @bounds(-4.013, 3.987, -4.021, 3.979),
);
t!(
    t_7ab3566794ee4608b067ff7018f46bc1,
    "y = root([1, tan(x), 1], 1)",
    @bounds(-4.013, 3.987, -4.021, 3.979),
);
t!(t_a99a60361a8d4b69a1461484c0622e10, "y = S(x)");
t!(
    t_58ef3b5c2add4a8c8b3297ac676eda86,
    "x + i y = S(n/4 + i t) ∧ |n| ≤ 4 ∧ |t| ≤ 3/2",
    @bounds(-2.013, 1.987, -2.021, 1.979),
);
t!(
    t_91bd332625a14e40870a7e08981812ef,
    "Re(sech(exp(x + i y))) = 1/2"
);
t!(t_15e48b4aa9864b56bc295596008ced2f, "y = sgn(x)");
t!(t_c6e28ae9902e4517885c39c5c776e26a, "y = Shi(x)");
t!(t_1a93bd43905e4d7eb041e4fe75175534, "y = Si(x)");
t!(
    t_034e6e8470e5429a926c55ca507a7f21,
    "x + i y = Si(m/4 + i t) ∧ |m| ≤ 16",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_b9fb18d5692e4ae6ab6e011ee31e32e6, "y = sin(x)");
t!(t_2167a4da30594e209d49215d180c6edb, "y = sinc(x)");
t!(t_9e4c167f00254e9396f3f0e04b32096b, "Re(sinc(x + i y)) = 0");
t!(
    t_95ef9e9c37574dc4aed55472669b695c,
    "Im(sinc(x + i y)) = 1/2"
);
t!(t_5ac006668e084891a8394362499446ea, "y = sinh(x)");
t!(t_b3e68e7b1e114515bbc50f8688f21987, "y = sn(x, 1/2)");
t!(
    t_daec67078a9743cebe308f7a62880873,
    "x + i y = sn(t + i (n + 1/2) K(1/2)/5, 1/2)",
    @bounds(-2.513, 2.487, -2.521, 2.479),
);
t!(
    t_e435775a32eb4cd9906feceb5acb950a,
    "|sn(x + i y, 1/2 + i sqrt(3)/2)| = 1",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(t_58ee894ce5fb4164ac0e3c422ac7948f, "y = sqrt(x)");
t!(
    t_44f175c1c0de490c84c1185e3599f631,
    "Re(sqrt(sqrt(x + i y) + 1)) = 3/2"
);
// log(z), cosh⁻¹(z) and √z must be evaluated on the same side of the branch cut.
t!(
    t_b60533adf3894e8189f521eb4e493d62,
    "Re((x + i y)^cosh⁻¹(x + i y) sqrt(x + i y)) > 0",
    @bounds(-4.1, 3.9, -4.1, 3.9),
);
t!(t_51f6423ada6a45eba368eb03b57e10ee, "y = tan(x)");
t!(t_fd1ccfaf37144980abe951baf6427bad, "Re(tan(x + 0 i)) = 2");
t!(t_c88349f5b4a74502b82b56c56ffd9ea7, "y = tanh(x)");
t!(t_0a655aecc017422a8a829bb33f8ff280, "y = W(x)");
t!(t_91b4b44592264430835999d3ec1b0363, "y = W(-1, x)");
t!(
    t_28b4bab7a6fa4f1d86af8563adf0e391,
    "|W(-log(x + i y))| = 1",
    @bounds(-1.6, 3.4, -2.6, 2.4),
);
t!(
    t_7864d76180e44e71ab13e23cdbcabb56,
    "x + i y = W(m, t + i n)",
    @bounds(-6, 1.5, -3, 4.5),
);
t!(t_e2a2a39070e6465fb4ce10c6b6ab3588, "y = ζ(x)");
t!(
    t_e43692c45c4149709b11de211e9ad9e8,
    "|ζ(x + i y)| = 2",
    @bounds(-5.013, 4.987, -5.021, 4.979),
);
t!(
    t_1392e1a417054cf58a7ed92b03f4b4bb,
    "x = Re(ζ(1/2 + i y))",
    @bounds(-2, 4, 0, 40),
);
t!(
    t_fbb47367871f41049e9fb664de44cbde,
    "x = Im(ζ(1/2 + i y))",
    @bounds(-3, 3, 0, 40),
);
t!(
    t_1f5b5878288b4ef1a0e94929ca289223,
    "y = ζ(x, 1/2)",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_d586cfc1f68f4b03b150f650e00b51e5,
    "Re(ζ(x + i y, 1/2 + i/2)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_c49529c76aa1464da5a52e6f80e5d593,
    "Re(ζ(1/2 + 3 i, x + i y)) = 0",
    @bounds(-12.013, 7.987, -10.021, 9.979),
);

// Bessel functions
t!(
    t_1766086ff8d848829170cead2dc18e7b,
    "y = J(-3/2, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_4f55a2d3f14b4539b5a1c38277a1aaf1,
    "y = J(-1, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_e657f897db644391905f6245dfd67df1,
    "y = J(-1/2, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_f8780e7966644953b23ded3a6ce8e2a6,
    "y = J(0, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_b7e50ea47abe42559b286b66964498d7,
    "y = J(1/2, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_6334b67231b84fcaa62320fa65b7c77f,
    "y = J(1, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_49dd5ac993f24e078ae1a0606b95a49f,
    "y = J(3/2, x)",
    @bounds(-4, 4, -4, 4),
);

t!(
    t_19532c1221be449481385eaf7c42a279,
    "y = Y(-3/2, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_2bba64e6e7d24423bbd3d2a08fe5c780,
    "y = Y(-1, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_1d96ba0ba09f44e7a9e3f497526013fa,
    "y = Y(-1/2, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_9359b338708e4df1a8bdc6220b95e527,
    "y = Y(0, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_795e8b2422db48ca86b5de4a2de94b4c,
    "y = Y(1/2, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_a95ce899a2c24239b21bd1f787610d4b,
    "y = Y(1, x)",
    @bounds(-4, 4, -4, 4),
);
t!(
    t_7432071d9b3c4526bfe61c05f91e1964,
    "y = Y(3/2, x)",
    @bounds(-4, 4, -4, 4),
);

t!(t_27eebd1d353b4aada53c8dfd22f7e08c, "y = I(-3/2, x)",);
t!(t_eaa5ae3d73ac4599a0dcb865278684f2, "y = I(-1, x)",);
t!(t_a495cd2e3ac141729ce70da2bbf69005, "y = I(-1/2, x)",);
t!(t_8355dc4b93bf4a8896db89c7abdb804f, "y = I(0, x)",);
t!(t_6a5ff0062f8c46ad9bbb4c8dc7d9681c, "y = I(1/2, x)",);
t!(t_961ac5f68d8747db8b1e701cd0138931, "y = I(1, x)",);
t!(t_6a99a6054e314aedb19af97d03ca66f8, "y = I(3/2, x)",);

t!(t_0c5785ed91294fd9b87815926fb92c4a, "y = K(-3/2, x)",);
t!(t_24fee629fc8d49008760b5da7a2122c6, "y = K(-1, x)",);
t!(t_17e51ff3f84d463384561a781a909c5c, "y = K(-1/2, x)",);
t!(t_52c7fee2d49a4cc7ab8500dc20bc917d, "y = K(0, x)",);
t!(t_d90cfe5768e045d2b2f06f6a17de8f45, "y = K(1/2, x)",);
t!(t_2a7837af7fa54a4ca9da271ac72f339b, "y = K(1, x)",);
t!(t_b81dbc5c9ffa4286922c2989ef730638, "y = K(3/2, x)",);

t!(
    t_4a93b69227d741dbbb0cc7d62d27ac04,
    "J(y, x) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_627e04dd2be0433abad4196c9a865d75,
    "y = n + Re(J(n, x + 0 i))",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_c5e43b430208419db2d6b8a31d75a400,
    "|J(x + i y, 5)| = 1",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
t!(
    t_ea7fb0d50c564e34b12f47d524608594,
    "Re(Y(1/3, x + i y)) = 0",
    @bounds(-10.013, 9.987, -10.021, 9.979),
);
