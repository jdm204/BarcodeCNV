from read_phase import collect_patterns


def alignment(pos, seq, umi="U"):
    return "\t".join(
        [
            "r",
            "0",
            "chr1",
            str(pos),
            "60",
            f"{len(seq)}M",
            "*",
            "0",
            "0",
            seq,
            "I" * len(seq),
            "CB:Z:C",
            f"UB:Z:{umi}",
        ]
    )


def test_same_marginals_retain_opposite_read_phase():
    variants = [(10, "A", "G", 0), (11, "C", "T", 1)]
    cis = collect_patterns(
        [alignment(10, "AC"), alignment(10, "GT", "V")], variants, {"C"}
    )
    trans = collect_patterns(
        [alignment(10, "AT"), alignment(10, "GC", "V")], variants, {"C"}
    )
    for reads, expected in [(cis, 0), (trans, 1)]:
        for patterns in reads.values():
            ((a, b),) = patterns
            assert a[1] ^ b[1] == expected


def test_disjoint_duplicate_and_conflicting_observations():
    variants = [(10, "A", "G", 0), (15, "A", "G", 1)]
    reads = collect_patterns(
        [
            alignment(10, "A"),
            alignment(10, "A"),
            alignment(10, "G"),
            alignment(15, "G"),
        ],
        variants,
        {"C"},
    )
    assert reads == {("C", "U"): {((0, 0),), ((0, 1),), ((1, 1),)}}
