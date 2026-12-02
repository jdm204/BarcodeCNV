"""hg38 centromere gaps used to partition physical discovery windows.

Coordinates match the hg38 cytoband centromere intervals used by the pilot.
They are annotation boundaries, not inferred CNA breakpoints.
"""

HG38_CENTROMERES = (
    ("chr1", 121700000, 125100000),
    ("chr2", 91800000, 96000000),
    ("chr3", 87800000, 94000000),
    ("chr4", 48200000, 51800000),
    ("chr5", 46100000, 51400000),
    ("chr6", 58500000, 62600000),
    ("chr7", 58100000, 62100000),
    ("chr8", 43200000, 47200000),
    ("chr9", 42200000, 45500000),
    ("chr10", 38000000, 41600000),
    ("chr11", 51000000, 55800000),
    ("chr12", 33200000, 37800000),
    ("chr13", 16500000, 18900000),
    ("chr14", 16100000, 18200000),
    ("chr15", 17500000, 20500000),
    ("chr16", 35300000, 38400000),
    ("chr17", 22700000, 27400000),
    ("chr18", 15400000, 21500000),
    ("chr19", 24200000, 28100000),
    ("chr20", 25700000, 30400000),
    ("chr21", 10900000, 13000000),
    ("chr22", 13700000, 17400000),
    ("chrX", 58100000, 63800000),
    ("chrY", 10300000, 10600000),
)

# GRCh38 pseudoautosomal regions on chrX (0-based half-open intervals,
# matching the non-PAR complement chrX:2781480-155701382 used by Beagle).
HG38_PAR1_END = 2_781_479
HG38_PAR2_START = 155_701_382
HG38_PAR = (
    ("chrX", 10_000, HG38_PAR1_END),
    ("chrX", HG38_PAR2_START, 156_030_895),
)
HG38_CHRY_CENTROMERE_START = 10_300_000
HG38_CHRY_CENTROMERE_END = 10_600_000
