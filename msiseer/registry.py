"""Which trained MSI-SEER weights go with which cancer type (paper, Results)."""
# colorectal: model trained on Yonsei-1; gastric: model trained on TCGA-STAD + Yonsei-Classic.
WEIGHTS_SUBDIR = {
    'crc': 'crc_yonsei1',
    'gastric': 'gastric_tcga_stad_yonsei_classic',
}
