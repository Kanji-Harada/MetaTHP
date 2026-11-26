# Source, data and model notices

- The recovered project carries the MIT notice in `LICENSE.txt`, Copyright2024 Kyushu Institut of Technology Kurata Laboratory. That notice is preserved unchanged. The public edits do not remove the original attribution.
- The sequence descriptor implementation follows the recovered local `encodingAA_23.py`, with iFeature/iLearn-related encodings discussed in the manuscript: Chen et al., Bioinformatics2018, doi:10.1093/bioinformatics/bty140; Chen et al., Briefings in Bioinformatics2020, doi:10.1093/bib/bbz041. AAindex and PAAC property resources are carried with the same source snapshot and should retain their attribution.
- Main sequences are third-party benchmark data; see `data/README.md`. This release does not assert new ownership or grant broader dataset rights.
- ESM2 is a third-party pretrained model (Lin et al., Science2023, doi:10.1126/science.ade2574). Its model and software terms apply separately. Pretrained ESM2 weights are downloaded by fair-esm when explicitly requested and are not bundled.
- The bundled Word2Vec files are recovered Main-experiment embeddings. Their byte hashes and original identifiers are recorded; the disclosed corpus/token limitations remain.
- PepNet adaptation is the recovered THP-specific multi-kernel CNN/BLSTM/attention architecture, inspired by Han et al., Communications Biology2024, doi:10.1038/s42003-024-06911-1. No claim is made that it is the original unmodified PepNet implementation or checkpoint.
- The optional StackTHP adaptation runner cites https://github.com/Ashikur562/StackTHP and the iLearnPlus feature definitions in its source. It is a local adaptation, not a reproduction of the original paper's reported score. MAPLE adaptation training source was not recovered and is not represented as included.

- ESM2 dictionary-construction source is adapted from Kurata Laboratory’s PredIL13, https://github.com/kuratahiroyuki/PredIL13/tree/1f4a4dff697a92582a303f4584b6e393037bc24b/esm2. The MIT copyright and permission notice is preserved in LICENSE.txt.
