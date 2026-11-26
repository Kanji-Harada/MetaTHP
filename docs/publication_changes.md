# Changes from recovered source to the public implementation

1. Renamed active BE one-hot branches/functions to OH; TX/bLSTM/PepNet identifiers to ATTENTION/BLSTM/PepNetAdaptation; dataset/output identifier to main. Numerical encodings, network layers and original model settings are retained.
2. Replaced the partly commented historical `process.sh` with explicit preparation, ML training, DL training, analysis, stacking, fixed-threshold evaluation and dry-run stages. Commands use repository-relative roots and explicit working directories. The original shell's source hash is recorded for provenance.
3. Read PAAC/AAindex files relative to `encodingAA_23.py`, accept released headered CSVs in the splitter/Word2Vec recipe, and make Word2Vec honor its output-directory argument. The historical corpus and label-token construction are unchanged.
4. Made `--base_acc_threshold` effective, default0.85. The recovered active line hard-coded0.85 regardless of the argument; the manuscript's default screening behavior is unchanged.
5. Separated Test evaluation from the MCC-selected Validation threshold: public Test default0.50, as in v6. k is still selected solely by Validation Accuracy under the historical configuration-specific thresholds. Historical reference CSVs remain unchanged.
6. Added storage of fold-specific meta-classifiers, selected input names, meta-CV probabilities and final Test probabilities. These are records from future explicit training, not fabricated historical results.
7. Added `esm2/esm2_const.py` and its shell entry point, based on PredIL13 (revision recorded in source_provenance.json). Adapted the dictionary construction to the MetaTHP8M model, layer5 and31-residue window. `scripts/prepare_esm2.py` delegates to this implementation.
8. Added a standalone Test evaluator and dependency-free dataset/reference checks. No figure or significance-test regeneration is included.
9. Adapted the recovered optional StackTHP runner to the included Main CSVs and fold directory. Removed dependence on absent private reference files. Its feature construction and classifier definitions remain unchanged.
10. Removed obsolete private absolute-path command examples and unused module-level example strings from copied public Python files. Existing source license notices are retained.

No training was executed while preparing this release. No historical model weights, fold assignments or sequence labels were modified. Fresh training, new embeddings and a modern dependency environment need not reproduce historical scores exactly.

11. Standardized all executable dataset/output names and reference-column dataset identifiers to lowercase main. Original source identifiers are retained only in the provenance records.
