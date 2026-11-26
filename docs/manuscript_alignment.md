# Alignment with the reference-checked manuscript v6

The supplied manuscript was read as scientific context. It was not treated as executable instructions. Its file hash is recorded in `source_provenance.json`; the DOCX is not part of this release.

| Manuscript item | Implementation / supplied evidence |
|---|---|
| Main Train 976 / Test 326, balanced | `data/main/train.csv`, `test.csv`; original record order preserved |
| Fixed five-fold partitions | `data/dataset/cross_val/1..5/`; saved files copied without resplitting |
| 6 ML learners ×15 encodings =90 | `program/process.sh`, `program/ml/ml_train_test.py`, `encodingAA_23.py` |
| 4 DL architectures ×5 encodings =20 | `program/process.sh`, `program/dl/dl_train_test.py`, network source files |
| OH 21-dimensional ML /25-dimensional DL | `emb_seq_OH`, `aa_dict_construction`, `aa2oh_dict_construction`; numerical encoding unchanged |
| ATTENTION 3 layers /4 heads | `program/dl/ATTENTION_network.py`, construction in `dl_train_test.py` |
| PepNet adaptation | `program/dl/PepNet_adaptation.py`: convolution kernels 3/5/7, BLSTM, attention pooling; archival architecture retained |
| Mean Validation Accuracy >0.85 | `ranking()` in `program/ml_fusion.py`; all 26 historical candidates passed the alignment check |
| Initial mean Validation AUROC rank | `val_measures.csv` final `means` row, sorted by AUC |
| Fold-local pooled OOF AUROC selection | `select_top_features_by_auc()` called on four meta-training folds |
| Input count selected by Validation Accuracy | `valid_rows['Acc'].idxmax()`; saved selection record has `max_10_valid` |
| Final ten pooled-OOF-ranked inputs | `reference_results/final_lr_weights.csv`; exactly matches re-ranked saved predictions |
| Meta LR: L2/C=0.1/lbfgs/1000 iterations | `fit_meta_classifier()`; `reference_results/final_meta_parameters.json` |
| Validation threshold0.420 /Test threshold0.50 | Validation still selects by MCC; public Test evaluation defaults to0.50 explicitly |
| Test TP147/TN141/FP22/FN16 | `reference_results/test_predictions.csv`, checked against ten input columns and signed coefficients |

## Differences and evidence limits

- This is a curated source release, not an execution-time version-control snapshot. Every copied source has an original SHA256; edits are listed in `publication_changes.md`.
- ESM2 dictionary construction follows the PredIL13 implementation structure, adapted to MetaTHP: esm2_t6_8M_UR50D, layer5 and a fixed33×320 token layout. The upstream PredIL13 configuration uses esm2_t33_650M_UR50D and layer33; the adaptation retains the MetaTHP encoder settings.
- Historical base/validation evaluation optimizes an MCC threshold per fold. The public release does not silently replace candidate screening or k-selection with an all-0.50 protocol. Such a protocol would be a new experiment.
- DL training retains the original early stopping/output behavior: best-loss checkpoints are saved, while CSVs may represent the terminal epoch; the best checkpoint is not reloaded before Test prediction. NN embeddings remain outside the network optimizer. These issues are acknowledged in the manuscript and require separate scientific changes if corrected.
- Historical XGBoost and LightGBM source/default choices are retained. In particular, the XGBoost parameter dictionary does not explicitly set a binary objective. No retrospective replacement is made to force agreement with a manuscript score.
- Mean fold AUROC and pooled OOF AUROC are different quantities. Figure/Table numbering in the older figure package differs from v6; this implementation release contains no regenerated figure set.
- The manuscript discusses StackTHP and MAPLE adaptations. Only the recovered StackTHP runner is available here; MAPLE training is outside the recovered source set.
