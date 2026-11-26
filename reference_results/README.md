# Historical experiment references

These small records document the model described in manuscript v6. They are not the inputs to a figure/statistical regeneration pipeline and are not used to select k in a fresh training run.

- `stacking_selection_historical.csv`: original1..26 configuration comparisons and `max_10_valid` /`max_10_test`. The saved Test values use configuration-specific Validation thresholds; the ten-input row uses0.420. Do not present this file as the fixed0.50 Test report.
- `final_lr_weights.csv`: signed `oof_weight` coefficients, including intercept. Use that row for probability evaluation; `mean_weight` takes absolute values and loses the intercept sign. Historical SD rows do not represent variation among independently fitted meta-models.
- `final_lr_active_inputs.csv`: all ten coefficients are nonzero; this is a coefficient report, not a separate recursive input-elimination procedure.
- `final_meta_parameters.json`: primitive parameters extracted from the saved final meta-model.
- `test_base_probabilities.csv`: five-fold-averaged Test probabilities for each of the ten base inputs, matched by sequence and label.
- `test_predictions.csv`: saved/reconstructed final Test probabilities. The checker uses continuous probabilities and applies its own strict0.50 decision rule.

Dataset identifiers in the reference columns use main. Numerical coefficients and probabilities are unchanged. Source-file hashes are recorded separately in `docs/source_provenance.json`.
