# Leakage-safe, theory-aligned employee attrition pipeline

Code for the manuscript *Responsible AI for Digital HR Decision Support* (IBM HR Analytics Employee Attrition dataset, `RawDataset.csv`).

## Dataset

The analysis uses the publicly available IBM HR Analytics Employee Attrition & Performance dataset.

Data source:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

Download the dataset, rename it `RawDataset.csv`, and place it in the root directory of the repository.

## Environment

Python 3.14 with the exact package versions pinned in `requirements.txt`:

```
pip install -r requirements.txt
```

The Bayesian search for Logistic Regression tunes `l1_ratio`. From scikit-learn 1.8 `l1_ratio` controls the penalty directly; on older versions the script adds `penalty="elasticnet"` automatically so that `l1_ratio` is not ignored. The reported results use the pinned version.

The nested analysis with class weighting fixed to "balanced" (the last row of Table A4) is kept in `outputs_revision_optimisation/sensitivity_class_weight_fixed_balanced/`. It was produced by the same nested protocol before class weighting was added to the LR and SVM grids.

## Reproducing the manuscript results

Run from this folder. Every script uses seed 42 and the same stratified 80/20 train-test split. The feature-regime ablation, the imbalance-strategy comparison and the nested optimisation analysis use the training split only.

1. **Main analysis (additive regime, Logistic Regression designated as the final model for interpretability):**

   ```
   python revised_leakage_free_turnover_pipeline.py --data RawDataset.csv --out outputs_revision_additive --feature-mode additive --final-model LR
   ```

2. **Substitution-regime run (only the substitution curves in Figure 5):**

   ```
   python revised_leakage_free_turnover_pipeline.py --data RawDataset.csv --out outputs_revision_substitution --feature-mode substitution --final-model LR --skip-ablation --skip-imbalance
   ```

3. **Nested cross-validation optimisation sensitivity analysis (Appendix A, Tables A3-A4):**

   ```
   python revision_optimisation_analysis.py --data RawDataset.csv --out outputs_revision_optimisation
   ```

4. **Manuscript figures (Figures 1-7):**

   ```
   python revision_make_figures.py --main outputs_revision_additive --substitution outputs_revision_substitution
   ```

   The figures are written to `outputs_revision_additive/manuscript_figures/`.

## Notes

- `--feature-mode` defaults to `substitution`, so pass `--feature-mode additive` for the main analysis.
- `--final-model` defaults to `LR`. Pass `--final-model auto` to use the single model with the highest cross-validated PR-AUC instead.
- The Logistic Regression and SVM grids include `class_weight` in {None, balanced}, so cross-validation decides whether to use class weighting.
- Other flags: `--quick` (2 repeats, 200 bootstrap draws, for testing), `--skip-ablation`, `--skip-imbalance`, `--skip-shap`, `--skip-ensemble`.

## Superseded outputs

`superseded/` holds earlier results that are no longer reported: the first-submission run (all-rows ablation), the first-revision all-rows nested analysis, and the v4 results with class weighting fixed to "balanced". Do not include this folder in the anonymised repository.
