# paper_fbhp_automl_open

Supplementary material for the manuscript on automated machine learning
for flowing bottom-hole pressure (FBHP) prediction, submitted to the
Journal of CO2 Utilization (manuscript JCOU-D-26-01342).

## Contents

- `selected_models.csv`: original run-by-run record with full
  framework-specific configuration details, as exported from the
  experiments.
- `selected_models_standardized.csv`: final model or configuration
  selected in each of the 180 optimization runs, 30 runs for each of six
  AutoML frameworks (AutoGluon, Auto-Sklearn, FLAML, TPOT, H2O, Fedot).
- `selected_models_summary.csv`: frequency and percentage of each
  selected model family or configuration, counted within each framework.

## Columns of selected_models_standardized.csv

- `framework`: AutoML framework.
- `run`: repeated optimization run index, 0 to 29.
- `selected_model`: final model, ensemble members, or pipeline steps in
  execution order.
- `model_kind`: kind of final object. Final objects differ across
  frameworks: weighted and stacked ensembles, ensembles of regressors,
  single estimators, and evolved pipelines. Frequencies are comparable
  only within each framework.
- `detail`: supporting detail, such as ensemble weights, terminal
  estimator or operation, number of base models, and version when
  recorded.

## Experimental design

795 field observations from producing wells, fixed sequential partition
into 596 training and 199 test samples, nominal optimization budget of
240 s per run. Results are conditional on this dataset, partition, and
the evaluated framework configurations.
