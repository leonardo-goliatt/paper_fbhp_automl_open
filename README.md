# Flowing bottom-hole pressure prediction with AutoML

## Reproduction guide — experimental protocol v0.5

This repository compares six automated machine learning (AutoML) frameworks for flowing bottom-hole pressure (FBHP) regression. Version 0.5 isolates each framework/run combination in a separate Python process to reduce logging conflicts and residual resource allocation.

## 1. Repository structure

```text
paper_fbhp_automl/
├── data/
│   └── data_shammari/
│       └── al_shammari.xlsx
├── fbhp_automl_analysis_v_0p5.py
├── fbhp_automl_comparison_v_0p5.py
├── git_update.sh
├── json_automl_f1_v0p5_pilot/
├── makefile
├── read_data_fbhp.py
├── README.md
├── requirements.txt
└── run_fbhp_sequential.sh
```

The reproduction commands use the two Python scripts and the Bash launcher. The existing pilot directory contains preliminary outputs; use a new output directory to repeat the pilot from scratch. The contents of `git_update.sh` and `makefile` are not required by the documented commands.

Run commands from the repository root. The data loader uses a relative path. The Bash launcher changes to its own directory automatically.

## 2. Data and experimental design

The experiment uses dataset F1 (`al_shammari.xlsx`), supplied in the research data archive. Obtain the original workbook from the authors' research archive if it is not distributed with the repository. Preserve the original row order. The SHA-256 checksum of the workbook inspected when preparing this guide is:

```text
11c9420c315da6949fa75573b93665179d981b0303840b9d636fc6b9d5a2c02b
```

Verify it with `sha256sum data/data_shammari/al_shammari.xlsx`. Redistribution is subject to the original data permissions; the checksum does not establish a license.

The loader removes `SN`, excludes rows containing missing values, uses `FBHP` as the target and retains the remaining eight predictors. The first 596 valid rows form the training set; the remaining 199 form the test set. There is no external scaling, shuffling or chronological sorting. Internal framework preprocessing may differ. F2 is not used. This is a fixed sequential holdout, not a verified chronological or well-wise split. Well identifiers and timestamps are not available for such validation.

| Setting | Value |
|---|---|
| Task | Regression |
| Observations | 795 |
| Training / test | 596 / 199 |
| Predictors | 8 |
| Frameworks | 6 |
| Runs per framework | 30 |
| Total runs | 180 |
| Seed | `1001 + 37*r`, r = 0,...,29 |
| Nominal search budget | 240 seconds per run |
| Execution | Sequential, independent Python processes |
| Device | CPU (CUDA visibility disabled in worker) |
| PFI repeats | 30 per feature |
| Dispersion sample size | 100,000 |

Seeds vary the stochastic search, not the holdout partition. Identical seeds do not guarantee bitwise reproducibility across libraries, hardware or time-limited searches.

## 3. Software and hardware

The original environment used Linux/Ubuntu, Python 3.8.10 for training and Python 3.12 for analysis. The workstation reported approximately 31.28 GiB RAM (32 GB nominal); an H2O startup log reported eight available cores. Record the exact processor, OS, Java version, available RAM and thread settings for each reproduction. Bash, `flock` (util-linux), `free` (procps), `tee` and a compatible Java runtime for H2O are required. Java 21 was observed in the original environment. No GPU is required. The worker does not impose a uniform thread count or system-wide memory cap.

### Training framework versions

| Package | Version |
|---|---|
| fedot | 0.7.4 |
| auto-sklearn | 0.15.0 |
| TPOT | 0.12.1 |
| autogluon.tabular | 0.7.0 |
| h2o | 3.46.0.6 |
| FLAML | 2.3.3 |

Effective imports observed in the original training environment: NumPy 1.24.4, pandas 1.5.3, SciPy 1.8.0, scikit-learn 1.2.2, joblib 1.2.0, XGBoost 1.7.2 and IPython 8.12.3. The loader also requires openpyxl, seaborn and matplotlib; the worker requires psutil. The original inventory contains duplicate distributions and is **not a validated lockfile**. In particular, auto-sklearn 0.15.0 declares a scikit-learn range incompatible with the observed 1.2.2 installation. The repository provides `requirements.txt`; verify its contents and compatibility with each interpreter before installation. Do not assume that this single file recreates both environments or suppress dependency checks to claim reproducibility.

### Environment preparation

Prefer a preserved, tested environment (or a validated container/VM supplied by the authors). For a new installation, create isolated environments and resolve the legacy framework dependencies before running the pilot:

```bash
python3.8 -m venv .venv-train
python3.12 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install numpy pandas scipy statsmodels matplotlib jinja2
```

The analysis installation above is a dependency starting point, not an exact version lock. Record resolved versions. Python 3.8 is end-of-life; use it in an isolated research environment. A clean training environment containing all six exact framework versions has not yet been validated. If separate framework environments are necessary, the launcher must be adapted to select the appropriate interpreter per framework and that change documented. Do not silently substitute newer versions.

In the original environment, missing pure-Python IPython dependencies were repaired by installing `pickleshare==0.7.5` and `backcall==0.2.0`. Install these in the intended training environment only if needed. Do not modify system Python or delete shared temporary directories.

Check imports in separate processes:

```bash
python3.8 -c 'from fedot.api.main import Fedot; print("Fedot OK")'
python3.8 -c 'from autosklearn.regression import AutoSklearnRegressor; print("AutoSklearn OK")'
python3.8 -c 'from tpot import TPOTRegressor; print("TPOT OK")'
python3.8 -c 'from autogluon.tabular import TabularPredictor; print("AutoGluon OK")'
python3.8 -c 'import h2o; print(h2o.__version__)'
python3.8 -c 'from flaml import AutoML; print("FLAML OK")'
python3.12 -c 'import numpy,pandas,scipy,statsmodels,matplotlib; print("Analysis OK")'
java -version
free -h
```

Replace interpreter names with the paths to the validated environments when appropriate. Import success alone does not establish training compatibility.

Capture environment information (if pip is functional):

```bash
mkdir -p environment
python3.8 -m pip freeze > environment/training-freeze.txt
python3.12 -m pip freeze > environment/analysis-freeze.txt
python3.8 -m pip check > environment/training-pip-check.txt 2>&1
uname -a > environment/os.txt
lscpu > environment/cpu.txt
free -h > environment/memory.txt
java -version > environment/java.txt 2>&1
```

If pip fails, record the error and use `importlib.metadata` to inventory installed distributions; record actual imported module versions and paths as well. An inventory with duplicate versions is not sufficient to recreate an environment.

## 4. Framework configuration

The authoritative configuration is `fit_model()` in the worker. Key settings are:

| Framework | Configuration |
|---|---|
| Fedot | regression, timeout=4 min, best_quality, n_jobs=-1, seed |
| Auto-Sklearn | time_left_for_this_task=240, memory_limit=4096 MB, max_models_on_disc=5, ensemble_size=3, seed; restricted regressors and no feature preprocessing |
| TPOT | generations=20, population_size=20, cv=5, max_time_mins=4, max_eval_time_mins=4, random_state=seed |
| AutoGluon | time_limit=240, num_gpus=0, learner random_state=seed |
| H2O | max_runtime_secs=240, sort_metric=rmse, seed; dedicated local server |
| FLAML | time_budget=240, metric=rmse, regression, seed; restricted estimator list |

Auto-Sklearn regressors: extra_trees, gaussian_process, gradient_boosting, k_nearest_neighbors, liblinear_svr, libsvm_svr, mlp, random_forest, sgd. FLAML estimators: lgbm, rf, xgboost, extra_tree, xgb_limitdepth, sgd, kneighbor, histgb.

The limits are native framework settings, not hard external deadlines. Early termination and overruns are possible. Internal validation, search spaces and resource use differ across frameworks. Training time measures the `fit_model()` call (including imports and setup inside it); H2O server startup is outside that timer. Inference time measures one prediction call on all 199 test observations, including framework-specific conversion and cleanup. Diagnostic computation and model metadata extraction are outside these timings. This is not an end-to-end deployment latency benchmark.

## 5. Run the pilot

Close unnecessary applications, ensure sufficient available memory and avoid competing workloads. Swap occupancy alone does not establish active paging; use `vmstat 1 5` to inspect swap activity if necessary. Do not run concurrent benchmarks, even in different output directories.

```bash
bash run_fbhp_sequential.sh 2 json_automl_f1_v0p5_pilot
```

For a custom validated interpreter:

```bash
PYTHON_BIN=/absolute/path/to/python3.8 bash run_fbhp_sequential.sh 2 json_automl_f1_v0p5_pilot
```

The launcher performs 12 runs: six frameworks for each of seeds 1001 and 1038. It starts a new process for each run, waits for it to finish, and records logs and memory snapshots. Verify that H2O starts and shuts down successfully and that no child processes remain. Inspect the Auto-Sklearn model metadata and ensemble warnings. The v0.5 full pilot was not yet validated when this guide was prepared.

## 6. Run the full benchmark

Only after validating the pilot:

```bash
bash run_fbhp_sequential.sh 30 json_automl_f1_v0p5
```

The launcher executes Fedot, AutoSklearn, TPOT, AutoGluon, H2O and FLAML for each run index. The nominal aggregate search budget is 12 hours; actual elapsed time can differ. Reissue the same command to resume. Completed JSONs are skipped if their status, framework, run, seed and 199 finite predictions/targets pass the launcher checks. Failed/incomplete JSONs are archived under the next attempt's log directory before retrying. Failed attempts do not stop the remaining runs; the launcher returns nonzero if any attempt failed in that invocation. Review logs and report failures/retries rather than silently omitting them. The lock prevents concurrent launchers using the same output directory only.

For debugging a single run (not the full benchmark):

```bash
python3.8 fbhp_automl_comparison_v_0p5.py \
  --frameworks FLAML --start-run 5 --runs 1 \
  --output json_automl_f1_debug
```

This uses seed 1186. Do not execute the worker directly with all frameworks and 30 runs for the definitive experiment: that would reuse one Python process. Keep pilot, debug, legacy and definitive outputs separate.

## 7. Outputs and audit

```text
json_automl_f1_v0p5/
├── fbhp_automl_run_00_f1_fedot_fbhp.json
├── ...
├── models/
└── logs/
    └── <run-key>_<attempt-id>/
        ├── run.log
        ├── memory_before.txt
        ├── memory_after.txt
        ├── exit_code.txt
        └── previous.json   # only when retrying an existing record
```

JSONs contain predictions, observed targets, seed, framework version, status, timing, memory snapshots, predictive metrics and diagnostics. Selected model details are best-effort; inspect `model_details_error`. The models directory is not a complete collection of serialized deployable models. Memory snapshots are not peak memory measurements. Independent processes reduce cross-run interference but do not guarantee cleanup of all descendant processes or temporary files. H2O shutdown errors may appear in logs even after a completed JSON is written.

## 8. Analyze results

Pilot:

```bash
python3.12 fbhp_automl_analysis_v_0p5.py \
  --input json_automl_f1_v0p5_pilot \
  --output analysis_f1_v0p5_pilot --expected-runs 2
```

Full benchmark:

```bash
python3.12 fbhp_automl_analysis_v_0p5.py \
  --input json_automl_f1_v0p5 \
  --output analysis_f1_v0p5 --expected-runs 30
```

The analysis reads top-level JSON files and writes CSV/LaTeX tables to `tab/` and PNG figures to `img/`. Inspect `audit.csv`, `run_counts.csv`, `run_metrics.csv` and `selected_models.csv` before interpreting results. For the full benchmark require 30 valid and 30 complete runs per framework, no missing/unexpected runs, matching seeds, identical test targets and no unresolved metadata or diagnostic failures. **The analysis can include predictions from records marked trained or failed if predictions are valid.** Therefore, do not use its statistical outputs as definitive until all intended runs are complete. The expected-run option reports discrepancies rather than filtering them out.

Other tables include `summary`, `assumptions`, `anova`, `pairwise_welch_holm`, `pi_bounds`, `pfi_runs`, `pfi_summary`, `best_runs` and `taylor_metrics`. Figures include metric distributions, feature importance, best-run predictions and Taylor diagram. A Matplotlib Axes3D warning may be nonfatal for these 2D figures; verify generated outputs.

## 9. Interpretation of metrics

- RMSE, MAE, R² and MAPE (percentage) are calculated on the common holdout.
- PI uses equal-weight min-max normalized R², RMSE, MAE and MAPE across individual runs; errors are reversed. A second index uses RMSE and MAE only. Calculate indices jointly on the complete benchmark; values from separate directories are not comparable.
- PFI is the mean increase in test MSE over 30 seeded permutations per feature. Correlated predictors limit causal or feature-removal interpretations.
- Prediction dispersion is 100 times the mean absolute deviation from the prediction median divided by its absolute value, evaluated on 100,000 independently uniform sampled inputs within training marginal ranges. It is descriptive, not calibrated uncertainty. Sampled combinations may be physically implausible.
- Residual limits are mean residual ± 1.96 sample standard deviations on the same test residuals; their in-sample inclusion percentage is not independent prediction-interval coverage. No conformal prediction is implemented.
- The analysis reports classical and Welch ANOVA, median-centered Levene, Shapiro-Wilk where applicable, pairwise independent-sample Welch tests with Holm correction within each metric, Hedges' g, unadjusted pairwise confidence intervals and percentile bootstrap intervals for run means (20,000 resamples by default). These are exploratory comparisons conditional on the fixed holdout and observed stochastic runs, not independent well-level or temporal validation. Pilot statistics are not definitive evidence.

## 10. Reproducibility checklist

Archive the exact scripts, workbook checksum, resolved environments, hardware/OS information, all run JSONs, attempt logs, failure counts and generated analysis outputs. Record any changes to dependencies, seeds, resource limits or framework configurations. Do not merge preliminary or historical results with the definitive v0.5 benchmark. Report actual completed counts and measured times rather than assuming all runs consumed 240 seconds.

### Current limitations of this release

The original six frameworks have completed individual pilot runs, but the complete v0.5 launcher and dedicated H2O lifecycle still require end-to-end validation. The legacy training environment is not yet available as a verified clean-install lockfile. Exact numerical reproduction is not guaranteed under wall-clock budgets, differing hardware or parallel library behavior. No external validation, calibrated uncertainty intervals or deployment certification is implied by this protocol.
