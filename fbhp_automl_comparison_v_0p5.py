#!/usr/bin/env python3
"""FBHP benchmark, revised protocol. Python 3.8 compatible.
Default: one pilot run per framework. Use --runs 30 --output json_automl_f1_revised
for the definitive experiment only after checking pilot results.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import json
import time
import traceback
import random
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Compatibility aliases retained from the original script.
np.float = np.float64
np.bool = np.bool_
np.object = object
from read_data_fbhp import read_fbhp

TIME_BUDGET = 240
MEMORY_LIMIT = 4096
N_REPEATS = 30
N_OUTCOMES = 100_000
FRAMEWORKS = ['Fedot', 'AutoSklearn', 'TPOT', 'AutoGluon', 'H2O', 'FLAML']
PACKAGES = dict(zip(FRAMEWORKS, ['fedot', 'auto-sklearn', 'TPOT', 'autogluon.tabular', 'h2o', 'FLAML']))


def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def save_json(path, record):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as fp:
        json.dump([record], fp, default=json_default, indent=2)
    tmp.replace(path)


def memory_info():
    m = psutil.virtual_memory()
    return {'memory_total_gb': m.total / 1024**3,
            'memory_available_gb': m.available / 1024**3,
            'swap_used_gb': psutil.swap_memory().used / 1024**3}


def fit_model(auto, X, y, names, target, seed, model_path):
    # Native framework settings; time limits are nominal, not hard deadlines.
    if auto == 'Fedot':
        from fedot.api.main import Fedot
        model = Fedot(problem='regression', timeout=TIME_BUDGET / 60,
                      preset='best_quality', n_jobs=-1, seed=seed)
        model.fit(features=X, target=y)
    elif auto == 'AutoSklearn':
        from autosklearn.regression import AutoSklearnRegressor
        model = AutoSklearnRegressor(time_left_for_this_task=TIME_BUDGET,
            max_models_on_disc=5, memory_limit=MEMORY_LIMIT, ensemble_size=3,
            seed=seed, include={'regressor': ['extra_trees', 'gaussian_process',
                'gradient_boosting', 'k_nearest_neighbors', 'liblinear_svr',
                'libsvm_svr', 'mlp', 'random_forest', 'sgd'],
                'feature_preprocessor': ['no_preprocessing']})
        model.fit(X, y)
    elif auto == 'TPOT':
        from tpot import TPOTRegressor
        model = TPOTRegressor(generations=20, population_size=20, cv=5,
            max_time_mins=TIME_BUDGET / 60, max_eval_time_mins=TIME_BUDGET / 60,
            random_state=seed, verbosity=2)
        model.fit(X, y)
    elif auto == 'AutoGluon':
        from autogluon.tabular import TabularPredictor
        train = pd.DataFrame(X, columns=names)
        train[target] = y
        model = TabularPredictor(label=target, path=str(model_path),
            learner_kwargs={'random_state': seed}).fit(train_data=train,
            time_limit=TIME_BUDGET, verbosity=0, num_gpus=0)
    elif auto == 'H2O':
        import h2o
        from h2o.automl import H2OAutoML
        train = pd.DataFrame(X, columns=names)
        train[target] = y
        frame = h2o.H2OFrame(train)
        model = H2OAutoML(max_runtime_secs=TIME_BUDGET, seed=seed,
            sort_metric='rmse', project_name=model_path.name)
        model.train(x=names, y=target, training_frame=frame)
    elif auto == 'FLAML':
        from flaml import AutoML
        model = AutoML()
        model.fit(X_train=X, y_train=y, time_budget=TIME_BUDGET,
            metric='rmse', task='regression', log_file_name=str(model_path)+'.log',
            estimator_list=['lgbm','rf','xgboost','extra_tree','xgb_limitdepth',
                            'sgd','kneighbor','histgb'], seed=seed, verbose=False)
    else:
        raise ValueError(auto)
    return model


def predict(auto, model, X, names):
    if auto == 'AutoGluon':
        result = model.predict(pd.DataFrame(X, columns=names)).values
    elif auto == 'H2O':
        import h2o
        frame = h2o.H2OFrame(pd.DataFrame(X, columns=names))
        pred = None
        try:
            pred = model.predict(frame)
            result = pred.as_data_frame().values
        finally:
            if pred is not None:
                h2o.remove(pred)
            h2o.remove(frame)
    else:
        result = model.predict(X)
    result = np.asarray(result).ravel()
    if len(result) != len(X) or not np.isfinite(result).all():
        raise ValueError('Invalid predictions')
    return result


def model_details(auto, model):
    if auto == 'Fedot':
        nodes = model.current_pipeline.nodes
        return {'pipeline': str(model.current_pipeline), 'nodes': [
            {'operation': n.operation.operation_type, 'parameters': n.parameters,
             'parents': [next(i for i, node in enumerate(nodes) if node is p)
                         for p in (n.nodes_from or [])]} for n in nodes]}
    if auto == 'AutoSklearn':
        return {'models': model.show_models()}
    if auto == 'TPOT':
        return {'pipeline': str(model.fitted_pipeline_),
                'parameters': model.fitted_pipeline_.get_params(deep=True)}
    if auto == 'AutoGluon':
        return {'best_model': model.get_model_best(), 'model_info': model.info()}
    if auto == 'H2O':
        return {'leader': model.leader.model_id, 'algorithm': model.leader.algo,
                'parameters': model.leader.actual_params,
                'leaderboard': model.leaderboard.as_data_frame().to_dict('records')}
    if auto == 'FLAML':
        return {'best_estimator': model.best_estimator, 'best_config': model.best_config}


def diagnostics(auto, model, X_train, X_test, y_test, y_pred, names, seed):
    rng = np.random.default_rng(seed)
    baseline = mean_squared_error(y_test, y_pred)
    importance = []
    for j in range(X_test.shape[1]):
        scores = []
        for _ in range(N_REPEATS):
            shuffled = X_test.copy()
            rng.shuffle(shuffled[:, j])
            scores.append(mean_squared_error(y_test, predict(auto, model, shuffled, names)) - baseline)
        importance.append(float(np.mean(scores)))
    rng = np.random.default_rng(seed)
    samples = rng.uniform(X_train.min(axis=0), X_train.max(axis=0),
                          size=(N_OUTCOMES, X_train.shape[1]))
    predictions = predict(auto, model, samples, names)
    median = float(np.median(predictions))
    madm = float(np.abs(predictions - median).mean())
    dispersion = 100 * madm / abs(median) if median != 0 else None
    residuals = y_pred - y_test
    bias = float(residuals.mean())
    sd = float(residuals.std(ddof=1))
    # Descriptive residual limits, NOT calibrated prediction intervals.
    limits = [bias - 1.96 * sd, bias + 1.96 * sd]
    return {'feature_importances': importance, 'madm': madm,
            'prediction_dispersion': dispersion, 'prediction_median': median,
            'pei95': limits, 'unc_m': bias, 'residual_sd': sd,
            'residual_in_sample_coverage': float(np.mean((residuals >= limits[0]) & (residuals <= limits[1]))),
            # Legacy aliases for existing analysis script; not uncertainty.
            'mad': madm, 'uncertainty': dispersion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--start-run', type=int, default=0)
    parser.add_argument('--output', default='json_automl_f1_pilot')
    parser.add_argument('--frameworks', nargs='+', choices=FRAMEWORKS, default=FRAMEWORKS)
    args = parser.parse_args()
    if args.start_run < 0:
        parser.error('--start-run must be nonnegative')
    if args.runs < 1:
        parser.error('--runs must be positive')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    models = output / 'models'
    models.mkdir(exist_ok=True)
    dataset = read_fbhp('F1')
    names = list(dataset['feature_names'])
    X_train, X_test = map(np.asarray, (dataset['X_train'], dataset['X_test']))
    for run in range(args.start_run, args.start_run + args.runs):
        seed = run * 37 + 1001
        for tk, target in enumerate(dataset['target_names']):
            y_train = np.asarray(dataset['y_train'][tk]).ravel()
            y_test = np.asarray(dataset['y_test'][tk]).ravel()
            for auto in args.frameworks:
                key = 'fbhp_automl_run_%02d_%s_%s_%s' % (run, dataset['name'], auto, target)
                key = ''.join(c if c.isalnum() else '_' for c in key).lower()
                path = output / (key + '.json')
                if path.exists():
                    with path.open() as fp:
                        previous = json.load(fp)[0]
                    if previous.get('status') == 'complete':
                        print('Skipping completed:', key, flush=True)
                        continue
                random.seed(seed)
                np.random.seed(seed)
                record = {'run': run, 'seed': seed, 'estimator': auto,
                    'dataset': '%s-%s' % (dataset['name'], target), 'target': target,
                    'feature_names': names, 'time_budget': TIME_BUDGET,
                    'memory_limit_autosklearn_mb': MEMORY_LIMIT, 'status': 'started'}
                model = None
                h2o_server = None
                try:
                    record['framework_version'] = version(PACKAGES[auto])
                    if auto == 'H2O':
                        import h2o
                        from h2o.backend.server import H2OLocalServer

                        h2o_server = H2OLocalServer.start(
                        port="54321+",
                        max_mem_size=4 * 1024**3
                    )

                        h2o.connect(server=h2o_server)
                    record.update(memory_info())
                    print(key, memory_info(), flush=True)
                    start = time.perf_counter()
                    model = fit_model(auto, X_train, y_train, names, target, seed,
                                      models / (key + '_' + str(time.time_ns())))
                    training_time = time.perf_counter() - start
                    start = time.perf_counter()
                    y_pred = predict(auto, model, X_test, names)
                    inference_time = time.perf_counter() - start
                    record.update(training_time=training_time, inference_time=inference_time,
                        elapsed_time=training_time + inference_time,
                        budget_overrun=max(0, training_time - TIME_BUDGET),
                        budget_utilization=100 * training_time / TIME_BUDGET,
                        y_pred=y_pred.tolist(), y_test=y_test.tolist(),
                        rmse=float(np.sqrt(mean_squared_error(y_test, y_pred))),
                        mae=float(mean_absolute_error(y_test, y_pred)),
                        r2=float(r2_score(y_test, y_pred)), status='trained')
                    save_json(path, record)
                    try:
                        record['selected_model'] = model_details(auto, model)
                    except Exception as exc:
                        record['model_details_error'] = repr(exc)
                    save_json(path, record)
                    record.update(diagnostics(auto, model, X_train, X_test, y_test, y_pred, names, seed))
                    record['status'] = 'complete'
                    save_json(path, record)
                    print('Completed:', key, 'RMSE:', record['rmse'], flush=True)
                except Exception:
                    record['status'] = 'failed'
                    record['error'] = traceback.format_exc()
                    save_json(path, record)
                    print(record['error'], flush=True)
                finally:
                    if h2o_server is not None:
                        try:
                            h2o_server.shutdown()
                        except Exception:
                            traceback.print_exc()
                    del model
                    import gc
                    gc.collect()


if __name__ == '__main__':
    main()
