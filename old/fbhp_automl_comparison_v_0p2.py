#!/usr/bin/python
# -*- coding: utf-8 -*-    
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
np.float = np.float64
import glob as gl
import pylab as pl
import os
import json
import time
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score#, root_mean_squared_error

#import os
#os.environ["OMP_NUM_THREADS"] = "4"
#os.environ["TF_NUM_INTRAOP_THREADS"] = "4"
#os.environ["TF_NUM_INTEROP_THREADS"] = "2"
#os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


autosklearn_v1=False
try:
    # Preferred: official auto-sklearn
    from autosklearn.regression import AutoSklearnRegressor
    autosklearn_v1=True
except ImportError:
    # Fallback: lightweight auto_sklearn2 package
    from auto_sklearn2 import AutoSklearnRegressor

try:
    from evalml.automl import AutoMLSearch
except ImportError:
    pass


from flaml import AutoML
from tpot import TPOTRegressor
from autokeras import StructuredDataRegressor
from autogluon.tabular import TabularDataset, TabularPredictor
from fedot.api.main import Fedot

tbpfn_ok=False
try:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    tbpfn_ok=True
except ImportError:
    pass

import h2o
from h2o.automl import H2OAutoML
h2o.init()

from read_data_fbhp import *

def converter_numpy(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Objeto do tipo {type(obj)} não é serializável em JSON")

def permutation_feature_importance(model_name, model, X_test, y_test, scoring_func=mean_squared_error, n_repeats=100):
    """
    Calculate permutation feature importance for a given model.
    
    Parameters:
        model: Trained model with a `predict` method.
        X_test: Test features (numpy array or pandas DataFrame).
        y_test: True target values (numpy array or pandas Series).
        scoring_func: Scoring function (default is mean squared error).
        n_repeats: Number of times to shuffle each feature (default is 10).
    
    Returns:
        Dictionary containing feature names and their importance scores.
    """
    # Initialize results
    if model_name=='AutoGluon':
        #train_data = pd.DataFrame(X_train, columns=feature_names)
        #train_data[target] = y_train
        test_data = pd.DataFrame(X_test, columns=feature_names)
        test_data[target] = y_test
        baseline_score = scoring_func(y_test, model.predict(test_data).values)
    elif model_name=='H2O':
        test_data = pd.DataFrame(X_test, columns=feature_names)
        test_data[target] = y_test
        test_df = h2o.H2OFrame(test_data)           
        baseline_score = scoring_func(y_test, model.predict(test_df).as_data_frame().values.ravel())
    else:
        baseline_score = scoring_func(y_test, model.predict(X_test))

    feature_importances = {feature: [] for feature in range(X_test.shape[1])}
    
    for feature_idx in range(X_test.shape[1]):
        for _ in range(n_repeats):
            # Shuffle the column
            X_test_shuffled = X_test.copy()
            np.random.shuffle(X_test_shuffled[:, feature_idx])
            
            # Predict and score with shuffled feature
            if model_name=='AutoGluon':
                test_data = pd.DataFrame(X_test_shuffled, columns=feature_names)
                test_data[target] = y_test
                shuffled_score = scoring_func(y_test, model.predict(test_data).values)
            elif model_name=='H2O':
                test_data = pd.DataFrame(X_test_shuffled, columns=feature_names)
                test_data[target] = y_test
                test_df = h2o.H2OFrame(test_data)           
                shuffled_score = scoring_func(y_test, model.predict(test_df).as_data_frame().values.ravel())                
            else:
                shuffled_score = scoring_func(y_test, model.predict(X_test_shuffled))
            
            # Store the difference from baseline
            feature_importances[feature_idx].append(shuffled_score - baseline_score)
    
    # Compute mean importance for each feature
    feature_importances_mean = {
        feature: np.mean(importances) for feature, importances in feature_importances.items()
    }
    
    return feature_importances_mean

#%%----------------------------------------------------------------------------   
pd.options.display.float_format = '{:.3f}'.format

np.bool = np.bool_
np.object = object
basename='fbhp_automl_'

time_budget = 240 # seconds
n_runs      = 30
n_splits    = 5
epochs      = 100
scoring     = 'neg_root_mean_squared_error'
for run in range(12, n_runs):
    #random_seed=1
    seed=random_seed=run*37+1001
    test_size=0.30
    datasets = [
                 read_fbhp('F1'),
                 #read_fbhp('F2'),
                ]
    
    for dataset in datasets:#[:1]:
        dr=dataset['name'].replace(' ','_').replace("'","").lower()
        path='./json_automl_'+dr+'/'
        os.system('mkdir -p '+path.replace(' ','_').replace("-","_").lower())
        
        for tk, tn in enumerate(dataset['target_names']):
            print (tk, tn)
            dataset_name = dataset['name']+'-'+tn
            target                          = dataset['target_names'][tk]
            y_train, y_test                 = dataset['y_train'][tk], dataset['y_test'][tk]
            X_train, X_test                 = dataset['X_train'], dataset['X_test']
            n_samples_train, n_features     = dataset['n_samples'], dataset['n_features']
            task, normalize                 = dataset['task'], dataset['normalize']
            feature_names                   = dataset['feature_names']
            n_samples_test                  = len(y_test)
            
            s=''+'\n'
            s+='='*80+'\n'
            s+='Dataset                    : '+dataset_name+' -- '+target+'\n'
            s+='Output                     : '+tn+'\n'
            s+='Number of training samples : '+str(n_samples_train) +'\n'
            s+='Number of testing  samples : '+str(n_samples_test) +'\n'
            s+='Number of features         : '+str(n_features)+'\n'
            s+='Normalization              : '+str(normalize)+'\n'
            s+='Task                       : '+str(dataset['task'])+'\n'
            #s+='Reference                  : '+str(dataset['reference'])+'\n'
            s+='='*80
            s+='\n'            
            
            scoring = 'f1_micro' if task=='classification' else 'neg_root_mean_squared_error'

            print(s)
            e=1e-5
            
            train_data = pd.DataFrame(X_train, columns=feature_names)
            train_data[target] = y_train
            test_data = pd.DataFrame(X_test, columns=feature_names)
            test_data[target] = y_test
          
            train_df = h2o.H2OFrame(train_data)
            test_df = h2o.H2OFrame(test_data)            
            
            # FLAML
            flaml = AutoML()
            flaml_settings = {
                "time_budget": time_budget,  # in seconds
                "metric": "rmse",
                "task": "regression",
                "log_file_name": "ucs.log",
                "estimator_list":['lgbm', 'rf', 'xgboost', 'extra_tree', 'xgb_limitdepth', 'sgd','kneighbor', 'histgb',],
                "seed": seed,
                "verbose":False,
            }
            # TPOT
            pipeline_optimizer = TPOTRegressor(generations=20, population_size=20, cv=5,
                                               max_eval_time_mins=time_budget/60.,
                                               random_state=seed, 
                                               verbosity=True,
                                               )
          
            # AutoSklearn
            include_autosklearn = {
                'regressor': [#'adaboost', 'ard_regression', 'decision_tree', 
                              'extra_trees', 'gaussian_process', 'gradient_boosting', 
                              'k_nearest_neighbors', 'liblinear_svr', 
                              'libsvm_svr', 'mlp', 'random_forest', 'sgd'],
                #"data_preprocessor": ["no_preprocessing"],
                'feature_preprocessor': ['no_preprocessing']
            }
            
            if autosklearn_v1:
                autosklearn_params = {
                    "time_left_for_this_task": time_budget,
                    "max_models_on_disc": 5,
                    "memory_limit": 102400,
                    "ensemble_size": 3,
                    "seed": seed,
                    "include": include_autosklearn,
                }
            else:
                autosklearn_params = {
                    "time_limit": time_budget,
                    "n_jobs": -1,
                    "random_state": seed,
                    "scoring": "r2",
                    "include": include_autosklearn,
                }
            
            n_outcomes=100_000
            data=np.random.uniform( low=X_test.min(axis=0), high=X_test.max(axis=0), size=(n_outcomes, X_test.shape[1]) )
           
            for auto in [
                    #'Fedot',
                    'AutoSklearn',
                    'TPOT',
                    'AutoGluon', 
                    'AutoKeras', 
                    'H2O',
                    'FLAML',
                    ##'TabPFN',
                    ]:
              start_time = time.time()
              print(auto)
              if auto=='EvalML':
                automl=AutoMLSearch(X_train=pd.DataFrame(X_train, columns=feature_names), 
                                    y_train=pd.DataFrame(y_train, columns=[target]), 
                                    problem_type='regression', 
                                    max_time=time_budget, 
                                    ensembling=True,
                                    random_seed=seed,
                                    #optimize_thresholds=True,
                                    #verbose=True,
                                    )
                automl.search()
                y_pred= automl.predict(X_test)
              elif auto=='Fedot':
                  automl=Fedot(problem='regression', timeout=time_budget/60, preset='best_quality', n_jobs=-1, seed=seed)
                  automl.fit(features=X_train, target=y_train)
                  y_pred= automl.predict(X_test)
              elif auto=='TabPFN':
                automl=TabPFNRegressor.create_default_for_version(ModelVersion.V2)
                automl.fit(X=X_train, y=y_train,)
                y_pred= automl.predict(X_test)
              elif auto=='FLAML':
                automl=flaml
                automl.fit(X_train=X_train, y_train=y_train, **flaml_settings)
                y_pred= automl.predict(X_test)
              elif auto=='TPOT':
                automl=pipeline_optimizer
                automl.fit(X_train, y_train)
                y_pred= automl.predict(X_test)
              elif auto=='AutoGluon':
                automl = TabularPredictor(
                        label=target, 
                        learner_kwargs={'random_state': seed},
                    ).fit(train_data=train_data, 
                          #eval_metric='mean_absolute_error',
                          verbosity=False,
                        )
                y_pred = automl.predict(test_data).values
              elif auto=='AutoSklearn':
                automl = AutoSklearnRegressor(**autosklearn_params)                
                automl.fit(X_train, y_train)#.reshape(-1,1))
                #print(automl.show_models())
                #print(automl.leaderboard())
                y_pred = automl.predict(X_test)
              elif auto=='AutoKeras':
                #X_train = X_train.astype('float32')
                #y_train = y_train.astype('float32')
                automl=StructuredDataRegressor(max_trials=50,
                                               column_names=list(feature_names),
                                               overwrite=True,
                                               loss='mean_absolute_error', 
                                               seed=seed,
                                               )
                automl.fit(x=X_train, y=y_train, epochs=epochs, verbose=False)
                y_pred = automl.predict(X_test).ravel()
              elif auto=='H2O':
                  automl = H2OAutoML(max_runtime_secs = time_budget,
                                  #qexclude_algos =['DeepLearning'],
                                  seed = seed,
                                  # stopping_metric ='logloss',
                                  sort_metric ='rmse',
                                  #balance_classes = False,
                  )
                  automl.train(x = list(feature_names), y = target, training_frame = train_df)
                  y_pred=automl.predict(test_df).as_data_frame().values.ravel()                  
              else:
                pass
          
              elapsed_time = time.time() - start_time
              ds_name, est_name, tg_name = dataset_name, auto, target
              #print('='*60+'\n'+str(run)+' - '+str(seed)+'\n'+'='*60)
              #pl.plot(y_test,y_test,'k-', y_test, y_pred,'ro')
              #pl.title(ds_name+' - '+tg_name+': '+auto+' - '+str(r2_score(y_test,y_pred)))
              #pl.gca().set_aspect('equal')
              #pl.xlabel('Observed values')
              #pl.ylabel('Predicted values')
              #pl.show()
              print('>> ', run, auto,'\t\t' ,r2_score(y_test,y_pred), elapsed_time)
          
              feature_importances=permutation_feature_importance(auto, automl, X_test, y_test, scoring_func=mean_squared_error, n_repeats=10)
              
              
              # uncertainty analysis
              
              if auto=='Fedot':
                predict = automl.predict(data)
              if auto=='TabPFN':
                predict = automl.predict(data)
              if auto=='FLAML':
                predict = automl.predict(data)
              elif auto=='TPOT':
                predict = automl.predict(data)
              elif auto=='AutoGluon':
                data_df = pd.DataFrame(data, columns=feature_names)
                data_df[target] = 0         
                predict = automl.predict(data_df).values
              elif auto=='AutoSklearn':
                predict = automl.predict(data)
              elif auto=='AutoKeras':
                predict = automl.predict(data).ravel()
              elif auto=='H2O':
                data_df = pd.DataFrame(data, columns=feature_names)
                data_df[target] = 0         
                data_df = h2o.H2OFrame(data_df)
                predict = automl.predict(data_df).as_data_frame().values.ravel()                
              else:
                pass
              
              median = np.median(predict)
              mad=np.abs(predict - median).mean()
              uncertainty = 100*mad/median
              print(auto, median, mad, n_features, uncertainty/n_features, uncertainty)
              
              ix=y_pred>-1e12; unc_p,unc_t = y_pred[ix], y_test[ix]
              unc_e = ((unc_p) - (unc_t))
              unc_m=unc_e.mean()
              unc_s = np.sqrt(sum((unc_e - unc_m)**2)/(len(unc_e)-1))
              #pei95=fmt(10**(-unc_m-1.96*unc_s))+' to '+fmt(10**(-unc_m+1.96*unc_s))
              #pei95=fmt((-unc_m-1.96*unc_s))+' to '+fmt((-unc_m+1.96*unc_s))
              pei95=[unc_m-1.96*unc_s, unc_m+1.96*unc_s]
              
              print(auto, (unc_m), (unc_s), pei95 )
              sig = '+' if unc_m > 0 else ''


              X=[]
              l={}
          
              l['run']=run
              l['elapsed_time']=elapsed_time
              l['seed']=seed
              l['estimator'] = auto
              l['y_pred']=y_pred.tolist()
              l['y_test']=y_test.tolist()
              l['dataset']=dataset_name
              l['target']=target
              l['feature_names']=feature_names.tolist()
              l['feature_importances']=list(feature_importances.values())
              l['mad'] = mad
              l['uncertainty']=uncertainty
              l['pei95']= pei95
              l['unc_m']=unc_m

          
              X.append(l)
                       
              pk=(path+#'_'+
                basename+'_'+
                '_run_'+str("{:02d}".format(run))+'_'+
                ("%15s"%ds_name         ).rjust(15).replace(' ','_')+#'_'+
                ("%11s"%est_name         ).rjust( 12).replace(' ','_')+#'_'+
                #("%10s"%alg_name        ).rjust(10).replace(' ','_')+#'_'+
                ("%15s"%tg_name         ).rjust(16).replace(' ','_')+#'_'+
                #("%15s"%os.uname()[1]   ).rjust(25).replace(' ','_')+#'_'+
                #time.strftime("%Y_%m_%d_") + time.strftime("_%Hh_%Mm_%S")+
                '.json') 
              pk=pk.replace(' ','_').replace("'","").lower()
              pk=pk.replace('(','_').replace(")","_").lower()
              pk=pk.replace('[','_').replace("]","_").lower()
              pk=pk.replace('-','_').replace("_","_").lower()
              pk=pk.replace('{','').replace("}","").lower()
              pk=pk.replace('$','').replace("}","").lower()
            
              with open(pk, 'w') as fp:
                 json.dump(X, fp, default=converter_numpy)
                                    
#%%----------------------------------------------------------------------------
