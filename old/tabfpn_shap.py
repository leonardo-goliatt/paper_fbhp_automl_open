import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

import shap
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

# -------------------------------------------
# 1) Data Loading & TabPFN Training
# -------------------------------------------
df = fetch_openml(data_id=531, as_frame=True, parser='auto') 
X = df.data
y = df.target.astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

print("Training TabPFN...")
regressor = TabPFNRegressor.create_default_for_version(ModelVersion.V2)
regressor.fit(X_train, y_train)

predictions = regressor.predict(X_test)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"TabPFN -> MSE: {mse:.4f}, R²: {r2:.4f}")

# -------------------------------------------
# 2b) SHAP with KernelExplainer on TabPFN
# -------------------------------------------
import shap

# For speed, take a small background sample from the training set
X_background = X_train.sample(n=50, random_state=42)

# Define prediction function (must take ndarray and return 1D array)
f_tabpfn = lambda data: regressor.predict(pd.DataFrame(data, columns=X_train.columns))

print("Building KernelExplainer (this can be slow)...")
explainer_kernel = shap.KernelExplainer(
    f_tabpfn,
    X_background,          # background / reference data
)

# Also subsample test points to explain (Kernel SHAP is expensive)
X_explain = X_test.sample(n=100, random_state=42)

print("Computing Kernel SHAP values...")
shap_values_kernel = explainer_kernel.shap_values(
    X_explain,
    nsamples="auto",       # or an int, e.g. 512
)

# -------------------------------------------
# 3b) Plots for Kernel SHAP
# -------------------------------------------
feature_names = X_explain.columns

plt.figure(figsize=(8, 6))
shap.summary_plot(
    shap_values_kernel,
    X_explain,
    feature_names=feature_names,
    show=False
)
plt.tight_layout()
plt.savefig("shap_kernel_summary_tabpfn.png", dpi=300)
plt.close()

# Example dependence plot for one feature
feat = "RM" if "RM" in feature_names else feature_names[0]
plt.figure(figsize=(6, 5))
shap.dependence_plot(
    feat,
    shap_values_kernel,
    X_explain,
    show=False
)
plt.tight_layout()
plt.savefig(f"shap_kernel_dependence_{feat}.png", dpi=300)
plt.close()

print("Kernel SHAP analysis for TabPFN finished.")
