import os
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Caminho da pasta contendo os arquivos JSON
folder_path = 'json_automl_rca'

# Carregar arquivos e separar por tipo de alvo
def load_grouped_json_files(folder_path):
    fs_files = []
    cs_files = []

    for filename in os.listdir(folder_path):
        if filename.endswith('.json'):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, 'r') as f:
                data = json.load(f)
                if filename.endswith('_fs.json'):
                    fs_files.append(data)
                elif filename.endswith('_cs.json'):
                    cs_files.append(data)
    return fs_files, cs_files

# Extrair importâncias das features por grupo de arquivos
def extract_feature_importances(json_files):
    feature_importances = {}

    for file in json_files:
        if isinstance(file, list):
            for sub_file in file:
                model = sub_file.get('estimator')
                importances = sub_file.get('feature_importances', [])
                feature_names = sub_file.get('feature_names', [])

                if not model or len(importances) != len(feature_names):
                    continue

                for i, feature in enumerate(feature_names):
                    # Ignorar features chamadas "fs" ou "cs"
                    if feature in ['fs', 'cs']:
                        continue
                    if feature not in feature_importances:
                        feature_importances[feature] = {}
                    feature_importances[feature][model] = importances[i]
        elif isinstance(file, dict):
            model = file.get('estimator')
            importances = file.get('feature_importances', [])
            feature_names = file.get('feature_names', [])

            if not model or len(importances) != len(feature_names):
                continue

            for i, feature in enumerate(feature_names):
                # Ignorar features chamadas "fs" ou "cs"
                if feature in ['fs', 'cs']:
                    continue
                if feature not in feature_importances:
                    feature_importances[feature] = {}
                feature_importances[feature][model] = importances[i]

    # Converter para DataFrame por feature
    dfs = {}
    for feature, values in feature_importances.items():
        dfs[feature] = pd.Series(values).sort_index()
    return dfs

# Carrega os arquivos
fs_json, cs_json = load_grouped_json_files(folder_path)

# Extração dos dados
fs_data = extract_feature_importances(fs_json)
cs_data = extract_feature_importances(cs_json)

# Remover as features 'fs' e 'cs' das variáveis fs_data e cs_data
fs_data = {key: value for key, value in fs_data.items() if key not in ['fs', 'cs']}
cs_data = {key: value for key, value in cs_data.items() if key not in ['fs', 'cs']}

# Função para gerar gráfico para um dado conjunto de dados (fs ou cs)
def plot_feature_importances(data, title):
    features = list(data.keys())
    models = sorted({model for feature_values in data.values() for model in feature_values.index})
    n_models = len(models)
    bar_height = 0.8 / n_models  # altura de cada barra (dividida entre os modelos)

    y = np.arange(len(features))  # posições das features no eixo y

    plt.figure(figsize=(8, 6))

    for i, model in enumerate(models):
        importances = [data[feature].get(model, 0) for feature in features]
        plt.barh(y + i * bar_height, importances, height=bar_height, label=model)#, alpha=0.7)

    plt.yticks(y + bar_height * (n_models - 1) / 2, features)
    plt.xlabel('Feature Importance', fontsize=14)
    plt.ylabel('Features', fontsize=14)
    plt.title(f'Feature Importance for {title}', fontsize=14)
    plt.legend(title='Models', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'./img/Feature_Importance_{title}.png',dpi=300)
    plt.show()


# Gerar gráficos separados para FS e CS
plot_feature_importances(fs_data, 'FS')
plot_feature_importances(cs_data, 'CS')
