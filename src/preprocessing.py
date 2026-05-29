"""
preprocessing.py
Pipeline de pré-processamento para o dataset de Churn.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


BINARY_COLS = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling'
]

ORDINAL_MULTI = [
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaymentMethod'
]


def preprocess_data(df: pd.DataFrame):
    """
    Transforma o DataFrame raw em arrays X, y para treinamento.

    Returns:
        X (np.ndarray), y (np.ndarray), feature_names (list)
    """
    data = df.drop(columns=['customerID']).copy()

    # Variável alvo
    y = data.pop('Churn').values

    # Codifica binárias (Yes/No → 1/0)
    for col in BINARY_COLS:
        data[col] = (data[col].str.strip().isin(['Yes', 'Male', 'Female'])).astype(int)
        # gender: Male=1, Female=0 já funciona pelo .isin com Male
    data['gender'] = (data['gender'].map({'Male': 1, 'Female': 0})
                      if 'Male' in df['gender'].values else data['gender'])
    data['gender'] = df['gender'].map({'Male': 1, 'Female': 0}).values
    data['Partner'] = df['Partner'].map({'Yes': 1, 'No': 0}).values
    data['Dependents'] = df['Dependents'].map({'Yes': 1, 'No': 0}).values
    data['PhoneService'] = df['PhoneService'].map({'Yes': 1, 'No': 0}).values
    data['PaperlessBilling'] = df['PaperlessBilling'].map({'Yes': 1, 'No': 0}).values

    # Ordinal para categorias com 3 valores
    for col in ORDINAL_MULTI:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))

    # Feature engineering
    data['has_internet'] = (df['InternetService'] != 'No').astype(int)
    data['n_services'] = (
        (df['OnlineSecurity'] == 'Yes').astype(int) +
        (df['OnlineBackup'] == 'Yes').astype(int) +
        (df['DeviceProtection'] == 'Yes').astype(int) +
        (df['TechSupport'] == 'Yes').astype(int) +
        (df['StreamingTV'] == 'Yes').astype(int) +
        (df['StreamingMovies'] == 'Yes').astype(int)
    ).values
    data['n_services'] = data['n_services']
    data['avg_monthly_per_service'] = (
        df['MonthlyCharges'] / (data['n_services'] + 1)
    ).values
    data['is_new_customer'] = (df['tenure'] <= 6).astype(int)

    X = data.values.astype(np.float64)
    feature_names = list(data.columns)

    return X, y, feature_names
