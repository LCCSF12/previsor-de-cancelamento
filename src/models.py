"""
models.py
Definição, treinamento e avaliação dos modelos de ML.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    f1_score, precision_score, recall_score
)


def get_models(xgb_available: bool = False) -> dict:
    """Retorna dicionário com os modelos a serem comparados."""
    models = {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                C=1.0, max_iter=1000, class_weight='balanced', random_state=42
            ))
        ]),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            class_weight='balanced', random_state=42, n_jobs=-1
        ),
    }

    if xgb_available:
        import xgboost as xgb
        models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=3, random_state=42,
            eval_metric='logloss', verbosity=0
        )
    else:
        models['Gradient Boosting'] = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        )

    return models


def evaluate_model(model, X_test, y_test, name: str) -> dict:
    """Avalia um modelo e retorna métricas."""
    y_pred = model.predict(X_test)

    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min())

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return {
        'roc_auc': roc_auc_score(y_test, y_prob),
        'f1': f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'fpr': fpr,
        'tpr': tpr,
        'y_prob': y_prob,
        'y_pred': y_pred,
    }


def plot_feature_importance(model, model_name: str, feature_names: list):
    """Plota as features mais importantes do modelo."""
    PALETTE = ['#2563EB', '#DC2626', '#16A34A', '#D97706']

    # Extrai importâncias
    clf = model.named_steps['clf'] if hasattr(model, 'named_steps') else model

    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        importances = np.abs(clf.coef_[0])
    else:
        print('Modelo não suporta feature importance diretamente.')
        return

    idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color=PALETTE[0], alpha=0.85
    )
    ax.set_title(f'Top 15 Features — {model_name}', fontweight='bold')
    ax.set_xlabel('Importância')
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    plt.tight_layout()
    plt.savefig('reports/figures/feature_importance.png', bbox_inches='tight')
    plt.show()
