# 📊 Alerta de Cancelamento

> Modelo de Machine Learning para predição de cancelamento em empresa de telecomunicações — projeto completo de Data Science.

## 🎯 Objetivo

Identificar clientes com alta probabilidade de cancelar o serviço (**churn**), permitindo ações preventivas de retenção antes que a rescisão aconteça.

**Impacto de negócio:** Reduzir o churn em 5% pode aumentar o lucro em até 25–95% (Harvard Business Review). Identificar o cliente certo para reter é mais barato do que adquirir um novo.

---

## 📁 Estrutura do Projeto

```
churn-predictor/
├── data/                          # Dataset gerado automaticamente
│   └── telco_churn.csv
├── notebooks/
│   └── analise_cancelamentos.ipynb       # Análise completa (EDA + Modelos)
├── src/
│   ├── __init__.py
│   ├── data_generator.py          # Geração de dataset sintético realista
│   ├── preprocessing.py           # Pipeline de pré-processamento
│   └── models.py                  # Definição e avaliação dos modelos
├── models/                        # Modelos treinados (gerados pelo notebook)
├── reports/
│   └── figures/                   # Gráficos gerados
├── app.py                         # Dashboard interativo (Streamlit)
├── requirements.txt
└── README.md
```

---

## 🛠️ Tecnologias

| Categoria | Bibliotecas |
|-----------|-------------|
| Dados | `pandas`, `numpy` |
| Machine Learning | `scikit-learn`, `xgboost` |
| Visualização | `matplotlib`, `seaborn` |
| Dashboard | `streamlit` |
| Ambiente | `jupyter`, `ipykernel` |

---


## 📈 Resultados Obtidos

| Modelo | AUC-ROC | F1-Score | Precision | Recall |
|--------|---------|----------|-----------|--------|
| Logistic Regression | ~0.845 | ~0.62 | ~0.68 | ~0.57 |
| Random Forest | ~0.880 | ~0.65 | ~0.71 | ~0.60 |
| **XGBoost** | **~0.895** | **~0.68** | **~0.72** | **~0.64** |

> Resultados podem variar levemente entre execuções. XGBoost geralmente alcança o melhor desempenho.

---

## 🔍 Principais Insights

### O que mais prediz churn?

1. **Tipo de Contrato** — clientes *Month-to-month* têm ~3× mais risco
2. **Tempo de Permanência** — quanto maior, menor o risco (relação forte e negativa)
3. **Valor Mensal** — charges acima de R$80/mês elevam o risco
4. **Serviços de Segurança** — Online Security e Tech Support reduzem significativamente o churn
5. **Forma de Pagamento** — clientes com boleto eletrônico (Electronic check) têm maior taxa de churn

### Perfil de alto risco

```
Contrato mensal + Fiber optic + sem Online Security + tenure < 6 meses
→ Probabilidade de churn estimada: ~65–80%
```

---

## 🏗️ Pipeline Técnico

```
Raw Data → Feature Engineering → Label Encoding → Train/Test Split (80/20)
    ↓
Logistic Regression (baseline) ─┐
Random Forest                   ├─→ Comparação por AUC-ROC, F1, Precision, Recall
XGBoost / Gradient Boosting    ─┘
    ↓
Melhor modelo → Análise de Feature Importance → Confusion Matrix → Salvar .pkl
```

### Feature Engineering (criadas):

- `has_internet` — flag booleana de acesso à internet
- `n_services` — número de serviços adicionais contratados
- `avg_monthly_per_service` — ticket médio por serviço
- `is_new_customer` — flag para clientes com ≤ 6 meses

---

## 💼 Recomendações de Negócio

| Segmento | Ação | Prioridade |
|----------|------|-----------|
| Contrato mensal + tenure < 3m | Oferecer 20% de desconto para plano anual | 🔴 Alta |
| Fiber optic sem security | Trial gratuito de Online Security por 60 dias | 🟡 Média |
| Charges > R$90 + sem parceiro | Revisão de plano + oferta de downgrade inteligente | 🟡 Média |
| Clientes fiéis (>36m) | Programa de fidelidade / ambassador | 🟢 Baixa |

---

## Visualizações Geradas

O notebook gera automaticamente os seguintes gráficos em `reports/figures/`:

- `churn_distribution.png` — distribuição de churn por contrato
- `numeric_distributions.png` — histogramas por variável numérica
- `correlation_heatmap.png` — matriz de correlação
- `model_comparison.png` — curvas ROC e métricas comparativas
- `confusion_matrix.png` — matriz de confusão do melhor modelo
- `feature_importance.png` — top 15 features mais importantes

---






