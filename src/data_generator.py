"""
data_generator.py
Gera um dataset sintético realista de Telco Customer Churn.
Baseado na estrutura do dataset IBM Telco (kaggle.com/blastchar/telco-customer-churn).
"""
import numpy as np
import pandas as pd


def generate_telco_dataset(n_samples: int = 7043, random_state: int = 42) -> pd.DataFrame:
    """
    Gera dataset sintético de churn com padrões realistas.

    Args:
        n_samples: Número de clientes a gerar.
        random_state: Semente aleatória para reprodutibilidade.

    Returns:
        DataFrame com features e coluna 'Churn' (0/1).
    """
    rng = np.random.default_rng(random_state)

    # Dados demográficos
    gender = rng.choice(['Male', 'Female'], n_samples)
    senior_citizen = rng.choice([0, 1], n_samples, p=[0.84, 0.16])
    partner = rng.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52])
    dependents = rng.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70])

    # Dados de serviço
    tenure = rng.integers(0, 73, n_samples)

    phone_service = rng.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == 'No', 'No phone service',
        rng.choice(['Yes', 'No'], n_samples, p=[0.42, 0.58])
    )

    internet_service = rng.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.44, 0.22])

    def internet_addon(name, p_yes=0.4):
        return np.where(
            internet_service == 'No', 'No internet service',
            rng.choice(['Yes', 'No'], n_samples, p=[p_yes, 1 - p_yes])
        )

    online_security   = internet_addon('online_security', 0.28)
    online_backup     = internet_addon('online_backup', 0.34)
    device_protection = internet_addon('device_protection', 0.34)
    tech_support      = internet_addon('tech_support', 0.29)
    streaming_tv      = internet_addon('streaming_tv', 0.38)
    streaming_movies  = internet_addon('streaming_movies', 0.39)

    contract = rng.choice(
        ['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.21, 0.24]
    )
    paperless_billing = rng.choice(['Yes', 'No'], n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        n_samples, p=[0.34, 0.23, 0.22, 0.21]
    )

    # Gera charges com base em serviços contratados
    base_charge = 20.0
    monthly_charges = (
        base_charge
        + (phone_service == 'Yes') * rng.uniform(8, 12, n_samples)
        + (multiple_lines == 'Yes') * rng.uniform(10, 15, n_samples)
        + (internet_service == 'DSL') * rng.uniform(20, 30, n_samples)
        + (internet_service == 'Fiber optic') * rng.uniform(35, 50, n_samples)
        + (online_security == 'Yes') * rng.uniform(5, 8, n_samples)
        + (online_backup == 'Yes') * rng.uniform(5, 8, n_samples)
        + (device_protection == 'Yes') * rng.uniform(5, 8, n_samples)
        + (tech_support == 'Yes') * rng.uniform(5, 8, n_samples)
        + (streaming_tv == 'Yes') * rng.uniform(6, 10, n_samples)
        + (streaming_movies == 'Yes') * rng.uniform(6, 10, n_samples)
        + rng.normal(0, 2, n_samples)
    ).clip(18, 120)

    total_charges = monthly_charges * tenure + rng.normal(0, 10, n_samples)
    total_charges = np.where(tenure == 0, monthly_charges, total_charges).clip(0)

    # ── Churn com padrões realistas ────────────────────────────────────────
    # Probabilidade base
    churn_prob = np.full(n_samples, 0.12)

    # Contrato mensal aumenta muito o risco
    churn_prob += (contract == 'Month-to-month') * 0.22
    churn_prob += (contract == 'One year') * 0.05

    # Tempo de permanência reduz risco (clientes fiéis)
    churn_prob -= np.clip(tenure / 72, 0, 0.18)

    # Fiber optic tem maior churn (competição)
    churn_prob += (internet_service == 'Fiber optic') * 0.08

    # Serviços de segurança reduzem churn
    churn_prob -= (online_security == 'Yes') * 0.06
    churn_prob -= (tech_support == 'Yes') * 0.05

    # Cobrança eletrônica aumenta levemente
    churn_prob += (payment_method == 'Electronic check') * 0.06

    # Charges altos aumentam risco
    churn_prob += np.clip((monthly_charges - 65) / 100, 0, 0.10)

    # Idosos têm maior churn
    churn_prob += senior_citizen * 0.05

    # Sem parceiro/dependentes = maior risco
    churn_prob += (partner == 'No') * 0.03
    churn_prob += (dependents == 'No') * 0.02

    churn_prob = np.clip(churn_prob, 0.02, 0.92)
    churn = (rng.random(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame({
        'customerID': [f'TC-{i:05d}' for i in range(n_samples)],
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges.round(2),
        'TotalCharges': total_charges.round(2),
        'Churn': churn,
    })

    # Salva CSV para uso externo
    import os
    os.makedirs('../data', exist_ok=True)
    df.to_csv('../data/telco_churn.csv', index=False)
    print(f"Dataset salvo em data/telco_churn.csv | Shape: {df.shape} | Churn rate: {churn.mean():.1%}")

    return df
