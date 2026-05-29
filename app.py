"""
app.py — Dashboard interativo de predição de Churn
Execute com:  streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="Churn Predictor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Estilos ─────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8faff;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    border: 1px solid #e2e8f0;
    text-align: center;
}
.churn-high { color: #DC2626; font-size: 2rem; font-weight: 700; }
.churn-low  { color: #16A34A; font-size: 2rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("")
    st.markdown("**Telco Customer Churn**")
    st.markdown("---")
    st.markdown("### Dados do Cliente")

    tenure = st.slider("Tempo de permanência (meses)", 0, 72, 12)
    monthly_charges = st.slider("Valor mensal (R$)", 18.0, 120.0, 65.0, step=0.5)
    contract = st.selectbox("Tipo de contrato", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
    online_security = st.selectbox("Segurança online", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Suporte técnico", ["Yes", "No", "No internet service"])
    senior = st.checkbox("Cliente sênior?")
    partner = st.checkbox("Tem cônjuge/parceiro?")

# ── Calcula score heurístico (sem modelo salvo ainda) ─────────────
def compute_churn_score(tenure, monthly, contract, internet, sec, support, senior, partner):
    score = 0.12
    if contract == "Month-to-month":
        score += 0.22
    elif contract == "One year":
        score += 0.05
    score -= min(tenure / 72, 0.18)
    if internet == "Fiber optic":
        score += 0.08
    if sec == "Yes":
        score -= 0.06
    if support == "Yes":
        score -= 0.05
    score += max((monthly - 65) / 100, 0) * 0.8
    if senior:
        score += 0.05
    if not partner:
        score += 0.03
    return float(np.clip(score, 0.02, 0.97))

score = compute_churn_score(
    tenure, monthly_charges, contract, internet_service,
    online_security, tech_support, senior, partner
)

# ── Layout principal ─────────────────────────────────────────────────
st.title("Análise de Cancelamentos Predição de Churn — Telco")
st.markdown("Análise de risco de cancelamento para clientes de telecomunicações.")

col1, col2, col3 = st.columns(3)

with col1:
    pct = f"{score*100:.1f}%"
    css_class = "churn-high" if score > 0.5 else "churn-low"
    label = "⚠️ Alto Risco" if score > 0.5 else "✅ Baixo Risco"
    st.markdown(f"""
    <div class="metric-card">
        <p style="margin:0;color:#64748b;font-size:0.85rem">Probabilidade de Churn</p>
        <p class="{css_class}">{pct}</p>
        <p style="margin:0;font-size:0.9rem;font-weight:600">{label}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    monthly_fmt = f"R$ {monthly_charges:.0f}"
    st.markdown(f"""
    <div class="metric-card">
        <p style="margin:0;color:#64748b;font-size:0.85rem">Receita Mensal</p>
        <p style="font-size:2rem;font-weight:700;color:#1e40af;margin:8px 0">{monthly_fmt}</p>
        <p style="margin:0;font-size:0.9rem;color:#64748b">por mês</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    tenure_label = f"{tenure} meses"
    segment = "Novo" if tenure <= 6 else ("Fiel" if tenure >= 36 else "Regular")
    st.markdown(f"""
    <div class="metric-card">
        <p style="margin:0;color:#64748b;font-size:0.85rem">Permanência</p>
        <p style="font-size:2rem;font-weight:700;color:#1e40af;margin:8px 0">{tenure_label}</p>
        <p style="margin:0;font-size:0.9rem;font-weight:600">{segment}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Gauge chart
col_g, col_rec = st.columns([1, 1])

with col_g:
    st.subheader("Medidor de Risco")
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw={'projection': 'polar'})
    fig.patch.set_facecolor('none')
    ax.set_facecolor('none')

    theta = np.linspace(np.pi, 0, 200)
    ax.plot(theta, [1]*200, color='#e2e8f0', lw=12, solid_capstyle='round')

    colors = ['#16A34A', '#EAB308', '#DC2626']
    splits = [int(67*0.4), int(67*0.7), 67]
    c_idx = 0
    for i, t in enumerate(theta):
        color = colors[0] if i < 80 else (colors[1] if i < 140 else colors[2])
        ax.plot(t, 1, 'o', color=color, ms=3, alpha=0.5)

    needle = np.pi * (1 - score)
    ax.annotate('', xy=(needle, 0.9), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='#1e293b', lw=2.5))

    ax.set_ylim(0, 1.3)
    ax.set_rticks([])
    ax.set_thetagrids([])
    ax.spines['polar'].set_visible(False)
    ax.text(0, -0.05, f"{score*100:.0f}%", ha='center', va='center',
            fontsize=18, fontweight='bold',
            color='#DC2626' if score > 0.5 else '#16A34A',
            transform=ax.transAxes)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

with col_rec:
    st.subheader("💡 Recomendações")
    recs = []
    if contract == "Month-to-month":
        recs.append("📋 Oferecer desconto para migrar para contrato anual")
    if tenure < 6:
        recs.append("🎁 Aplicar programa de onboarding e acompanhamento nos primeiros 90 dias")
    if monthly_charges > 80:
        recs.append("💰 Revisar plano — cliente pode estar pagando por serviços não utilizados")
    if online_security != "Yes":
        recs.append("🔒 Oferecer teste gratuito de 30 dias do Online Security")
    if score < 0.3:
        recs.append("✅ Cliente em zona segura — manter experiência de qualidade")

    for r in recs[:4]:
        st.markdown(f"- {r}")

st.markdown("---")
st.markdown("* Analise de cancelamentos com Machine Learning*")
