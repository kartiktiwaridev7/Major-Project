"""
Heart Disease Risk Predictor – Streamlit App
=============================================
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0a0e1a;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0e1a 100%);
    border-right: 1px solid #1e2a4a;
}

/* Main title */
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ff4757 0%, #ff6b81 50%, #ff4757 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin-bottom: 0.2rem;
}
.hero-sub {
    text-align: center;
    color: #8892a4;
    font-size: 1rem;
    margin-bottom: 2rem;
}

/* Cards */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1a2234 100%);
    border: 1px solid #1e2a4a;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    margin-bottom: 1rem;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: #ff4757;
}
.metric-lbl {
    color: #8892a4;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* Result box */
.result-high {
    background: linear-gradient(135deg, rgba(255,71,87,0.15) 0%, rgba(255,107,129,0.08) 100%);
    border: 1px solid rgba(255,71,87,0.4);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.result-low {
    background: linear-gradient(135deg, rgba(46,213,115,0.15) 0%, rgba(46,213,115,0.08) 100%);
    border: 1px solid rgba(46,213,115,0.4);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.result-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
}
.result-pct {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 4rem;
    font-weight: 700;
}

/* Section headers */
.section-header {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
    border-left: 3px solid #ff4757;
    padding-left: 0.8rem;
    margin: 1.2rem 0 0.8rem 0;
}

/* Input labels */
label { color: #cbd5e1 !important; font-size: 0.88rem !important; }

/* Divider */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #1e2a4a, transparent);
    margin: 1.5rem 0;
}

/* Tip card */
.tip-card {
    background: #111827;
    border: 1px solid #1e2a4a;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
}
.tip-icon { font-size: 1.2rem; margin-right: 0.5rem; }
.tip-text { color: #94a3b8; font-size: 0.85rem; }

/* Predict button */
.stButton > button {
    background: linear-gradient(135deg, #ff4757, #c0392b) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.8rem 2rem !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    transition: all 0.2s !important;
    letter-spacing: 0.03em !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #ff6b81, #e74c3c) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(255,71,87,0.35) !important;
}

/* Risk bar */
.risk-bar-container {
    background: #111827;
    border-radius: 12px;
    padding: 1.2rem;
    margin: 1rem 0;
    border: 1px solid #1e2a4a;
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load('heart_model.pkl')

artifact = load_model()
model    = artifact['model']
scaler   = artifact['scaler']
features = artifact['features']

# ── Load Data ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv('heart.csv')

df = load_data()

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR – Input Form
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem 0;'>
        <div style='font-size:2.5rem;'>❤️</div>
        <div style='font-family:Space Grotesk; font-size:1.2rem; font-weight:700; color:#e2e8f0;'>
            Enter Your Health Data
        </div>
        <div style='color:#8892a4; font-size:0.8rem; margin-top:0.3rem;'>
            All fields are required for accurate prediction
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">👤 Demographics</div>', unsafe_allow_html=True)
    age = st.slider("Age (years)", 20, 80, 52)
    sex = st.radio("Sex", ["Female (0)", "Male (1)"], horizontal=True)
    sex_val = 0 if "Female" in sex else 1

    st.markdown('<div class="section-header">🫀 Cardiac Symptoms</div>', unsafe_allow_html=True)
    cp_options = {
        "Typical Angina (0)": 0,
        "Atypical Angina (1)": 1,
        "Non-anginal Pain (2)": 2,
        "Asymptomatic (3)": 3
    }
    cp = st.selectbox("Chest Pain Type", list(cp_options.keys()))
    cp_val = cp_options[cp]

    thalach = st.slider("Max Heart Rate Achieved (bpm)", 60, 210, 150)
    exang   = st.radio("Exercise-Induced Angina", ["No (0)", "Yes (1)"], horizontal=True)
    exang_val = 0 if "No" in exang else 1
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
    slope_options = {"Upsloping (0)": 0, "Flat (1)": 1, "Downsloping (2)": 2}
    slope = st.selectbox("Slope of Peak Exercise ST Segment", list(slope_options.keys()))
    slope_val = slope_options[slope]

    st.markdown('<div class="section-header">🩺 Vitals & Labs</div>', unsafe_allow_html=True)
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 130)
    chol     = st.slider("Serum Cholesterol (mg/dL)", 100, 600, 240)
    fbs      = st.radio("Fasting Blood Sugar > 120 mg/dL", ["No (0)", "Yes (1)"], horizontal=True)
    fbs_val  = 0 if "No" in fbs else 1

    st.markdown('<div class="section-header">🔬 Diagnostic Tests</div>', unsafe_allow_html=True)
    restecg_options = {
        "Normal (0)": 0,
        "ST-T Wave Abnormality (1)": 1,
        "Left Ventricular Hypertrophy (2)": 2
    }
    restecg = st.selectbox("Resting ECG Results", list(restecg_options.keys()))
    restecg_val = restecg_options[restecg]
    ca       = st.slider("Major Vessels Colored by Fluoroscopy (0–3)", 0, 3, 0)
    thal_options = {"Normal (1)": 1, "Fixed Defect (2)": 2, "Reversible Defect (3)": 3}
    thal = st.selectbox("Thalassemia Type", list(thal_options.keys()))
    thal_val = thal_options[thal]

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔍 Predict Heart Disease Risk", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# MAIN PANEL
# ═══════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-title">❤️ Heart Disease Risk Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">AI-powered cardiovascular risk assessment using machine learning</div>', unsafe_allow_html=True)

# ── Dataset Overview Metrics ───────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">303</div>
        <div class="metric-lbl">Patients in Dataset</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">13</div>
        <div class="metric-lbl">Clinical Features</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val" style="color:#3498db;">67%</div>
        <div class="metric-lbl">Model Accuracy</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val" style="color:#2ecc71;">0.71</div>
        <div class="metric-lbl">ROC-AUC Score</div>
    </div>""", unsafe_allow_html=True)

# ── Prediction Result ──────────────────────────────────────────────────────
if predict_btn:
    input_data = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val, restecg_val,
                             thalach, exang_val, oldpeak, slope_val, ca, thal_val]])
    input_df   = pd.DataFrame(input_data, columns=features)
    input_s    = scaler.transform(input_df)
    proba      = model.predict_proba(input_s)[0][1]
    pred       = int(proba >= 0.5)
    pct        = round(proba * 100, 1)

    # Risk level
    if pct < 30:
        risk_label, risk_color, risk_emoji = "LOW RISK", "#2ecc71", "💚"
    elif pct < 60:
        risk_label, risk_color, risk_emoji = "MODERATE RISK", "#f39c12", "🟡"
    else:
        risk_label, risk_color, risk_emoji = "HIGH RISK", "#ff4757", "🔴"

    box_class = "result-high" if pred == 1 else "result-low"
    st.markdown(f"""
    <div class="{box_class}">
        <div class="result-title" style="color:{risk_color};">{risk_emoji} {risk_label}</div>
        <div class="result-pct" style="color:{risk_color};">{pct}%</div>
        <div style="color:#8892a4; font-size:0.95rem; margin-top:0.5rem;">
            Estimated probability of heart disease
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Gauge Chart ────────────────────────────────────────────────────────
    col_g, col_i = st.columns([1, 1])
    with col_g:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Risk Score", 'font': {'color': '#e2e8f0', 'size': 16}},
            number={'suffix': '%', 'font': {'color': risk_color, 'size': 40}},
            delta={'reference': 50, 'increasing': {'color': '#ff4757'}, 'decreasing': {'color': '#2ecc71'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#8892a4', 'tickfont': {'color': '#8892a4'}},
                'bar': {'color': risk_color, 'thickness': 0.3},
                'bgcolor': '#111827',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 30],  'color': 'rgba(46,213,115,0.15)'},
                    {'range': [30, 60], 'color': 'rgba(243,156,18,0.15)'},
                    {'range': [60, 100],'color': 'rgba(255,71,87,0.15)'},
                ],
                'threshold': {'line': {'color': 'white', 'width': 3}, 'thickness': 0.8, 'value': 50}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#e2e8f0'},
            height=280, margin=dict(t=30, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_i:
        # Risk factor breakdown for this patient
        patient_risks = {
            'Age > 55': int(age > 55),
            'Male Sex': sex_val,
            'Asymptomatic CP': int(cp_val == 0),
            'High BP (>140)': int(trestbps > 140),
            'High Chol (>240)': int(chol > 240),
            'Low Max HR (<140)': int(thalach < 140),
            'Exercise Angina': exang_val,
            'ST Depression >1.5': int(oldpeak > 1.5),
            'Calcium Deposits': int(ca > 0),
            'Reversible Defect': int(thal_val == 3),
        }
        pr_df = pd.DataFrame({'Factor': list(patient_risks.keys()),
                               'Present': list(patient_risks.values())})
        present = pr_df[pr_df['Present'] == 1]['Factor'].tolist()
        absent  = pr_df[pr_df['Present'] == 0]['Factor'].tolist()

        st.markdown('<div class="section-header">⚠️ Your Risk Factors</div>', unsafe_allow_html=True)
        if present:
            for f in present:
                st.markdown(f"🔴 **{f}**", unsafe_allow_html=False)
        else:
            st.markdown("✅ No major risk factors detected!", unsafe_allow_html=False)
        if absent:
            with st.expander(f"✅ {len(absent)} protective factors present"):
                for f in absent:
                    st.markdown(f"💚 {f}")

    # ── Feature Contribution Bar ───────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Feature Contribution to Risk</div>', unsafe_allow_html=True)
    
    # Approximate contribution using model's partial effects
    base_proba = model.predict_proba(scaler.transform(
        pd.DataFrame([df.drop('target', axis=1).median()], columns=features)
    ))[0][1]
    
    contributions = {}
    for col_name in features:
        alt = input_df.copy()
        alt[col_name] = df[col_name].median()
        alt_proba = model.predict_proba(scaler.transform(alt))[0][1]
        contributions[col_name] = proba - alt_proba

    feat_labels = {
        'age':'Age','sex':'Sex','cp':'Chest Pain','trestbps':'Resting BP',
        'chol':'Cholesterol','fbs':'Fasting BS','restecg':'Rest ECG',
        'thalach':'Max Heart Rate','exang':'Exercise Angina','oldpeak':'ST Depression',
        'slope':'ST Slope','ca':'Vessels','thal':'Thalassemia'
    }
    contrib_df = pd.Series(contributions).rename(feat_labels).sort_values()
    colors_c = ['#ff4757' if v > 0 else '#2ecc71' for v in contrib_df.values]
    
    fig_contrib = go.Figure(go.Bar(
        x=contrib_df.values,
        y=contrib_df.index,
        orientation='h',
        marker_color=colors_c,
        marker_line_width=0,
        opacity=0.85
    ))
    fig_contrib.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)", line_width=1)
    fig_contrib.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827',
        font={'color': '#e2e8f0', 'size': 12},
        xaxis_title="Impact on Risk (+/–)",
        height=380, margin=dict(t=10, b=40, l=10, r=10),
        xaxis=dict(gridcolor='#1e2a4a', zerolinecolor='#1e2a4a'),
        yaxis=dict(gridcolor='rgba(0,0,0,0)')
    )
    st.plotly_chart(fig_contrib, use_container_width=True)

    # ── Recommendations ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">💊 Recommendations</div>', unsafe_allow_html=True)
    
    tips = []
    if trestbps > 140:
        tips.append(("🩺", "Your resting blood pressure is elevated. Consult a doctor about hypertension management."))
    if chol > 240:
        tips.append(("🥗", "High cholesterol detected. Consider dietary changes and possibly medication."))
    if thalach < 140:
        tips.append(("🏃", "Low maximum heart rate. Regular aerobic exercise can improve cardiovascular fitness."))
    if cp_val == 0:
        tips.append(("⚠️", "Asymptomatic chest pain is a strong risk factor. Seek cardiac evaluation."))
    if exang_val == 1:
        tips.append(("🏥", "Exercise-induced angina is present. This requires medical attention."))
    if oldpeak > 1.5:
        tips.append(("📈", "Significant ST depression noted. This may indicate ischemia — consult a cardiologist."))
    if not tips:
        tips = [
            ("✅", "Maintain a heart-healthy diet rich in fruits, vegetables, and whole grains."),
            ("🏃", "Continue regular physical activity — at least 150 min/week of moderate exercise."),
            ("🚭", "Avoid smoking and limit alcohol consumption."),
            ("😴", "Ensure 7–9 hours of quality sleep per night."),
        ]
    
    cols_tip = st.columns(2)
    for i, (icon, text) in enumerate(tips):
        with cols_tip[i % 2]:
            st.markdown(f"""
            <div class="tip-card">
                <span class="tip-icon">{icon}</span>
                <span class="tip-text">{text}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="background: rgba(255,71,87,0.08); border: 1px solid rgba(255,71,87,0.2); 
                border-radius:12px; padding:1rem; margin-top:1rem; text-align:center;
                color:#8892a4; font-size:0.8rem;">
        ⚠️ <strong>Medical Disclaimer:</strong> This tool is for educational purposes only. 
        It is NOT a substitute for professional medical advice, diagnosis, or treatment. 
        Always consult a qualified healthcare provider.
    </div>""", unsafe_allow_html=True)

else:
    # ── Default View: Dataset EDA ──────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Dataset Overview</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📊 Distributions", "🔗 Correlations", "📉 Risk Analysis"])
    
    with tab1:
        col_l, col_r = st.columns(2)
        with col_l:
            # Age distribution
            fig_age = px.histogram(df, x='age', color='target', nbins=25,
                                   color_discrete_map={0:'#3498db', 1:'#ff4757'},
                                   labels={'target':'Disease','age':'Age'},
                                   barmode='overlay', opacity=0.7,
                                   title='Age Distribution by Disease Status')
            fig_age.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827',
                                  font={'color':'#e2e8f0'}, height=300,
                                  legend=dict(bgcolor='rgba(0,0,0,0)'))
            fig_age.for_each_trace(lambda t: t.update(
                name='No Disease' if t.name == '0' else 'Disease'))
            st.plotly_chart(fig_age, use_container_width=True)

        with col_r:
            # Chest pain type
            cp_labels = {0:'Typical', 1:'Atypical', 2:'Non-anginal', 3:'Asymptomatic'}
            cp_df = df.copy()
            cp_df['cp_label'] = cp_df['cp'].map(cp_labels)
            cp_df['target_label'] = cp_df['target'].map({0:'No Disease', 1:'Disease'})
            fig_cp = px.histogram(cp_df, x='cp_label', color='target_label', barmode='group',
                                  color_discrete_map={'No Disease':'#3498db','Disease':'#ff4757'},
                                  title='Chest Pain Type vs Disease',
                                  labels={'cp_label':'Chest Pain Type','count':'Count','target_label':'Status'})
            fig_cp.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827',
                                 font={'color':'#e2e8f0'}, height=300,
                                 legend=dict(bgcolor='rgba(0,0,0,0)'))
            st.plotly_chart(fig_cp, use_container_width=True)

        # Max HR vs Age scatter
        fig_scatter = px.scatter(df, x='age', y='thalach', color=df['target'].map({0:'No Disease',1:'Disease'}),
                                 color_discrete_map={'No Disease':'#3498db','Disease':'#ff4757'},
                                 title='Age vs Maximum Heart Rate',
                                 labels={'age':'Age','thalach':'Max Heart Rate','color':'Status'},
                                 opacity=0.65, size_max=10)
        fig_scatter.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827',
                                  font={'color':'#e2e8f0'}, height=320,
                                  legend=dict(bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tab2:
        corr = df.corr().round(3)
        fig_hm = px.imshow(corr, color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                           text_auto='.2f', aspect='auto', title='Feature Correlation Matrix')
        fig_hm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827',
                             font={'color':'#e2e8f0'}, height=500)
        fig_hm.update_traces(textfont_size=9)
        st.plotly_chart(fig_hm, use_container_width=True)

    with tab3:
        # Risk factor prevalence
        risk_data = {
            'Risk Factor': ['Asymptomatic CP', 'Exercise Angina', 'High BP >140',
                            'High Chol >240', 'Low Max HR <140', 'Age > 55', 'Male Sex'],
            'Disease Rate': [
                df[df['cp']==0]['target'].mean(),
                df[df['exang']==1]['target'].mean(),
                df[df['trestbps']>140]['target'].mean(),
                df[df['chol']>240]['target'].mean(),
                df[df['thalach']<140]['target'].mean(),
                df[df['age']>55]['target'].mean(),
                df[df['sex']==1]['target'].mean(),
            ]
        }
        risk_chart_df = pd.DataFrame(risk_data).sort_values('Disease Rate')
        colors_risk = ['#ff4757' if v > 0.5 else '#3498db' for v in risk_chart_df['Disease Rate']]
        
        fig_risk = go.Figure(go.Bar(
            x=risk_chart_df['Disease Rate'],
            y=risk_chart_df['Risk Factor'],
            orientation='h',
            marker_color=colors_risk,
            marker_line_width=0,
            text=[f"{v:.0%}" for v in risk_chart_df['Disease Rate']],
            textposition='outside', textfont_color='#e2e8f0'
        ))
        fig_risk.add_vline(x=0.5, line_dash='dash', line_color='rgba(255,255,255,0.3)')
        fig_risk.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827',
            font={'color':'#e2e8f0'}, height=380,
            title='Disease Rate by Risk Factor',
            xaxis=dict(tickformat='.0%', gridcolor='#1e2a4a', range=[0, 1.1]),
            yaxis=dict(gridcolor='rgba(0,0,0,0)'),
            margin=dict(l=20, r=60, t=40, b=20)
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    st.markdown("""
    <div style="text-align:center; color:#8892a4; font-size:0.85rem; margin-top:2rem; padding:1rem;
                border-top: 1px solid #1e2a4a;">
        👈 Enter your health data in the sidebar and click <strong>Predict</strong> to get your risk assessment
    </div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:2rem 0 1rem 0; color:#4a5568; font-size:0.78rem;">
    Built with ❤️ using Streamlit · Scikit-learn · Plotly<br>
    Dataset: Cleveland Heart Disease (UCI ML Repository)
</div>""", unsafe_allow_html=True)
