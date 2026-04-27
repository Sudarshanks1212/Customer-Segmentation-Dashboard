import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Customer Segmentation", layout="wide")

# Apply better theme for plots
plt.style.use('dark_background')

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
}
.sub-title {
    text-align: center;
    color: gray;
    margin-bottom: 20px;
}
.card {
    background-color: transparent;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    border: 1px solid rgba(200,200,200,0.3);
}
</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.markdown("<div class='main-title'>📊 Customer Segmentation Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Machine Learning Based Customer Analysis</div>", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open("kmeans_model3.pkl", "rb"))
scaler = pickle.load(open("scaler3.pkl", "rb"))

df = pd.read_csv("Customer Purchasing Behaviors.csv")

# Add cluster column
if 'Cluster' not in df.columns:
    X = df[['age','annual_income','purchase_amount',
            'purchase_frequency','loyalty_score']]
    X_scaled = scaler.transform(X)
    df['Cluster'] = model.predict(X_scaled)

# =========================
# SIDEBAR INPUT
# =========================
st.sidebar.header("🔍 Customer Input")

age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.slider("Annual Income", 10000, 100000, 50000)
purchase = st.sidebar.slider("Purchase Amount", 0, 1000, 300)
frequency = st.sidebar.slider("Purchase Frequency", 1, 30, 10)
loyalty = st.sidebar.slider("Loyalty Score", 0.0, 10.0, 5.0)

cluster = None

if st.sidebar.button("🚀 Predict"):
    input_data = np.array([[age, income, purchase, frequency, loyalty]])
    scaled = scaler.transform(input_data)
    cluster = model.predict(scaled)[0]

    st.sidebar.success(f"Cluster: {cluster}")

# =========================
# KPI CARDS
# =========================
col1, col2, col3, col4 = st.columns(4)

col1.markdown(f"<div class='card'>👥<br><b>{len(df)}</b><br>Total Customers</div>", unsafe_allow_html=True)
col2.markdown(f"<div class='card'>💰<br><b>{int(df['annual_income'].mean())}</b><br>Avg Income</div>", unsafe_allow_html=True)
col3.markdown(f"<div class='card'>🛒<br><b>{int(df['purchase_amount'].mean())}</b><br>Avg Purchase</div>", unsafe_allow_html=True)
col4.markdown(f"<div class='card'>⭐<br><b>{round(df['loyalty_score'].mean(),2)}</b><br>Avg Loyalty</div>", unsafe_allow_html=True)

st.markdown("---")

# =========================
# SCATTER PLOTS (FIXED COLORS)
# =========================
st.subheader("📊 Customer Behavior Analysis")

col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots(figsize=(6,4))
    sns.scatterplot(
        data=df,
        x='annual_income',
        y='purchase_amount',
        hue='Cluster',
        palette='bright',
        s=80,
        ax=ax1
    )

    if cluster is not None:
        ax1.scatter(income, purchase, color='red', s=250, marker='X', label='You')
        ax1.legend()

    ax1.set_title("Income vs Purchase")
    ax1.grid(True, linestyle='--', alpha=0.3)

    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots(figsize=(6,4))
    sns.scatterplot(
        data=df,
        x='purchase_frequency',
        y='loyalty_score',
        hue='Cluster',
        palette='bright',
        s=80,
        ax=ax2
    )

    if cluster is not None:
        ax2.scatter(frequency, loyalty, color='red', s=250, marker='X', label='You')
        ax2.legend()

    ax2.set_title("Frequency vs Loyalty")
    ax2.grid(True, linestyle='--', alpha=0.3)

    st.pyplot(fig2)

# =========================
# DONUT CHART (FIXED LABELS)
# =========================
st.subheader("📊 Cluster Distribution")

cluster_counts = df['Cluster'].value_counts().sort_index()

col1, col2, col3 = st.columns([1,2,1])

with col2:
    fig3, ax3 = plt.subplots(figsize=(3.5,3.5))

    colors = sns.color_palette("bright")

    ax3.pie(
        cluster_counts,
        labels=None,  # REMOVE OUTSIDE LABELS
        autopct='%1.1f%%',  # INSIDE VALUES
        pctdistance=0.75,   # move inside
        startangle=90,
        colors=colors,
        wedgeprops=dict(width=0.4, edgecolor='white')
    )

    # Center text
    ax3.text(0, 0, f"{len(df)}\nCustomers",
             ha='center', va='center',
             fontsize=10, fontweight='bold')

    ax3.set_title("Segments")

    st.pyplot(fig3)

# =========================
# INSIGHTS
# =========================
st.subheader("📈 Cluster Insights")

summary = df.groupby("Cluster")[[
    'annual_income','purchase_amount',
    'purchase_frequency','loyalty_score'
]].mean()

st.dataframe(summary)

# =========================
# USER DETAILS
# =========================
if cluster is not None:
    st.subheader("🎯 Your Cluster Details")
    st.write(summary.loc[cluster])

# =========================
# INTERPRETATION
# =========================
if cluster is not None:
    st.subheader("🧠 Customer Insight")

    if cluster == 0:
        st.success("💰 High Value Customers")
    elif cluster == 1:
        st.info("📊 Average Customers")
    elif cluster == 2:
        st.warning("🛒 Low Spending Customers")
    elif cluster == 3:
        st.success("❤️ Loyal Customers")
    else:
        st.info("📍 Balanced Customers")