import streamlit as st
import pandas as pd
import joblib
import sys

# ==============================================================================
# KODE PENYELAMAT: MENANGGULANGI ERROR _RemainderColsList AKIBAT BEDA VERSI SKLEARN
# ==============================================================================
import sklearn.compose._column_transformer
if not hasattr(sklearn.compose._column_transformer, '_RemainderColsList'):
    class _RemainderColsList(list):
        pass
    sklearn.compose._column_transformer._RemainderColsList = _RemainderColsList
# ==============================================================================

# 1. Judul dan Deskripsi Aplikasi
st.set_page_config(page_title="Prediksi Churn Pelanggan", layout="wide")
st.title("📊 Aplikasi Prediksi Churn Pelanggan")
st.write("Aplikasi ini memprediksi apakah seorang pelanggan akan berhenti berlangganan (Churn) atau tetap bertahan, menggunakan model Machine Learning terbaik yang telah dilatih.")

st.markdown("---")

# 2. Load Model
@st.cache_resource
def load_model():
    return joblib.load('best_churn_model.pkl')

model = load_model()

# 3. Membuat Form Input untuk User
st.subheader("Masukkan Data Pelanggan:")

# Membagi form menjadi 3 kolom agar lebih rapi
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Demografi & Akun**")
    gender = st.selectbox("Gender", ['Male', 'Female'])
    age = st.number_input("Age", min_value=15, max_value=100, value=30)
    country = st.selectbox("Country", ['UK', 'Germany', 'India', 'USA', 'Other'])
    city = st.text_input("City", value="London")
    subscription_type = st.selectbox("Subscription Type", ['Free', 'Monthly', 'Annual'])
    is_premium_user = st.selectbox("Is Premium User?", [0, 1])

with col2:
    st.markdown("**Aktivitas & Interaksi**")
    acquisition_channel = st.selectbox("Acquisition Channel", ['Email', 'Facebook Ads', 'Organic', 'Referral'])
    device_type = st.selectbox("Device Type", ['Desktop', 'Tablet', 'Mobile'])
    total_visits = st.number_input("Total Visits", min_value=0, value=10)
    avg_session_time = st.number_input("Avg Session Time (mins)", min_value=0.0, value=5.0)
    pages_per_session = st.number_input("Pages Per Session", min_value=0.0, value=3.0)
    email_open_rate = st.number_input("Email Open Rate (0-1)", min_value=0.0, max_value=1.0, value=0.5)
    email_click_rate = st.number_input("Email Click Rate (0-1)", min_value=0.0, max_value=1.0, value=0.2)
    support_tickets = st.number_input("Support Tickets", min_value=0, value=0)

with col3:
    st.markdown("**Transaksi & Kepuasan**")
    total_spent = st.number_input("Total Spent ($)", min_value=0.0, value=100.0)
    avg_order_value = st.number_input("Avg Order Value ($)", min_value=0.0, value=20.0)
    discount_used = st.selectbox("Discount Used?", [0, 1])
    refund_requested = st.selectbox("Refund Requested?", [0, 1])
    delivery_delay_days = st.number_input("Delivery Delay (Days)", min_value=0, value=0)
    payment_method = st.selectbox("Payment Method", ['Card', 'PayPal', 'UPI', 'Bank Transfer'])
    satisfaction_score = st.slider("Satisfaction Score", 1, 5, 4)
    nps_score = st.slider("NPS Score", 1, 10, 8)
    marketing_spend_per_user = st.number_input("Marketing Spend ($)", min_value=0.0, value=15.0)
    lifetime_value = st.number_input("Lifetime Value ($)", min_value=0.0, value=500.0)
    last_3_month_purchase_freq = st.number_input("Last 3 Month Purchase Freq", min_value=0, value=2)

st.markdown("---")

# 4. Tombol Prediksi
if st.button("🔮 Prediksi Status Churn", type="primary"):
    # Membungkus inputan user ke dalam DataFrame Pandas
    input_data = pd.DataFrame({
        'gender': [gender],
        'age': [age],
        'country': [country],
        'city': [city],
        'acquisition_channel': [acquisition_channel],
        'device_type': [device_type],
        'subscription_type': [subscription_type],
        'is_premium_user': [is_premium_user],
        'total_visits': [total_visits],
        'avg_session_time': [avg_session_time],
        'pages_per_session': [pages_per_session],
        'email_open_rate': [email_open_rate],
        'email_click_rate': [email_click_rate],
        'total_spent': [total_spent],
        'avg_order_value': [avg_order_value],
        'discount_used': [discount_used],
        'support_tickets': [support_tickets],
        'refund_requested': [refund_requested],
        'delivery_delay_days': [delivery_delay_days],
        'payment_method': [payment_method],
        'satisfaction_score': [satisfaction_score],
        'nps_score': [nps_score],
        'marketing_spend_per_user': [marketing_spend_per_user],
        'lifetime_value': [lifetime_value],
        'last_3_month_purchase_freq': [last_3_month_purchase_freq]
    })
    
    try:
        prediction = model.predict(input_data)
        
        # Menampilkan Hasil
        st.subheader("Hasil Prediksi:")
        if prediction[0] == 1:
            st.error("🚨 **CHURN: Pelanggan ini berpotensi TINGGI untuk meninggalkan layanan!**")
            st.write("Saran: Segera berikan penawaran khusus, diskon retensi, atau hubungi melalui tim Customer Support.")
        else:
            st.success("✅ **RETAINED: Pelanggan ini kemungkinan besar akan TETAP BERTAHAN.**")
            st.write("Saran: Pertahankan kualitas layanan dan tawarkan program loyalitas/premium.")
            
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses data: {e}")
