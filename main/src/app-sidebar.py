import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Mengimpor modul kustom dari file Anda
# Pastikan file scraper.py dan preprocessing.py berada di direktori yang sama dengan app.py
from module.scraper import playstore_scraper
from module.preprocessing import pipeline_preprocessing

# Konfigurasi Halaman Streamlit (Opsional untuk tampilan yang lebih baik)
st.set_page_config(
    page_title="Dashboard Analisis Sentimen",
    page_icon="📊",
    layout="wide"
)

# 1. Caching Model
# Decorator @st.cache_resource menyimpan output fungsi agar tidak dijalankan ulang 
@st.cache_resource
def load_models():
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    model = joblib.load(os.path.join(model_dir, 'multiclass_mnb.pkl'))
    vectorizer = joblib.load(os.path.join(model_dir, 'multiclass_tfidfvec.pkl'))
    return model, vectorizer

def main():
    model, vectorizer = load_models()

    # 2. Desain UI (Halaman Utama)
    st.title("📊 Dashboard Analisis Sentimen Google Play")
    st.markdown("""
    Aplikasi web ini mengekstraksi ulasan aplikasi dari Google Play Store dan menganalisis 
    sentimen pengguna menggunakan model **Multinomial Naive Bayes**.
    """)
    st.divider()

    # 3. Desain UI (Sidebar)
    st.sidebar.header("⚙️ Konfigurasi Scraping")
    st.sidebar.write("Masukkan detail aplikasi yang ingin dianalisis:")
    
    # Input dari pengguna
    app_id = st.sidebar.text_input("ID Aplikasi Google Play", value="com.whatsapp", help="Contoh: com.whatsapp, com.instagram.android")
    jumlah_ulasan = st.sidebar.number_input("Jumlah Ulasan yang Ditarik", min_value=10, max_value=5000, value=100, step=10)
    
    # Tombol Eksekusi
    tombol_eksekusi = st.sidebar.button("🚀 Mulai Analisis", use_container_width=True)

    # 4. Alur Logika 
    if tombol_eksekusi:
        if app_id.strip() == "":
            st.warning("Mohon masukkan ID Aplikasi (App ID) terlebih dahulu!")
            return

        # Tampilkan status pemuatan menggunakan st.spinner
        with st.spinner(f"Mengambil {jumlah_ulasan} ulasan dari {app_id}..."):
            try:
                # Memanggil fungsi scraping untuk mendapatkan data
                df = playstore_scraper(app_id, jumlah_ulasan)
                
                if df is None or df.empty:
                    st.error("Tidak ada ulasan yang ditemukan atau terjadi kesalahan saat scraping.")
                    return

                nama_kolom_ulasan = 'content' if 'content' in df.columns else df.columns[0]

            except Exception as e:
                st.error(f"Terjadi kesalahan pada proses scraping: {e}")
                return
        
        with st.spinner("Membersihkan teks dan memprediksi sentimen..."):
            try:
                # Preprocessing teks: menerapkan fungsi pembersihan ke setiap baris pada kolom teks
                df['teks_bersih'] = df[nama_kolom_ulasan].apply(pipeline_preprocessing)

                # Vektorisasi teks menggunakan TF-IDF
                X_tfidf = vectorizer.transform(df['teks_bersih'])

                # Prediksi menggunakan model Naive Bayes
                df['Sentimen'] = model.predict(X_tfidf)
                
            except Exception as e:
                st.error(f"Terjadi kesalahan pada proses prediksi: {e}")
                return

        st.success("Analisis Selesai!")
        
        # 5. Visualisasi Hasil: Tampilkan Metrik Ringkasan
        st.subheader("📈 Ringkasan Sentimen")
        
        # Menghitung sebaran kelas sentimen
        sentimen_counts = df['Sentimen'].value_counts()
        total_data = len(df)
        
        # Asumsi label model Anda adalah 'Positif' dan 'Negatif'. 
        # (Jika label di model Anda adalah angka 1 dan 0, ganti string di bawah menjadi angka)
        jumlah_positif = sentimen_counts.get('Positif', sentimen_counts.get(1, 0))
        jumlah_negatif = sentimen_counts.get('Negatif', sentimen_counts.get(0, 0))
        jumlah_netral = sentimen_counts.get('Netral', sentimen_counts.get(2, 0)) 

        # Menampilkan metrik dalam bentuk kolom
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Ulasan Dianalisis", f"{total_data}")
        with col2:
            st.metric("Sentimen Positif 👍", f"{jumlah_positif}")
        with col3:
            st.metric("Sentimen Negatif 👎", f"{jumlah_negatif}")

        # 6. Visualisasi Grafik (Bar Chart dan Pie Chart)
        st.write("---")
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("**Perbandingan Sentimen (Bar Chart)**")
            # Menggunakan bawaan streamlit untuk bar chart
            st.bar_chart(sentimen_counts)
            
        with chart_col2:
            st.markdown("**Persentase Sentimen (Pie Chart)**")
            # Menggunakan matplotlib untuk pie chart
            fig, ax = plt.subplots(figsize=(4, 4))
            
            # Warna bisa disesuaikan, ini default sederhana (Hijau untuk Positif, Merah untuk Negatif, Abu untuk Netral)
            warna_custom = ['#4CAF50' if label in ['Positif', 1] else '#F44336' if label in ['Negatif', 0] else '#9E9E9E' for label in sentimen_counts.index]
            
            ax.pie(sentimen_counts.values, labels=sentimen_counts.index, autopct='%1.1f%%', 
                   startangle=140, colors=warna_custom, textprops={'fontsize': 10})
            ax.axis('equal')  # Memastikan pie chart berbentuk bulat sempurna
            
            st.pyplot(fig)

        st.write("---")
        
        # 7. Menampilkan DataFrame Akhir di Layar
        st.subheader("📋 Detail Data Ulasan")
        st.write("Berikut adalah tabel lengkap hasil scraping beserta hasil prediksi sentimennya:")
        
        # Tampilkan DataFrame
        st.dataframe(df, use_container_width=True)

        # Tombol Unduh/Download hasil DataFrame dalam format CSV
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Unduh Data (CSV)",
            data=csv_data,
            file_name=f"hasil_sentimen_{app_id}.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()
