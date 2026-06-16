import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
from module.scraper import playstore_scraper
from module.preprocessing import pipeline_preprocessing

st.set_page_config(
    page_title="Google Play Store Sentiment Classification",
    page_icon="🔍",
    layout="centered" 
)

# 1. Caching Model
@st.cache_resource
def load_models():
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    model = joblib.load(os.path.join(model_dir, 'multiclass_mnb.pkl'))
    vectorizer = joblib.load(os.path.join(model_dir, 'multiclass_tfidfvec.pkl'))
    return model, vectorizer

def main():
    model, vectorizer = load_models()

    # 2. Desain Terpusat (Centered UI)
    # Menampilkan judul aplikasi dengan styling HTML agar berada di tengah
    st.markdown("<h1 style='text-align: center;'>🔍 Analisis Sentimen Play Store</h1>", unsafe_allow_html=True)
    
    # Menampilkan deskripsi singkat di bawah judul
    st.markdown("<p style='text-align: center; color: gray; font-size: 1.1em;'>Masukkan ID Aplikasi Play Store untuk menganalisis sentimen ulasan secara otomatis.</p>", unsafe_allow_html=True)
    
    # Spasi untuk mempercantik UI
    st.write("")
    st.write("")

    # 3. Parameter Statis
    RATING_COUNT = 1000
    
    # Membuat kolom untuk search bar dan tombol agar sejajar (inline)
    # Rasio [4, 1] berarti kolom input teks 4x lebih lebar dari kolom tombol
    col_input, col_btn = st.columns([4, 1])
    
    with col_input:
        # label_visibility="collapsed" digunakan untuk menyembunyikan label asli agar terlihat seperti kotak pencarian
        app_id = st.text_input("ID Aplikasi Google Play", placeholder="Contoh: id.dana, com.whatsapp", label_visibility="collapsed")
        
    with col_btn:
        # Tombol akan menyesuaikan lebar kolomnya
        tombol_eksekusi = st.button("Analisis", use_container_width=True)

    st.write("---")

    # 4. Alur Logika (Saat form disubmit)
    if tombol_eksekusi:
        if not app_id or app_id.strip() == "":
            st.warning("Mohon masukkan ID Aplikasi terlebih dahulu (contoh: id.dana).")
            return

        # Tampilkan loading state menggunakan st.spinner
        with st.spinner(f"Mengumpulkan ulasan dan menganalisis..."):
            try:
                # Memanggil fungsi scraping dari scraper.py
                df = playstore_scraper(app_id.strip(), RATING_COUNT)
                
                if df is None or df.empty:
                    st.error("Tidak ada ulasan yang ditemukan. Pastikan ID Aplikasi benar.")
                    return

                # Menyesuaikan nama kolom teks berdasarkan struktur DataFrame scraper
                nama_kolom_ulasan = 'content' if 'content' in df.columns else df.columns[0]

                # Memproses hasil scraping menggunakan fungsi dari preprocessing.py
                df['teks_bersih'] = df[nama_kolom_ulasan].apply(pipeline_preprocessing)

                # Melakukan transformasi teks bersih ke bentuk vektor dengan TF-IDF Vectorizer
                X_tfidf = vectorizer.transform(df['teks_bersih'])

                # Memprediksi kelas sentimen menggunakan model Naive Bayes
                df['Sentimen'] = model.predict(X_tfidf)
                
            except Exception as e:
                st.error(f"Terjadi kesalahan pada proses analisis: {e}")
                return

        # 5. Visualisasi Hasil
        st.subheader("Ringkasan Sentimen")
        
        # Menghitung proporsi masing-masing kelas sentimen
        sentimen_counts = df['Sentimen'].value_counts()
        
        # Menentukan sentimen dominan (kesimpulan hasil klasifikasi)
        sentimen_dominan = sentimen_counts.idxmax()
        
        # Menampilkan teks kesimpulan sentimen
        if sentimen_dominan in ['Positif', 1]:
            st.success(f"**Hasil Klasifikasi Sentimen: Positif 👍**")
        elif sentimen_dominan in ['Negatif', 0]:
            st.error(f"**Hasil Klasifikasi Sentimen: Negatif 👎**")
        else:
            st.info(f"**Hasil Klasifikasi Sentimen: Netral 😐**")
            
        st.write("")
        
        # Mengekstrak jumlah berdasarkan nama kelas sentimen
        jumlah_positif = sentimen_counts.get('Positif', sentimen_counts.get(1, 0))
        jumlah_negatif = sentimen_counts.get('Negatif', sentimen_counts.get(0, 0))
        jumlah_netral = sentimen_counts.get('Netral', sentimen_counts.get(2, 0))

        # Membagi layar menggunakan st.columns untuk menampilkan kartu ringkasan
        if jumlah_netral > 0:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Positif 👍", f"{jumlah_positif}")
            with col2:
                st.metric("Total Negatif 👎", f"{jumlah_negatif}")
            with col3:
                st.metric("Total Netral 😐", f"{jumlah_netral}")
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Positif 👍", f"{jumlah_positif}")
            with col2:
                st.metric("Total Negatif 👎", f"{jumlah_negatif}")

        st.write("---")
        
        # 6. Visualisasi Grafik (Bar Chart dan Pie Chart) berdampingan
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("**Perbandingan Sentimen**")
            # Menggunakan bawaan streamlit untuk bar chart
            st.bar_chart(sentimen_counts)
            
        with chart_col2:
            st.markdown("**Persentase Sentimen**")
            fig, ax = plt.subplots(figsize=(4, 4)) # Ukuran disesuaikan agar pas di kolom
            
            # Menyesuaikan warna berdasarkan kelas: Hijau (Positif), Merah (Negatif), Abu-abu (Netral)
            warna_custom = []
            for label in sentimen_counts.index:
                if label in ['Positif', 1]:
                    warna_custom.append('#0068c9') 
                elif label in ['Negatif', 0]:
                    warna_custom.append('#F44336') 
                else:
                    warna_custom.append('#9E9E9E') 
    
    
            # Menggambar Pie Chart
            ax.pie(
                sentimen_counts.values, 
                labels=sentimen_counts.index, 
                autopct='%1.1f%%', 
                startangle=140, 
                colors=warna_custom, 
                textprops={'fontsize': 10, 'color': '#333333'},
                shadow=False,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
            )
            ax.axis('equal')  # Memastikan pie chart berbentuk bulat sempurna
            
            # Menampilkan plot Pie Chart di antarmuka Streamlit
            st.pyplot(fig)

        st.write("---")
        
        # Menampilkan sebagian atau seluruh DataFrame hasil prediksi di bagian paling bawah
        st.subheader("📋 Data Hasil Prediksi")
        st.write("Berikut adalah rincian ulasan dan hasil prediksi sentimennya:")
        
        # Untuk melihat teks bersih, tambahkan kolom teks_bersih ke dalam df_display
        df_display = df[['userName', 'score', 'content', 'Sentimen']].copy()
        df_display = df_display.rename(columns={'userName': 'Username', 'score': 'Rating', 'content': 'Ulasan', 'Sentimen': 'Prediksi Sentimen'})

        st.dataframe(df_display, use_container_width=True)

if __name__ == "__main__":
    main()
