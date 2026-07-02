import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
from module.scraper import playstore_scraper
from module.preprocessing import pipeline_preprocessing

st.set_page_config(
    page_title="Google Play Store Sentiment Classification",
    page_icon="🔍",
    layout="centered" 
)

@st.cache_resource

# Fungsi untuk memuat model Machine Learning (Multinomial Naive Bayes) 
# dan TF-IDF Vectorizer yang telah dilatih sebelumnya.
def load_models():
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    model = joblib.load(os.path.join(model_dir, 'multinomial_naive_bayes_4.pkl'))
    vectorizer = joblib.load(os.path.join(model_dir, 'tfidf_vectorizer_4.pkl'))
    return model, vectorizer

def main():
    model, vectorizer = load_models()
    RATING_COUNT = 1000 

    st.markdown("<h1 style='text-align: center;'>🔍 Analisis Sentimen Play Store</h1>", unsafe_allow_html=True)    
    st.markdown("<p style='text-align: center; color: gray; font-size: 1.1em;'>Masukkan ID Aplikasi Play Store untuk menganalisis sentimen ulasan secara otomatis.</p>", unsafe_allow_html=True)
    st.write("")
    st.write("")

    col_input, col_btn = st.columns([4, 1]) 
    with col_input:
        app_id = st.text_input("ID Aplikasi Google Play", placeholder="Contoh: id.dana, com.whatsapp, com.mobile.legends", label_visibility="collapsed")
    with col_btn:
        tombol_eksekusi = st.button("Analisis", use_container_width=True)
    st.write("---")

    if tombol_eksekusi:
        if not app_id or app_id.strip() == "":
            st.warning("Mohon masukkan ID Aplikasi terlebih dahulu (contoh: id.dana).")
            return

        app_id_clean = app_id.strip()
        cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"{app_id_clean}_cache.csv")

        # Cek apakah data ulasan untuk aplikasi ini sudah pernah disimpan (cache)
        if os.path.exists(cache_file):
            try:
                df = pd.read_csv(cache_file)
                if 'sentiment' in df.columns:
                    df = df.drop(columns=['sentiment'])
            except Exception as e:
                st.error(f"Gagal memuat cache: {e}")
                return
        else:
            with st.spinner(f"Mengumpulkan ulasan dari Play Store..."):
                try:
                    df = playstore_scraper(app_id_clean, RATING_COUNT)
                    
                    if df is None or df.empty:
                        st.error("Tidak ada ulasan yang ditemukan. Pastikan ID Aplikasi benar.")
                        return
                    
                except Exception as e:
                    st.error(f"Terjadi kesalahan pada proses scraping: {e}")
                    return

        with st.spinner("Menganalisis sentimen..."):
            try:
                # Mapping nama kolom ulasan agar konsisten
                content_column = next((col for col in ['content', 'ulasan', 'text'] if col in df.columns), df.columns[0])

                # Terapkan pipeline preprocessing pada kolom teks ulasan jika belum ada
                if 'teks_bersih' not in df.columns:
                    df['teks_bersih'] = df[content_column].apply(pipeline_preprocessing)
                    df_to_cache = df.drop(columns=['sentiment']) if 'sentiment' in df.columns else df
                    df_to_cache.to_csv(cache_file, index=False)
                
                df['teks_bersih'] = df['teks_bersih'].fillna("")

                # Transformasi teks ulasan yang sudah bersih menjadi representasi vektor TF-IDF
                X_tfidf = vectorizer.transform(df['teks_bersih'])

                # Lakukan prediksi sentimen menggunakan model
                df['sentiment'] = model.predict(X_tfidf)
                
            except Exception as e:
                st.error(f"Terjadi kesalahan pada proses analisis: {e}")
                return

        st.subheader("Ringkasan Sentimen")
        
        sentiment_count = df['sentiment'].value_counts()
        
        # Menentukan sentimen dominan (kesimpulan hasil klasifikasi)
        sentiment_domain = sentiment_count.idxmax()
        
        # Menampilkan teks kesimpulan sentimen
        if sentiment_domain in ['positif', 1]:
            st.success(f"**Hasil Klasifikasi Sentimen: Positif 👍**")
        elif sentiment_domain in ['negatif', 0]:
            st.error(f"**Hasil Klasifikasi Sentimen: Negatif 👎**")
        else:
            st.info(f"**Hasil Klasifikasi Sentimen: Netral 😐**")
            
        st.write("")
        
        jumlah_positif = sentiment_count.get('positif', sentiment_count.get(1, 0))
        jumlah_negatif = sentiment_count.get('negatif', sentiment_count.get(0, 0))
        jumlah_netral = sentiment_count.get('netral', sentiment_count.get(2, 0))

        # Tampilan metrik dalam bentuk kolom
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
        
        # Visualisasi data: Bar Chart dan Pie Chart
        chart_col1, chart_col2 = st.columns(2)
        
        # Bar Chart
        with chart_col1:
            st.markdown("**Perbandingan Sentimen**")
            st.bar_chart(sentiment_count)
            
        # Pie Chart
        with chart_col2:
            st.markdown("**Persentase Sentimen**")
            warna_custom = {}
            for label in sentiment_count.index:
                if label in ['positif', 1]:
                    warna_custom[label] = '#0068c9' 
                elif label in ['negatif', 0]:
                    warna_custom[label] = '#F44336' 
                else:
                    warna_custom[label] = '#9E9E9E' 
            fig = px.pie(
                values=sentiment_count.values, 
                names=sentiment_count.index, 
                color=sentiment_count.index,
                color_discrete_map=warna_custom,
                hole=0.3
            )
            fig.update_traces(
                textposition='inside', 
                textinfo='percent+label',
                marker=dict(line=dict(color='#0e1117', width=5))
            )
            fig.update_layout(
                margin=dict(t=15, b=15, l=15, r=15),
                showlegend=False,
                height=325
            )
            st.plotly_chart(fig, use_container_width=True)

        st.write("---")
        
        # Tabel rincian data ulasan dan hasil prediksi sentimen
        st.subheader("📋 Data Hasil Prediksi")
        st.write("Berikut adalah rincian ulasan dan hasil prediksi sentimennya:")
        
        df_display = df[['userName', 'score', 'content', 'sentiment']].copy()
        df_display = df_display.rename(columns={'userName': 'Username', 'score': 'Rating', 'content': 'Ulasan', 'sentiment': 'Prediksi Sentimen'})

        st.dataframe(df_display, use_container_width=True)

if __name__ == "__main__":
    main()
