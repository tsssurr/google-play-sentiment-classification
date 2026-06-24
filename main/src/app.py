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
def load_models():
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    model = joblib.load(os.path.join(model_dir, 'multinomial_naive_bayes.pkl'))
    vectorizer = joblib.load(os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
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
        app_id = st.text_input("ID Aplikasi Google Play", placeholder="Contoh: id.dana, com.whatsapp", label_visibility="collapsed")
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

        if os.path.exists(cache_file):
            st.info(f"✨ Menampilkan hasil analisis tersimpan untuk aplikasi: **{app_id_clean}**")
            try:
                df = pd.read_csv(cache_file)
            except Exception as e:
                st.error(f"Gagal memuat cache: {e}")
                return
        else:
            with st.spinner(f"Mengumpulkan ulasan dan menganalisis..."):
                try:
                    df = playstore_scraper(app_id_clean, RATING_COUNT)
                    
                    if df is None or df.empty:
                        st.error("Tidak ada ulasan yang ditemukan. Pastikan ID Aplikasi benar.")
                        return

                    nama_kolom_ulasan = 'content' if 'content' in df.columns else df.columns[0]

                    df['teks_bersih'] = df[nama_kolom_ulasan].apply(pipeline_preprocessing)

                    X_tfidf = vectorizer.transform(df['teks_bersih'])

                    df['Sentimen'] = model.predict(X_tfidf)
                    
                    # Simpan hasil ke cache
                    df.to_csv(cache_file, index=False)
                    
                except Exception as e:
                    st.error(f"Terjadi kesalahan pada proses analisis: {e}")
                    return

        st.subheader("Ringkasan Sentimen")
        
        # Menghitung proporsi masing-masing kelas sentimen
        sentimen_counts = df['Sentimen'].value_counts()
        
        # Menentukan sentimen dominan (kesimpulan hasil klasifikasi)
        sentimen_dominan = sentimen_counts.idxmax()
        
        # Menampilkan teks kesimpulan sentimen
        if sentimen_dominan in ['positif', 1]:
            st.success(f"**Hasil Klasifikasi Sentimen: Positif 👍**")
        elif sentimen_dominan in ['negatif', 0]:
            st.error(f"**Hasil Klasifikasi Sentimen: Negatif 👎**")
        else:
            st.info(f"**Hasil Klasifikasi Sentimen: Netral 😐**")
            
        st.write("")
        
        jumlah_positif = sentimen_counts.get('positif', sentimen_counts.get(1, 0))
        jumlah_negatif = sentimen_counts.get('negatif', sentimen_counts.get(0, 0))
        jumlah_netral = sentimen_counts.get('netral', sentimen_counts.get(2, 0))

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
        
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("**Perbandingan Sentimen**")
            st.bar_chart(sentimen_counts)
            
        with chart_col2:
            st.markdown("**Persentase Sentimen**")
            
            warna_custom = {}
            for label in sentimen_counts.index:
                if label in ['positif', 1]:
                    warna_custom[label] = '#0068c9' 
                elif label in ['negatif', 0]:
                    warna_custom[label] = '#F44336' 
                else:
                    warna_custom[label] = '#9E9E9E' 
    
            fig = px.pie(
                values=sentimen_counts.values, 
                names=sentimen_counts.index, 
                color=sentimen_counts.index,
                color_discrete_map=warna_custom,
                hole=0.3 # Membuatnya sedikit color='rgba(0,0,0,0)'seperti donut chart (opsional, tapi terlihat lebih modern)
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
        
        st.subheader("📋 Data Hasil Prediksi")
        st.write("Berikut adalah rincian ulasan dan hasil prediksi sentimennya:")
        
        df_display = df[['userName', 'score', 'content', 'Sentimen']].copy()
        df_display = df_display.rename(columns={'userName': 'Username', 'score': 'Rating', 'content': 'Ulasan', 'Sentimen': 'Prediksi Sentimen'})

        st.dataframe(df_display, use_container_width=True)

if __name__ == "__main__":
    main()
