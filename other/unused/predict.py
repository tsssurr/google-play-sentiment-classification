import os
import joblib
from module.preprocessing import pipeline_preprocessing

# Mendefinisikan path untuk folder model
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'multiclass_mnb.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'multiclass_tfidfvec.pkl')

# Variabel global agar model tidak diload berulang kali
model_nb = None
vectorizer = None

def load_models():
    """Fungsi untuk memuat model dan vectorizer dari disk."""
    global model_nb, vectorizer
    if model_nb is None or vectorizer is None:
        try:
            model_nb = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            print("Model dan Vectorizer berhasil dimuat.\n")
        except FileNotFoundError:
            print(f"Error: File model tidak ditemukan di folder {MODEL_DIR}.")
            print("Pastikan Anda sudah mengeksekusi kode ekspor model di Jupyter Notebook.")
            exit(1)

def sentiment_prediction(text):
    """
    Memproses teks mentah dan mengembalikan prediksi sentimen.
    """
    # 1. Pastikan model dan vectorizer sudah diload
    load_models()
    
    # 2. Preprocessing teks mentah (cleansing, stopword, stemming, dll)
    clean_text = pipeline_preprocessing(text)
    
    # 3. Transformasi teks bersih ke dalam bentuk vektor TF-IDF
    text_vector = vectorizer.transform([clean_text])
    
    # 4. Lakukan prediksi sentimen
    prediction = model_nb.predict(text_vector)
    
    # Mengembalikan label hasil prediksi
    return prediction[0]

if __name__ == "__main__":
    # --- Contoh Pengujian (Dummy Data) ---
    contoh_positif = "Aplikasi ini sangat luar biasa! Sangat membantu saya dalam mengatur keuangan, fitur transfernya juga super cepat. Keren banget!"
    contoh_negatif = "Sangat mengecewakan, aplikasinya sering force close sendiri dan loadingnya lemot parah. Uang saya nyangkut tolong diperbaiki."
    contoh_netral = "Aplikasinya lumayan, fungsinya standar seperti dompet digital pada umumnya."

    print("=== Uji Coba Model Analisis Sentimen ===")
    
    print(f"Teks Asli  : '{contoh_positif}'")
    print(f"Prediksi   : {sentiment_prediction(contoh_positif)}\n")
    
    print(f"Teks Asli  : '{contoh_negatif}'")
    print(f"Prediksi   : {sentiment_prediction(contoh_negatif)}\n")
    
    print(f"Teks Asli  : '{contoh_netral}'")
    print(f"Prediksi   : {sentiment_prediction(contoh_netral)}\n")
