import pandas as pd

def cek_jumlah_label(file_path, nama_kolom_label='label'):
    try:
        file_path = 'dataset/indonesian-sentiment-analysis/train_preprocess_ori.csv'
        # Membaca file CSV
        df = pd.read_csv(file_path)
        
        # Mengecek apakah kolom label ada di dalam file CSV
        if nama_kolom_label not in df.columns:
            print(f"Error: Kolom '{nama_kolom_label}' tidak ditemukan di dalam file CSV.")
            print(f"Kolom yang tersedia: {list(df.columns)}")
            return
        
        # Menghitung jumlah masing-masing label
        jumlah_label = df[nama_kolom_label].value_counts()
        
        print(f"--- Hasil Perhitungan Label untuk '{file_path}' ---")
        
        # Mengambil nilai untuk setiap kategori (jika tidak ada akan diisi 0)
        positif = jumlah_label.get('positive', 0)
        negatif = jumlah_label.get('negative', 0)
        netral = jumlah_label.get('neutral', 0)
        
        print(f"Total Label Positive : {positif}")
        print(f"Total Label Negative : {negatif}")
        print(f"Total Label Neutral  : {netral}")
        print("-" * 50)
        print("Detail keseluruhan:\n", jumlah_label)
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' tidak ditemukan. Pastikan path file benar.")
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

# --- Cara Penggunaan ---
# Ganti 'path/to/dataset.csv' dengan lokasi file CSV kamu
# Ganti 'label' dengan nama kolom yang berisi sentiment (misalnya 'sentiment', 'label', dsb)
cek_jumlah_label('path/to/dataset.csv', nama_kolom_label='sentiment')
