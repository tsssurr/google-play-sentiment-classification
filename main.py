import os
import pandas as pd
from scraper import playstore_scraper
from preprocessing import pipeline_preprocessing

TARGET_APP_ID = 'id.dana'
RATING_COUNT = 1000
OUTPUT_DIR = "dataset"

RAW_FILE = os.path.join(OUTPUT_DIR, f"dataset_{TARGET_APP_ID}_raw.csv")
CLEAN_FILE = os.path.join(OUTPUT_DIR, f"dataset_{TARGET_APP_ID}_bersih.csv")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if os.path.exists(CLEAN_FILE):
        print(f"File data bersih ditemukan di: {CLEAN_FILE}")
        print("Melewati proses scraping dan preprocessing.")
        df_reviews = pd.read_csv(CLEAN_FILE)
        
        print("\nPratinjau Data Bersih:")
        print(df_reviews[['content', 'teks_bersih']].head())
        return df_reviews

    if os.path.exists(RAW_FILE):
        print(f"File data mentah ditemukan di: {RAW_FILE}")
        print("Melewati proses scraping.")
        df_reviews = pd.read_csv(RAW_FILE)
    else:
        print("=== Scraping ===")
        df_reviews = playstore_scraper(TARGET_APP_ID, RATING_COUNT)
        
        if df_reviews is not None:
            df_reviews.to_csv(RAW_FILE, index=False, encoding='utf-8')
            print(f"Data mentah berhasil disimpan di: {RAW_FILE}")
        else:
            print("Gagal mengambil data ulasan.")
            return None
            
    print("\n=== Text Preprocessing ===")
    print("Memulai pembersihan teks, ini mungkin memakan waktu beberapa menit karena proses stemming...")
    
    # Mencegah error jika ada baris ulasan yang kosong (NaN)
    df_reviews['content'] = df_reviews['content'].fillna("")
    
    df_reviews['teks_bersih'] = df_reviews['content'].apply(pipeline_preprocessing)
    
    df_reviews.to_csv(CLEAN_FILE, index=False, encoding='utf-8')
    print(f"\nSelesai! Data teks bersih telah disimpan di: {CLEAN_FILE}")
    # print("\nPratinjau Data Bersih:")
    # print(df_reviews[['content', 'teks_bersih']].head())
    return df_reviews

if __name__ == "__main__":
    data_final = main()