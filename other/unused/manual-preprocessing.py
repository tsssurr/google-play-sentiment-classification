import os
import pandas as pd
from module.scraper import playstore_scraper
from module.preprocessing import pipeline_preprocessing

OUTPUT_DIR = "dataset/"

RAW_FILE = os.path.join(OUTPUT_DIR, f"test_preprocess_masked_label.csv")
CLEAN_FILE = os.path.join(OUTPUT_DIR, f"preprocessed-test-4.csv")

def main():            
    print("\n=== Text Preprocessing ===\nMemulai pembersihan teks, ini mungkin memakan waktu beberapa menit karena proses stemming...")
    
    df_reviews = pd.read_csv(RAW_FILE)
    df_reviews['text'] = df_reviews['text'].fillna("")
    df_reviews['clean_text'] = df_reviews['text'].apply(pipeline_preprocessing)
    
    df_reviews.to_csv(CLEAN_FILE, index=False, encoding='utf-8')
    print(f"\nSelesai! Data teks bersih telah disimpan di: {CLEAN_FILE}")

    return df_reviews

if __name__ == "__main__":
    data_final = main()