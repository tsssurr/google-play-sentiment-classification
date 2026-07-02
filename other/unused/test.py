import os
import pandas as pd
from scraper import playstore_scraper
from preprocessing import pipeline_preprocessing

TARGET_APP_ID = 'com.mobile.legends'
RATING_COUNT = 1000

def main():
    print("=== Scraping ===")
    df_reviews = playstore_scraper(TARGET_APP_ID, RATING_COUNT)
    
    if df_reviews is not None:
        print("\n=== Preprocessing ===")
        print("Memulai pembersihan teks...")
        
        df_reviews['teks_bersih'] = df_reviews['content'].apply(pipeline_preprocessing)
        
        output_dir = "dataset"
        os.makedirs(output_dir, exist_ok=True)
        nama_file = os.path.join(output_dir, f"dataset_{TARGET_APP_ID}_bersih.csv")
        
        df_reviews.to_csv(nama_file, index=False, encoding='utf-8')
        print(f"\nSelesai! Data mentah dan teks bersih telah disimpan di: {nama_file}")
        print("\nPratinjau Data Bersih:")
        print(df_reviews[['content', 'teks_bersih']].head())

if __name__ == "__main__":
    main()