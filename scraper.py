from google_play_scraper import Sort, reviews
import pandas as pd
import os

def playstore_scraper(app_id, count):
    # print(f"Memulai proses scraping untuk aplikasi: {app_id}...")

    result, continuation_token = reviews(
        app_id,
        lang='id',          
        country='id',       
        sort=Sort.NEWEST,   
        count=count         
    )

    df = pd.DataFrame(result)
    if df.empty:
        print("Tidak ada ulasan yang ditemukan.")
        return None
    df = df[['userName', 'at', 'score', 'content']]
    
    return df

# Test
# if __name__ == "__main__":
#     TARGET_APP_ID = 'com.ironhidegames.android.kingdomrush'
#     RATING_COUNT = 1000

#     df_reviews = playstore_scraper(TARGET_APP_ID, RATING_COUNT)

#     if df_reviews is not None:
#         output_dir = "dataset"
#         os.makedirs(output_dir, exist_ok=True)
#         nama_file = os.path.join(output_dir, f"dataset_{TARGET_APP_ID}.csv")
#         df_reviews.to_csv(nama_file, index=False, encoding='utf-8')

#         print(f"\nBerhasil mengunduh {len(df_reviews)} ulasan.")
#         # print(f"Dataset telah disimpan dengan nama file: {nama_file}")
#         print("\nPratinjau Dataset:")
#         print(df_reviews.head())