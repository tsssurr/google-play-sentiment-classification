from google_play_scraper import Sort, reviews
import pandas as pd

# Fungsi untuk menarik data ulasan aplikasi dari Google Play Store.
def playstore_scraper(app_id, count):

    result, continuation_token = reviews(
        app_id,                         # ID aplikasi
        lang='id',                      # Bahasa ulasan
        country='id',                   # Negara ulasan
        sort=Sort.NEWEST, # Urutan ulasan (terbaru paling atas)
        count=count                     # Jumlah ulasan
    )

    df = pd.DataFrame(result)
    if df.empty:
        # Jika tidak ada ulasan, maka akan mengembalikan nilai None
        print("Tidak ada ulasan yang ditemukan.")
        return None

    # Membuat dataframe yang berisikan kolom username, at (waktu), score (rating), dan content (ulasan)
    df = df[['userName', 'at', 'score', 'content']]
    
    # Mengembalikan nilai berupa dataframe ulasan
    return df