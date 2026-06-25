from google_play_scraper import Sort, reviews
import pandas as pd

def playstore_scraper(app_id, count):
    result, continuation_token = reviews(
        app_id,
        lang='id',          
        country='id',       
        sort=Sort.NEWEST.MOST_RELEVANT,   
        count=count         
    )

    df = pd.DataFrame(result)
    if df.empty:
        print("Tidak ada ulasan yang ditemukan.")
        return None
    df = df[['userName', 'at', 'score', 'content']]
    
    return df