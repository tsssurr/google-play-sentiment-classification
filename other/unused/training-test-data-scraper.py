from google_play_scraper import Sort, reviews
import pandas as pd
from sklearn.model_selection import train_test_split
import time

target_apps = {
    'positif': 'com.canva.editor',
    'netral': 'cn.wps.moffice_eng',
    'negatif': 'id.dana'
}

target_per_class = 1000

def scrape_by_sentiment(app_id, target_sentiment, target_count):
    data = []
    continuation_token = None
    
    print(f"\nMencari ulasan {target_sentiment.upper()} dari aplikasi: {app_id}...")
    
    while len(data) < target_count:
        result, continuation_token = reviews(
            app_id,
            lang='id', 
            country='id', 
            sort=Sort.NEWEST, 
            count=1000, 
            continuation_token=continuation_token
        )
        
        if not result:
            print(f"Tidak ada ulasan lagi yang bisa diambil dari {app_id}.")
            break
            
        for r in result:
            score = r['score']
            review_text = r['content']
            
            if review_text is None or len(str(review_text).split()) < 3:
                continue
            
            row = {'ulasan': review_text, 'rating': score, 'sentimen': target_sentiment}
            
            if target_sentiment == 'positif' and score >= 4:
                data.append(row)
            elif target_sentiment == 'netral' and score == 3:
                data.append(row)
            elif target_sentiment == 'negatif' and score <= 2:
                data.append(row)
                
            if len(data) >= target_count:
                break
        
        print(f"-> Terkumpul: {len(data)} / {target_count}")
        time.sleep(5)
        
    return data

data_positif = scrape_by_sentiment(target_apps['positif'], 'positif', target_per_class)
data_netral = scrape_by_sentiment(target_apps['netral'], 'netral', target_per_class)
data_negatif = scrape_by_sentiment(target_apps['negatif'], 'negatif', target_per_class)

df_pos = pd.DataFrame(data_positif)
df_neu = pd.DataFrame(data_netral)
df_neg = pd.DataFrame(data_negatif)

df_pos.to_csv('positif.csv', index=False, encoding='utf-8')
df_neu.to_csv('netral.csv', index=False, encoding='utf-8')
df_neg.to_csv('negatif.csv', index=False, encoding='utf-8')
print("\n[V] Berhasil menyimpan positif.csv, netral.csv, negatif.csv")

train_pos, test_pos = train_test_split(df_pos, test_size=0.2, random_state=42)
train_neu, test_neu = train_test_split(df_neu, test_size=0.2, random_state=42)
train_neg, test_neg = train_test_split(df_neg, test_size=0.2, random_state=42)

train_pos.to_csv('positif-training.csv', index=False, encoding='utf-8')
test_pos.to_csv('positif-test.csv', index=False, encoding='utf-8')

train_neu.to_csv('netral-training.csv', index=False, encoding='utf-8')
test_neu.to_csv('netral-test.csv', index=False, encoding='utf-8')

train_neg.to_csv('negatif-training.csv', index=False, encoding='utf-8')
test_neg.to_csv('negatif-test.csv', index=False, encoding='utf-8')
print("[V] Berhasil memisahkan data menjadi file training dan test untuk masing-masing kelas")

df_training = pd.concat([train_pos, train_neu, train_neg], ignore_index=True)
df_training = df_training.sample(frac=1, random_state=42).reset_index(drop=True)

df_test = pd.concat([test_pos, test_neu, test_neg], ignore_index=True)
df_test = df_test.sample(frac=1, random_state=42).reset_index(drop=True)

df_training.to_csv('training.csv', index=False, encoding='utf-8')
df_test.to_csv('test.csv', index=False, encoding='utf-8')

print("\n[V] SELESAI! Data berhasil digabungkan:")
print(f"-> training.csv berjumlah: {len(df_training)} baris (80%)")
print(f"-> test.csv berjumlah: {len(df_test)} baris (20%)")