import pandas as pd
from google_play_scraper import reviews, Sort
from sklearn.model_selection import train_test_split
import time

# ==========================================
# 1. KONFIGURASI PARAMETER
# ==========================================
# Daftar App ID (Pilih aplikasi besar untuk mendapatkan volume ulasan yang banyak)
APP_PACKAGES = [
    'com.tokopedia.tkpd', 'com.shopee.id', 
    'com.gojek.app', 'id.dana',
    'com.whatsapp', 'com.instagram.android',
    'com.mobile.legends', 'com.gryphline.endfield.gp',
    'com.canva.editor', 'com.ilovepdf.www', 
    'com.lemon.lvoverseas', 'cn.wps.moffice_eng'
]

TARGET_PER_CLASS = 4000
MIN_WORD_COUNT = 5

POS_KEYWORDS = [
    'cepat', 'mudah', 'bantu', 'rapi',
    'ui', 'responsif', 'bagus', 'lancar',
    'keren', 'mantap', 'terbaik', 'puas', 
    'mantap', 'good'
]
NEG_KEYWORDS = [
    'bug', 'error', 'keluar sendiri', 'lemot',
    'berat', 'iklan', 'update', 'macet', 
    'force close', 'lambat', 'jelek', 'kecewa', 
    'sampah', 'susah',
]
NEU_KEYWORDS = [
    'tambah', 'saran', 'mungkin', 'lumayan', 
    'coba', 'ke depannya', 'standar', 'biasa', 
    'oke', 'fitur baru', 'tengah'
]

def auto_label(review_text):
    text_lower = str(review_text).lower()
    has_pos = any(word in text_lower for word in POS_KEYWORDS)
    has_neg = any(word in text_lower for word in NEG_KEYWORDS)
    has_neu = any(word in text_lower for word in NEU_KEYWORDS)
    
    # Syarat mutlak: tidak boleh ada tumpang tindih kata kunci
    if has_pos and not has_neg and not has_neu: return 'Positif'
    elif has_neg and not has_pos and not has_neu: return 'Negatif'
    elif has_neu and not has_pos and not has_neg: return 'Netral'
    return None

data_terkumpul = {'Positif': [], 'Negatif': [], 'Netral': []}
seen_reviews = set() # Untuk mencegah duplikasi data

print(f"Memulai proses scraping dengan target TEPAT {TARGET_PER_CLASS} per kelas...\n")

for app in APP_PACKAGES:
    # Cek apakah semua target sudah terpenuhi sebelum memproses aplikasi baru
    if all(len(v) == TARGET_PER_CLASS for v in data_terkumpul.values()):
        break
        
    print(f"Mengambil data dari: {app}...")
    try:
        # Ambil data kombinasi Paling Relevan dan Terbaru (total 10.000 per app)
        app_reviews = []
        res_rel, _ = reviews(app, lang='id', country='id', sort=Sort.MOST_RELEVANT, count=5000)
        res_new, _ = reviews(app, lang='id', country='id', sort=Sort.NEWEST, count=5000)
        app_reviews.extend(res_rel)
        app_reviews.extend(res_new)
        
        for review in app_reviews:
            rev_id = review['reviewId']
            content = review['content']
            
            # Lewati jika ulasan sudah pernah diproses (duplikat)
            if rev_id in seen_reviews:
                continue
            seen_reviews.add(rev_id)
            
            # Filter 1: Panjang kata
            if len(str(content).split()) < MIN_WORD_COUNT:
                continue
                
            # Filter 2: Pelabelan
            label = auto_label(content)
            
            # Filter 3: Masukkan HANYA jika kuota kelas tersebut belum mencapai 3000
            if label and len(data_terkumpul[label]) < TARGET_PER_CLASS:
                data_terkumpul[label].append(content)
                
            # Berhenti instan jika di tengah loop kuota sudah pas 3000 untuk semua kelas
            if all(len(v) == TARGET_PER_CLASS for v in data_terkumpul.values()):
                print("\n[SUKSES] Seluruh kelas telah mencapai target tepat 3000 data!")
                break
                
        time.sleep(1)
        
        # Tampilkan progres setelah satu aplikasi selesai diproses
        print(f"Progres: Positif ({len(data_terkumpul['Positif'])}/{TARGET_PER_CLASS}) | " 
              f"Negatif ({len(data_terkumpul['Negatif'])}/{TARGET_PER_CLASS}) | "
              f"Netral ({len(data_terkumpul['Netral'])}/{TARGET_PER_CLASS})")
              
    except Exception as e:
        print(f"Gagal memproses {app}: {e}")

# Cek apakah setelah semua aplikasi diproses data masih ada yang kurang
syarat_terpenuhi = True
for sentiment, items in data_terkumpul.items():
    if len(items) < TARGET_PER_CLASS:
        print(f"PERINGATAN: Kelas {sentiment} hanya terkumpul {len(items)}. Tambahkan lebih banyak aplikasi di APP_PACKAGES!")
        syarat_terpenuhi = False

if syarat_terpenuhi:
    # Gabungkan menjadi DataFrame
    df_final = pd.DataFrame({
        'content': data_terkumpul['Positif'] + data_terkumpul['Negatif'] + data_terkumpul['Netral'],
        'label': ['Positif'] * TARGET_PER_CLASS + 
                 ['Negatif'] * TARGET_PER_CLASS + 
                 ['Netral']  * TARGET_PER_CLASS
    })

    print("\nMelakukan pemisahan Train & Test (80:20)...")
    
    X = df_final['content']
    y = df_final['label']
    
    # Split data menggunakan stratify agar komposisi 80:20 terjaga seimbang antar kelas
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    df_train = pd.DataFrame({'content': X_train, 'label': y_train})
    df_test = pd.DataFrame({'content': X_test, 'label': y_test})
    
    df_final.to_csv('dataset_lengkap_terlabel.csv', index=False)
    df_train.to_csv('data_train.csv', index=False)
    df_test.to_csv('data_test.csv', index=False)
    
    print("\nSELESAI! File CSV telah berhasil dibuat.")
    print("Distribusi Data Final:")
    print(df_final['label'].value_counts())
else:
    print(f"\nPROSES EXPORT DIBATALKAN: Syarat mutlak tepat {TARGET_PER_CLASS} data per kelas belum terpenuhi. Silakan tambahkan target aplikasi.")