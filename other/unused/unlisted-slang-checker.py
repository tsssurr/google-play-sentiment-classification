import pandas as pd
import re
from collections import Counter

FILE_ULASAN = 'dataset/training/preprocessed-training.csv'
KOLOM_TEKS = 'content'
FILE_COLLOQUIAL = 'main/dictionary/colloquial-indonesian-lexicon/colloquial-indonesian-lexicon.csv'

print("Memulai proses ekstraksi kata...")

df_ulasan = pd.read_csv(FILE_ULASAN)
df_colloquial = pd.read_csv(FILE_COLLOQUIAL)

kata_slang_dikenal = set(df_colloquial['slang'].astype(str).tolist())

def tokenisasi_bersih(teks):
    if pd.isna(teks):
        return []
    teks = str(teks).lower()              
    teks = re.sub(r'[^a-z\s]', '', teks)  
    return teks.split()                   

semua_kata = []
for ulasan in df_ulasan[KOLOM_TEKS]:
    semua_kata.extend(tokenisasi_bersih(ulasan))

hitungan_kata = Counter(semua_kata)

kandidat_kata_baru = []
for kata, frekuensi in hitungan_kata.items():
    if kata not in kata_slang_dikenal:
        kandidat_kata_baru.append({
            'kata_kandidat': kata, 
            'frekuensi_muncul': frekuensi
        })

df_hasil = pd.DataFrame(kandidat_kata_baru)

if not df_hasil.empty:
    df_hasil = df_hasil.sort_values(by='frekuensi_muncul', ascending=False).reset_index(drop=True)
    
    nama_file_output = 'hasil.csv'
    df_hasil.to_csv(nama_file_output, index=False)
else:
    print("Tidak ada kata baru yang ditemukan.")