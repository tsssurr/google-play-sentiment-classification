import pandas as pd
import re
import os
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.StopWordRemover.StopWordRemover import StopWordRemover
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary

# Inisialisasi Stemmer Sastrawi untuk mengubah kata berimbuhan menjadi kata dasar
stemmer = StemmerFactory().create_stemmer()

# Inisialisasi Stopword Remover Sastrawi
stopword_factory = StopWordRemoverFactory()
stopwords = stopword_factory.get_stop_words()

# Daftar kata negasi yang tidak boleh dihapus agar makna kalimat tidak berubah
negation_words = ['tidak', 'bukan', 'belum', 'jangan', 'tak', 'tiada', 'nggak', 'enggak', 'kurang']

# Menghapus kata negasi dari daftar stopword Sastrawi
for word in negation_words:
    if word in stopwords:
        stopwords.remove(word)

# Membuat objek stopword remover baru dengan daftar stopword yang sudah dimodifikasi
dictionary = ArrayDictionary(stopwords)
stopword = StopWordRemover(dictionary)

# Blok ini bertujuan untuk memuat kamus konversi kata slang atau tidak baku menjadi kata baku atau formal
try:
    MODULE_DIR = os.path.dirname(os.path.abspath(__file__)) 
    MAIN_DIR = os.path.dirname(os.path.dirname(MODULE_DIR)) 
   
    # Path ke file CSV yang berisi mapping kata slang ke formal
    colloquial_path = os.path.join(MAIN_DIR, 'dictionary', 'colloquial-indonesian-lexicon', 'colloquial-indonesian-lexicon.csv')
    additional_path = os.path.join(MAIN_DIR, 'dictionary', 'additional-word-dictionary', 'additional.csv')

    # Memuat dataset kamus utama
    df_colloquial = pd.read_csv(colloquial_path)
    main_dic = dict(zip(df_colloquial['slang'], df_colloquial['formal']))

    # Memuat dataset kamus tambahan
    df_additional = pd.read_csv(additional_path)
    additional_dic = dict(zip(df_additional['slang'], df_additional['formal']))
    
    # Menggabungkan kedua kamus ke dalam satu variabel
    final_dic = main_dic.copy()
    final_dic.update(additional_dic)
except FileNotFoundError as e:
    print(f"File kamus tidak ditemukan: {e}")
    final_dic = {}

def text_normalizer(text):
    words = text.split()
    # Ganti kata dengan bentuk formalnya jika ada di kamus, jika tidak biarkan apa adanya
    normalized_words = [final_dic.get(word, word) for word in words]
    return ' '.join(normalized_words)

# Fungsi utama pipeline preprocessing teks yang menjalankan:
def pipeline_preprocessing(raw_text):
    # Case Folding (Mengubah seluruh isi ulasan menjadi lowercase)
    text = raw_text.lower()
    
    # Cleansing (Ulasan hanya menyisakan huruf alfabet dan spasi)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Normalisasi Kata (Kata slang atau kata kata yang disingkat diubah menjadi bentuk aslinya atau bentuk formal)
    text = text_normalizer(text)
    
    # Stopword Removal (Menghilangkan kata tidak bermakna dalam teks ulasan)
    text = stopword.remove(text)
    
    # Stemming (Mengubah kata berimbuhan menjadi kata dasar)
    clean_text = stemmer.stem(text)
    
    return clean_text