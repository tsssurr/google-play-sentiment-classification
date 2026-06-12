import pandas as pd
import re
import os
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

stemmer = StemmerFactory().create_stemmer()
stopword = StopWordRemoverFactory().create_stop_word_remover()

try:
    # Mendapatkan path absolut dari folder 'main'
    MODULE_DIR = os.path.dirname(os.path.abspath(__file__)) # folder: main/src/module
    MAIN_DIR = os.path.dirname(os.path.dirname(MODULE_DIR)) # folder: main
    
    # Membangun path absolut untuk file kamus
    colloquial_path = os.path.join(MAIN_DIR, 'dictionary', 'colloquial-indonesian-lexicon', 'colloquial-indonesian-lexicon.csv')
    additional_path = os.path.join(MAIN_DIR, 'dictionary', 'additional-word-dictionary', 'additional.csv')

    df_colloquial = pd.read_csv(colloquial_path)
    main_dic = dict(zip(df_colloquial['slang'], df_colloquial['formal']))

    df_additional = pd.read_csv(additional_path)
    additional_dic = dict(zip(df_additional['slang'], df_additional['formal']))
    
    final_dic = main_dic.copy()
    final_dic.update(additional_dic)
except FileNotFoundError as e:
    print(f"File kamus tidak ditemukan: {e}")
    final_dic = {}

def text_normalizer(text):
    words = text.split()
    normalized_words = [final_dic.get(word, word) for word in words]
    return ' '.join(normalized_words)

def pipeline_preprocessing(raw_text):
    # 1. Case Folding
    text = raw_text.lower()
    
    # 2. Cleansing 
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Normalisasi 
    text = text_normalizer(text)
    
    # 4. Stopword Removal
    text = stopword.remove(text)
    
    # 5. Stemming
    clean_text = stemmer.stem(text)
    
    return clean_text

# Test
# df_reviews = pd.read_csv('dataset/dataset_id.dana_raw.csv')
# df_reviews['teks_bersih'] = df_reviews['content'].apply(pipeline_preprocessing)
# print(df_reviews.head())

# if df_reviews is not None:
#     output_dir = "dataset"
#     os.makedirs(output_dir, exist_ok=True)
#     nama_file = os.path.join(output_dir, f"dataset.csv")
#     df_reviews.to_csv(nama_file, index=False, encoding='utf-8')