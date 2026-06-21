import pandas as pd
import re
import os
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

stemmer = StemmerFactory().create_stemmer()
stopword = StopWordRemoverFactory().create_stop_word_remover()

try:
    MODULE_DIR = os.path.dirname(os.path.abspath(__file__)) 
    MAIN_DIR = os.path.dirname(os.path.dirname(MODULE_DIR)) 
   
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
    text = raw_text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = text_normalizer(text)
    text = stopword.remove(text)
    clean_text = stemmer.stem(text)
    return clean_text