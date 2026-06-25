import pandas as pd
import re
import os
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.StopWordRemover.StopWordRemover import StopWordRemover
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary

stemmer = StemmerFactory().create_stemmer()

stopword_factory = StopWordRemoverFactory()
stopwords = stopword_factory.get_stop_words()
negation_words = ['tidak', 'bukan', 'belum', 'jangan', 'tak', 'tiada', 'nggak', 'enggak', 'kurang']
for word in negation_words:
    if word in stopwords:
        stopwords.remove(word)
dictionary = ArrayDictionary(stopwords)
stopword = StopWordRemover(dictionary)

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