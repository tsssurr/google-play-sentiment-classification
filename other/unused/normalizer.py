import pandas as pd

df_colloquial = pd.read_csv('main/dictionary/colloquial-indonesian-lexicon/colloquial-indonesian-lexicon.csv')
main_dic = dict(zip(df_colloquial['slang'], df_colloquial['formal']))

df_additional = pd.read_csv('main/dictionary/additional-word-dictionary/additional.csv')
additional_dic = dict(zip(df_additional['slang'], df_additional['formal']))

final_dic = main_dic.copy()
final_dic.update(additional_dic)

def text_normalizer(text):
    words = text.split()
    normalized_words = [final_dic.get(word, word) for word in words]
    return ' '.join(normalized_words)

raw_text = "sya ska bgt"
normalized_text = text_normalizer(raw_text)
print(normalized_text)