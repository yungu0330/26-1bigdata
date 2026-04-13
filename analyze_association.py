import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# 1. 정제된 데이터 로드
df = pd.read_csv('output/job_text_refined_for_embedding.csv')

def get_top_bigrams(corpus, n=None):
    # 2개 단어 조합(Bigram) 추출 설정
    vec = CountVectorizer(ngram_range=(2, 2)).fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq = sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:n]

# 2. 화자별 연관 단어(Bigram) 추출
speaker_bigrams = []
for speaker in df['speaker'].unique():
    # 해당 화자의 내용어(content_text) 추출
    corpus = df[df['speaker'] == speaker]['content_text'].fillna("").tolist()
    if corpus:
        top_bi = get_top_bigrams(corpus, n=10)
        for bi, freq in top_bi:
            speaker_bigrams.append([speaker, bi, freq])

# 3. 결과 저장
df_bigram = pd.DataFrame(speaker_bigrams, columns=['speaker', 'bigram', 'freq'])
df_bigram.to_csv('output/speaker_word_association.csv', index=False, encoding='utf-8-sig')

print("✅ 화자별 단어 연관관계 분석이 완료되었습니다.")