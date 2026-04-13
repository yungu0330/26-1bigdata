import pandas as pd
from collections import Counter
from itertools import combinations

from preprocess_utils import get_stopwords

# =========================================
# 데이터 불러오기
# =========================================
df = pd.read_csv("output/job_text_filtered.csv")

co_stopwords = get_stopwords("cooccurrence")

# =========================================
# 문자열 -> 리스트 + 불용어 제거
# =========================================
df["content_words"] = df["content_words_str"].fillna("").apply(
    lambda x: [
        w.strip() for w in x.split(",")
        if w.strip() != "" and w.strip() not in co_stopwords and len(w.strip()) > 1
    ]
)

# =========================================
# 전체 공기어
# =========================================
pair_counter = Counter()

for words in df["content_words"]:
    unique_words = sorted(set(words))
    if len(unique_words) >= 2:
        for pair in combinations(unique_words, 2):
            pair_counter[pair] += 1

filtered_pairs = [(pair, freq) for pair, freq in pair_counter.items() if freq >= 3]
filtered_pairs = sorted(filtered_pairs, key=lambda x: x[1], reverse=True)
top_pairs = filtered_pairs[:30]

print("\n[전체 공기어 상위 30개]")
for pair, freq in top_pairs:
    print(pair, freq)

result_df = pd.DataFrame(
    [(w1, w2, freq) for (w1, w2), freq in top_pairs],
    columns=["word1", "word2", "freq"]
)

result_df.to_csv("output/top_cooccurrence_overall.csv", index=False, encoding="utf-8-sig")
print("\n저장 완료: output/top_cooccurrence_overall.csv")

# =========================================
# 화자별 공기어
# =========================================
speaker_rows = []

for speaker in df["speaker"].unique():
    sub = df[df["speaker"] == speaker]
    speaker_counter = Counter()

    for words in sub["content_words"]:
        unique_words = sorted(set(words))
        if len(unique_words) >= 2:
            for pair in combinations(unique_words, 2):
                speaker_counter[pair] += 1

    speaker_filtered = [(pair, freq) for pair, freq in speaker_counter.items() if freq >= 2]
    speaker_filtered = sorted(speaker_filtered, key=lambda x: x[1], reverse=True)

    print(f"\n[{speaker} 화자 공기어 상위 30개]")
    for (w1, w2), freq in speaker_filtered[:30]:
        print((w1, w2), freq)
        speaker_rows.append([speaker, w1, w2, freq])

speaker_df = pd.DataFrame(
    speaker_rows,
    columns=["speaker", "word1", "word2", "freq"]
)

speaker_df.to_csv("output/top_cooccurrence_by_speaker.csv", index=False, encoding="utf-8-sig")

print("\n[화자별 공기어 상위 30개 저장 완료]")
print("저장 파일: output/top_cooccurrence_by_speaker.csv")