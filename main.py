import os
import pandas as pd
from collections import Counter

from preprocess_utils import (
    clean_text,
    extract_tokens,
    extract_nouns,
    extract_pos,
    extract_content_words,
    extract_refined_nouns,
    get_stopwords,
)

# =========================================
# 경로 설정
# =========================================
INPUT_PATH = "data/job_text.csv"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================
# 데이터 로드
# =========================================
df = pd.read_csv(INPUT_PATH)

print("데이터 미리보기")
print(df.head())
print("\n컬럼 정보")
print(df.columns)
print("\n화자 분포")
print(df["speaker"].value_counts())

# =========================================
# 공통 전처리
# =========================================
common_stopwords = get_stopwords("common")

df["text"] = df["text"].astype(str)
df["clean_text"] = df["text"].apply(clean_text)

# =========================================
# 어절 수 계산
# =========================================
df["eojeol_list"] = df["clean_text"].str.split()
df["eojeol_count"] = df["eojeol_list"].apply(len)

print("\n전체 문장 수:", len(df))
print("전체 어절 수:", df["eojeol_count"].sum())
print("문장당 평균 어절 수:", round(df["eojeol_count"].mean(), 2))

speaker_basic = df.groupby("speaker")["eojeol_count"].agg(["count", "sum", "mean"])
print("\n화자별 기본 통계")
print(speaker_basic)

speaker_basic.to_csv(f"{OUTPUT_DIR}/speaker_basic_stats.csv", encoding="utf-8-sig")

# =========================================
# 형태소 분석
# =========================================
df["tokens"] = df["clean_text"].apply(extract_tokens)
df["nouns"] = df["clean_text"].apply(extract_nouns)
df["pos"] = df["clean_text"].apply(extract_pos)

# =========================================
# 토큰 수 / 명사 수 계산
# =========================================
df["token_count"] = df["tokens"].apply(len)
df["noun_count"] = df["nouns"].apply(len)

token_noun_summary = df.groupby("speaker")[["token_count", "noun_count"]].agg(["sum", "mean"])
print("\n화자별 토큰/명사 통계")
print(token_noun_summary)

token_noun_summary.to_csv(f"{OUTPUT_DIR}/token_noun_summary_by_speaker.csv", encoding="utf-8-sig")

# =========================================
# 정제 명사 / 내용어
# =========================================
df["nouns_clean"] = df["clean_text"].apply(lambda x: extract_refined_nouns(x, stopwords=common_stopwords, min_len=2))

def build_content_words_from_pos(pos_tags):
    return extract_content_words(pos_tags, stopwords=common_stopwords, min_len=2)

df["content_words"] = df["pos"].apply(build_content_words_from_pos)
df["content_text"] = df["content_words"].apply(lambda x: " ".join(x))

# =========================================
# 짧은 문장 필터
# =========================================
# 이 필터는 일부 내용어 기반 분석용 보조 말뭉치임
df_filtered = df[(df["eojeol_count"] >= 7) & (df["token_count"] >= 8)].copy()

print("\n필터 전 문장 수:", len(df))
print("필터 후 문장 수:", len(df_filtered))

# =========================================
# 전체 고빈도 명사
# =========================================
all_nouns = sum(df["nouns_clean"], [])
overall_counter = Counter(all_nouns)
overall_top20 = pd.DataFrame(overall_counter.most_common(20), columns=["noun", "freq"])

print("\n전체 고빈도 명사 TOP 20")
print(overall_top20)

overall_top20.to_csv(f"{OUTPUT_DIR}/top_nouns_overall.csv", index=False, encoding="utf-8-sig")

# =========================================
# 화자별 고빈도 명사
# =========================================
rows = []
for speaker in df["speaker"].unique():
    nouns = sum(df[df["speaker"] == speaker]["nouns_clean"], [])
    counter = Counter(nouns)
    for noun, freq in counter.most_common(20):
        rows.append([speaker, noun, freq])

speaker_top20 = pd.DataFrame(rows, columns=["speaker", "noun", "freq"])
speaker_top20.to_csv(f"{OUTPUT_DIR}/top_nouns_by_speaker.csv", index=False, encoding="utf-8-sig")

print("\n화자별 고빈도 명사 저장 완료")

# =========================================
# 화자별 내용어 빈도 저장
# =========================================
content_rows = []
for speaker in df_filtered["speaker"].unique():
    words = sum(df_filtered[df_filtered["speaker"] == speaker]["content_words"], [])
    counter = Counter(words)
    for word, freq in counter.most_common(20):
        content_rows.append([speaker, word, freq])

content_top20 = pd.DataFrame(content_rows, columns=["speaker", "word", "freq"])
content_top20.to_csv(f"{OUTPUT_DIR}/top_content_words_by_speaker.csv", index=False, encoding="utf-8-sig")

# =========================================
# 문자열 컬럼 저장
# =========================================
df["tokens_str"] = df["tokens"].apply(lambda x: ",".join(x))
df["nouns_str"] = df["nouns"].apply(lambda x: ",".join(x))
df["content_words_str"] = df["content_words"].apply(lambda x: ",".join(x))

df_filtered["tokens_str"] = df_filtered["tokens"].apply(lambda x: ",".join(x))
df_filtered["nouns_str"] = df_filtered["nouns"].apply(lambda x: ",".join(x))
df_filtered["content_words_str"] = df_filtered["content_words"].apply(lambda x: ",".join(x))

# =========================================
# 저장
# =========================================
df.to_csv(f"{OUTPUT_DIR}/job_text_analyzed.csv", index=False, encoding="utf-8-sig")
df_filtered.to_csv(f"{OUTPUT_DIR}/job_text_filtered.csv", index=False, encoding="utf-8-sig")

print("\n모든 분석 완료")