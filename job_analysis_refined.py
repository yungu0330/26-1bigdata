import os
import pandas as pd
from collections import Counter

from preprocess_utils import (
    clean_text,
    extract_refined_nouns,
    extract_content_text,
    get_stopwords,
)

# =========================================
# 환경 설정 및 데이터 로드
# =========================================
INPUT_PATH = "data/job_text.csv"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

common_stopwords = get_stopwords("common")

# =========================================
# 텍스트 정제
# =========================================
df["clean_text"] = df["text"].apply(clean_text)

# =========================================
# 정제 명사 / 내용어 텍스트 생성
# =========================================
df["refined_nouns"] = df["clean_text"].apply(
    lambda x: extract_refined_nouns(x, stopwords=common_stopwords, min_len=2)
)
df["noun_count"] = df["refined_nouns"].apply(len)

df["content_text"] = df["clean_text"].apply(
    lambda x: extract_content_text(x, stopwords=common_stopwords, min_len=2)
)

# =========================================
# 화자별 기본 통계
# =========================================
speaker_stats = df.groupby("speaker")["noun_count"].agg(["count", "sum", "mean"]).reset_index()
speaker_stats.columns = ["speaker", "sentence_count", "total_nouns", "mean_nouns_per_sentence"]
speaker_stats.to_csv(f"{OUTPUT_DIR}/speaker_refined_stats.csv", index=False, encoding="utf-8-sig")

# =========================================
# 전체 고빈도 명사
# =========================================
all_nouns = [n for sublist in df["refined_nouns"] for n in sublist]
top_nouns_overall = pd.DataFrame(Counter(all_nouns).most_common(50), columns=["noun", "freq"])
top_nouns_overall.to_csv(f"{OUTPUT_DIR}/top_nouns_overall_refined.csv", index=False, encoding="utf-8-sig")

# =========================================
# 화자별 고빈도 명사
# =========================================
speaker_top_nouns = []
for speaker in df["speaker"].unique():
    sp_nouns = [n for sublist in df[df["speaker"] == speaker]["refined_nouns"] for n in sublist]
    top_30 = Counter(sp_nouns).most_common(30)
    for noun, freq in top_30:
        speaker_top_nouns.append([speaker, noun, freq])

df_speaker_top = pd.DataFrame(speaker_top_nouns, columns=["speaker", "noun", "freq"])
df_speaker_top.to_csv(f"{OUTPUT_DIR}/top_nouns_by_speaker_refined.csv", index=False, encoding="utf-8-sig")

# =========================================
# 임베딩 및 특징어 분석용 표준 입력 저장
# =========================================
df.to_csv(f"{OUTPUT_DIR}/job_text_refined_for_embedding.csv", index=False, encoding="utf-8-sig")

print("✅ 정제 및 분석이 완료되었습니다.")
print("저장 파일:")
print("- speaker_refined_stats.csv")
print("- top_nouns_overall_refined.csv")
print("- top_nouns_by_speaker_refined.csv")
print("- job_text_refined_for_embedding.csv")