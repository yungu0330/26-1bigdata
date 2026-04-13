import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 데이터 불러오기
df = pd.read_csv("output/job_text_filtered.csv")

# 사전학습 문장 임베딩 모델
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 1) 원문 기반 clean_text
sentences_clean = df["clean_text"].fillna("").astype(str).tolist()
valid_idx_clean = [i for i, s in enumerate(sentences_clean) if s.strip() != ""]

df_clean = df.iloc[valid_idx_clean].reset_index(drop=True)
sentences_clean = [sentences_clean[i] for i in valid_idx_clean]

vectors_clean = model.encode(sentences_clean)
np.save("output/sentence_vectors_clean.npy", vectors_clean)
df_clean.to_csv("output/job_text_filtered_for_embedding_clean.csv", index=False, encoding="utf-8-sig")

# 2) 내용어 기반 content_text
sentences_content = df["content_text"].fillna("").astype(str).tolist()
valid_idx_content = [i for i, s in enumerate(sentences_content) if s.strip() != ""]

df_content = df.iloc[valid_idx_content].reset_index(drop=True)
sentences_content = [sentences_content[i] for i in valid_idx_content]

vectors_content = model.encode(sentences_content)
np.save("output/sentence_vectors_content.npy", vectors_content)
df_content.to_csv("output/job_text_filtered_for_embedding_content.csv", index=False, encoding="utf-8-sig")

print("clean_text 벡터 shape:", vectors_clean.shape)
print("content_text 벡터 shape:", vectors_content.shape)

# 예시 유사도
if len(vectors_clean) >= 2:
    sim_clean = cosine_similarity([vectors_clean[0]], [vectors_clean[1]])[0][0]
    print("clean_text 1번-2번 문장 유사도:", sim_clean)

if len(vectors_content) >= 2:
    sim_content = cosine_similarity([vectors_content[0]], [vectors_content[1]])[0][0]
    print("content_text 1번-2번 문장 유사도:", sim_content)