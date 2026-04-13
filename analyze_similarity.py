import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def calc_similarity_matrix(df, vectors, mode_name):
    speakers = df["speaker"].tolist()
    unique_speakers = sorted(df["speaker"].unique())

    results = []

    for spk1 in unique_speakers:
        idx1 = [i for i, s in enumerate(speakers) if s == spk1]
        vec1 = vectors[idx1]

        for spk2 in unique_speakers:
            idx2 = [i for i, s in enumerate(speakers) if s == spk2]
            vec2 = vectors[idx2]

            sim_matrix = cosine_similarity(vec1, vec2)
            mean_sim = sim_matrix.mean()

            results.append([spk1, spk2, mean_sim, mode_name])

    return pd.DataFrame(results, columns=["speaker_1", "speaker_2", "mean_similarity", "mode"])

# 1) clean_text 기반
df_clean = pd.read_csv("output/job_text_filtered_for_embedding_clean.csv")
vectors_clean = np.load("output/sentence_vectors_clean.npy")
result_clean = calc_similarity_matrix(df_clean, vectors_clean, "clean_text")

# 2) content_text 기반
df_content = pd.read_csv("output/job_text_filtered_for_embedding_content.csv")
vectors_content = np.load("output/sentence_vectors_content.npy")
result_content = calc_similarity_matrix(df_content, vectors_content, "content_text")

# 결과 합치기
result_df = pd.concat([result_clean, result_content], ignore_index=True)
result_df.to_csv("output/speaker_similarity_matrix_compare.csv", index=False, encoding="utf-8-sig")

print(result_df)