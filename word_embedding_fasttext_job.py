import os
import itertools
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from preprocess_utils import parse_list_cell, get_stopwords

# =========================================
# 설정
# =========================================
INPUT_CSV = "output/job_text_refined_for_embedding.csv"
VEC_PATH = "model/cc.ko.300.vec"
OUTPUT_DIR = "output/outputwordembedding"

TOP_K_KEYWORDS = 5
TOP_N_SENTENCE_PAIRS = 20
MIN_WORD_LEN = 2
INCLUDE_SAME_WORD_PAIRS = False

embedding_stopwords = get_stopwords("embedding")

MANUAL_KEYWORDS = {
    "Job": ["마음", "생각", "고통", "죽음", "불의"],
    "Friends": ["지혜", "불의", "악인", "재난", "잘못"],
    "Elihu": ["정의", "지혜", "생명", "지식", "구름"],
    "God": ["바다", "새끼", "들소", "구름", "번개"],
}

# =========================================
# 유틸 함수
# =========================================
def ensure_output_dir(path):
    os.makedirs(path, exist_ok=True)

def cosine_similarity(vec1, vec2):
    denom = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if denom == 0:
        return np.nan
    return float(np.dot(vec1, vec2) / denom)

def normalize_word(word):
    return str(word).strip()

def is_valid_word(word):
    word = normalize_word(word)
    if len(word) < MIN_WORD_LEN:
        return False
    if word in embedding_stopwords:
        return False
    if word.isdigit():
        return False
    return True

def read_target_words(df):
    speaker_counters = defaultdict(Counter)
    all_words = set()

    for _, row in df.iterrows():
        speaker = str(row["speaker"])
        words = parse_list_cell(row["refined_nouns"])
        if not words:
            words = [w for w in str(row["content_text"]).split() if w.strip()]

        cleaned = []
        for w in words:
            w = normalize_word(w)
            if is_valid_word(w):
                cleaned.append(w)

        speaker_counters[speaker].update(cleaned)
        all_words.update(cleaned)

    for words in MANUAL_KEYWORDS.values():
        for w in words:
            w = normalize_word(w)
            if is_valid_word(w):
                all_words.add(w)

    for text in df["content_text"].fillna("").astype(str):
        for w in text.split():
            w = normalize_word(w)
            if is_valid_word(w):
                all_words.add(w)

    return speaker_counters, all_words

def load_selected_vectors(vec_path, target_words):
    vectors = {}

    with open(vec_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        if len(header) < 2 or not header[0].isdigit() or not header[1].isdigit():
            raise ValueError(".vec 파일 첫 줄 형식이 올바르지 않습니다.")

        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) <= 2:
                continue

            word = parts[0]
            if word not in target_words:
                continue

            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
                vectors[word] = vector
            except ValueError:
                continue

    print(f"[loaded vectors] {len(vectors)} / {len(target_words)} words")
    return vectors

def select_keywords_by_speaker(speaker_counters, vectors, top_k=5):
    rows = []
    selected = {}

    for speaker, counter in speaker_counters.items():
        chosen = []
        chosen_set = set()

        manual = MANUAL_KEYWORDS.get(speaker, [])
        for w in manual:
            w = normalize_word(w)
            if not is_valid_word(w):
                continue

            freq = counter[w]
            rows.append({
                "speaker": speaker,
                "word": w,
                "frequency": int(freq),
                "in_vocab": w in vectors,
                "selection_type": "manual"
            })

            if w in vectors and w not in chosen_set:
                chosen.append(w)
                chosen_set.add(w)

        selected[speaker] = chosen[:top_k]

    return pd.DataFrame(rows), selected

def build_word_similarity_table(selected_keywords, speaker_counters, vectors):
    rows = []
    items = []

    for speaker, words in selected_keywords.items():
        for w in words:
            items.append((speaker, w, speaker_counters[speaker][w]))

    for (spk1, w1, f1), (spk2, w2, f2) in itertools.combinations(items, 2):
        if not INCLUDE_SAME_WORD_PAIRS and w1 == w2:
            continue

        sim = cosine_similarity(vectors[w1], vectors[w2])
        rows.append({
            "speaker_1": spk1,
            "word_1": w1,
            "freq_1": int(f1),
            "speaker_2": spk2,
            "word_2": w2,
            "freq_2": int(f2),
            "similarity": sim
        })

    return pd.DataFrame(rows).sort_values("similarity", ascending=False).reset_index(drop=True)

def build_speaker_keyword_centroids(selected_keywords, vectors):
    centroids = {}
    for speaker, words in selected_keywords.items():
        valid_vecs = [vectors[w] for w in words if w in vectors]
        if valid_vecs:
            centroids[speaker] = np.mean(valid_vecs, axis=0)
    return centroids

def centroid_similarity_matrix(centroids):
    speakers = list(centroids.keys())
    matrix = []

    for s1 in speakers:
        row = []
        for s2 in speakers:
            row.append(cosine_similarity(centroids[s1], centroids[s2]))
        matrix.append(row)

    return pd.DataFrame(matrix, index=speakers, columns=speakers)

def sentence_vector_from_fasttext(text, vectors, dim):
    words = [w.strip() for w in str(text).split() if w.strip()]
    words = [w for w in words if is_valid_word(w)]
    valid = [vectors[w] for w in words if w in vectors]

    if not valid:
        return np.zeros(dim, dtype=np.float32), 0

    return np.mean(valid, axis=0).astype(np.float32), len(valid)

def build_sentence_vectors(df, vectors):
    dim = len(next(iter(vectors.values())))
    sentence_vecs = []
    token_hits = []

    for _, row in df.iterrows():
        base_text = row["content_text"]
        vec, hit = sentence_vector_from_fasttext(base_text, vectors, dim)
        sentence_vecs.append(vec)
        token_hits.append(hit)

    sentence_matrix = np.vstack(sentence_vecs)
    out_df = df.copy()
    out_df["fasttext_token_hits"] = token_hits
    out_df["has_fasttext_vector"] = out_df["fasttext_token_hits"] > 0
    return out_df, sentence_matrix

def top_cross_speaker_sentence_pairs(df, sentence_matrix, top_n=20):
    rows = []
    valid_idx = df.index[df["has_fasttext_vector"]].tolist()

    for i_pos, i in enumerate(valid_idx):
        for j in valid_idx[i_pos + 1:]:
            spk_i = df.at[i, "speaker"]
            spk_j = df.at[j, "speaker"]

            if spk_i == spk_j:
                continue

            sim = cosine_similarity(sentence_matrix[i], sentence_matrix[j])
            rows.append({
                "speaker_1": spk_i,
                "chapter_1": int(df.at[i, "chapter"]),
                "verse_1": int(df.at[i, "verse"]),
                "text_1": df.at[i, "text"],
                "speaker_2": spk_j,
                "chapter_2": int(df.at[j, "chapter"]),
                "verse_2": int(df.at[j, "verse"]),
                "text_2": df.at[j, "text"],
                "similarity": sim
            })

    return (
        pd.DataFrame(rows)
        .sort_values("similarity", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

def save_keyword_rows(selected_keywords, speaker_counters):
    keyword_rows = []
    for speaker, words in selected_keywords.items():
        for rank, word in enumerate(words, start=1):
            keyword_rows.append({
                "speaker": speaker,
                "rank": rank,
                "word": word,
                "frequency": int(speaker_counters[speaker][word])
            })
    return pd.DataFrame(keyword_rows)

# =========================================
# 실행
# =========================================
def main():
    ensure_output_dir(OUTPUT_DIR)

    df = pd.read_csv(INPUT_CSV)

    required_cols = {"chapter", "verse", "speaker", "text", "refined_nouns", "content_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {missing}")

    speaker_counters, target_words = read_target_words(df)
    vectors = load_selected_vectors(VEC_PATH, target_words)
    if not vectors:
        raise ValueError("불러온 벡터가 없습니다.")

    keyword_pool_df, selected_keywords = select_keywords_by_speaker(
        speaker_counters=speaker_counters,
        vectors=vectors,
        top_k=TOP_K_KEYWORDS
    )

    keyword_pool_df.to_csv(
        os.path.join(OUTPUT_DIR, "selected_keywords_by_speaker.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    save_keyword_rows(selected_keywords, speaker_counters).to_csv(
        os.path.join(OUTPUT_DIR, "speaker_representative_keywords_fasttext.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    word_sim_df = build_word_similarity_table(selected_keywords, speaker_counters, vectors)
    word_sim_df.to_csv(
        os.path.join(OUTPUT_DIR, "word_similarity_results_fasttext.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    speaker_centroids = build_speaker_keyword_centroids(selected_keywords, vectors)
    speaker_keyword_sim = centroid_similarity_matrix(speaker_centroids)
    speaker_keyword_sim.to_csv(
        os.path.join(OUTPUT_DIR, "speaker_keyword_embedding_similarity.csv"),
        encoding="utf-8-sig"
    )

    sentence_df, sentence_matrix = build_sentence_vectors(df, vectors)
    sentence_df.to_csv(
        os.path.join(OUTPUT_DIR, "job_text_with_fasttext_sentence_info.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    np.save(os.path.join(OUTPUT_DIR, "sentence_vectors_fasttext.npy"), sentence_matrix)

    valid_sentence_df = sentence_df[sentence_df["has_fasttext_vector"]].copy()
    sentence_centroids = {}

    for speaker, group in valid_sentence_df.groupby("speaker"):
        idx = group.index.tolist()
        sentence_centroids[speaker] = np.mean(sentence_matrix[idx], axis=0)

    speaker_sentence_sim = centroid_similarity_matrix(sentence_centroids)
    speaker_sentence_sim.to_csv(
        os.path.join(OUTPUT_DIR, "speaker_sentence_similarity_fasttext.csv"),
        encoding="utf-8-sig"
    )

    top_pairs_df = top_cross_speaker_sentence_pairs(
        sentence_df,
        sentence_matrix,
        top_n=TOP_N_SENTENCE_PAIRS
    )
    top_pairs_df.to_csv(
        os.path.join(OUTPUT_DIR, "top_cross_speaker_sentence_pairs_fasttext.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\n분석 완료")

if __name__ == "__main__":
    main()