import os
from collections import Counter, defaultdict
from math import log
import pandas as pd

from preprocess_utils import parse_list_cell, get_stopwords

# =========================================
# 설정
# =========================================
INPUT_CSV = "output/job_text_refined_for_embedding.csv"
OUTPUT_DIR = "output/speaker_distinctive_words"

MIN_WORD_LEN = 2
MIN_TOTAL_FREQ = 2
TOP_N = 30
ALPHA = 0.01

distinctive_stopwords = get_stopwords("distinctive")

# =========================================
# 유틸 함수
# =========================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def normalize_word(word: str) -> str:
    return str(word).strip()

def is_valid_word(word: str) -> bool:
    word = normalize_word(word)
    if len(word) < MIN_WORD_LEN:
        return False
    if word.isdigit():
        return False
    if word in distinctive_stopwords:
        return False
    return True

def get_tokens_from_row(row, mode: str):
    if mode == "nouns":
        words = parse_list_cell(row.get("refined_nouns", []))
    elif mode == "content":
        words = str(row.get("content_text", "")).split()
    else:
        raise ValueError("mode는 'nouns' 또는 'content' 여야 합니다.")

    return [normalize_word(w) for w in words if is_valid_word(w)]

def build_speaker_counters(df: pd.DataFrame, mode: str):
    speaker_counters = defaultdict(Counter)
    speaker_token_totals = Counter()
    global_counter = Counter()

    for _, row in df.iterrows():
        speaker = str(row["speaker"])
        tokens = get_tokens_from_row(row, mode)
        speaker_counters[speaker].update(tokens)
        speaker_token_totals[speaker] += len(tokens)
        global_counter.update(tokens)

    return speaker_counters, speaker_token_totals, global_counter

def compute_distinctive_words(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    speaker_counters, speaker_token_totals, global_counter = build_speaker_counters(df, mode)
    speakers = list(speaker_counters.keys())

    vocabulary = sorted([w for w, c in global_counter.items() if c >= MIN_TOTAL_FREQ])
    vocab_size = len(vocabulary)

    rows = []
    total_all_tokens = sum(speaker_token_totals.values())

    for speaker in speakers:
        speaker_total = speaker_token_totals[speaker]
        other_total = total_all_tokens - speaker_total
        speaker_counter = speaker_counters[speaker]

        other_counter = Counter()
        for other_speaker in speakers:
            if other_speaker == speaker:
                continue
            other_counter.update(speaker_counters[other_speaker])

        for word in vocabulary:
            a = speaker_counter[word]
            c = other_counter[word]
            total_freq = global_counter[word]

            p_speaker = (a + ALPHA) / (speaker_total + ALPHA * vocab_size)
            p_other = (c + ALPHA) / (other_total + ALPHA * vocab_size)

            log_odds = log(p_speaker / p_other)
            freq_ratio = p_speaker / p_other
            speaker_share = a / total_freq if total_freq > 0 else 0.0

            rows.append({
                "speaker": speaker,
                "word": word,
                "count_in_speaker": int(a),
                "count_in_others": int(c),
                "speaker_total_tokens": int(speaker_total),
                "other_total_tokens": int(other_total),
                "total_freq": int(total_freq),
                "speaker_relative_freq": p_speaker,
                "others_relative_freq": p_other,
                "log_odds": log_odds,
                "freq_ratio": freq_ratio,
                "speaker_share_of_word": speaker_share,
                "mode": mode,
            })

    result = pd.DataFrame(rows)
    return result.sort_values(["speaker", "log_odds", "count_in_speaker"], ascending=[True, False, False])

def save_top_tables(result_df: pd.DataFrame, mode_name: str):
    top_df = (
        result_df[result_df["count_in_speaker"] > 0]
        .sort_values(["speaker", "log_odds", "count_in_speaker"], ascending=[True, False, False])
        .groupby("speaker", as_index=False)
        .head(TOP_N)
        .reset_index(drop=True)
    )

    top_df.to_csv(
        os.path.join(OUTPUT_DIR, f"top_{mode_name}_distinctive_words_by_speaker.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    compact_df = top_df[[
        "speaker", "word", "count_in_speaker", "count_in_others",
        "total_freq", "log_odds", "freq_ratio", "speaker_share_of_word"
    ]].copy()

    compact_df.to_csv(
        os.path.join(OUTPUT_DIR, f"top_{mode_name}_distinctive_words_by_speaker_compact.csv"),
        index=False,
        encoding="utf-8-sig",
    )

def build_summary_table(df: pd.DataFrame):
    rows = []
    for speaker, group in df.groupby("speaker"):
        rows.append({
            "speaker": speaker,
            "sentence_count": int(len(group)),
            "avg_noun_count": float(group["noun_count"].mean()) if "noun_count" in group.columns else None,
            "total_noun_count": int(group["noun_count"].sum()) if "noun_count" in group.columns else None,
        })
    return pd.DataFrame(rows)

# =========================================
# 실행
# =========================================
def main():
    ensure_dir(OUTPUT_DIR)

    df = pd.read_csv(INPUT_CSV)
    required = {"speaker", "refined_nouns", "content_text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {missing}")

    summary_df = build_summary_table(df)
    summary_df.to_csv(
        os.path.join(OUTPUT_DIR, "speaker_distinctive_word_analysis_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    noun_result = compute_distinctive_words(df, mode="nouns")
    noun_result.to_csv(
        os.path.join(OUTPUT_DIR, "speaker_distinctive_nouns_full.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    save_top_tables(noun_result, mode_name="noun")

    content_result = compute_distinctive_words(df, mode="content")
    content_result.to_csv(
        os.path.join(OUTPUT_DIR, "speaker_distinctive_content_words_full.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    save_top_tables(content_result, mode_name="content")

    print("\n화자별 특징어 분석 완료")

if __name__ == "__main__":
    main()