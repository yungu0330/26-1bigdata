import re
import pandas as pd
from pathlib import Path

RAW_TXT_PATH = Path("data/job_raw_all.txt")
SKELETON_CSV_PATH = Path("data/job_skeleton.csv")
OUTPUT_CSV_PATH = Path("data/job_text.csv")

# True면 기존 text를 새로 덮어씀
# False면 비어 있는 text만 채움
OVERWRITE_EXISTING = True

# 욥기 각 장의 실제 절 수
JOB_CHAPTER_VERSE_COUNTS = {
    1: 22,  2: 13,  3: 26,  4: 21,  5: 27,  6: 30,  7: 21,
    8: 22,  9: 35, 10: 22, 11: 20, 12: 25, 13: 28, 14: 22,
    15: 35, 16: 22, 17: 16, 18: 21, 19: 29, 20: 29, 21: 34,
    22: 30, 23: 17, 24: 25, 25: 6,  26: 14, 27: 23, 28: 28,
    29: 25, 30: 31, 31: 40, 32: 22, 33: 33, 34: 37, 35: 16,
    36: 33, 37: 24, 38: 41, 39: 30, 40: 24, 41: 34, 42: 17
}


def is_heading_to_remove(line: str) -> bool:
    """
    True면 소제목/장식 문구로 보고 제거
    """
    s = line.strip()
    if not s:
        return True

    # 장 제목은 제거하지 말고 별도 처리
    if re.fullmatch(r"욥기\s+\d+", s):
        return False

    # 소제목류 제거
    # 예: 욥의 말 / 엘리바스의 말 / 욥의 두 번째 대답 / 세 친구가 위로하러 오다
    if (
        not re.match(r"^\d", s)
        and not re.search(r'[.!?,"“”‘’:;]', s)
        and len(s) <= 40
    ):
        return True

    return False


def preprocess_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("⁕", "")  # 별표 제거

    lines = text.split("\n")
    processed = []

    for line in lines:
        s = line.strip()
        if not s:
            continue

        chap_match = re.fullmatch(r"욥기\s+(\d+)", s)
        if chap_match:
            chap = int(chap_match.group(1))
            processed.append(f"@@CHAPTER:{chap}@@")
            continue

        if is_heading_to_remove(s):
            continue

        processed.append(s)

    return "\n".join(processed)


def split_into_chapter_blocks(preprocessed_text: str) -> dict:
    parts = re.split(r"@@CHAPTER:(\d+)@@", preprocessed_text)
    chapters = {}

    i = 1
    while i < len(parts):
        chap = int(parts[i])
        block = parts[i + 1].strip() if i + 1 < len(parts) else ""
        chapters[chap] = block
        i += 2

    return chapters


def find_verse_starts(block: str, max_verse: int):
    """
    장 블록에서 각 절 시작 위치를 순차적으로 찾음
    """
    starts = {}
    pos = 0

    for verse_num in range(1, max_verse + 1):
        if verse_num == 1:
            m = re.search(rf'^\s*{verse_num}(?=[^\d])', block)
            if not m:
                raise ValueError(f"절 시작을 찾지 못함: 1절")
            starts[verse_num] = m.start()
            pos = m.start() + 1
            continue

        # 1차: 줄바꿈/문장끝/닫는 따옴표 뒤에 오는 절 번호
        pat = rf'(?:(?<=\n)|(?<=[\.\?\!…])|(?<=[”’]))\s*{verse_num}(?=[^\d])'
        m = re.search(pat, block[pos:])

        # 2차: 공백 뒤 숫자 (산문 구간 대응)
        if not m:
            m = re.search(rf'(?<=\s){verse_num}(?=[^\d])', block[pos:])

        if not m:
            raise ValueError(f"절 시작을 찾지 못함: {verse_num}절")

        abs_start = pos + m.start()

        # 숫자 시작점으로 이동
        while abs_start < len(block) and block[abs_start].isspace():
            abs_start += 1

        starts[verse_num] = abs_start
        pos = abs_start + 1

    return starts


def parse_chapter_block(block: str, max_verse: int) -> dict:
    starts = find_verse_starts(block, max_verse)
    verse_texts = {}

    for verse_num in range(1, max_verse + 1):
        start = starts[verse_num]

        # 절 번호 길이만큼 이동
        start_after_num = start + len(str(verse_num))

        end = starts[verse_num + 1] if verse_num < max_verse else len(block)

        verse_text = block[start_after_num:end].strip()
        verse_text = verse_text.replace("\n", " ")
        verse_text = re.sub(r"\s+", " ", verse_text).strip()

        verse_texts[verse_num] = verse_text

    return verse_texts


def parse_job_raw_text(raw_text: str) -> dict:
    preprocessed = preprocess_text(raw_text)
    chapter_blocks = split_into_chapter_blocks(preprocessed)

    verse_dict = {}

    for chapter, max_verse in JOB_CHAPTER_VERSE_COUNTS.items():
        if chapter not in chapter_blocks:
            raise ValueError(f"{chapter}장 블록을 찾지 못했습니다.")

        block = chapter_blocks[chapter]
        verse_texts = parse_chapter_block(block, max_verse)

        for verse_num, verse_text in verse_texts.items():
            verse_dict[(chapter, verse_num)] = verse_text

    return verse_dict


def main():
    raw_text = RAW_TXT_PATH.read_text(encoding="utf-8")
    verse_dict = parse_job_raw_text(raw_text)

    print(f"[파싱 완료] 원문에서 추출한 절 수: {len(verse_dict)}")

    df = pd.read_csv(SKELETON_CSV_PATH)

    required_cols = {"chapter", "verse", "speaker", "text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV에 필요한 컬럼이 없습니다: {missing}")

    df["chapter"] = df["chapter"].astype(int)
    df["verse"] = df["verse"].astype(int)

    filled_count = 0
    missing_count = 0
    new_texts = []

    for _, row in df.iterrows():
        key = (row["chapter"], row["verse"])
        parsed_text = verse_dict.get(key, "")

        current_text = ""
        if pd.notna(row["text"]):
            current_text = str(row["text"]).strip()

        if OVERWRITE_EXISTING:
            final_text = parsed_text if parsed_text else current_text
        else:
            final_text = current_text if current_text else parsed_text

        if final_text and not current_text:
            filled_count += 1

        if not final_text:
            missing_count += 1

        new_texts.append(final_text)

    df["text"] = new_texts
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")

    print(f"[저장 완료] {OUTPUT_CSV_PATH}")
    print(f"[새로 채운 행 수] {filled_count}")
    print(f"[아직 비어 있는 행 수] {missing_count}")

    unmatched = df[df["text"].fillna("").astype(str).str.strip() == ""][["chapter", "verse", "speaker"]]
    if len(unmatched) > 0:
        print("\n[본문이 비어 있는 행들]")
        print(unmatched.to_string(index=False))
    else:
        print("\n모든 skeleton 행의 text가 채워졌습니다.")


if __name__ == "__main__":
    main()