import pandas as pd
from collections import defaultdict

# 욥기 각 장의 실제 절 수
job_chapter_verse_counts = {
    1: 22,  2: 13,  3: 26,  4: 21,  5: 27,  6: 30,  7: 21,
    8: 22,  9: 35, 10: 22, 11: 20, 12: 25, 13: 28, 14: 22,
    15: 35, 16: 22, 17: 16, 18: 21, 19: 29, 20: 29, 21: 34,
    22: 30, 23: 17, 24: 25, 25: 6,  26: 14, 27: 23, 28: 28,
    29: 25, 30: 31, 31: 40, 32: 22, 33: 33, 34: 37, 35: 16,
    36: 33, 37: 24, 38: 41, 39: 30, 40: 24, 41: 34, 42: 17
}

df = pd.read_csv("data/job_skeleton.csv")

# chapter, verse 정수화
df["chapter"] = df["chapter"].astype(int)
df["verse"] = df["verse"].astype(int)

# 장별로 어떤 절이 들어있는지 확인
chapter_map = defaultdict(set)
for _, row in df.iterrows():
    chapter_map[row["chapter"]].add(row["verse"])

print("=== 장별 최대 절 확인 ===")
for chap in sorted(job_chapter_verse_counts):
    expected_max = job_chapter_verse_counts[chap]
    actual_max = max(chapter_map[chap]) if chapter_map[chap] else None
    print(f"{chap}장: 실제 최대 절 {expected_max}, skeleton 최대 절 {actual_max}")

print("\n=== 범위 밖 절 검사 ===")
for chap, verses in chapter_map.items():
    expected_max = job_chapter_verse_counts[chap]
    bad = [v for v in verses if v < 1 or v > expected_max]
    if bad:
        print(f"{chap}장 오류 절: {bad}")

print("\n=== 중복 검사 ===")
dup = df.duplicated(subset=["chapter", "verse", "speaker"]).sum()
print(f"중복 행 수: {dup}")

print("\n=== 화자별 행 수 ===")
print(df["speaker"].value_counts())