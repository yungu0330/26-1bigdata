import csv
from pathlib import Path

output_path = Path("data/job_skeleton.csv")
output_path.parent.mkdir(exist_ok=True)

rows = []

def add_range(chapter, start_verse, end_verse, speaker):
    for verse in range(start_verse, end_verse + 1):
        rows.append([chapter, verse, speaker, ""])

def add_single(chapter, verse, speaker):
    rows.append([chapter, verse, speaker, ""])

# --------------------------------------------------
# 기준:
# - 직접 발화만 포함
# - 서술부 제외
# - Friends = 엘리바스 + 빌닷 + 소발 통합
# - 욥기 28장은 과제용 편의상 Job에 포함
# --------------------------------------------------

# -----------------------------
# Job
# -----------------------------
add_single(1, 21, "Job")
add_single(2, 10, "Job")

add_range(3, 1, 26, "Job")

add_range(6, 1, 30, "Job")
add_range(7, 1, 21, "Job")

add_range(9, 1, 35, "Job")
add_range(10, 1, 22, "Job")

add_range(12, 1, 25, "Job")
add_range(13, 1, 28, "Job")
add_range(14, 1, 22, "Job")

add_range(16, 1, 22, "Job")
add_range(17, 1, 16, "Job")

add_range(19, 1, 29, "Job")
add_range(21, 1, 34, "Job")

add_range(23, 1, 17, "Job")
add_range(24, 1, 25, "Job")

add_range(26, 1, 14, "Job")
add_range(27, 1, 23, "Job")
add_range(28, 1, 28, "Job")

add_range(29, 1, 25, "Job")
add_range(30, 1, 31, "Job")
add_range(31, 1, 40, "Job")

add_range(40, 3, 5, "Job")
add_range(42, 1, 6, "Job")

# -----------------------------
# Friends = Eliphaz + Bildad + Zophar
# -----------------------------
# Eliphaz
add_range(4, 1, 21, "Friends")
add_range(5, 1, 27, "Friends")
add_range(15, 1, 35, "Friends")
add_range(22, 1, 30, "Friends")

# Bildad
add_range(8, 1, 22, "Friends")
add_range(18, 1, 21, "Friends")
add_range(25, 1, 6, "Friends")

# Zophar
add_range(11, 1, 20, "Friends")
add_range(20, 1, 29, "Friends")

# -----------------------------
# Elihu
# -----------------------------
add_range(32, 6, 22, "Elihu")
add_range(33, 1, 33, "Elihu")
add_range(34, 1, 37, "Elihu")
add_range(35, 1, 16, "Elihu")
add_range(36, 1, 33, "Elihu")
add_range(37, 1, 24, "Elihu")

# -----------------------------
# God
# -----------------------------
add_range(1, 8, 12, "God")
add_range(2, 3, 6, "God")

add_range(38, 1, 41, "God")
add_range(39, 1, 30, "God")
add_range(40, 1, 2, "God")
add_range(40, 6, 24, "God")
add_range(41, 1, 34, "God")

add_range(42, 7, 8, "God")

# -----------------------------
# 화자 순서 고정 정렬
# -----------------------------
speaker_order = {
    "Job": 1,
    "Friends": 2,
    "Elihu": 3,
    "God": 4
}

rows.sort(key=lambda x: (speaker_order[x[2]], x[0], x[1]))

# -----------------------------
# 저장
# -----------------------------
with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["chapter", "verse", "speaker", "text"])
    writer.writerows(rows)

print(f"저장 완료: {output_path}")
print(f"총 행 수: {len(rows)}")