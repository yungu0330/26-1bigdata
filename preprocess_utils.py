import re
import ast
import pandas as pd
from konlpy.tag import Okt

# =========================================
# 공통 불용어
# =========================================
COMMON_STOPWORDS = {
    # 대명사/지시어/의문어
    "나", "너", "우리", "너희", "당신", "그대", "그대들",
    "이", "그", "저", "이것", "그것", "저것",
    "누가", "누구", "무엇", "무슨", "왜", "어디", "언제", "어느", "어떻게", "어찌",

    # 일반 기능어/의미 기여 낮은 단어
    "것", "수", "때", "곳", "일", "자", "정도", "경우", "통해", "대해", "관련",
    "지금", "오늘", "어제", "내일", "다시", "또", "더", "참", "사실", "정말", "진짜",

    # 텍스트 전반에서 너무 일반적인 단어
    "사람", "하나님", "주님", "말", "말씀", "대답", "소리", "자기",

    # 용언/보조적 의미가 강한 일반어
    "하다", "있다", "없다", "않다", "되다", "주다", "보다",
    "가다", "오다", "들다", "놓다", "두다", "말다", "알다", "같다", "이다",

    # 보고서 해석상 일반성이 너무 강한 단어
    "위해", "가운데", "때문", "보고"
}

# 공기어 분석에서 추가 제거할 수 있는 단어
COOCCURRENCE_EXTRA_STOPWORDS = {
    "그렇다", "아니다", "어떻다", "나쁘다"
}

# 임베딩/대표 키워드 선택에서 추가 제거할 수 있는 단어
EMBEDDING_EXTRA_STOPWORDS = set()

# 특징어 분석에서 추가 제거할 수 있는 단어
DISTINCTIVE_EXTRA_STOPWORDS = {
    "이지", "서든",
    "이러하다", "겠다",
    "보시", "뵈다"
    # Friends에서 해석력이 낮은 일반 서술어/동사류
    "걸리다", "길다", "내놓다", "도로", "건드리다"
}

# =========================================
# 형태소 분석기
# =========================================
okt = Okt()

# =========================================
# 공통 함수
# =========================================
def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = re.sub(r"[^가-힣0-9\s]", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_stopwords(mode: str = "common") -> set:
    if mode == "common":
        return set(COMMON_STOPWORDS)
    elif mode == "cooccurrence":
        return set(COMMON_STOPWORDS) | set(COOCCURRENCE_EXTRA_STOPWORDS)
    elif mode == "embedding":
        return set(COMMON_STOPWORDS) | set(EMBEDDING_EXTRA_STOPWORDS)
    elif mode == "distinctive":
        return set(COMMON_STOPWORDS) | set(DISTINCTIVE_EXTRA_STOPWORDS)
    else:
        raise ValueError("mode must be one of: common, cooccurrence, embedding, distinctive")


def extract_tokens(text: str):
    text = clean_text(text)
    return okt.morphs(text)


def extract_nouns(text: str):
    text = clean_text(text)
    return okt.nouns(text)


def extract_pos(text: str):
    text = clean_text(text)
    return okt.pos(text, stem=True)


def filter_words(words, stopwords=None, min_len=2):
    if stopwords is None:
        stopwords = get_stopwords("common")
    return [w for w in words if len(str(w).strip()) >= min_len and str(w).strip() not in stopwords]


def extract_refined_nouns(text: str, stopwords=None, min_len=2):
    if stopwords is None:
        stopwords = get_stopwords("common")
    nouns = extract_nouns(text)
    return filter_words(nouns, stopwords=stopwords, min_len=min_len)


def extract_content_words(pos_tags, stopwords=None, min_len=2):
    if stopwords is None:
        stopwords = get_stopwords("common")

    selected = []
    for word, pos in pos_tags:
        if pos in ["Noun", "Verb", "Adjective"]:
            if len(word) >= min_len and word not in stopwords:
                selected.append(word)
    return selected


def extract_content_text(text: str, stopwords=None, min_len=2):
    if stopwords is None:
        stopwords = get_stopwords("common")
    pos_tags = extract_pos(text)
    words = extract_content_words(pos_tags, stopwords=stopwords, min_len=min_len)
    return " ".join(words)


def parse_list_cell(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]

    text = str(x).strip()
    if not text:
        return []

    try:
        value = ast.literal_eval(text)
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
    except Exception:
        pass

    return [tok.strip() for tok in text.split() if tok.strip()]