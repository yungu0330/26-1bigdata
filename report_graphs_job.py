import os
import warnings
from math import ceil, sqrt

import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib import font_manager
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# =========================
# 경로 설정
# =========================
BASE_OUTPUT = "output"
GRAPH_DIR = os.path.join(BASE_OUTPUT, "graph")

TOP_N_DISTINCTIVE = 7
TOP_N_COOC = 20

# 화자별 색상
SPEAKER_COLORS = {
    "Job": "#4C78A8",
    "Friends": "#F58518",
    "Elihu": "#54A24B",
    "God": "#E45756",
    "Mixed": "#B279A2",
}


def first_existing_path(candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


FILES = {
    "speaker_stats": first_existing_path([
        os.path.join(BASE_OUTPUT, "speaker_refined_stats.csv"),
        os.path.join(BASE_OUTPUT, "speaker_basic_stats.csv"),
    ]),
    "rep_keywords": first_existing_path([
        os.path.join(BASE_OUTPUT, "outputwordembedding", "speaker_representative_keywords_fasttext.csv"),
        os.path.join(BASE_OUTPUT, "newoutputwordembedding", "speaker_representative_keywords_fasttext.csv"),
    ]),
    "keyword_sim": first_existing_path([
        os.path.join(BASE_OUTPUT, "outputwordembedding", "speaker_keyword_embedding_similarity.csv"),
        os.path.join(BASE_OUTPUT, "newoutputwordembedding", "speaker_keyword_embedding_similarity.csv"),
    ]),
    "sentence_sim": first_existing_path([
        os.path.join(BASE_OUTPUT, "outputwordembedding", "speaker_sentence_similarity_fasttext.csv"),
        os.path.join(BASE_OUTPUT, "newoutputwordembedding", "speaker_sentence_similarity_fasttext.csv"),
    ]),
    "distinctive_content": first_existing_path([
        os.path.join(BASE_OUTPUT, "speaker_distinctive_words", "top_noun_distinctive_words_by_speaker_compact.csv"),
        os.path.join(BASE_OUTPUT, "speaker_distinctive_words", "top_noun_distinctive_words_by_speaker.csv"),
    ]),
    "cooccurrence_by_speaker": first_existing_path([
        os.path.join(BASE_OUTPUT, "top_cooccurrence_by_speaker.csv"),
    ]),
}


# =========================
# 기본 설정
# =========================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_korean_font():
    import matplotlib

    candidates = [
        "Malgun Gothic",
        "AppleGothic",
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = name
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def get_korean_fontprop():
    font_candidates = [
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/NanumGothic.ttf",
        "C:/Windows/Fonts/NanumSquareR.ttf",
    ]
    for font_path in font_candidates:
        if os.path.exists(font_path):
            return font_manager.FontProperties(fname=font_path)
    return None


def get_font_family_name(font_prop):
    if font_prop is None:
        return None
    try:
        return font_prop.get_name()
    except Exception:
        return None


def save_fig(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"파일을 찾을 수 없습니다: {path}\n"
            f"실제 output 폴더 안 파일명과 폴더명을 다시 확인하세요."
        )
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_similarity_df(df: pd.DataFrame) -> pd.DataFrame:
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "speaker"})
        df = df.set_index("speaker")
    elif str(df.columns[0]).startswith("Unnamed"):
        df = df.set_index(df.columns[0])
    return df


def ordered_speakers(speakers):
    preferred = ["Job", "Friends", "Elihu", "God"]
    ordered = [s for s in preferred if s in speakers]
    ordered += [s for s in speakers if s not in ordered]
    return ordered


# =========================
# 네트워크 레이아웃 보조 함수
# =========================
def normalize_pos_dict(pos_dict, scale=1.0):
    if not pos_dict:
        return pos_dict

    xs = [v[0] for v in pos_dict.values()]
    ys = [v[1] for v in pos_dict.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)

    new_pos = {}
    for node, (x, y) in pos_dict.items():
        nx_ = ((x - min_x) / width - 0.5) * scale
        ny_ = ((y - min_y) / height - 0.5) * scale
        new_pos[node] = (nx_, ny_)
    return new_pos


def component_layout_no_overlap(G, component_scale=1.8, padding=3.5):
    """
    연결 성분별로 레이아웃을 계산한 뒤, 격자 형태로 배치해서 겹침을 줄인다.
    """
    components = [list(c) for c in nx.connected_components(G)]
    if not components:
        return {}

    n = len(components)
    ncols = ceil(sqrt(n))
    nrows = ceil(n / ncols)

    final_pos = {}

    for idx, nodes in enumerate(components):
        subG = G.subgraph(nodes).copy()

        if len(nodes) == 1:
            local_pos = {nodes[0]: (0.0, 0.0)}
        elif len(nodes) == 2:
            local_pos = {
                nodes[0]: (-0.5, 0.0),
                nodes[1]: (0.5, 0.0),
            }
        else:
            try:
                local_pos = nx.kamada_kawai_layout(subG)
            except Exception:
                local_pos = nx.spring_layout(subG, seed=42, k=1.2)

        local_pos = normalize_pos_dict(local_pos, scale=component_scale)

        row = idx // ncols
        col = idx % ncols

        offset_x = col * padding
        offset_y = -row * padding

        for node, (x, y) in local_pos.items():
            final_pos[node] = (x + offset_x, y + offset_y)

    return final_pos


def get_node_speaker_from_incident_edges(G, node):
    speakers = []
    for neighbor in G.neighbors(node):
        edge_data = G.get_edge_data(node, neighbor)
        if edge_data and "speaker" in edge_data:
            speakers.append(edge_data["speaker"])

    unique_speakers = list(set(speakers))
    if len(unique_speakers) == 1:
        return unique_speakers[0]
    if len(unique_speakers) > 1:
        return "Mixed"
    return "Mixed"


def build_legend_handles(include_mixed=False):
    order = ["Job", "Friends", "Elihu", "God"]
    if include_mixed:
        order.append("Mixed")

    handles = []
    for spk in order:
        handles.append(Patch(color=SPEAKER_COLORS[spk], label=spk))
    return handles


# =========================
# 그래프 1: 화자별 기본 통계
# =========================
def plot_speaker_stats():
    df = load_csv(FILES["speaker_stats"]).copy()

    if "total_nouns" not in df.columns and "total_noun_count" in df.columns:
        df["total_nouns"] = df["total_noun_count"]
    if "mean_nouns_per_sentence" not in df.columns and "avg_noun_count" in df.columns:
        df["mean_nouns_per_sentence"] = df["avg_noun_count"]

    speakers = ordered_speakers(df["speaker"].tolist())
    df["speaker"] = pd.Categorical(df["speaker"], categories=speakers, ordered=True)
    df = df.sort_values("speaker")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(df["speaker"], df["sentence_count"])
    axes[0].set_title("화자별 문장 수")
    axes[0].set_ylabel("문장 수")

    axes[1].bar(df["speaker"], df["total_nouns"])
    axes[1].set_title("화자별 총 명사 수")
    axes[1].set_ylabel("명사 수")

    axes[2].bar(df["speaker"], df["mean_nouns_per_sentence"])
    axes[2].set_title("문장당 평균 명사 수")
    axes[2].set_ylabel("평균 명사 수")

    fig.suptitle("화자별 기본 통계", fontsize=14)
    save_fig(os.path.join(GRAPH_DIR, "graph_01_speaker_basic_stats.png"))


# =========================
# 그래프 2: 화자별 대표 키워드
# =========================
def plot_representative_keywords():
    df = load_csv(FILES["rep_keywords"]).copy()
    speakers = ordered_speakers(df["speaker"].drop_duplicates().tolist())

    fig, axes = plt.subplots(len(speakers), 1, figsize=(10, 2.8 * len(speakers)))
    if len(speakers) == 1:
        axes = [axes]

    for ax, speaker in zip(axes, speakers):
        sub = df[df["speaker"] == speaker].sort_values("frequency", ascending=True)
        ax.barh(sub["word"], sub["frequency"], color=SPEAKER_COLORS.get(speaker, "#4C78A8"))
        ax.set_title(f"{speaker} 대표 키워드")
        ax.set_xlabel("빈도")
        ax.set_ylabel("단어")

    fig.suptitle("화자별 대표 키워드 빈도", fontsize=14)
    save_fig(os.path.join(GRAPH_DIR, "graph_02_representative_keywords.png"))


# =========================
# 그래프 3: 화자별 특징어
# =========================
def plot_distinctive_words():
    df = load_csv(FILES["distinctive_content"]).copy()

    extra_stop = {
        "게다가", "계속", "도록", "때로는", "서서", "여러분", "보아", "다오", "가령", "인제"
    }
    if "word" in df.columns:
        df = df[~df["word"].isin(extra_stop)].copy()

    speakers = ordered_speakers(df["speaker"].drop_duplicates().tolist())
    fig, axes = plt.subplots(len(speakers), 1, figsize=(10, 3 * len(speakers)))
    if len(speakers) == 1:
        axes = [axes]

    for ax, speaker in zip(axes, speakers):
        sub = (
            df[df["speaker"] == speaker]
            .sort_values(["log_odds", "count_in_speaker"], ascending=[False, False])
            .head(TOP_N_DISTINCTIVE)
            .sort_values("log_odds", ascending=True)
        )
        ax.barh(sub["word"], sub["log_odds"], color=SPEAKER_COLORS.get(speaker, "#4C78A8"))
        ax.set_title(f"{speaker} 특징어 (상위 {len(sub)}개)")
        ax.set_xlabel("log-odds")
        ax.set_ylabel("단어")

    fig.suptitle("화자별 특징어 분석", fontsize=14)
    save_fig(os.path.join(GRAPH_DIR, "graph_03_distinctive_words.png"))


# =========================
# 그래프 4~5: 유사도 히트맵
# =========================
def draw_heatmap(df: pd.DataFrame, title: str, filename: str):
    data = df.values.astype(float)
    labels = list(df.index)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(data)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_title(title)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(os.path.join(GRAPH_DIR, filename))


def plot_similarity_heatmaps():
    keyword_df = clean_similarity_df(load_csv(FILES["keyword_sim"]))
    sentence_df = clean_similarity_df(load_csv(FILES["sentence_sim"]))

    draw_heatmap(
        keyword_df,
        "대표 키워드 임베딩 유사도",
        "graph_04_keyword_embedding_similarity_heatmap.png",
    )
    draw_heatmap(
        sentence_df,
        "문장 벡터 유사도",
        "graph_05_sentence_similarity_heatmap.png",
    )


# =========================
# 그래프 6: 전체 공기어 네트워크
# =========================
def plot_cooccurrence_network_overall():
    df = load_csv(FILES["cooccurrence_by_speaker"]).copy()
    font_prop = get_korean_fontprop()
    font_family_name = get_font_family_name(font_prop)

    selected = (
        df.sort_values(["speaker", "freq"], ascending=[True, False])
        .groupby("speaker", as_index=False)
        .head(5)
        .reset_index(drop=True)
    )

    G = nx.Graph()
    for _, row in selected.iterrows():
        w1, w2, freq, speaker = row["word1"], row["word2"], row["freq"], row["speaker"]
        G.add_edge(w1, w2, weight=float(freq), speaker=speaker)

    pos = component_layout_no_overlap(G, component_scale=1.9, padding=4.4)

    node_colors = []
    node_sizes = []
    for node in G.nodes():
        spk = get_node_speaker_from_incident_edges(G, node)
        node_colors.append(SPEAKER_COLORS.get(spk, SPEAKER_COLORS["Mixed"]))

        degree_weight = sum(G[node][nbr].get("weight", 1.0) for nbr in G.neighbors(node))
        node_sizes.append(700 + degree_weight * 90)

    edge_colors = []
    edge_widths = []
    for u, v in G.edges():
        speaker = G[u][v].get("speaker", "Mixed")
        edge_colors.append(SPEAKER_COLORS.get(speaker, SPEAKER_COLORS["Mixed"]))
        edge_widths.append(1.5 + G[u][v].get("weight", 1.0) * 0.8)

    plt.figure(figsize=(13, 10))

    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=0.8,
        alpha=0.95,
    )
    nx.draw_networkx_edges(
        G,
        pos,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.75,
    )

    if font_family_name:
        nx.draw_networkx_labels(
            G,
            pos,
            font_size=9,
            font_family=font_family_name,
            font_weight="bold",
        )
    else:
        nx.draw_networkx_labels(
            G,
            pos,
            font_size=9,
            font_weight="bold",
        )

    edge_labels = {(u, v): int(G[u][v]["weight"]) for u, v in G.edges()}
    if font_family_name:
        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            font_size=8,
            font_family=font_family_name,
            rotate=False,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7),
        )
    else:
        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            font_size=8,
            rotate=False,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7),
        )

    plt.legend(
        handles=build_legend_handles(include_mixed=True),
        title="화자 구분",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
    )

    plt.title("화자별 상위 공기어 네트워크", fontsize=15)
    plt.axis("off")
    save_fig(os.path.join(GRAPH_DIR, "graph_06_cooccurrence_network_overall.png"))


# =========================
# 그래프 7: 화자별 공기어 네트워크
# =========================
def plot_cooccurrence_network_by_speaker():
    df = load_csv(FILES["cooccurrence_by_speaker"]).copy()
    speakers = ordered_speakers(df["speaker"].drop_duplicates().tolist())
    font_prop = get_korean_fontprop()
    font_family_name = get_font_family_name(font_prop)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    for ax, speaker in zip(axes, speakers):
        sub = (
            df[df["speaker"] == speaker]
            .sort_values("freq", ascending=False)
            .head(8)
            .copy()
        )

        G = nx.Graph()
        for _, row in sub.iterrows():
            G.add_edge(row["word1"], row["word2"], weight=float(row["freq"]), speaker=speaker)

        if len(G.nodes()) == 0:
            ax.axis("off")
            continue

        pos = component_layout_no_overlap(G, component_scale=1.6, padding=3.4)

        color = SPEAKER_COLORS.get(speaker, "#4C78A8")
        node_sizes = []
        for node in G.nodes():
            degree_weight = sum(G[node][nbr].get("weight", 1.0) for nbr in G.neighbors(node))
            node_sizes.append(650 + degree_weight * 80)

        edge_widths = [1.5 + G[u][v].get("weight", 1.0) * 0.8 for u, v in G.edges()]

        nx.draw_networkx_nodes(
            G,
            pos,
            node_size=node_sizes,
            node_color=color,
            edgecolors="black",
            linewidths=0.8,
            alpha=0.95,
            ax=ax,
        )
        nx.draw_networkx_edges(
            G,
            pos,
            width=edge_widths,
            edge_color=color,
            alpha=0.7,
            ax=ax,
        )

        if font_family_name:
            nx.draw_networkx_labels(
                G,
                pos,
                font_size=8,
                ax=ax,
                font_family=font_family_name,
                font_weight="bold",
            )
        else:
            nx.draw_networkx_labels(
                G,
                pos,
                font_size=8,
                ax=ax,
                font_weight="bold",
            )

        ax.legend(
            handles=[Patch(color=color, label=speaker)],
            loc="upper right",
            fontsize=8,
            frameon=True,
        )
        ax.set_title(f"{speaker} 공기어 네트워크")
        ax.axis("off")

    for i in range(len(speakers), len(axes)):
        axes[i].axis("off")

    fig.suptitle("화자별 공기어 네트워크", fontsize=15)
    save_fig(os.path.join(GRAPH_DIR, "graph_07_cooccurrence_network_by_speaker.png"))


def main():
    ensure_dir(GRAPH_DIR)
    set_korean_font()

    print("그래프 생성 시작")
    print("저장 폴더:", os.path.abspath(GRAPH_DIR))
    print("사용 파일:")
    for key, value in FILES.items():
        print(f"- {key}: {os.path.abspath(value)}")

    plot_speaker_stats()
    plot_representative_keywords()
    plot_distinctive_words()
    plot_similarity_heatmaps()
    plot_cooccurrence_network_overall()
    plot_cooccurrence_network_by_speaker()

    print("그래프 생성 완료")
    print("생성 파일:")
    print("- graph_01_speaker_basic_stats.png")
    print("- graph_02_representative_keywords.png")
    print("- graph_03_distinctive_words.png")
    print("- graph_04_keyword_embedding_similarity_heatmap.png")
    print("- graph_05_sentence_similarity_heatmap.png")
    print("- graph_06_cooccurrence_network_overall.png")
    print("- graph_07_cooccurrence_network_by_speaker.png")


if __name__ == "__main__":
    main()