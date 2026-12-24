"""课程评价情感分析器 · Streamlit 版。

上传课程评价（CSV / TXT / Excel）→ 自动分词、情感分类、词云与高频词 → 导出结果。
情感分析为“词典法规则分析”，不使用大模型或外部 API，结果可解释。
"""

from __future__ import annotations

import html
import io
import os
import re
from collections import Counter
from pathlib import Path

import jieba
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

BASE = Path(__file__).resolve().parent
SAMPLE = BASE / "samples" / "课程评价示例.csv"

jieba.setLogLevel(20)

st.set_page_config(
    page_title="课程评价情感分析器",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.block-container { max-width: 1180px; padding-top: 2.0rem; }
.hero { background: linear-gradient(135deg, #0f172a 0%, #6d28d9 100%);
        color: #fff; border-radius: 18px; padding: 20px 26px; margin-bottom: 16px; }
.hero h1 { font-size: 28px; margin: 0 0 6px; color: #fff; }
.hero p { color: #e9d5ff; margin: 0; font-size: 14px; }
.insight { background: #faf5ff; border: 1px solid #e9d5ff; border-left: 4px solid #7c3aed;
           border-radius: 12px; padding: 14px 18px; margin: 12px 0; }
.insight h4 { margin: 0 0 8px; color: #6d28d9; font-size: 14px; }
.insight li { margin: 4px 0; line-height: 1.7; color: #334155; }
.quality { background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
           border-radius: 10px; padding: 10px 14px; font-size: 13px; }
.quote { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
         padding: 10px 14px; margin: 8px 0; color: #334155; font-size: 14px; line-height: 1.7; }
.quote b { color: #6d28d9; }
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 8px 0 6px; }
.kpi { background: #fff; border: 1px solid #e6eaf2; border-radius: 12px; padding: 12px 14px; }
.kpi .label { color: #6b7280; font-size: 12px; }
.kpi .value { color: #0f172a; font-size: 22px; font-weight: 700; margin: 2px 0; white-space: nowrap; }
.kpi .hint { color: #98a2b3; font-size: 11px; }
@media (max-width: 800px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
</style>
"""


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


# ---------------------------------------------------------------- 词典
STOPWORDS = set("""
的 了 在 是 我 有 和 就 不 都 一个 这 那 我们 你们 他们 它们 这个 那个 这些 那些
这门 这门课 课程 老师 教师 感觉 觉得 比较 非常 特别 真的 时候 一些 有点 还是 可以
因为 所以 但是 而且 如果 虽然 然后 还有 以及 自己 什么 怎么 为什么 这样 那样 大家
上课 课堂 平时 期末 考试 作业 内容 知识点 问题 方面 地方 东西 方式 时间 学期
很多 不少 比较 非常 真的 确实 整体 整体来说 来说 通过 进行 需要 能够 可以 没有
同学 学生 学习 学校 学院 专业 这门课程 每次 一周 一下 一起 一下 以后 之前 之后
非常 十分 比较 相当 最为 更加 还挺 算是 基本 大概 可能 应该 已经 正在 还 都 也 又
讲得 起来 得到 很大 不会 知道 以后 之前 之后 每次 每周 一次 两个 很多 不少
课程内容 这门课程 每个 大家 比较 一般 时候 方面 地方 东西 方式 时间
""".split())

POSITIVE = {
    "清楚": 2, "清晰": 2, "好": 1, "不错": 2, "棒": 2, "优秀": 2, "满意": 2,
    "喜欢": 2, "推荐": 2, "耐心": 2, "负责": 2, "认真": 2, "细致": 2, "生动": 2,
    "有趣": 2, "幽默": 2, "轻松": 1, "丰富": 2, "合理": 2, "合适": 1, "顺畅": 1,
    "高效": 1, "透彻": 2, "明白": 2, "易懂": 2, "收获": 2, "有帮助": 2, "有用": 2,
    "重点": 1, "突出": 1, "结合实际": 2, "案例": 1, "互动": 1, "氛围": 1, "及时": 1,
    "扎实": 2, "专业": 1, "成就感": 1, "兴趣": 1, "条理": 2, "逻辑": 2, "全面": 1,
    "到位": 1, "鼓励": 1, "亲切": 1, "适中": 1, "贴心": 1, "精彩": 2, "有效": 2,
    "方便": 1, "实用": 2, "喜欢": 2, "愿意": 1, "配合": 1, "耐心": 2, "好评": 2,
}
NEGATIVE = {
    "难": 1, "太难": 2, "听不懂": 2, "不清楚": 2, "枯燥": 2, "无聊": 2, "照本宣科": 3,
    "失望": 2, "差": 2, "不好": 2, "不太好": 2, "不负责": 3, "混乱": 2, "繁琐": 2,
    "太快": 2, "压力": 1, "太多": 2, "低": 1, "痛苦": 2, "陈旧": 1, "旧": 1, "沉闷": 1,
    "不推荐": 3, "没有重点": 2, "缺少": 2, "扣分": 2, "冲突": 1, "不均": 1,
    "慢": 1, "久": 1, "作业量很大": 2, "疲惫": 2, "头疼": 2, "后悔": 2, "一般": 1,
    "难懂": 2, "模糊": 1, "敷衍": 2, "不耐烦": 2, "缺": 1, "偏难": 2, "偏多": 2,
    "啰嗦": 2, "拖": 1, "不够": 2, "没用": 2, "浪费时间": 2, "沉重": 1, "崩溃": 2,
}
NEGATORS = {"不", "没", "没有", "不是", "不太", "不够", "未", "别", "无法", "无", "非", "不怎么", "不是很"}
for _word in list(POSITIVE) + list(NEGATIVE):
    jieba.add_word(_word)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-VF.otf.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


def pickup_font() -> str | None:
    for candidate in FONT_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return None


# ---------------------------------------------------------------- 读取
TEXT_ALIASES = ("评价内容", "评论内容", "评论", "评价", "评语", "内容", "text", "review", "comment")
COURSE_ALIASES = ("课程", "课程名称", "科目", "subject", "course")


def clean_col(name) -> str:
    return " ".join(str(name).replace("\n", " ").replace("\u3000", " ").split())


def find_col(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    for c in columns:
        if any(alias.lower() in c.lower() for alias in aliases):
            return c
    return None


@st.cache_data(show_spinner=False)
def read_raw(data: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        return pd.read_excel(io.BytesIO(data), sheet_name=0, engine="openpyxl")
    if suffix == ".xls":
        return pd.read_excel(io.BytesIO(data), sheet_name=0, engine="xlrd")
    text = None
    for candidate in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            text = data.decode(candidate)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = data.decode("utf-8", errors="replace")
    if suffix == ".txt" or ("\t" not in text and "," not in text and "\n" in text and suffix not in (".csv", ".xlsx", ".xls")):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return pd.DataFrame({"评价内容": lines})
    for sep in (",", "\t", ";", "|"):
        try:
            frame = pd.read_csv(io.StringIO(text), sep=sep)
            if len(frame.columns) >= 2:
                return frame
        except Exception:  # noqa: BLE001
            continue
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return pd.DataFrame({"评价内容": lines})


# ---------------------------------------------------------------- 情感
def score_text(text: str) -> tuple[float, str, list[str], list[str]]:
    """返回 (得分, 标签, 正面词, 负面词)。规则清晰，便于解释。"""
    tokens = jieba.lcut(str(text))
    score = 0.0
    pos_words: list[str] = []
    neg_words: list[str] = []
    negate = False
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token in NEGATORS:
            negate = True
            continue
        if token in POSITIVE or token in NEGATIVE:
            weight = float(POSITIVE.get(token, 0) or -NEGATIVE.get(token, 0))
            if negate:
                weight = -weight
            score += weight
            if weight > 0:
                pos_words.append(token)
            elif weight < 0:
                neg_words.append(token)
            negate = False
        elif token in STOPWORDS or not re.search(r"[\u4e00-\u9fffA-Za-z]", token):
            # “不/没有”后面的“很/太”等程度词不打断否定
            if token in "，。！？；,.!?;":
                negate = False
        else:
            # 普通名词/动词：结束当前否定窗口
            negate = False
    if score >= 1:
        label = "正面"
    elif score <= -1:
        label = "负面"
    else:
        label = "中性"
    return round(score, 2), label, pos_words, neg_words


def tokenize_for_cloud(text: str, extra_stop: set[str]) -> list[str]:
    tokens = []
    for token in jieba.lcut(str(text)):
        token = token.strip()
        if len(token) < 2:
            continue
        if not re.search(r"[\u4e00-\u9fffA-Za-z]", token):
            continue
        if token in STOPWORDS or token in extra_stop:
            continue
        tokens.append(token)
    return tokens


def word_freq(frame: pd.DataFrame, extra_stop: set[str], sentiment: str | None = None) -> Counter:
    subset = frame if sentiment is None else frame[frame["情感"] == sentiment]
    counter: Counter = Counter()
    for text in subset["评价内容"].astype(str):
        counter.update(tokenize_for_cloud(text, extra_stop))
    return counter


def make_wordcloud(freq: Counter):
    if not freq:
        return None
    font = pickup_font()
    cloud = WordCloud(
        width=1000,
        height=420,
        background_color="white",
        font_path=font,
        max_words=120,
        colormap="viridis",
        random_state=42,
        collocations=False,
        prefer_horizontal=0.9,
    )
    cloud.generate_from_frequencies(dict(freq))
    return cloud.to_image()


# ---------------------------------------------------------------- 图表
def style_fig(fig, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=70, t=46, b=10),
        font=dict(family="Microsoft YaHei, PingFang SC, Arial, sans-serif", size=13, color="#334155"),
        title=dict(font=dict(color="#0f172a", size=16)),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(title_text="", font=dict(color="#334155")),
    )
    fig.update_xaxes(title_font=dict(color="#334155"), tickfont=dict(color="#334155"),
                     gridcolor="#eef1f6", linecolor="#d8dde6")
    fig.update_yaxes(title_font=dict(color="#334155"), tickfont=dict(color="#334155"),
                     gridcolor="#eef1f6", linecolor="#d8dde6")
    return fig


SENTIMENT_COLORS = {"正面": "#16a34a", "中性": "#94a3b8", "负面": "#dc2626"}


def sentiment_counts(frame: pd.DataFrame) -> pd.DataFrame:
    order = ["正面", "中性", "负面"]
    counts = frame["情感"].value_counts().reindex(order, fill_value=0)
    return pd.DataFrame({"情感": order, "数量": counts.values})


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown("## 💬 课程评价情感\n上传评语，自动分析情绪与关键词")

    uploaded = st.sidebar.file_uploader("上传评价文件（CSV / TXT / Excel）", type=["csv", "txt", "xlsx", "xls"])
    use_demo = st.sidebar.checkbox("使用示例数据", value=True, disabled=uploaded is not None)
    st.sidebar.caption("示例：6 门课程 × 25 条评价，共 150 条")

    data = None
    source_name = ""
    if uploaded is not None:
        data = uploaded.getvalue()
        source_name = uploaded.name
    elif use_demo and SAMPLE.exists():
        data = SAMPLE.read_bytes()
        source_name = SAMPLE.name

    if data is None:
        st.markdown("""
        <div class="hero"><h1>课程评价情感分析器</h1>
        <p>上传课程评价，自动完成中文分词、情感分类、词云和关键词统计。</p></div>
        """, unsafe_allow_html=True)
        st.info("请在左侧上传评价 CSV / TXT / Excel，或者勾选“使用示例数据”。")
        st.markdown("""
### 支持的数据
- CSV / Excel：有“评价内容 / 评论内容 / 评语 / 评论”其中一列即可
- TXT：一行一条评价
- 可选“课程”列，用于按课程筛选
""")
        return

    try:
        raw = read_raw(data, source_name)
    except Exception as exc:  # noqa: BLE001
        st.error(f"文件读取失败：{exc}")
        return
    raw.columns = [clean_col(c) for c in raw.columns]
    if raw.empty:
        st.error("文件里没有读到数据。")
        return

    columns = list(raw.columns)
    text_guess = find_col(columns, TEXT_ALIASES)
    if text_guess is None:
        # 选平均字数最长的文本列
        text_candidates = [c for c in columns if raw[c].dtype == object]
        text_guess = max(text_candidates, key=lambda c: raw[c].astype(str).str.len().mean()) if text_candidates else columns[0]
    course_guess = find_col(columns, COURSE_ALIASES)

    st.sidebar.markdown("### 数据列")
    text_options = columns
    text_col = st.sidebar.selectbox("文本列（评价内容）", text_options,
                                    index=text_options.index(text_guess))
    course_options = ["（不指定）"] + [c for c in columns if c != text_col]
    default_course = course_options.index(course_guess) if course_guess in course_options else 0
    course_col = st.sidebar.selectbox("课程列（可选）", course_options, index=default_course)
    course_col = None if course_col == "（不指定）" else course_col

    st.sidebar.caption("情感分析：jieba 分词 + 情感词典规则，不使用大模型。")

    # 清洗
    info = {"raw_rows": len(raw), "empty": 0, "duplicates": 0}
    df = pd.DataFrame()
    df["评价内容"] = raw[text_col].astype(str).str.strip()
    df["课程"] = raw[course_col].astype(str).str.strip() if course_col else "未填写"
    df["课程"] = df["课程"].replace({"": "未填写", "nan": "未填写", "None": "未填写"})
    info["empty"] = int((df["评价内容"].isin(["", "nan", "None"])).sum())
    df = df[~df["评价内容"].isin(["", "nan", "None"])].copy()
    before = len(df)
    df = df.drop_duplicates(subset=["评价内容", "课程"]).reset_index(drop=True)
    info["duplicates"] = before - len(df)

    if df.empty:
        st.error("清洗后没有有效评价。")
        return

    scored = df["评价内容"].map(score_text)
    df["情感得分"] = [x[0] for x in scored]
    df["情感"] = [x[1] for x in scored]
    df["正面词"] = ["、".join(x[2]) for x in scored]
    df["负面词"] = ["、".join(x[3]) for x in scored]
    df["字数"] = df["评价内容"].str.len()
    info["clean_rows"] = len(df)
    info["courses"] = df["课程"].nunique()

    # 全局筛选
    st.sidebar.markdown("### 筛选")
    course_vals = sorted(df["课程"].unique())
    selected_courses = st.sidebar.multiselect("课程", course_vals, default=course_vals)
    selected_courses = [c for c in selected_courses if c in course_vals]
    selected_sentiments = st.sidebar.multiselect("情感", ["正面", "中性", "负面"], default=["正面", "中性", "负面"])
    keyword = st.sidebar.text_input("包含关键词", placeholder="例如：作业、考试、案例")

    view = df[df["课程"].isin(selected_courses) & df["情感"].isin(selected_sentiments)]
    if keyword.strip():
        view = view[view["评价内容"].str.contains(keyword.strip(), case=False, na=False)]

    st.markdown(f"""
    <div class="hero">
      <h1>课程评价情感分析器</h1>
      <p>数据来源：{esc(source_name)}　·　jieba 分词 + 情感词典规则分析（可解释，不调用大模型）</p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("### 数据质量")
    quality = f"原始 {info['raw_rows']} 条，清洗后 {info['clean_rows']} 条"
    if info["empty"]:
        quality += f"；空评价 {info['empty']} 条"
    if info["duplicates"]:
        quality += f"；重复 {info['duplicates']} 条"
    st.sidebar.markdown(f"<div class='quality'>{esc(quality)}</div>", unsafe_allow_html=True)

    if view.empty:
        st.warning("当前筛选条件下没有评价，请放宽筛选或清空关键词。")
        return

    total = len(view)
    pos_rate = (view["情感"] == "正面").mean()
    neu_rate = (view["情感"] == "中性").mean()
    neg_rate = (view["情感"] == "负面").mean()
    avg_len = view["字数"].mean()
    kpi_cards = [
        ("评价数", f"{total:,}", "当前筛选"),
        ("正面率", f"{pos_rate * 100:.1f}%", "正面评价占比"),
        ("中性率", f"{neu_rate * 100:.1f}%", "中性评价占比"),
        ("负面率", f"{neg_rate * 100:.1f}%", "负面评价占比"),
    ]
    st.markdown('<div class="kpi-grid">' + ''.join(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="hint">{hint}</div></div>'
        for label, value, hint in kpi_cards) + '</div>', unsafe_allow_html=True)

    # 自动结论
    extra_stop = set(df["课程"].unique()) | {"这门课", "这门课程"}
    freq_all = word_freq(df, extra_stop)
    top_all = freq_all.most_common(5)
    top_course = df.groupby("课程")["情感"].apply(lambda s: (s == "正面").mean()).sort_values(ascending=False)
    best_course = top_course.index[0] if not top_course.empty else "—"
    worst_course = top_course.index[-1] if not top_course.empty else "—"
    insights = [
        f"当前共 {total} 条评价：正面 {pos_rate * 100:.1f}%，中性 {neu_rate * 100:.1f}%，负面 {neg_rate * 100:.1f}%。",
        f"正面率最高的课程是「{best_course}」，最低的是「{worst_course}」。",
        "整体高频词：" + "、".join(f"{w}（{c}）" for w, c in top_all[:5]) + "。",
        f"评价平均长度约 {avg_len:.0f} 字。",
    ]
    if "作业" in df["评价内容"].str.cat(sep=""):
        sub = view[view["评价内容"].str.contains("作业", na=False)]
        if len(sub) >= 3:
            rate = (sub["情感"] == "负面").mean()
            insights.append(f"提到「作业」的评论有 {len(sub)} 条，其中负面占 {rate * 100:.1f}%。")
    st.markdown('<div class="insight"><h4>自动结论</h4><ul>'
                + "".join(f"<li>{esc(x)}</li>" for x in insights) + "</ul></div>",
                unsafe_allow_html=True)

    # 图表：情感分布
    sent_df = sentiment_counts(view)
    fig_pie = px.pie(sent_df, names="情感", values="数量", hole=0.55,
                     color="情感", color_discrete_map=SENTIMENT_COLORS,
                     title="情感分布")
    fig_pie.update_traces(textinfo="label+percent", textfont=dict(color="#0f172a"))
    fig_pie.update_layout(legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"))
    style_fig(fig_pie, 380)

    # 课程对比：正面率 / 负面率
    course_df = (view.groupby("课程")
                 .agg(评论数=("评价内容", "size"),
                      正面率=("情感", lambda s: (s == "正面").mean()),
                      负面率=("情感", lambda s: (s == "负面").mean()))
                 .reset_index())
    course_long = course_df.melt(id_vars=["课程", "评论数"], value_vars=["正面率", "负面率"],
                                 var_name="指标", value_name="比例")
    fig_course = px.bar(course_long, x="课程", y="比例", color="指标", barmode="group",
                        text="比例", title="各课程正面率 / 负面率",
                        color_discrete_map={"正面率": "#16a34a", "负面率": "#dc2626"})
    fig_course.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False)
    fig_course.update_yaxes(tickformat=".0%", range=[0, 1.18])
    style_fig(fig_course, 370)

    # 词频图
    top_words = freq_all.most_common(15)
    if top_words:
        word_df = pd.DataFrame(top_words, columns=["词语", "次数"]).sort_values("次数")
        fig_words = px.bar(word_df, x="次数", y="词语", orientation="h", text="次数",
                           title="高频词 Top 15", color="次数", color_continuous_scale="Purples")
        fig_words.update_traces(textposition="outside", cliponaxis=False)
        fig_words.update_coloraxes(showscale=False)
        fig_words.update_xaxes(range=[0, max(word_df["次数"].max() * 1.18, 1)])
        style_fig(fig_words, 420)
    else:
        fig_words = None

    pos_freq = word_freq(view, extra_stop, "正面")
    neg_freq = word_freq(view, extra_stop, "负面")

    def word_bar(freq: Counter, title: str, color: str):
        top = freq.most_common(10)
        if not top:
            return None
        data = pd.DataFrame(top, columns=["词语", "次数"]).sort_values("次数")
        fig = px.bar(data, x="次数", y="词语", orientation="h", text="次数", title=title)
        fig.update_traces(marker_color=color, textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, max(data["次数"].max() * 1.18, 1)])
        style_fig(fig, 340)
        return fig

    fig_pos = word_bar(pos_freq, "正面评价高频词 Top 10", "#16a34a")
    fig_neg = word_bar(neg_freq, "负面评价高频词 Top 10", "#dc2626")

    # 代表评论
    pos_top = view[view["情感"] == "正面"].sort_values("情感得分", ascending=False).head(3)
    neg_top = view[view["情感"] == "负面"].sort_values("情感得分").head(3)

    tab1, tab2, tab3 = st.tabs(["总览", "关键词与词云", "评论明细"])

    with tab1:
        st.plotly_chart(fig_pie, width="stretch", key="pie_tab")
        st.plotly_chart(fig_course, width="stretch", key="course_tab")
        st.markdown("### 代表性评论")
        q1, q2 = st.columns(2)
        with q1:
            st.markdown("**最正面**")
            if pos_top.empty:
                st.caption("当前筛选下没有正面评价。")
            for _, row in pos_top.iterrows():
                st.markdown(f"<div class='quote'><b>{esc(row['课程'])}</b>　{esc(row['评价内容'])}</div>",
                            unsafe_allow_html=True)
        with q2:
            st.markdown("**最负面**")
            if neg_top.empty:
                st.caption("当前筛选下没有负面评价。")
            for _, row in neg_top.iterrows():
                st.markdown(f"<div class='quote'><b>{esc(row['课程'])}</b>　{esc(row['评价内容'])}</div>",
                            unsafe_allow_html=True)

    with tab2:
        cloud = make_wordcloud(freq_all)
        if cloud is not None:
            st.markdown("### 评价词云")
            st.image(cloud, width="stretch")
        else:
            st.info("当前筛选下没有可生成词云的词语。")
        if fig_words is not None:
            st.plotly_chart(fig_words, width="stretch", key="words_tab")
        if fig_pos is not None:
            st.plotly_chart(fig_pos, width="stretch", key="pos_tab")
        if fig_neg is not None:
            st.plotly_chart(fig_neg, width="stretch", key="neg_tab")
        if fig_pos is None and fig_neg is None:
            st.info("正面或负面评价不足，暂无情感关键词对比。")

    with tab3:
        st.markdown("### 评价明细")
        st.caption("“情感得分”由情感词典累加得到：正数偏正面、负数偏负面；|得分| < 1 归为中性。")
        show = view[["课程", "评价内容", "情感", "情感得分", "正面词", "负面词", "字数"]].copy()
        st.dataframe(show, width="stretch", hide_index=True, height=430)
        st.download_button(
            "下载当前筛选结果 CSV",
            data=show.to_csv(index=False).encode("utf-8-sig"),
            file_name="课程评价情感分析结果.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
