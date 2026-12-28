"""TextLens · 文本智能分析台 — Streamlit Web 应用。

功能：中英文分词、词频统计、词典情感分析、TF-IDF 关键词提取、
可读性评估、词云与可视化图表，支持文本粘贴 / 文件上传 / 一键导出报告。
"""

from __future__ import annotations

import csv
import io
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from analyzer import AnalysisResult, analyze

# ---------------------------------------------------------------------------
# 页面配置与样式
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TextLens · 文本智能分析台",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; }
    .hero {
        background: linear-gradient(120deg, #2563eb 0%, #7c3aed 55%, #db2777 100%);
        color: #fff; border-radius: 16px; padding: 1.5rem 2rem; margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(37, 99, 235, .18);
    }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 1.9rem; letter-spacing: .5px; }
    .hero p { margin: 0; opacity: .92; font-size: .98rem; }
    .chip {
        display: inline-block; padding: .22rem .7rem; border-radius: 999px;
        background: rgba(255,255,255,.18); font-size: .8rem; margin-right: .4rem;
    }
    .metric-box {
        border: 1px solid #e5e7eb; border-radius: 12px; padding: .85rem 1rem;
        background: #f8fafc; text-align: center;
    }
    .metric-box .val { font-size: 1.45rem; font-weight: 700; color: #1e3a8a; }
    .metric-box .lab { font-size: .78rem; color: #64748b; margin-top: .15rem; }
    .footer-note { text-align: center; color: #94a3b8; font-size: .8rem; margin-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 中文字体准备（云端环境默认无中文字体，优先复用系统字体，其次联网缓存）
# ---------------------------------------------------------------------------
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
FONT_URL = "https://cdn.jsdelivr.net/gh/anthonyfok/fonts-wqy-microhei@master/wqy-microhei.ttc"
CACHE_FONT = Path("/tmp/textlens_chinese_font.ttc")


@st.cache_resource(show_spinner=False)
def setup_chinese_font() -> str | None:
    """返回可用于 matplotlib / wordcloud 的中文字体路径，失败返回 None。"""
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return path
    try:
        if not CACHE_FONT.exists():
            urllib.request.urlretrieve(FONT_URL, CACHE_FONT)
        if CACHE_FONT.stat().st_size > 100_000:
            return str(CACHE_FONT)
    except Exception:
        pass
    for f in fm.fontManager.ttflist:
        if any(k in f.name.lower() for k in ("cjk", "hei", "song", "han", "pingfang")):
            return f.fname
    return None


FONT_PATH = setup_chinese_font()
if FONT_PATH:
    try:
        fm.fontManager.addfont(FONT_PATH)
        prop = fm.FontProperties(fname=FONT_PATH)
        matplotlib.rcParams["font.family"] = prop.get_name()
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False

try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

# ---------------------------------------------------------------------------
# 示例文本
# ---------------------------------------------------------------------------
SAMPLES = {
    "中文 · 产品评价": (
        "这款文本分析工具非常出色，界面清晰、操作便捷，分析结果也很准确。"
        "我特别喜欢它的词云和关键词提取功能，帮助团队快速了解用户反馈的重点。"
        "部署过程十分流畅，文档写得详细又专业，整体体验让人满意，值得推荐给有需要的同事。"
        "唯一的问题是处理超长文本时稍微有点慢，偶尔还会出现加载延迟，希望后续版本能够优化性能。"
        "尽管存在一点小缺陷，但从实用性、稳定性和性价比来看，它仍然是一款优秀的产品。"
    ),
    "中文 · 城市交通": (
        "近年来，城市公共交通系统持续升级，智能调度平台让公交运行更加高效与稳定。"
        "通过实时客流分析与线路优化，高峰时段的拥堵问题得到一定缓解，乘客等待时间明显缩短。"
        "新能源公交车的大规模投运降低了运营能耗与尾气排放，为绿色出行提供了有力支撑。"
        "不过，部分老旧站点的无障碍设施仍然不完善，换乘指引也不够清晰，乘客投诉时有发生。"
        "整体来看，智慧公交建设成效显著，但仍需在服务细节与人性化体验上继续改进。"
    ),
    "English · Product Review": (
        "This text analytics web app is excellent and surprisingly easy to use. "
        "The dashboard is clean, the visualizations are beautiful, and the keyword extraction "
        "is genuinely helpful for understanding customer feedback. Deployment on the cloud was "
        "fast and smooth, and the documentation is very clear. However, processing extremely "
        "large documents can be a bit slow and occasionally causes a minor delay. "
        "Overall, it is a reliable and useful tool that I would happily recommend to my team."
    ),
}


def make_bar_chart(items: list[tuple[str, float]], title: str, color: str = "#4f46e5") -> None:
    """绘制横向条形图，自动适配中文字体。"""
    if not items:
        st.info("暂无可展示的数据")
        return
    items = items[::-1]
    labels = [k if len(k) <= 14 else k[:13] + "…" for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.38 * len(items))), dpi=130)
    bars = ax.barh(labels, values, color=color, edgecolor="none", height=0.68)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:g}", va="center", fontsize=9, color="#334155")
    ax.set_xlim(0, max(values) * 1.18)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def make_wordcloud(counts: dict[str, int]) -> None:
    """生成词云；若字体不可用则给出降级提示。"""
    if not counts:
        st.info("暂无可生成词云的词语")
        return
    if not HAS_WORDCLOUD:
        st.warning("词云组件未安装，已展示词频条形图。")
        return
    if not FONT_PATH:
        st.warning("云端未检测到中文字体，中文词云可能显示方框；可参考下方词频表。")
    try:
        wc = WordCloud(
            width=900, height=420, background_color="white",
            font_path=FONT_PATH, max_words=80, colormap="viridis",
            contour_width=0, margin=12,
        ).generate_from_frequencies(counts)
        fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        fig.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as exc:
        st.warning(f"词云渲染失败（{exc}），已跳过，请参考词频统计。")


def render_report_md(r: AnalysisResult, top_n: int) -> str:
    """生成 Markdown 格式分析报告。"""
    lines = [
        f"# TextLens 文本分析报告", "",
        f"- 检测语言：{r.language}",
        f"- 字符数（含空白 / 不含空白）：{r.char_count} / {r.char_no_space}",
        f"- 分词后词数：{r.word_count}（唯一词：{r.unique_word_count}）",
        f"- 句子数：{r.sentence_count}，段落数：{r.paragraph_count}",
        f"- 平均句长（词）：{r.avg_sentence_len}，词汇丰富度：{r.lexical_diversity}",
        f"- 情感倾向：{r.sentiment_label}（得分 {r.sentiment_score}）",
        f"- 可读性评分：{r.readability}（{r.readability_label}）", "",
        "## 高频词 Top " + str(top_n), "",
        "| 排名 | 词语 | 频次 |", "| --- | --- | --- |",
    ]
    for i, (word, cnt) in enumerate(r.token_counts.most_common(top_n), 1):
        lines.append(f"| {i} | {word} | {cnt} |")
    lines += ["", "## TF-IDF 关键词 Top 10", "", "| 排名 | 关键词 | 权重 |", "| --- | --- | --- |"]
    for i, (word, weight) in enumerate(r.keywords[:10], 1):
        lines.append(f"| {i} | {word} | {weight} |")
    return "\n".join(lines)


def render_report_csv(r: AnalysisResult, top_n: int) -> str:
    """生成词频 CSV 内容。"""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["rank", "word", "count"])
    for i, (word, cnt) in enumerate(r.token_counts.most_common(top_n), 1):
        writer.writerow([i, word, cnt])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ 分析设置")
    input_mode = st.radio("文本来源", ["示例文本", "手动输入", "上传文件"], index=0)
    language = st.selectbox("分析语言", ["自动检测", "中文", "英文"], index=0)
    remove_stopwords = st.checkbox("过滤停用词", value=True, help="移除「的、了、the、and」等无实义词")
    top_n = st.slider("高频词展示数量", 5, 25, 12)
    st.divider()
    st.markdown("### 📦 项目信息")
    st.caption("**TextLens** · 基于 Streamlit 的开源文本分析工具")
    st.caption("技术栈：Python · Streamlit · jieba · pandas · matplotlib")
    st.caption("源码仓库：github.com/Y-yyn/text-analysis-webapp")
    st.divider()
    st.caption("支持中英双语 · 数据仅在本地会话中处理，不上传服务器")

# ---------------------------------------------------------------------------
# 主区域：文本输入
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>📝 TextLens · 文本智能分析台</h1>
      <p>一键完成中英文分词、词频统计、情感倾向、关键词提取与可读性评估</p>
      <div>
        <span class="chip">中文 / English</span>
        <span class="chip">情感分析</span>
        <span class="chip">TF-IDF 关键词</span>
        <span class="chip">词云可视化</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

raw_text = ""
if input_mode == "示例文本":
    sample_name = st.selectbox("选择示例语料", list(SAMPLES.keys()))
    raw_text = SAMPLES[sample_name]
    st.text_area("文本内容（可自由编辑）", raw_text, height=220, key="sample_area")
    raw_text = st.session_state["sample_area"]
elif input_mode == "手动输入":
    raw_text = st.text_area(
        "在这里粘贴需要分析的文本",
        height=260,
        placeholder="请输入中文或英文文本，例如一段产品评价、新闻或报告……",
        key="manual_area",
    )
else:
    uploaded = st.file_uploader("上传文本文件", type=["txt", "md", "csv", "log"], help="建议使用 UTF-8 编码")
    if uploaded is not None:
        content = uploaded.getvalue()
        for enc in ("utf-8", "utf-8-sig", "gbk", "latin-1"):
            try:
                raw_text = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        st.caption(f"已读取文件：{uploaded.name}（{len(raw_text)} 字符）")
    else:
        st.info("请上传一个 .txt / .md / .csv 文件，或切换到「示例文本」快速体验。")

st.button("🔄 重新分析", type="primary", use_container_width=True)

if not raw_text.strip():
    st.info("👆 请输入或选择一段文本，然后点击「开始分析」。")
    st.stop()

with st.spinner("正在进行文本分析…"):
    result = analyze(raw_text, language=language, remove_stopwords=remove_stopwords)

# ---------------------------------------------------------------------------
# 核心指标卡片
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5, c6 = st.columns(6)
metrics = [
    ("字符数", result.char_count),
    ("分词词数", result.word_count),
    ("唯一词", result.unique_word_count),
    ("句子数", result.sentence_count),
    ("平均句长", result.avg_sentence_len),
    ("词汇丰富度", result.lexical_diversity),
]
for col, (label, value) in zip([c1, c2, c3, c4, c5, c6], metrics):
    with col:
        st.markdown(f'<div class="metric-box"><div class="val">{value}</div><div class="lab">{label}</div></div>',
                    unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# 结果标签页
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📊 概览与情感", "☁️ 词频与词云", "🔑 关键词与可读性", "📥 数据与报告"])

with tab1:
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("情感倾向分析")
        score = result.sentiment_score
        label = result.sentiment_label
        emoji = "😊" if label == "正面" else ("😞" if label == "负面" else "😐")
        badge_color = "#16a34a" if label == "正面" else ("#dc2626" if label == "负面" else "#d97706")
        st.markdown(f"### {emoji} {label}　<span style='color:{badge_color};font-size:.9rem'>综合得分 {score:+.3f}</span>",
                    unsafe_allow_html=True)
        st.progress((score + 1) / 2, text="情感极性：-1.0（负面） → +1.0（正面）")
        col_p, col_n = st.columns(2)
        with col_p:
            st.caption(f"✅ 正面命中词（{len(result.positive_hits)}）")
            if result.positive_hits:
                st.dataframe(pd.DataFrame(result.positive_hits[:8], columns=["词语", "权重"]),
                             hide_index=True, use_container_width=True)
            else:
                st.caption("无")
        with col_n:
            st.caption(f"⚠️ 负面命中词（{len(result.negative_hits)}）")
            if result.negative_hits:
                st.dataframe(pd.DataFrame(result.negative_hits[:8], columns=["词语", "权重"]),
                             hide_index=True, use_container_width=True)
            else:
                st.caption("无")
        st.caption("说明：基于内置中英文情感词典，结合否定词与程度副词加权计算。")
    with right:
        st.subheader("文本结构概览")
        info = pd.DataFrame({
            "指标": ["检测语言", "字符数（不含空白）", "段落数", "句子数", "平均句长（词/句）", "词汇丰富度（TTR）"],
            "数值": [result.language, result.char_no_space, result.paragraph_count,
                     result.sentence_count, result.avg_sentence_len, result.lexical_diversity],
        })
        st.dataframe(info, hide_index=True, use_container_width=True)
        if result.sentence_lengths:
            make_bar_chart(
                [(f"句 {i+1}", float(n)) for i, n in enumerate(result.sentence_lengths[:10])],
                "各句词数分布（前 10 句）", "#0ea5e9",
            )

with tab2:
    common = result.token_counts.most_common(top_n)
    c_left, c_right = st.columns([1.1, 1])
    with c_left:
        st.subheader(f"高频词 Top {top_n}")
        make_bar_chart([(w, float(c)) for w, c in common], f"词频统计（Top {top_n}）", "#6366f1")
    with c_right:
        st.subheader("词云可视化")
        make_wordcloud(dict(result.token_counts.most_common(100)))
    with st.expander("查看完整词频表"):
        df_freq = pd.DataFrame(common, columns=["词语", "频次"])
        st.dataframe(df_freq, hide_index=True, use_container_width=True)

with tab3:
    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        st.subheader("TF-IDF 关键词提取")
        make_bar_chart(result.keywords[:10], "关键词权重（TF-IDF）", "#ec4899")
    with c_right:
        st.subheader("可读性评估")
        st.metric("可读性评分", result.readability, delta=result.readability_label)
        st.progress(result.readability / 100)
        st.caption(
            "英文采用 Flesch Reading Ease（分值越高越易读）；"
            "中文采用基于平均句长的易读性近似评分。"
        )
        st.subheader("高频关键词一览")
        st.dataframe(pd.DataFrame(result.keywords[:10], columns=["关键词", "TF-IDF 权重"]),
                     hide_index=True, use_container_width=True)

with tab4:
    st.subheader("导出分析结果")
    st.caption("可将词频数据或完整 Markdown 报告下载到本地。")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ 下载词频 CSV",
            data=render_report_csv(result, top_n).encode("utf-8-sig"),
            file_name="textlens_wordfreq.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "⬇️ 下载完整分析报告 (Markdown)",
            data=render_report_md(result, top_n).encode("utf-8"),
            file_name="textlens_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with st.expander("预览 Markdown 报告"):
        st.markdown(render_report_md(result, top_n))

st.markdown('<div class="footer-note">TextLens · 由 Streamlit 驱动 · 开源文本分析 Web 应用</div>',
            unsafe_allow_html=True)
