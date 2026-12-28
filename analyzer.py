"""文本分析核心模块：分词、统计、情感分析、关键词提取与可读性指标。"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import jieba

# ---------------------------------------------------------------------------
# 停用词表（中英文常用虚词、标点与高频无实义词）
# ---------------------------------------------------------------------------
ZH_STOPWORDS = set("""
的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们 这个 那个
这 那 在 有 我 你 他 她 它 不 也 很 到 说 要 去 会 着 看 好 自己 这 那 里
对 从 向 把 被 给 让 并 又 再 还 但 但是 如果 因为 所以 虽然 然后 已经 可以
通过 进行 以及 对于 关于 之后 之前 之间 其中 一种 一些 这样 那样 什么 怎么
吗 呢 吧 啊 呀 哦 嗯 啦 嘛 吧 呀 被 把 给 使 令 以 为 于 之 其 此 该 各 每
个 些 种 类 等 上 下 中 内 外 前 后 左 右 时 时候 现在 今天 明天 昨天 年 月 日
""".split())

EN_STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from as is are was were
be been being have has had do does did doing will would shall should can could may
might must not no nor so such than that this these those it its he she they them his
her their we us our you your i me my who whom which what where when why how all any
both each few more most other some only own same too very just about into over under
again further once here there also s t don didn doesn isn aren wasn weren won wouldn
couldn shouldn haven hasn hadn
""".split())

# ---------------------------------------------------------------------------
# 情感词典（含程度权重），用于可解释的词典规则打分
# ---------------------------------------------------------------------------
ZH_POSITIVE = {
    "优秀": 3, "出色": 3, "卓越": 3, "精彩": 3, "完美": 3, " fantastic": 0,
    "满意": 2, "喜欢": 2, "好评": 2, "推荐": 2, "便捷": 2, "高效": 2, "稳定": 2,
    "美观": 2, "清晰": 2, "友好": 2, "专业": 2, "可靠": 2, "智能": 2, "创新": 2,
    "好": 1, "棒": 2, "快": 1, "美": 1, "强": 1, "赞": 2, "优": 1, "开心": 2,
    "高兴": 2, "惊喜": 3, "值得": 2, "方便": 2, "实用": 2, "流畅": 2, "贴心": 2,
    "提升": 1, "增长": 1, "成功": 2, "突破": 2, "领先": 2, "温暖": 2, "幸福": 3,
    "感谢": 2, "支持": 1, "肯定": 2, "便利": 2, "简洁": 2, "直观": 2, "准确": 2,
}
ZH_NEGATIVE = {
    "糟糕": 3, "差劲": 3, "糟糕透顶": 4, "失望": 3, "垃圾": 4, "崩溃": 3, "诈骗": 4,
    "问题": 1, "错误": 2, "故障": 2, "卡顿": 2, "缓慢": 2, "延迟": 1, "复杂": 1,
    "难用": 3, "不便": 2, "模糊": 1, "粗糙": 2, "失败": 2, "亏损": 2, "下降": 1,
    "差": 2, "坏": 2, "慢": 1, "贵": 1, "烂": 3, "烦": 2, "累": 1, "难": 1,
    "不满": 2, "投诉": 3, "担心": 2, "焦虑": 2, "生气": 3, "愤怒": 3, "讨厌": 3,
    "浪费": 2, "缺陷": 2, "漏洞": 2, "落后": 2, "拥堵": 2, "拥挤": 2, "迟钝": 2,
    "不动": 2, "无法": 1, "不能": 1, "没有": 0,
}
EN_POSITIVE = {
    "excellent": 3, "amazing": 3, "awesome": 3, "perfect": 3, "outstanding": 3,
    "great": 2, "good": 2, "love": 3, "liked": 2, "like": 2, "best": 3, "better": 2,
    "happy": 2, "pleased": 2, "satisfied": 2, "recommend": 2, "useful": 2,
    "helpful": 2, "easy": 2, "fast": 2, "clean": 1, "beautiful": 2, "smooth": 2,
    "reliable": 2, "efficient": 2, "innovative": 2, "impressive": 3, "wonderful": 3,
    "thank": 2, "thanks": 2, "success": 2, "win": 2, "improve": 1, "strong": 1,
}
EN_NEGATIVE = {
    "terrible": 3, "awful": 3, "horrible": 3, "worst": 4, "bad": 2, "poor": 2,
    "hate": 3, "disappointed": 3, "disappointing": 3, "broken": 3, "bug": 2,
    "bugs": 2, "slow": 2, "crash": 3, "crashed": 3, "failed": 2, "fail": 2,
    "error": 2, "difficult": 2, "hard": 1, "confusing": 2, "expensive": 1,
    "useless": 3, "waste": 2, "angry": 3, "sad": 2, "worried": 2, "problem": 1,
    "problems": 1, "delay": 1, "crowded": 2, "ugly": 2, "annoying": 2,
}
ZH_INTENSIFIERS = {"非常": 1.6, "极其": 1.8, "特别": 1.5, "十分": 1.5, "很": 1.3, "太": 1.4, "超": 1.4, "相当": 1.3, "稍微": 0.7, "有点": 0.7, "略微": 0.7}
ZH_NEGATORS = {"不", "没", "没有", "无", "并非", "并非是", "未"}
EN_INTENSIFIERS = {"very": 1.4, "extremely": 1.7, "really": 1.3, "quite": 1.2, "slightly": 0.7, "somewhat": 0.7}
EN_NEGATORS = {"not", "never", "no", "hardly", "without"}

# 清理字典中的误写键
ZH_POSITIVE.pop(" fantastic", None)
ZH_NEGATIVE.pop("没有", None)


@dataclass
class AnalysisResult:
    """一次文本分析的完整结果。"""
    text: str
    language: str
    tokens: List[str] = field(default_factory=list)
    token_counts: Counter = field(default_factory=Counter)
    sentences: List[str] = field(default_factory=list)
    paragraphs: List[str] = field(default_factory=list)
    char_count: int = 0
    char_no_space: int = 0
    word_count: int = 0
    unique_word_count: int = 0
    sentence_count: int = 0
    paragraph_count: int = 0
    avg_sentence_len: float = 0.0
    lexical_diversity: float = 0.0
    sentiment_score: float = 0.0
    sentiment_label: str = "中性"
    positive_hits: List[Tuple[str, float]] = field(default_factory=list)
    negative_hits: List[Tuple[str, float]] = field(default_factory=list)
    keywords: List[Tuple[str, float]] = field(default_factory=list)
    readability: float = 0.0
    readability_label: str = ""
    sentence_lengths: List[int] = field(default_factory=list)


def detect_language(text: str) -> str:
    """根据中日韩字符占比自动判断文本主要语言。"""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if cjk == 0 and latin == 0:
        return "中文"
    return "中文" if cjk >= latin * 0.35 else "英文"


def tokenize(text: str, language: str, remove_stopwords: bool = True) -> List[str]:
    """按语言分词并可过滤停用词。"""
    if language == "中文":
        raw = [w.strip().lower() for w in jieba.lcut(text)]
        tokens = [w for w in raw if len(w) >= 2 and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", w)]
        stopwords = ZH_STOPWORDS
    else:
        tokens = [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+", text)]
        stopwords = EN_STOPWORDS
    if remove_stopwords:
        tokens = [w for w in tokens if w not in stopwords]
    return tokens


def split_sentences(text: str, language: str) -> List[str]:
    """按中英文标点切分句子。"""
    if language == "中文":
        parts = re.split(r"[。！？!?；;]+|\n+", text)
    else:
        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def analyze_sentiment(tokens: List[str], language: str) -> Tuple[float, str, List[Tuple[str, float]], List[Tuple[str, float]]]:
    """基于情感词典与否定/程度词规则计算情感得分。"""
    pos_dict = ZH_POSITIVE if language == "中文" else EN_POSITIVE
    neg_dict = ZH_NEGATIVE if language == "中文" else EN_NEGATIVE
    intensifiers = ZH_INTENSIFIERS if language == "中文" else EN_INTENSIFIERS
    negators = ZH_NEGATORS if language == "中文" else EN_NEGATORS

    positive_hits: List[Tuple[str, float]] = []
    negative_hits: List[Tuple[str, float]] = []
    window = 3
    for i, token in enumerate(tokens):
        base = pos_dict.get(token, 0) - neg_dict.get(token, 0)
        if base == 0:
            continue
        prev = tokens[max(0, i - window):i]
        multiplier = 1.0
        for w in prev:
            if w in negators:
                multiplier *= -0.8
            elif w in intensifiers:
                multiplier *= intensifiers[w]
        value = round(base * multiplier, 2)
        if value >= 0:
            positive_hits.append((token, value))
        else:
            negative_hits.append((token, abs(value)))

    pos_sum = sum(v for _, v in positive_hits)
    neg_sum = sum(v for _, v in negative_hits)
    total = pos_sum + neg_sum
    score = round((pos_sum - neg_sum) / total, 3) if total > 0 else 0.0
    if score >= 0.25:
        label = "正面"
    elif score <= -0.25:
        label = "负面"
    else:
        label = "中性"
    return score, label, positive_hits, negative_hits


def extract_keywords(tokens: List[str], sentences: List[str], top_n: int = 10) -> List[Tuple[str, float]]:
    """单文档 TF-IDF 关键词提取（以句子作为上下文窗口）。"""
    if not tokens or not sentences:
        return []
    n = len(sentences)
    counts = Counter(tokens)
    doc_freq: Counter = Counter()
    for sent in sentences:
        doc_freq.update(set(tokenize(sent, detect_language(sent), remove_stopwords=False)))
    scored = []
    for word, tf in counts.items():
        df = doc_freq.get(word, 0)
        idf = math.log(1 + (n + 1) / (df + 1))
        scored.append((word, round(tf * idf, 3)))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:top_n]


def readability_score(text: str, sentences: List[str], language: str) -> Tuple[float, str]:
    """英文使用 Flesch Reading Ease，中文使用平均句长与词长综合可读性近似分。"""
    if not sentences:
        return 0.0, "无有效句子"
    words = re.findall(r"[A-Za-z]+", text)
    syllables = 0
    for w in words:
        w = w.lower()
        groups = re.findall(r"[aeiouy]+", w)
        syllables += max(1, len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0))
    if language == "英文" and words and syllables:
        score = 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syllables / len(words))
        score = round(max(0.0, min(100.0, score)), 1)
        label = "易读" if score >= 60 else ("中等" if score >= 30 else "较难")
        return score, label
    avg_len = len(text.replace(" ", "")) / len(sentences)
    score = round(max(0.0, min(100.0, 100 - avg_len * 1.2)), 1)
    label = "易读" if score >= 60 else ("中等" if score >= 30 else "较难")
    return score, label


def analyze(text: str, language: str = "自动检测", remove_stopwords: bool = True) -> AnalysisResult:
    """执行完整文本分析并返回结构化结果。"""
    text = text.strip()
    lang = detect_language(text) if language == "自动检测" else language
    sentences = split_sentences(text, lang)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    tokens = tokenize(text, lang, remove_stopwords=remove_stopwords)
    counts = Counter(tokens)
    word_count = len(tokens)
    unique = len(counts)
    avg_sentence_len = round(word_count / len(sentences), 1) if sentences else 0.0
    diversity = round(unique / word_count, 3) if word_count else 0.0

    score, label, pos_hits, neg_hits = analyze_sentiment(tokens, lang)
    keywords = extract_keywords(tokens, sentences, top_n=15)
    readability, readability_label = readability_score(text, sentences, lang)

    return AnalysisResult(
        text=text,
        language=lang,
        tokens=tokens,
        token_counts=counts,
        sentences=sentences,
        paragraphs=paragraphs,
        char_count=len(text),
        char_no_space=len(re.sub(r"\s", "", text)),
        word_count=word_count,
        unique_word_count=unique,
        sentence_count=len(sentences),
        paragraph_count=max(1, len(paragraphs)),
        avg_sentence_len=avg_sentence_len,
        lexical_diversity=diversity,
        sentiment_score=score,
        sentiment_label=label,
        positive_hits=pos_hits,
        negative_hits=neg_hits,
        keywords=keywords,
        readability=readability,
        readability_label=readability_label,
        sentence_lengths=[len(tokenize(s, lang, remove_stopwords=False)) for s in sentences],
    )


if __name__ == "__main__":
    sample = "这款文本分析工具非常出色，界面清晰、操作便捷，分析结果也很准确。唯一的问题是处理超长文本时稍微有点慢，但整体仍然值得推荐！"
    r = analyze(sample)
    print("语言:", r.language, "词数:", r.word_count, "情感:", r.sentiment_label, r.sentiment_score)
    print("高频词:", r.token_counts.most_common(8))
    print("关键词:", r.keywords[:8])
