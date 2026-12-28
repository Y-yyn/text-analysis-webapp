# 📝 TextLens · 文本智能分析台

一个基于 **Streamlit** 的开源中英文文本分析 Web 应用，支持文本粘贴、文件上传、一键示例体验，并输出可视化分析结果与可下载报告。

## ✨ 核心功能

| 模块 | 说明 |
| --- | --- |
| 语言识别与分词 | 自动检测中/英文，中文使用 `jieba` 分词，英文使用正则分词，支持停用词过滤 |
| 文本基础统计 | 字符数、词数、唯一词数、句子数、段落数、平均句长、词汇丰富度（TTR） |
| 情感倾向分析 | 内置中英文情感词典，结合否定词与程度副词加权，输出极性得分与命中词明细 |
| 词频统计与词云 | Top N 词频横向条形图、词云可视化、完整词频表 |
| 关键词提取 | 单文档 TF-IDF 关键词权重排序 |
| 可读性评估 | 英文 Flesch Reading Ease、中文平均句长近似评分 |
| 报告导出 | 一键下载词频 CSV 与完整 Markdown 分析报告 |

## 🛠️ 技术栈

- Python 3.11+
- Streamlit 1.69
- jieba、pandas、numpy、matplotlib、wordcloud、Pillow

## 🚀 本地运行

```bash
git clone https://github.com/Y-yyn/text-analysis-webapp.git
cd text-analysis-webapp
pip install -r requirements.txt
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

## ☁️ 部署到 Streamlit Cloud

1. 将本仓库推送至 GitHub 并设为 **Public**。
2. 访问 [share.streamlit.io](https://share.streamlit.io)，使用 GitHub 账号登录并授权。
3. 点击 **New app** → 选择仓库 `Y-yyn/text-analysis-webapp`、分支 `main`、入口文件 `app.py`。
4. 点击 **Deploy**，等待构建完成（依赖由 `requirements.txt` 自动安装，Python 版本由 `runtime.txt` 指定）。
5. 获得公开访问链接即可分享。

## 📁 项目结构

```text
.
├── app.py                  # Streamlit 主界面与可视化
├── analyzer.py             # 分词、统计、情感、TF-IDF、可读性核心算法
├── requirements.txt        # 依赖清单
├── runtime.txt             # Python 版本声明（Streamlit Cloud）
├── .streamlit/config.toml  # 主题与服务端配置
└── README.md               # 项目说明
```

## 📄 许可证

MIT License · 欢迎学习与二次开发。
