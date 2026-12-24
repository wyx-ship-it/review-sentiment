# 课程评价情感分析器

Streamlit Web 应用：上传课程评价（CSV / TXT / Excel），自动完成中文分词、情感分类、词云、高频词与评论明细。

## 功能

- 上传 CSV / TXT / Excel，或使用内置示例（6 门课程 × 25 条，共 150 条）
- 自动识别“评价内容”列，可选“课程”列
- 清洗：空评价、完全重复（按评价内容 + 课程）
- 情感分析：jieba 分词 + 情感词典规则，分为正面 / 中性 / 负面
  - 不使用大模型、不调用外部 API，结果可解释
- 顶部指标：评价数、正面率、中性率、负面率
- 自动结论：整体情绪、正面率最高/最低课程、高频词、平均字数、提到“作业”的负面占比
- 图表：
  - 情感分布环形图
  - 各课程正面率 / 负面率对比
  - 高频词 Top 15
  - 正面评价 / 负面评价高频词 Top 10
  - 词云
- 筛选：课程、情感、关键词
- 代表性评论：最正面 3 条、最负面 3 条
- 导出当前筛选结果 CSV

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

浏览器打开 `http://localhost:8501`。

## 部署到 Streamlit Community Cloud

1. 在 GitHub 新建 Public 仓库，例如 `review-sentiment`
2. 上传本目录文件：
   - `streamlit_app.py`
   - `requirements.txt`
   - `packages.txt`
   - `README.md`
   - `samples/课程评价示例.csv`
3. 在 https://share.streamlit.io 新建 app：
   - Repository：你的账号 / `review-sentiment`
   - Branch：`main`
   - Main file path：`streamlit_app.py`
4. Deploy，等待构建完成，提交生成的 `.streamlit.app` 域名

> `packages.txt` 里的 `fonts-noto-cjk` 用于让云端词云正确显示中文，不要漏传。
>
> 这是基于情感词典的规则分析，不是大模型；结果适合做快速概览，不等同于人工逐条标注。
