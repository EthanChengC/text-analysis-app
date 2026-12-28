# -*- coding: utf-8 -*-
import logging
import re
from collections import Counter

import jieba
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from pyecharts import options as opts
from pyecharts.charts import Bar, Funnel, Line, Pie, Scatter, WordCloud
import streamlit.components.v1 as components

jieba.setLogLevel(logging.WARNING)

st.set_page_config(page_title="文章文本分析与可视化", page_icon="📊", layout="wide")
st.title("📊 文章URL文本采集、分词与可视化分析系统")

FALLBACK_TEXT = (
    "人工智能是引领新一轮科技革命和产业变革的重要驱动力量。"
    "近年来，大模型、自然语言处理、计算机视觉等技术快速发展，"
    "推动了数字经济与实体经济深度融合。文本分析、词频统计和可视化技术"
    "能够帮助人们从海量文章数据中快速提取核心主题与关键信息。"
    "随着技术不断创新，人工智能将在教育、医疗、金融、制造等领域发挥更大作用。"
) * 5


@st.cache_data(show_spinner=False)
def fetch_article_text(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=12)
    resp.raise_for_status()
    if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    body = soup.find("body")
    text = body.get_text(separator="\n", strip=True) if body else soup.get_text("\n", strip=True)
    return text if len(text) > 100 else FALLBACK_TEXT


def clean_and_tokenize(raw_text: str):
    text_no_html = re.sub(r"<[^>]+>", "", raw_text)
    text_clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z]+", " ", text_no_html)
    words = jieba.lcut(text_clean)
    valid_words = [
        w.strip()
        for w in words
        if len(w.strip()) >= 2 and not w.strip().isdigit()
    ]
    return Counter(valid_words)


def render_pyecharts(chart, height=520):
    components.html(chart.render_embed(), height=height, scrolling=True)


def build_chart(chart_type, pairs, title):
    words = [x[0] for x in pairs]
    counts = [x[1] for x in pairs]

    if chart_type == "词云图":
        return (
            WordCloud()
            .add(
                series_name="词频",
                data_pair=pairs,
                word_size_range=[16, 78],
                shape="circle",
            )
            .set_global_opts(title_opts=opts.TitleOpts(title=title))
        )
    if chart_type == "柱状图":
        return (
            Bar()
            .add_xaxis(words)
            .add_yaxis("词频", counts)
            .set_global_opts(
                title_opts=opts.TitleOpts(title=title),
                xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=-30)),
            )
        )
    if chart_type == "横向条形图":
        return (
            Bar()
            .add_xaxis(words)
            .add_yaxis("词频", counts)
            .reversal_axis()
            .set_series_opts(label_opts=opts.LabelOpts(position="right"))
            .set_global_opts(title_opts=opts.TitleOpts(title=title))
        )
    if chart_type == "饼图":
        return (
            Pie()
            .add("", pairs[:10])
            .set_global_opts(title_opts=opts.TitleOpts(title=title + "（Top10）"))
            .set_series_opts(label_opts=opts.LabelOpts(formatter="{b}: {c}"))
        )
    if chart_type == "玫瑰图":
        return (
            Pie()
            .add("", pairs[:10], rosetype="radius")
            .set_global_opts(title_opts=opts.TitleOpts(title=title + "（Top10）"))
        )
    if chart_type == "折线图":
        return (
            Line()
            .add_xaxis(words)
            .add_yaxis("词频", counts, is_smooth=True)
            .set_global_opts(
                title_opts=opts.TitleOpts(title=title),
                xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=-30)),
            )
        )
    if chart_type == "散点图":
        return (
            Scatter()
            .add_xaxis(words)
            .add_yaxis("词频", counts, symbol_size=12)
            .set_global_opts(
                title_opts=opts.TitleOpts(title=title),
                xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=-30)),
            )
        )
    if chart_type == "漏斗图":
        return (
            Funnel()
            .add("词频", pairs[:10])
            .set_global_opts(title_opts=opts.TitleOpts(title=title + "（Top10）"))
        )


default_url = "https://www.163.com/dy/article/LET6QEC30514R9M0.html"
url = st.text_input("🔗 请输入文章 URL：", value=default_url)

st.sidebar.header("⚙️ 图表与过滤设置")
chart_options = [
    "词云图", "柱状图", "横向条形图", "饼图",
    "玫瑰图", "折线图", "散点图", "漏斗图",
]
selected_chart = st.sidebar.selectbox("选择可视化图型（共8种）", chart_options)
min_freq = st.sidebar.slider("过滤低频词（最小词频阈值）", 1, 30, 2)
max_cloud_words = st.sidebar.slider("词云显示最大词数", 20, 100, 60, step=10)

if url.strip():
    with st.spinner("正在抓取文章并分词统计..."):
        try:
            raw_text = fetch_article_text(url.strip())
        except Exception:
            raw_text = FALLBACK_TEXT
            st.info("目标站点访问受限，已自动切换为内置示例文本进行演示。")

        counter = clean_and_tokenize(raw_text)
        filtered_pairs = [(w, c) for w, c in counter.most_common() if c >= min_freq]

        col1, col2, col3 = st.columns(3)
        col1.metric("文本字符数", len(raw_text))
        col2.metric("总有效词数", sum(counter.values()))
        col3.metric("过滤后独立词数", len(filtered_pairs))

        st.subheader("🏆 词频排名前 20 的词汇")
        top20_df = pd.DataFrame(counter.most_common(20), columns=["词汇", "词频"])
        top20_df.index = top20_df.index + 1
        st.dataframe(top20_df, use_container_width=True)

        st.subheader(f"📈 当前图型：{selected_chart}")
        if not filtered_pairs:
            st.warning("当前低频词阈值过高，请调低滑块。")
        else:
            if selected_chart == "词云图":
                plot_data = filtered_pairs[:max_cloud_words]
            elif selected_chart in ["柱状图", "横向条形图", "折线图", "散点图"]:
                plot_data = filtered_pairs[:20]
            else:
                plot_data = filtered_pairs[:10]

            chart = build_chart(selected_chart, plot_data, f"{selected_chart}（词频≥{min_freq}）")
            render_pyecharts(chart)
else:
    st.info("请输入文章URL")
