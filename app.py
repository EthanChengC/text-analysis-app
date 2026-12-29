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

st.set_page_config(
    page_title="交互式文本分析 Web 应用",
    page_icon="📊",
    layout="wide",
)

# ---------- 常量 ----------
CHART_HEIGHT = 460
RENDER_HEIGHT = 480

HIGHLIGHT_COLOR = "#6d28d9"
HIGHLIGHT_BORDER = "#4c1d95"
DIM_TEXT_COLOR = "#9ca3af"
DIM_LINE_COLOR = "#d1d5db"

PASTEL_COLORS = [
    "#bfdbfe", "#bbf7d0", "#fde68a", "#fbcfe8", "#ddd6fe",
    "#fed7aa", "#bae6fd", "#fecaca", "#d9f99d", "#e9d5ff",
    "#cffafe", "#fef08a", "#f5d0fe", "#bbf7d0", "#bfdbfe",
    "#fde68a", "#fbcfe8", "#ddd6fe", "#fed7aa", "#bae6fd",
]

DEFAULT_URL = "https://www.chinanews.com.cn/"

FALLBACK_TEXT = (
    "中国人工智能产业快速发展，科技创新能力持续提升。"
    "近年来，大模型、自然语言处理、计算机视觉等技术加快落地，"
    "推动数字经济与实体经济深度融合。文本分析、词频统计与可视化技术"
    "能够帮助用户从海量新闻文本中快速提取核心主题与关键信息。"
) * 8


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
    return text if len(text) > 80 else FALLBACK_TEXT


@st.cache_data(show_spinner=False)
def analyze_text(raw_text: str):
    text_no_html = re.sub(r"<[^>]+>", "", raw_text)
    text_clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z]+", " ", text_no_html)
    words = jieba.lcut(text_clean)
    valid_words = [
        w.strip()
        for w in words
        if len(w.strip()) >= 2 and not w.strip().isdigit()
    ]
    return Counter(valid_words)


def render_pyecharts(chart, height=RENDER_HEIGHT):
    components.html(chart.render_embed(), height=height, scrolling=False)


def ensure_selected_in_pairs(pairs, selected_word, counter, max_len=None, replace_last=False):
    if not selected_word:
        return pairs[:max_len] if max_len else pairs
    words = [w for w, _ in pairs]
    if selected_word in words:
        return pairs[:max_len] if max_len else pairs
    sel_item = (selected_word, counter.get(selected_word, 1))
    if max_len:
        if replace_last and len(pairs) >= max_len:
            return pairs[: max_len - 1] + [sel_item]
        return (pairs + [sel_item])[:max_len]
    return pairs + [sel_item]


def make_init():
    return opts.InitOpts(
        width="100%",
        height=f"{CHART_HEIGHT}px",
        bg_color="transparent",
    )


def build_chart(
    chart_type,
    pairs,
    total_words,
    selected_word=None,
    selected_freq=0,
    selected_pct=0.0,
):
    words = [x[0] for x in pairs]
    counts = [x[1] for x in pairs]
    highlight = bool(selected_word)

    subtitle = (
        f"已选词汇：{selected_word}（词频 {selected_freq}，占比 {selected_pct:.2f}%）"
        if highlight
        else ""
    )
    title_opts = opts.TitleOpts(
        subtitle=subtitle,
        pos_left="center",
        subtitle_textstyle_opts=opts.TextStyleOpts(
            font_size=13,
            color=HIGHLIGHT_COLOR,
            font_weight="bold",
        ),
    )
    init = make_init()

    # ================= 词云图 =================
    if chart_type == "词云图":
        chart = (
            WordCloud(init_opts=init)
            .add(
                series_name="词频",
                data_pair=[(w, c) for w, c in pairs],
                word_size_range=[14, 74],
                shape="circle",
                rotate_step=30,
            )
            .set_global_opts(title_opts=title_opts)
        )
        if highlight:
            for item in chart.options.get("series", [{}])[0].get("data", []):
                if item.get("name") == selected_word:
                    item["textStyle"] = {
                        "color": "#4c1d95",
                        "fontWeight": "bold",
                    }
                else:
                    item["textStyle"] = {
                        "color": "rgba(148, 163, 184, 0.35)",
                    }
        return chart

    # ================= 柱状图 =================
    if chart_type == "柱状图":
        y_data = []
        for w, c in pairs:
            pct = (c / total_words * 100) if total_words else 0.0
            if highlight and w == selected_word:
                y_data.append({
                    "value": c,
                    "itemStyle": {
                        "color": HIGHLIGHT_COLOR,
                        "opacity": 1.0,
                        "borderColor": HIGHLIGHT_BORDER,
                        "borderWidth": 2,
                    },
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": f"{w}: {c} ({pct:.2f}%)",
                        "fontSize": 14,
                        "fontWeight": "bold",
                        "color": "#111827",
                    },
                })
            elif highlight:
                y_data.append({
                    "value": c,
                    "itemStyle": {"color": "#cbd5e1", "opacity": 0.25},
                    "label": {"show": False},
                })
            else:
                y_data.append({"value": c})

        return (
            Bar(init_opts=init)
            .add_xaxis(words)
            .add_yaxis("词频", y_data, bar_width="45%")
            .set_global_opts(
                title_opts=title_opts,
                xaxis_opts=opts.AxisOpts(
                    axislabel_opts=opts.LabelOpts(rotate=-30, font_size=11)
                ),
                yaxis_opts=opts.AxisOpts(name="词频"),
                legend_opts=opts.LegendOpts(is_show=False),
            )
        )

    # ================= 横向条形图 =================
    if chart_type == "横向条形图":
        y_data = []
        for w, c in pairs:
            pct = (c / total_words * 100) if total_words else 0.0
            if highlight and w == selected_word:
                y_data.append({
                    "value": c,
                    "itemStyle": {
                        "color": HIGHLIGHT_COLOR,
                        "opacity": 1.0,
                        "borderColor": HIGHLIGHT_BORDER,
                        "borderWidth": 2,
                    },
                    "label": {
                        "show": True,
                        "position": "right",
                        "formatter": f"{c} ({pct:.2f}%)",
                        "fontSize": 14,
                        "fontWeight": "bold",
                        "color": "#111827",
                    },
                })
            elif highlight:
                y_data.append({
                    "value": c,
                    "itemStyle": {"color": "#cbd5e1", "opacity": 0.25},
                    "label": {"show": False},
                })
            else:
                y_data.append({"value": c})

        return (
            Bar(init_opts=init)
            .add_xaxis(words)
            .add_yaxis("词频", y_data, bar_width="50%")
            .reversal_axis()
            .set_series_opts(label_opts=opts.LabelOpts(position="right"))
            .set_global_opts(
                title_opts=title_opts,
                legend_opts=opts.LegendOpts(is_show=False),
            )
        )

    # ================= 饼图 / 玫瑰图 =================
    if chart_type in ["饼图", "玫瑰图"]:
        pie_data = []
        for idx, (w, c) in enumerate(pairs):
            pct = (c / total_words * 100) if total_words else 0.0
            is_sel = bool(highlight and w == selected_word)

            if is_sel:
                item = opts.PieItem(
                    name=w,
                    value=c,
                    is_selected=True,
                    itemstyle_opts=opts.ItemStyleOpts(
                        color=HIGHLIGHT_COLOR,
                        opacity=1.0,
                        border_color="#ffffff",
                        border_width=2,
                    ),
                    label_opts=opts.LabelOpts(
                        is_show=True,
                        formatter=f"{w}: {c}",
                        font_size=16,
                        font_weight="bold",
                        color="#111827",
                    ),
                    label_line_opts=opts.PieLabelLineOpts(
                        linestyle_opts=opts.LineStyleOpts(
                            color=HIGHLIGHT_COLOR, width=2
                        )
                    ),
                )
            elif highlight:
                item = opts.PieItem(
                    name=w,
                    value=c,
                    is_selected=False,
                    itemstyle_opts=opts.ItemStyleOpts(
                        color=PASTEL_COLORS[idx % len(PASTEL_COLORS)],
                        opacity=0.55,
                        border_color="#ffffff",
                        border_width=1,
                    ),
                    label_opts=opts.LabelOpts(
                        is_show=True,
                        formatter=f"{w}: {c}",
                        font_size=10,
                        color=DIM_TEXT_COLOR,
                    ),
                    label_line_opts=opts.PieLabelLineOpts(
                        linestyle_opts=opts.LineStyleOpts(
                            color=DIM_LINE_COLOR, width=1
                        )
                    ),
                )
            else:
                item = opts.PieItem(
                    name=w,
                    value=c,
                    is_selected=False,
                    itemstyle_opts=opts.ItemStyleOpts(
                        color=PASTEL_COLORS[idx % len(PASTEL_COLORS)],
                        opacity=0.85,
                        border_color="#ffffff",
                        border_width=1,
                    ),
                    label_opts=opts.LabelOpts(
                        is_show=True,
                        formatter=f"{w}: {c}",
                        font_size=12,
                        color="#475569",
                    ),
                    label_line_opts=opts.PieLabelLineOpts(
                        linestyle_opts=opts.LineStyleOpts(
                            color="#94a3b8", width=1
                        )
                    ),
                )
            pie_data.append(item)

        rosetype = "radius" if chart_type == "玫瑰图" else None
        return (
            Pie(init_opts=init)
            .add(
                series_name="词频",
                data_pair=pie_data,
                radius=["0%", "66%"],
                center=["50%", "54%"],
                rosetype=rosetype,
                selected_mode="single",
                selected_offset=38,
            )
            .set_global_opts(
                title_opts=title_opts,
                legend_opts=opts.LegendOpts(is_show=False),
            )
        )

    # ================= 漏斗图 =================
    if chart_type == "漏斗图":
        funnel_data = []
        for idx, (w, c) in enumerate(pairs):
            pct = (c / total_words * 100) if total_words else 0.0

            if highlight and w == selected_word:
                funnel_data.append(
                    opts.FunnelItem(
                        name=w,
                        value=c,
                        itemstyle_opts=opts.ItemStyleOpts(
                            color=HIGHLIGHT_COLOR,
                            opacity=1.0,
                            border_color=HIGHLIGHT_BORDER,
                            border_width=2,
                        ),
                        label_opts=opts.LabelOpts(
                            is_show=True,
                            position="right",
                            formatter=f"{w}: {c} ({pct:.2f}%)",
                            font_size=14,
                            font_weight="bold",
                            color="#4c1d95",
                        ),
                    )
                )
            elif highlight:
                funnel_data.append(
                    opts.FunnelItem(
                        name=w,
                        value=c,
                        itemstyle_opts=opts.ItemStyleOpts(
                            color=PASTEL_COLORS[idx % len(PASTEL_COLORS)],
                            opacity=0.35,
                        ),
                        label_opts=opts.LabelOpts(is_show=False),
                    )
                )
            else:
                funnel_data.append(
                    opts.FunnelItem(
                        name=w,
                        value=c,
                        itemstyle_opts=opts.ItemStyleOpts(
                            color=PASTEL_COLORS[idx % len(PASTEL_COLORS)],
                            opacity=0.85,
                        ),
                        label_opts=opts.LabelOpts(
                            is_show=True,
                            position="inside",
                            formatter=f"{w}:{c}",
                            font_size=10,
                            color="#334155",
                        ),
                    )
                )

        return (
            Funnel(init_opts=init)
            .add(
                series_name="词频",
                data_pair=funnel_data,
                sort_="descending",
                gap=2,
                width="52%",
            )
            .set_global_opts(
                title_opts=title_opts,
                legend_opts=opts.LegendOpts(is_show=False),
            )
        )

    # ================= 折线图 =================
    if chart_type == "折线图":
        if highlight:
            line = (
                Line(init_opts=init)
                .add_xaxis(words)
                .add_yaxis(
                    "词频",
                    counts,
                    is_smooth=True,
                    linestyle_opts=opts.LineStyleOpts(
                        width=2, color="#cbd5e1", opacity=0.45
                    ),
                    itemstyle_opts=opts.ItemStyleOpts(
                        color="#cbd5e1", opacity=0.45
                    ),
                    label_opts=opts.LabelOpts(is_show=False),
                )
                .set_global_opts(
                    title_opts=title_opts,
                    xaxis_opts=opts.AxisOpts(
                        axislabel_opts=opts.LabelOpts(rotate=-30, font_size=11)
                    ),
                    yaxis_opts=opts.AxisOpts(name="词频"),
                    legend_opts=opts.LegendOpts(is_show=False),
                )
            )

            if selected_word in words:
                idx = words.index(selected_word)
                sel_val = counts[idx]
                pct = (sel_val / total_words * 100) if total_words else 0.0
                highlight_scatter = (
                    Scatter(init_opts=init)
                    .add_xaxis([selected_word])
                    .add_yaxis(
                        "聚焦词",
                        [sel_val],
                        symbol_size=24,
                        itemstyle_opts=opts.ItemStyleOpts(
                            color=HIGHLIGHT_COLOR,
                            border_color=HIGHLIGHT_BORDER,
                            border_width=3,
                        ),
                        label_opts=opts.LabelOpts(
                            is_show=True,
                            position="top",
                            formatter=f"{selected_word}: {sel_val} ({pct:.2f}%)",
                            font_size=14,
                            font_weight="bold",
                            color="#111827",
                        ),
                    )
                    .set_global_opts(legend_opts=opts.LegendOpts(is_show=False))
                )
                line.overlap(highlight_scatter)
            return line

        return (
            Line(init_opts=init)
            .add_xaxis(words)
            .add_yaxis("词频", counts, is_smooth=True)
            .set_global_opts(
                title_opts=title_opts,
                xaxis_opts=opts.AxisOpts(
                    axislabel_opts=opts.LabelOpts(rotate=-30, font_size=11)
                ),
                yaxis_opts=opts.AxisOpts(name="词频"),
                legend_opts=opts.LegendOpts(is_show=False),
            )
        )

    # ================= 散点图 =================
    if chart_type == "散点图":
        y_data = []
        for w, c in pairs:
            pct = (c / total_words * 100) if total_words else 0.0
            if highlight and w == selected_word:
                y_data.append({
                    "value": c,
                    "symbolSize": 30,
                    "itemStyle": {
                        "color": HIGHLIGHT_COLOR,
                        "opacity": 1.0,
                        "borderColor": HIGHLIGHT_BORDER,
                        "borderWidth": 2,
                    },
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": f"{w}: {c} ({pct:.2f}%)",
                        "fontSize": 14,
                        "fontWeight": "bold",
                        "color": "#111827",
                    },
                })
            elif highlight:
                y_data.append({
                    "value": c,
                    "symbolSize": 8,
                    "itemStyle": {"color": "#cbd5e1", "opacity": 0.25},
                    "label": {"show": False},
                })
            else:
                y_data.append({"value": c})

        return (
            Scatter(init_opts=init)
            .add_xaxis(words)
            .add_yaxis("词频", y_data)
            .set_global_opts(
                title_opts=title_opts,
                xaxis_opts=opts.AxisOpts(
                    axislabel_opts=opts.LabelOpts(rotate=-30, font_size=11)
                ),
                yaxis_opts=opts.AxisOpts(name="词频"),
                legend_opts=opts.LegendOpts(is_show=False),
            )
        )

    return Bar(init_opts=init)


# ================= 侧边栏 =================
st.sidebar.markdown("### 选择图型")
chart_options = [
    "饼图",
    "词云图",
    "柱状图",
    "折线图",
    "散点图",
    "玫瑰图",
    "横向条形图",
    "漏斗图",
]
selected_chart = st.sidebar.selectbox(
    "选择图型", chart_options, label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 过滤低频词（词频至少）")
min_freq = st.sidebar.slider("过滤低频词（词频至少）", 1, 30, 2)
max_cloud_words = st.sidebar.slider("词云显示最大词数", 20, 80, 50, step=5)

# ================= 顶部标题与 URL =================
st.markdown("## 交互式文本分析 Web 应用")

if "active_url" not in st.session_state:
    st.session_state.active_url = DEFAULT_URL

if "table_version" not in st.session_state:
    st.session_state.table_version = 0

url_col, btn_col = st.columns([5.2, 1])
with url_col:
    url_input = st.text_input(
        "文章URL",
        value=st.session_state.active_url,
        label_visibility="collapsed",
        placeholder="请输入文章 URL，例如 https://www.chinanews.com.cn/",
    )
with btn_col:
    start_clicked = st.button("开始分析", use_container_width=True, type="primary")

if start_clicked and url_input.strip():
    st.session_state.active_url = url_input.strip()
    st.session_state.table_version += 1

active_url = st.session_state.active_url.strip()

# ================= 分析数据 =================
with st.spinner("正在抓取文章并分词统计..."):
    try:
        raw_text = fetch_article_text(active_url)
    except Exception:
        raw_text = FALLBACK_TEXT
        st.info("目标站点访问受限，已自动切换为内置示例文本进行演示。")

    counter = analyze_text(raw_text)
    total_valid_words = sum(counter.values()) or 1
    distinct_words = len(counter)
    filtered_pairs = [(w, c) for w, c in counter.most_common() if c >= min_freq]

    top_word, top_count = counter.most_common(1)[0] if counter else ("无", 0)

    m1, m2, m3 = st.columns(3)
    m1.metric("总词数", total_valid_words)
    m2.metric("不同词汇", distinct_words)
    m3.metric("最高频词", f"{top_word}（{top_count}次）")

    # 严格按排名 1~20 顺序生成
    top20_rows = []
    for idx, (w, c) in enumerate(counter.most_common(20), start=1):
        pct = c / total_valid_words * 100
        top20_rows.append({
            "排名": idx,
            "词汇": w,
            "词频": c,
            "占比": round(pct, 2),
        })
    top20_df = (
        pd.DataFrame(top20_rows)
        .sort_values(by="排名", ascending=True)
        .reset_index(drop=True)
    )
    max_pct = float(top20_df["占比"].max()) if not top20_df.empty else 1.0

    left_col, right_col = st.columns([1.15, 1], gap="medium")

    # ---------- 右侧表格 ----------
    with right_col:
        header_col1, header_col2 = st.columns([1.15, 1.25])
        with header_col1:
            st.markdown("#### 词频排名前 20")
        with header_col2:
            if st.button("🔄 恢复排名顺序/返回全图", use_container_width=True):
                st.session_state.table_version += 1
                st.rerun()

        event = st.dataframe(
            top20_df,
            use_container_width=True,
            hide_index=True,
            height=420,
            on_select="rerun",
            selection_mode="single-cell",
            key=f"top20_table_{st.session_state.table_version}",
            column_config={
                "排名": st.column_config.NumberColumn("排名", width=45),
                "词汇": st.column_config.TextColumn("词汇", width=70),
                "词频": st.column_config.NumberColumn("词频", width=55),
                "占比": st.column_config.ProgressColumn(
                    "占比",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=max_pct if max_pct > 0 else 1.0,
                    width=120,
                ),
            },
        )

        selected_word = None
        selected_freq = 0
        selected_pct = 0.0

        selected_row_idx = None
        if event and getattr(event, "selection", None):
            cells = getattr(event.selection, "cells", None)
            if cells:
                selected_row_idx = cells[0][0]
            else:
                rows = getattr(event.selection, "rows", None)
                if rows:
                    selected_row_idx = rows[0]

        if selected_row_idx is not None and 0 <= selected_row_idx < len(top20_df):
            selected_word = str(top20_df.iloc[selected_row_idx]["词汇"])
            selected_freq = int(top20_df.iloc[selected_row_idx]["词频"])
            selected_pct = float(top20_df.iloc[selected_row_idx]["占比"])
            selected_rank = int(top20_df.iloc[selected_row_idx]["排名"])
        else:
            selected_rank = None

        if selected_word:
            st.markdown(
                f"""
                <div style="padding:6px 10px;border-radius:6px;background:#f5f3ff;border:1.5px solid #6d28d9;color:#4c1d95;font-size:14px;">
                    🎯 表格选中位置：第 <b>{selected_rank}</b> 名「<b>{selected_word}</b>」｜词频 <b>{selected_freq}</b>｜占比 <b>{selected_pct:.2f}%</b>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption("点击表格任意词汇单元格高亮该词；点击右上角按钮可恢复 1~20 顺序并返回全图")

        full_df = pd.DataFrame(
            [
                (w, c, round(c / total_valid_words * 100, 4))
                for w, c in counter.most_common()
            ],
            columns=["词汇", "词频", "占比(%)"],
        )
        st.download_button(
            "下载词频 CSV",
            data=full_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="word_frequency.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ---------- 左侧图表 ----------
    with left_col:
        chart_title_map = {
            "饼图": "词频饼图",
            "玫瑰图": "词频玫瑰图",
            "词云图": "词频词云图",
            "柱状图": "词频柱状图",
            "横向条形图": "词频横向条形图",
            "折线图": "词频折线图",
            "散点图": "词频散点图",
            "漏斗图": "词频漏斗图",
        }
        st.markdown(f"#### {chart_title_map.get(selected_chart, '词频图')}")

        if not filtered_pairs:
            st.warning("当前低频词阈值过高，没有符合条件的数据，请调低侧边栏滑块。")
        else:
            if selected_chart == "词云图":
                plot_data = filtered_pairs[:max_cloud_words]
                plot_data = ensure_selected_in_pairs(
                    plot_data, selected_word, counter, max_len=max_cloud_words, replace_last=False
                )
            elif selected_chart == "漏斗图":
                plot_data = filtered_pairs[:12]
                plot_data = ensure_selected_in_pairs(
                    plot_data, selected_word, counter, max_len=12, replace_last=True
                )
            else:
                plot_data = filtered_pairs[:20]
                plot_data = ensure_selected_in_pairs(
                    plot_data, selected_word, counter, max_len=20, replace_last=True
                )

            chart = build_chart(
                selected_chart,
                plot_data,
                total_valid_words,
                selected_word=selected_word,
                selected_freq=selected_freq,
                selected_pct=selected_pct,
            )
            render_pyecharts(chart, height=RENDER_HEIGHT)
