import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from gensim import corpora, models
import os
import math
import jieba.posseg as pseg
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
from collections import Counter
import itertools

st.set_page_config(page_title="黄梅戏文献可视化系统", layout="wide")

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df_path = os.path.join(BASE_DIR, 'huangmei_lda_results.pkl')
dict_path = os.path.join(BASE_DIR, 'huangmei_dictionary.gensim')
model_path = os.path.join(BASE_DIR, 'huangmei_lda_model.gensim')
stopword_path = os.path.join(BASE_DIR, 'stopwords.txt')

topic_names = {
    0: "影视剧目与文化品牌",
    1: "传统音乐与唱腔传承",
    2: "跨文化翻译与文创",
    3: "视频传播与戏曲教育",
    4: "新媒体技术与舞台传播",
    5: "安庆地方表演特色",
    6: "传统题材改编与角色创新",
    7: "非遗旅游与推广策略"
}


@st.cache_resource
def load_models():
    dictionary = corpora.Dictionary.load(dict_path)
    lda_model = models.LdaModel.load(model_path)
    return dictionary, lda_model


@st.cache_data
def load_data():
    df = pd.read_pickle(df_path)
    df['topic_name'] = df['dominant_topic'].map(topic_names)
    return df


@st.cache_data
def load_stopwords():
    stopwords = set()
    if os.path.exists(stopword_path):
        with open(stopword_path, 'r', encoding='utf-8') as f:
            stopwords = set([line.strip() for line in f])
    return stopwords


dictionary, lda_model = load_models()
df = load_data()
stopwords = load_stopwords()

st.sidebar.title("黄梅戏文献 LDA 分析系统")
menu = st.sidebar.radio("导航菜单", ["主题概览与热力图", "智能检索", "关系网络", "文献详情"])

if menu == "主题概览与热力图":
    st.title("主题概览与演化趋势")

    st.subheader("1. 特定主题核心词汇分布")
    selected_topic_id = st.selectbox(
        "选择要查看的主题：",
        options=list(topic_names.keys()),
        format_func=lambda x: f"Topic {x}: {topic_names[x]}"
    )

    topic_terms = lda_model.get_topic_terms(selected_topic_id, topn=15)
    words = [dictionary[word_id] for word_id, _ in topic_terms]
    weights = [weight for _, weight in topic_terms]

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    sns.barplot(x=weights, y=words, palette="viridis", ax=ax2)
    plt.title(f"【{topic_names[selected_topic_id]}】 核心词汇权重排行")
    plt.xlabel("词汇权重")
    plt.ylabel("核心词")
    st.pyplot(fig2)

    st.markdown("---")

    st.subheader("2. 主题演化热力图")
    valid_df = df[df['year'] > 0]
    heatmap_data = pd.crosstab(valid_df['topic_name'], valid_df['year'])

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(heatmap_data, cmap="YlGnBu", annot=True, fmt="d", linewidths=.5, ax=ax)
    plt.title("各年份黄梅戏研究主题文献数量分布", pad=20)
    plt.xlabel("发表年份")
    plt.ylabel("研究主题")
    st.pyplot(fig)

elif menu == "智能检索":
    st.title("文献智能检索引擎")
    st.markdown("基于 LDA 语义推断与 BM25 词频匹配的混合检索算法")

    query = st.text_input("请输入检索词 (例如: 黄梅戏的唱腔与音乐传承)", max_chars=50)

    if st.button("开始检索"):
        if not query.strip():
            st.warning("检索词不能为空，请输入内容！")
        else:
            with st.spinner('正在进行语义推断与全库匹配...'):
                allowed_pos = {'n', 'v', 'a', 'vn', 'an', 'nr', 'ns', 'nt', 'nz'}
                words = pseg.cut(query)
                query_tokens = [w.word for w in words if
                                w.word not in stopwords and len(w.word) > 1 and w.flag in allowed_pos]

                if not query_tokens:
                    st.warning("未能提取到有效的检索词，请换个表达重试。")
                else:
                    query_bow = dictionary.doc2bow(query_tokens)
                    topic_probs = lda_model.get_document_topics(query_bow)

                    if not topic_probs:
                        st.warning("模型未能识别该词汇的主题分布，请尝试其他学术词汇。")
                    else:
                        best_topic, max_prob = max(topic_probs, key=lambda x: x[1])
                        topic_name = topic_names.get(best_topic, f"Topic {best_topic}")

                        topic_terms = lda_model.get_topic_terms(best_topic, topn=10)
                        core_keywords = [dictionary[word_id] for word_id, _ in topic_terms]

                        st.success(f"**语义匹配成功！** 目标主题：【{topic_name}】")
                        st.info(f"💡 该主题核心研究词汇： {', '.join(core_keywords)}")
                        st.markdown("### 🏆 Top 5 推荐文献")

                        current_year = 2026
                        results = []

                        for index, row in df.iterrows():
                            doc_bow = dictionary.doc2bow(row['tokens'])
                            doc_topic_probs = dict(lda_model.get_document_topics(doc_bow))
                            p_topic_doc = doc_topic_probs.get(best_topic, 0.0)

                            match_count = sum([1 for token in query_tokens if token in row['tokens']])
                            tf_score = match_count / max(len(row['tokens']), 1)

                            year_diff = current_year - row['year']
                            decay_factor = math.exp(-0.1 * year_diff) if year_diff >= 0 else 1.0

                            final_score = (0.5 * p_topic_doc) + (0.3 * tf_score) + (0.2 * decay_factor)

                            if p_topic_doc > 0.05 or match_count > 0:
                                results.append({
                                    'title': row['title'],
                                    'year': row['year'],
                                    'score': final_score,
                                    'p_topic': p_topic_doc,
                                    'tokens_sample': " ".join(row['tokens'][:20]) + "..."
                                })

                        results = sorted(results, key=lambda x: x['score'], reverse=True)[:5]

                        if not results:
                            st.info("未找到足够相关度的文献。")
                        else:
                            for i, doc in enumerate(results):
                                with st.expander(f"Top {i + 1}: 《{doc['title']}》 ({doc['year']}年)"):
                                    pb_score = float(min(max(doc['score'], 0.0), 1.0))
                                    st.progress(pb_score)
                                    st.write(f"**综合推荐指数:** {doc['score']:.4f} (主题相关度: {doc['p_topic']:.4f})")
                                    st.write(f"**文献高频词探针:** {doc['tokens_sample']}")

elif menu == "关系网络":
    st.title("关键词共现关系网络")

    # 配色方案设计
    THEME_COLORS = {
        0: "#FF6B6B",  # 红色 - 影视剧目与文化品牌
        1: "#4ECDC4",  # 青绿色 - 传统音乐与唱腔传承
        2: "#45B7D1",  # 蓝色 - 跨文化翻译与文创
        3: "#FFA07A",  # 浅橙色 - 视频传播与戏曲教育
        4: "#98D8C8",  # 薄荷绿 - 新媒体技术与舞台传播
        5: "#F7DC6F",  # 黄色 - 安庆地方表演特色
        6: "#BB8FCE",  # 紫色 - 传统题材改编与角色创新
        7: "#85C1E9"   # 天蓝色 - 非遗旅游与推广策略
    }

    col1, col2 = st.columns(2)
    with col1:
        num_nodes = st.slider("选择显示的核心词数量 (Top N)", min_value=10, max_value=80, value=30, step=5)
    with col2:
        min_weight = st.slider("最低共现频次阈值 (过滤弱关联)", min_value=1, max_value=20, value=5, step=1)

    with st.spinner("正在快速构建并渲染共现网络..."):
        all_tokens = [token for tokens_list in df['tokens'] for token in tokens_list]
        word_counts = Counter(all_tokens)
        top_words_dict = dict(word_counts.most_common(num_nodes))
        top_words = set(top_words_dict.keys())

        co_occurrences = Counter()
        for tokens_list in df['tokens']:
            filtered_tokens = list(set([t for t in tokens_list if t in top_words]))
            for w1, w2 in itertools.combinations(filtered_tokens, 2):
                pair = tuple(sorted([w1, w2]))
                co_occurrences[pair] += 1

        G = nx.Graph()
        valid_nodes = set()

        for (w1, w2), weight in co_occurrences.items():
            if weight >= min_weight:
                G.add_edge(w1, w2, weight=weight, value=weight, title=f"共现次数: {weight}")
                valid_nodes.add(w1)
                valid_nodes.add(w2)

        # 计算每个词的主题分布（用于颜色映射）
        word_topic_dict = {}
        for word in valid_nodes:
            word_docs = [doc_tokens for doc_tokens in df['tokens'] if word in doc_tokens]
            topic_counts = Counter()

            for doc_tokens in word_docs:
                doc_bow = dictionary.doc2bow(doc_tokens)
                doc_topics = lda_model.get_document_topics(doc_bow)
                if doc_topics:
                    topic_counts[doc_topics[0][0]] += 1

            if topic_counts:
                word_topic_dict[word] = max(topic_counts, key=topic_counts.get)
            else:
                word_topic_dict[word] = 0

        # 添加节点并设置样式
        for word in valid_nodes:
            # 计算节点大小（非线性映射）
            node_size = int(15 + math.log(top_words_dict[word] + 1) * 8)
            font_size = max(12, int(node_size * 0.35))
            # 确定节点颜色（主题颜色）
            topic = word_topic_dict[word]
            bg_color = THEME_COLORS.get(topic, "#999999")
            # 设置节点属性（使用正确的 pyvis 格式）
            G.add_node(word,
                      size=node_size,
                      label=word,
                      title=f"<b>{word}</b><br>总频次: {top_words_dict[word]}<br>主题: {topic_names.get(word_topic_dict[word], '未知')}",
                      color={
                          "background": bg_color,
                          "border": "#333333",
                          "highlight": {
                              "background": "#FFD700",
                              "border": "#FFA500"
                          }
                      },
                      font={
                          "size": font_size,
                          "color": "#FFFFFF"
                      },
                      borderWidth=2,
                      shape="dot")

        if len(G.nodes) == 0:
            st.warning("当前阈值过高，没有满足条件的网络连边，请适当调低右侧的『最低共现频次阈值』。")
        else:
            # 创建网络可视化
            net = Network(height="650px", width="100%",
                        bgcolor="#1a1a2e",
                        font_color="#FFFFFF",
                        notebook=False,
                        directed=False,
                        heading="")

            net.from_nx(G)

            # 优化连边样式
            max_weight = max(co_occurrences.values())
            for edge in net.edges:
                weight = edge.get('value', 1)
                # 根据权重设置连边粗细
                edge['width'] = 0.5 + (weight / max_weight) * 5
                # 根据权重设置连边颜色和透明度（使用 rgba 格式）
                opacity = round(0.3 + (weight / max_weight) * 0.7, 2)
                edge['color'] = f"rgba(128, 128, 128, {opacity})"
                # 添加连边标签
                edge['title'] = f"共现次数: {weight}"

            # 配置交互选项（统一使用 barnesHut 物理引擎）
            net.set_options("""
                var options = {
                    "nodes": {
                        "scaling": {
                            "min": 15,
                            "max": 60,
                            "label": {
                                "enabled": true,
                                "min": 14,
                                "max": 24,
                                "maxVisible": 30,
                                "drawThreshold": 5
                            }
                        },
                        "borderWidthSelected": 4,
                        "shadow": {
                            "enabled": true,
                            "color": "rgba(0,0,0,0.5)",
                            "size": 10,
                            "x": 5,
                            "y": 5
                        }
                    },
                    "edges": {
                        "smooth": {
                            "enabled": true,
                            "type": "continuous",
                            "forceDirection": "none"
                        },
                        "hoverWidth": 1.5
                    },
                    "interaction": {
                        "hover": true,
                        "tooltipDelay": 200,
                        "zoomView": true,
                        "dragView": true,
                        "selectable": true
                    },
                    "physics": {
                        "enabled": true,
                        "barnesHut": {
                            "gravitationalConstant": -8000,
                            "centralGravity": 0.05,
                            "springLength": 250,
                            "springConstant": 0.001,
                            "damping": 0.9,
                            "avoidOverlap": 0.1
                        },
                        "minVelocity": 0.75,
                        "maxVelocity": 20,
                        "stabilization": {
                            "enabled": true,
                            "iterations": 100
                        }
                    }
                }
            """)

            tmp_html = os.path.join(BASE_DIR, "nx.html")
            net.save_graph(tmp_html)

            with open(tmp_html, 'r', encoding='utf-8') as f:
                source_code = f.read()

            components.html(source_code, height=700)

            # 添加图例（深色背景样式）
            st.markdown("---")
            st.markdown("<h3 style='color: #FFFFFF; background-color: #1a1a2e; padding: 10px; border-radius: 5px;'>主题颜色图例</h3>", unsafe_allow_html=True)

            legend_cols = st.columns(len(topic_names))
            for i, (topic_id, topic_name) in enumerate(topic_names.items()):
                with legend_cols[i]:
                    st.markdown(
                        f"<div style='background-color: #1a1a2e; padding: 8px; border-radius: 5px; text-align: center;'>"
                        f"<div style='background-color: {THEME_COLORS[topic_id]}; width: 30px; height: 30px; border-radius: 50%; margin: 0 auto 5px; border: 2px solid #333;'></div>"
                        f"<span style='font-size: 12px; color: #FFFFFF;'>{topic_name}</span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

elif menu == "文献详情":
    st.title("文献数据底座与概率分布")

    st.subheader("1. 完整文献数据集")
    display_df = df[['title', 'year', 'topic_name', 'topic_prob']].copy()
    display_df.columns = ['文献标题', '发表年份', '主导主题', '相关度概率']
    st.dataframe(display_df, use_container_width=True)

    st.markdown("---")
    st.subheader("2. 单篇文献主题概率分布")

    doc_titles = df['title'].tolist()
    selected_doc = st.selectbox("选择或搜索要查看的文献：", doc_titles)

    if selected_doc:
        doc_row = df[df['title'] == selected_doc].iloc[0]
        doc_bow = dictionary.doc2bow(doc_row['tokens'])
        doc_topics = lda_model.get_document_topics(doc_bow, minimum_probability=0.0)

        topic_indices = [t[0] for t in doc_topics]
        topic_probs = [t[1] for t in doc_topics]
        t_names = [topic_names[i] for i in topic_indices]

        fig3, ax3 = plt.subplots(figsize=(10, 5))
        sns.barplot(x=t_names, y=topic_probs, palette="magma", ax=ax3)
        plt.title(f"《{selected_doc}》 主题概率分布", pad=20)
        plt.xlabel("主题")
        plt.ylabel("概率")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig3)