import pandas as pd
from gensim import corpora, models
import jieba.posseg as pseg
import os
import math


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df_path = os.path.join(BASE_DIR, 'huangmei_lda_results.pkl')
    dict_path = os.path.join(BASE_DIR, 'huangmei_dictionary.gensim')
    model_path = os.path.join(BASE_DIR, 'huangmei_lda_model.gensim')
    stopword_path = os.path.join(BASE_DIR, 'stopwords.txt')

    df = pd.read_pickle(df_path)
    dictionary = corpora.Dictionary.load(dict_path)
    lda_model = models.LdaModel.load(model_path)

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

    stopwords = set()
    if os.path.exists(stopword_path):
        with open(stopword_path, 'r', encoding='utf-8') as f:
            stopwords = set([line.strip() for line in f])

    def search(query, top_n=5):
        allowed_pos = {'n', 'v', 'a', 'vn', 'an', 'nr', 'ns', 'nt', 'nz'}
        words = pseg.cut(query)
        query_tokens = [w.word for w in words if w.word not in stopwords and len(w.word) > 1 and w.flag in allowed_pos]

        if not query_tokens:
            return None

        query_bow = dictionary.doc2bow(query_tokens)
        topic_probs = lda_model.get_document_topics(query_bow)

        if not topic_probs:
            return None

        best_topic, max_prob = max(topic_probs, key=lambda x: x[1])
        topic_name = topic_names.get(best_topic, f"Topic {best_topic}")

        topic_terms = lda_model.get_topic_terms(best_topic, topn=10)
        core_keywords = [dictionary[word_id] for word_id, _ in topic_terms]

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
                    'p_topic': p_topic_doc
                })

        results = sorted(results, key=lambda x: x['score'], reverse=True)[:top_n]

        return {
            'query': query,
            'matched_topic': topic_name,
            'core_keywords': core_keywords,
            'top_docs': results
        }

    sample_query = "黄梅戏的唱腔与音乐传承"
    print(f"========== 检索测试 ==========")
    print(f"搜索词: {sample_query}\n")
    res = search(sample_query)

    if res:
        print(f"匹配主题: 【{res['matched_topic']}】")
        print(f"核心关键词: {', '.join(res['core_keywords'])}\n")
        print("Top 5 推荐文献:")
        for i, doc in enumerate(res['top_docs']):
            print(
                f"{i + 1}. 《{doc['title']}》 ({doc['year']}) | 综合评分: {doc['score']:.4f} | 主题相关度: {doc['p_topic']:.4f}")
    else:
        print("未能提取到有效的检索词，请换个词重试。")


if __name__ == '__main__':
    main()