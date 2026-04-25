import pandas as pd
from gensim import corpora, models
from gensim.models import CoherenceModel
import matplotlib.pyplot as plt
import os


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df_path = os.path.join(BASE_DIR, 'huangmei_processed.pkl')
    dict_path = os.path.join(BASE_DIR, 'huangmei_dictionary.gensim')
    corpus_path = os.path.join(BASE_DIR, 'huangmei_corpus.mm')

    df = pd.read_pickle(df_path)
    dictionary = corpora.Dictionary.load(dict_path)
    corpus = corpora.MmCorpus(corpus_path)

    coherence_scores = []
    model_list = []
    topic_nums = range(5, 13)

    for num_topics in topic_nums:
        model = models.LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            passes=20,
            alpha='auto',
            random_state=42
        )
        model_list.append(model)

        coherencemodel = CoherenceModel(
            model=model,
            texts=df['tokens'].tolist(),
            dictionary=dictionary,
            coherence='c_v'
        )
        coherence_scores.append(coherencemodel.get_coherence())

    plt.figure(figsize=(10, 6))
    plt.plot(topic_nums, coherence_scores, marker='o')
    plt.xlabel("Number of Topics")
    plt.ylabel("Coherence Score (c_v)")
    plt.title("Optimal Topic Number Selection")
    plt.grid(True)
    plt.savefig(os.path.join(BASE_DIR, 'coherence_curve.png'))
    plt.close()

    best_index = coherence_scores.index(max(coherence_scores))
    best_model = model_list[best_index]
    best_num_topics = topic_nums[best_index]

    print(f"Optimal number of topics found: {best_num_topics}")

    best_model.save(os.path.join(BASE_DIR, 'huangmei_lda_model.gensim'))

    def get_dominant_topic(bow):
        topic_probs = best_model.get_document_topics(bow)
        if not topic_probs:
            return -1, 0.0
        dominant_topic = max(topic_probs, key=lambda x: x[1])
        return dominant_topic[0], dominant_topic[1]

    df['dominant_topic'], df['topic_prob'] = zip(*[get_dominant_topic(bow) for bow in corpus])
    df.to_pickle(os.path.join(BASE_DIR, 'huangmei_lda_results.pkl'))


if __name__ == '__main__':
    main()