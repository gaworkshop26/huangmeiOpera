import os
from gensim import models


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, 'huangmei_lda_model.gensim')

    best_model = models.LdaModel.load(model_path)
    num_topics = best_model.num_topics

    print(f"Optimal number of topics: {num_topics}")
    print("-" * 30)

    for topic_id in range(num_topics):
        topic_terms = best_model.get_topic_terms(topic_id, topn=10)
        words = [best_model.id2word[word_id] for word_id, _ in topic_terms]
        print(f"Topic {topic_id}: {', '.join(words)}")


if __name__ == '__main__':
    main()