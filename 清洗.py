import pandas as pd
import jieba
import jieba.posseg as pseg
from gensim import corpora
import re
import os

# --- 1. 环境准备与路径设置 ---
# 获取当前文件所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(BASE_DIR, 'r.txt')
stopword_path = os.path.join(BASE_DIR, 'stopwords.txt')
dict_path = os.path.join(BASE_DIR, 'huangmei_userdict.txt')

# --- 2. 创建并加载专业词库 (核心改进) ---
# 你可以在这里继续添加你想保护的不被切分的专业词汇
professional_terms = [
    "黄梅戏", "天仙配", "女驸马", "牛郎织女", "打猪草", "夫妻双双把家还",
    "严凤英", "王少舫", "马兰", "韩再芬", "吴琼",
    "唱腔", "花腔", "平词", "采茶戏", "戏曲文化", "非物质文化遗产",
    "旦角", "生角", "小戏", "大戏", "黄梅调"
]

with open(dict_path, 'w', encoding='utf-8') as f:
    for term in professional_terms:
        f.write(f"{term} 10 n\n")  # 设置较高词频，确保不被切分

jieba.load_userdict(dict_path)

# --- 3. 解析原始数据 (r.txt) ---
data = []
current_record = {}

if not os.path.exists(input_path):
    print(f"错误：在 {input_path} 未找到原始数据文件！")
else:
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_record:
                    data.append(current_record)
                    current_record = {}
                continue
            match = re.match(r'^([A-Z0-9]{2})\s+(.*)$', line)
            if match:
                key, value = match.groups()
                if key in current_record:
                    current_record[key] += " " + value
                else:
                    current_record[key] = value
        if current_record:
            data.append(current_record)

# --- 4. 构建 DataFrame ---
df_list = []
for rec in data:
    title = rec.get('T1', '')
    keywords = rec.get('K1', '').replace(';', ' ')
    abstract = rec.get('AB', '')
    year = rec.get('YR', '')
    # 整合文本内容
    content = f"{title} {keywords} {abstract}".strip()
    df_list.append({'title': title, 'year': year, 'content_for_lda': content})

df = pd.DataFrame(df_list)
df = df[df['content_for_lda'] != '']
df = df.drop_duplicates(subset=['title'])
df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0).astype(int)

# --- 5. 专业分词预处理 ---
# 加载停用词
stopwords = set()
if os.path.exists(stopword_path):
    with open(stopword_path, 'r', encoding='utf-8') as f:
        stopwords = set([line.strip() for line in f])
else:
    print("提示：未检测到 stopwords.txt，建议在同级目录下放置该文件以提升分词效果。")

allowed_pos = {'n', 'v', 'a', 'vn', 'an', 'nr', 'ns', 'nt', 'nz'}

def preprocess_text(text):
    # 1. 预清洗：去掉特殊符号和数字
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z]', '', str(text))
    # 2. 词性切分
    words = pseg.cut(text)
    # 3. 过滤：停用词 + 长度 + 词性
    tokens = []
    for w in words:
        if w.word not in stopwords and len(w.word) > 1 and w.flag in allowed_pos:
            tokens.append(w.word)
    return tokens

print("正在进行专业分词，请稍候...")
df['tokens'] = df['content_for_lda'].apply(preprocess_text)

# --- 6. 生成 Gensim 语料库 ---
dictionary = corpora.Dictionary(df['tokens'])
# 过滤：过滤掉出现次数少于3次，或在80%以上文档中出现的词
dictionary.filter_extremes(no_below=3, no_above=0.8)
corpus = [dictionary.doc2bow(text) for text in df['tokens']]

# --- 7. 保存结果 ---
dictionary.save(os.path.join(BASE_DIR, 'huangmei_dictionary.gensim'))
corpora.MmCorpus.serialize(os.path.join(BASE_DIR, 'huangmei_corpus.mm'), corpus)
df.to_pickle(os.path.join(BASE_DIR, 'huangmei_processed.pkl'))

print(f"--- 处理完成 ---")
print(f"总处理条数: {len(df)}")
print(f"词典大小: {len(dictionary)}")
print(f"样例分词结果: {df['tokens'].iloc[0][:10] if not df.empty else '无数据'}")