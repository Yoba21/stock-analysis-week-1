# imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from load_data import load_news_csv

df = load_news_csv("data/fnspid.csv")   # path to your dataset

# 1) Basic shape
print(df.shape)
df.head()

# 2) Headline length stats
df['headline_len'] = df['headline'].str.len()
df['headline_word_count'] = df['headline'].str.split().apply(len)
df['headline_len'].describe()
df['headline_word_count'].describe()

# 3) Most active publishers
publisher_counts = df['publisher'].value_counts().reset_index()
publisher_counts.columns = ['publisher', 'count']
publisher_counts.head(30)

# 4) Publication time analysis
# ensure date is timezone-aware
df['date_local'] = pd.to_datetime(df['date'], utc=True).dt.tz_convert('UTC')
df['date_only'] = df['date_local'].dt.date
df['hour'] = df['date_local'].dt.hour

pub_by_day = df.groupby('date_only').size()
pub_by_hour = df.groupby('hour').size()

# plots
plt.figure(figsize=(10,4)); pub_by_day.plot(title='Articles per day'); plt.show()
plt.figure(figsize=(8,3)); pub_by_hour.plot(kind='bar', title='Articles by hour (UTC)'); plt.show()

# 5) Publisher domain extraction (if publisher is email)
def extract_domain(x):
    if '@' in x:
        return x.split('@')[-1].lower()
    return x.lower()
df['publisher_domain'] = df['publisher'].apply(extract_domain)
df['publisher_domain'].value_counts().head(30)

# 6) Topic modeling (LDA with CountVectorizer)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# simple cleaning
texts = df['headline'].fillna('').str.lower().values
vectorizer = CountVectorizer(stop_words='english', min_df=5, ngram_range=(1,2))
X = vectorizer.fit_transform(texts)
lda = LatentDirichletAllocation(n_components=8, random_state=42)
lda.fit(X)

# show top words per topic
def print_topics(model, feature_names, n_top_words):
    for topic_idx, topic in enumerate(model.components_):
        top = [feature_names[i] for i in topic.argsort()[:-n_top_words - 1:-1]]
        print(f"Topic {topic_idx}: {', '.join(top)}")
print_topics(lda, vectorizer.get_feature_names_out(), 10)
