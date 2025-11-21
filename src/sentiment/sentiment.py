from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
from transformers import pipeline

vader = SentimentIntensityAnalyzer()

def vader_sentiment(headlines: pd.Series) -> pd.DataFrame:
    """
    Return DataFrame with compound/polarity scores per headline
    """
    scores = headlines.fillna('').apply(lambda s: vader.polarity_scores(s)['compound'])
    return scores

# Transformer pipeline (FinBERT or finance-robust model). Might need model download.
def transformer_sentiment(headlines: pd.Series, model_name: str = "ProsusAI/finbert") -> pd.Series:
    """
    Uses HuggingFace pipeline to compute labels/scores. Model choice optional.
    """
    n = len(headlines)
    pipe = pipeline("sentiment-analysis", model=model_name, truncation=True)
    results = []
    for txt in headlines.fillna('').tolist():
        res = pipe(txt[:512])[0]   # truncate to avoid very long input
        # res may contain label and score
        results.append((res.get('label'), res.get('score')))
    return pd.Series(results, index=headlines.index)

# Aggregate per stock per day
def aggregate_sentiment(df: pd.DataFrame, method='vader') -> pd.DataFrame:
    """
    Adds 'sentiment' column and aggregates to daily and stock-level averages
    """
    if method == 'vader':
        df['sentiment'] = vader_sentiment(df['headline'])
    else:
        label_scores = transformer_sentiment(df['headline'], model_name=method)
        df['sentiment_label'] = label_scores.apply(lambda x: x[0])
        df['sentiment_score'] = label_scores.apply(lambda x: x[1])
        # convert labels to numeric (example)
        df['sentiment'] = df['sentiment_label'].map({'positive':1,'neutral':0,'negative':-1}).fillna(df['sentiment_score'])
    # aggregate
    df['date_only'] = pd.to_datetime(df['date']).dt.date
    agg = df.groupby(['stock','date_only'])['sentiment'].agg(['mean','count']).reset_index()
    agg = agg.rename(columns={'mean':'sentiment_mean','count':'n_articles'})
    return df, agg
