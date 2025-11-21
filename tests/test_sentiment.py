from src.sentiment.sentiment import vader_sentiment
import pandas as pd

def test_vader_basic():
    s = pd.Series(["Stocks surge after beat", "Company underperforms, shares fall"])
    scores = vader_sentiment(s)
    assert len(scores) == 2
    assert isinstance(scores.iloc[0], float)
