from src.data.load_data import load_news_csv
from src.sentiment.sentiment import aggregate_sentiment
from src.analysis.analysis import compute_event_returns, sentiment_vs_return_analysis

def main():
    df = load_news_csv("data/fnspid.csv")
    df, agg = aggregate_sentiment(df, method='vader')   # or method='ProsusAI/finbert'
    events = agg.merge(df[['stock','date_only','sentiment']], on=['stock','date_only'], how='left')
    events_df = compute_event_returns(events, market_ticker='SPY', window_pre=5, window_post=5)
    corr, summary = sentiment_vs_return_analysis(events_df)
    print("Pearson correlation (sentiment vs CAR):", corr)
    print(summary)

if __name__ == "__main__":
    main()
