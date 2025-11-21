import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from datetime import timedelta

def fetch_price_series(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    df = df[['Close']].rename(columns={'Close':'close'})
    df['return'] = np.log(df['close']).diff()
    return df

def compute_event_returns(news_df: pd.DataFrame, price_ticker_map: dict = None,
                          window_pre=5, window_post=5, market_ticker='SPY'):
    """
    news_df must have: stock, date (timezone-aware), sentiment
    returns stock-level aggregated CAR per event
    """
    # fetch market returns
    min_date = news_df['date'].min() - pd.Timedelta(days=30)
    max_date = news_df['date'].max() + pd.Timedelta(days=30)
    market = fetch_price_series(market_ticker, min_date.strftime('%Y-%m-%d'), max_date.strftime('%Y-%m-%d'))
    market['ret'] = market['return']
    results = []
    for idx, row in news_df.iterrows():
        ticker = row['stock']
        event_date = pd.to_datetime(row['date']).date()
        # define window bounds
        start = (pd.to_datetime(event_date) - pd.Timedelta(days=window_pre)).strftime('%Y-%m-%d')
        end = (pd.to_datetime(event_date) + pd.Timedelta(days=window_post)).strftime('%Y-%m-%d')
        try:
            price = fetch_price_series(ticker, start, end)
        except Exception as e:
            continue
        # align by date
        df = price.join(market[['ret']], how='left', lsuffix='_stock', rsuffix='_mkt')
        df = df.dropna(subset=['return'])
        # market model: regress stock returns on market returns using estimation window (e.g. -30 to -6)
        # For simplicity: compute abnormal returns = stock_ret - market_ret
        df['abnormal'] = df['return'] - df['ret']
        # compute CAR in event window (0 to +n)
        # find event index (the row with date == event_date)
        if str(event_date) in df.index.astype(str):
            event_idx = df.index.astype(str).tolist().index(str(event_date))
        else:
            event_idx = None
        # use event_idx to compute CAR from event_idx to event_idx + window_post
        # fallback: compute CAR for full df
        car = df['abnormal'].sum()
        results.append({
            'stock': ticker,
            'date': event_date,
            'sentiment': row.get('sentiment'),
            'CAR': car
        })
    return pd.DataFrame(results)

# correlation and regression
def sentiment_vs_return_analysis(events_df: pd.DataFrame):
    import statsmodels.formula.api as smf
    # simple pearson
    corr = events_df['sentiment'].corr(events_df['CAR'])
    # regression (CAR ~ sentiment)
    model = smf.ols('CAR ~ sentiment', data=events_df).fit(cov_type='HC3')
    return corr, model.summary()
