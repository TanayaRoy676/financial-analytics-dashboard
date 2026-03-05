import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def load_daily_revenue(filepath='data/transactions.csv'):
    df = pd.read_csv(filepath, parse_dates=['date'])
    daily = df.groupby('date')['revenue'].sum().reset_index()
    daily.columns = ['ds', 'y']
    daily = daily.sort_values('ds').reset_index(drop=True)
    return daily

def train_forecast_model(daily_df, forecast_days=90):
    model = ExponentialSmoothing(
        daily_df['y'],
        trend='add',
        seasonal='add',
        seasonal_periods=7  # weekly seasonality
    ).fit()

    forecast_values = model.forecast(forecast_days)

    last_date = daily_df['ds'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days)

    forecast_df = pd.DataFrame({
        'ds': future_dates,
        'yhat': forecast_values.values
    })

    return model, forecast_df

def plot_forecast(daily_df, forecast_df):
    fig = go.Figure()

    # Actual revenue
    fig.add_trace(go.Scatter(
        x=daily_df['ds'],
        y=daily_df['y'],
        name='Actual Revenue',
        line=dict(color='#2196F3', width=2)
    ))

    # Forecasted revenue
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat'],
        name='Forecasted Revenue',
        line=dict(color='#4CAF50', width=2, dash='dash')
    ))

    fig.update_layout(
        title='Revenue Forecast — Next 90 Days',
        xaxis_title='Date',
        yaxis_title='Revenue ($)',
        template='plotly_dark',
        hovermode='x unified'
    )
    return fig

def get_forecast_summary(forecast_df):
    return {
        'total_90_day_revenue': round(forecast_df['yhat'].sum(), 2),
        'avg_daily_revenue': round(forecast_df['yhat'].mean(), 2),
        'peak_day': forecast_df.loc[forecast_df['yhat'].idxmax(), 'ds'].strftime('%B %d, %Y'),
        'peak_revenue': round(forecast_df['yhat'].max(), 2)
    }

if __name__ == "__main__":
    print("Loading data...")
    daily_df = load_daily_revenue()
    print(f"Data loaded: {len(daily_df)} days of revenue data")

    print("Training forecast model...")
    model, forecast_df = train_forecast_model(daily_df)

    summary = get_forecast_summary(forecast_df)
    print("\n--- Forecast Summary ---")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nShowing forecast chart...")
    fig = plot_forecast(daily_df, forecast_df)
    fig.show()