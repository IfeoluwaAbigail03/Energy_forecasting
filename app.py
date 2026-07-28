import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Energy Consumption Forecaster",
    page_icon="⚡",
    layout="wide"
)

# ── Load forecast data ────────────────────────────────────────────────────
@st.cache_data
def load_forecast():
    df = pd.read_csv('energy_forecast.csv')
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df['Hour']   = df['Datetime'].dt.hour
    df['Day']    = df['Datetime'].dt.strftime('%A')
    df['Period'] = df['Hour'].apply(
        lambda h: 'Night'     if h < 6  else
                  'Morning'   if h < 12 else
                  'Afternoon' if h < 18 else 'Evening'
    )
    return df

df = load_forecast()

# ── Header ────────────────────────────────────────────────────────────────
st.title("⚡ Energy Consumption Forecaster")
st.markdown("Forecast hourly electricity demand using a **LSTM deep learning model** trained on 16 years of US grid data (PJM East region, 2002–2018).")
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────
st.sidebar.header("Forecast Settings")
forecast_hours = st.sidebar.slider("Hours to display", 24, 168, 48, step=24)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model Performance**")
st.sidebar.metric("LSTM MAPE",     "1.23%",    "vs Prophet 10.25%")
st.sidebar.metric("LSTM MAE",      "383 MW",   "per hour")
st.sidebar.metric("Training data", "16 years", "2002-2018")
st.sidebar.markdown("---")
st.sidebar.markdown("**How it works**")
st.sidebar.markdown("""
- LSTM trained on 145,000 hourly readings
- 24-hour lookback window
- Outperforms Prophet by 8x on MAPE
- Captures daily and weekly seasonality
""")

# ── Filter to selected hours ──────────────────────────────────────────────
display_df      = df.head(forecast_hours).copy()
forecast_values = display_df['Forecasted_MW'].tolist()
timestamps      = display_df['Datetime'].tolist()

# ── KPI cards ─────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Peak Forecast",    f"{max(forecast_values):,.0f} MW")
col2.metric("Lowest Forecast",  f"{min(forecast_values):,.0f} MW")
col3.metric("Average Forecast", f"{np.mean(forecast_values):,.0f} MW")
col4.metric("Forecast Range",   f"{max(forecast_values)-min(forecast_values):,.0f} MW")

st.divider()

# ── Forecast chart ────────────────────────────────────────────────────────
st.subheader(f"📈 {forecast_hours}-Hour Energy Consumption Forecast")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(display_df['Datetime'], display_df['Forecasted_MW'],
        color='#378ADD', linewidth=2, label='LSTM Forecast')
ax.fill_between(display_df['Datetime'],
                display_df['Forecasted_MW'] * 0.95,
                display_df['Forecasted_MW'] * 1.05,
                alpha=0.2, color='#378ADD', label='+-5% confidence band')

peak_idx = int(np.argmax(forecast_values))
ax.scatter(timestamps[peak_idx], forecast_values[peak_idx],
           color='#D85A30', s=100, zorder=5,
           label=f'Peak: {forecast_values[peak_idx]:,.0f} MW')

ax.set_ylabel('Energy Consumption (MW)')
ax.set_xlabel('Date / Hour')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

st.divider()

# ── Breakdown ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("📊 Forecast by Time of Day")
    period_order = ['Night', 'Morning', 'Afternoon', 'Evening']
    period_avg   = display_df.groupby('Period')['Forecasted_MW'].mean().round(0)
    for period in period_order:
        if period in period_avg:
            st.metric(period, f"{period_avg[period]:,.0f} MW")

with col_right:
    st.subheader("📋 Hourly Forecast Table")
    table_df = display_df[['Datetime', 'Day', 'Period', 'Forecasted_MW']].copy()
    table_df['Forecasted_MW'] = table_df['Forecasted_MW'].apply(
        lambda x: f"{x:,.0f} MW")
    table_df.columns = ['Date & Time', 'Day', 'Period', 'Forecast']
    st.dataframe(table_df, height=300, use_container_width=True)

st.divider()

# ── Model comparison ──────────────────────────────────────────────────────
st.subheader("🏆 Model Comparison — LSTM vs Prophet")
col_a, col_b, col_c = st.columns(3)
col_a.metric("LSTM MAPE",    "1.23%",
             delta="-9.02% vs Prophet", delta_color="inverse")
col_b.metric("Prophet MAPE", "10.25%", delta="baseline")
col_c.metric("LSTM is",      "8.3x more accurate",
             delta="winner", delta_color="normal")

fig2, ax2 = plt.subplots(figsize=(7, 4))
bars = ax2.bar(['Prophet', 'LSTM'], [10.25, 1.23],
               color=['#D3D1C7', '#1D9E75'], width=0.5)
ax2.set_title('MAPE Comparison — lower is better', fontweight='bold')
ax2.set_ylabel('MAPE (%)')
ax2.set_ylim(0, 12)
for bar, val in zip(bars, [10.25, 1.23]):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.2,
             f'{val}%', ha='center', fontweight='bold')
plt.tight_layout()
st.pyplot(fig2)

st.divider()

# ── Key insights ──────────────────────────────────────────────────────────
st.subheader("💡 Key Findings")
col_i1, col_i2, col_i3 = st.columns(3)
col_i1.info("**Peak demand** occurs at 7PM daily — driven by people returning home from work")
col_i2.info("**July** is the highest consumption month — summer air conditioning demand")
col_i3.info("**Sunday** is the lowest consumption day — reduced commercial activity")

st.caption("Built with Python · TensorFlow · Prophet · Streamlit | Ifeoluwa Abigail Oyedemi")