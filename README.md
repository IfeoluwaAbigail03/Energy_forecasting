#  Energy Consumption Forecaster

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-red)
![Render](https://img.shields.io/badge/Deployed-Render-purple)
![Status](https://img.shields.io/badge/Status-Live-brightgreen)

## Live App
**[View the live app on Render](https://energy-forecasting-8cxu.onrender.com/)**

---

## Project Summary
An interactive energy consumption forecasting dashboard built on 16 years
of hourly US electricity data (PJM East region, 145,000 readings).
Compares two forecasting approaches — Prophet and LSTM — to answer:

> *"How much electricity will this region consume over the next 7 days
> — and which model predicts it most accurately?"*

---

## Key Findings

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Prophet | 3,220 MW | 4,141 MW | 10.25% |
| LSTM | 383 MW | 519 MW | 1.23% |

**LSTM wins by 8x on MAPE** — achieving 1.23% vs Prophet's 10.25%.

**Why LSTM won:** The 24-hour lookback window allowed the model to learn
complex intraday consumption patterns that Prophet's trend-seasonality
decomposition could not capture at hourly granularity.

---

## Seasonality Patterns Discovered

| Pattern | Finding |
|---|---|
| Daily | Peak at 7PM (36,427 MW) · Trough at 4AM (25,415 MW) |
| Weekly | Tuesday highest (33,272 MW) · Sunday lowest (29,412 MW) |
| Yearly | July highest (37,882 MW) · April lowest (27,863 MW) |

---

## Project Structure

Phase 1 → EDA + seasonality analysis
Phase 2 → Prophet forecasting (trend + seasonality decomposition)
Phase 3 → LSTM deep learning (24-hour lookback sequences)
Phase 4 → Model comparison + business insights
Phase 5 → Streamlit dashboard + Render deployment

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| TensorFlow / Keras | LSTM model training |
| Prophet | Baseline forecasting model |
| Pandas / NumPy | Data manipulation |
| Matplotlib | Visualisations |
| Streamlit | Interactive dashboard |
| Render | Cloud deployment |

---

## Dataset
- **Source:** [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) — Kaggle
- **Region:** PJM East (major US power grid operator)
- **Size:** 145,366 hourly readings · 2002–2018

---

## Run Locally

```bash
git clone https://github.com/IfeoluwaAbigail03/Energy_forecasting.git
cd Energy_forecasting
pip install -r requirements.txt
streamlit run app.py
```

App runs at `http://localhost:8501`

---

## Author
**Ifeoluwa Abigail Oyedemi**
- [LinkedIn](https://www.linkedin.com/in/ifeoluwa-oyedemi/)
- [GitHub](https://github.com/IfeoluwaAbigail03)
- oyedemiifeoluwa03@gmail.com