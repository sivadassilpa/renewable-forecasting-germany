# Day-Ahead Solar Generation Forecasting (Germany)

This project builds a machine learning model to forecast **Germany’s solar power generation 24 hours ahead** using public energy and weather data.

The goal is to demonstrate a **complete, real-world ML pipeline** — not just modeling, but data preparation, evaluation, and interpretation.

---

## Problem

Solar generation depends on:

- weather (radiation, clouds, etc.)
- time (hour, season)
- recent generation patterns

We predict:

> Solar generation at time **t + 24 hours** (day-ahead forecasting)

---

## Data

The project uses public datasets:

- **Open Power System Data (OPSD)**  
  → Germany solar and wind generation (hourly)

- **Open-Meteo API**  
  → Historical weather data (multiple German cities)

---

## Features

- Weather features (radiation, cloud cover, temperature, etc.)
- Time features (hour, day of week, day of year)
- Lag features (previous solar generation)
- Rolling statistics

---

## Models

### 1. Persistence Baseline

Assumes:

> Tomorrow = yesterday at the same hour

### 2. LightGBM Model

- Gradient boosting tree model
- Uses weather + time + lag features

---

## Results

Results are saved in:

reports/results.csv

Typical outcome:

- Model improves over baseline
- Captures seasonality and weather influence
- Achieves strong R² (~0.8 for day-ahead)

---

## Visualization

Actual vs predicted plot:

reports/figures/actual_vs_predicted_solar.png

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Download and prepare the data:

```bash
python src/load_data.py
```

Train the model and generate results:

```bash
python src/train_model.py
```

---

## Key Learnings

- Built a time-series forecasting pipeline
- Created day-ahead prediction targets
- Avoided data leakage
- Compared against a strong baseline
- Interpreted model behavior using feature importance
- Worked with real-world energy + weather data

---

## Future Improvements

- Use weather forecast data instead of historical
- Add uncertainty prediction (prediction intervals)
- Extend to wind generation
- Try deep learning models (LSTM, Transformer)
- Multi-step forecasting

---

## Summary

This project demonstrates the ability to:

- Work with real-world datasets
- Build and evaluate ML models
- Understand forecasting challenges
- Present results clearly
