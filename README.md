# ☀️ Solar Yield Forecasting

Forecast a full day of solar generation from a date and weather conditions. The project combines XGBoost and a Temporal Convolutional Network (TCN), serves predictions through FastAPI, and displays results in a React dashboard.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-189FDD)
![TensorFlow](https://img.shields.io/badge/TensorFlow-TCN-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-Frontend-3178C6?logo=typescript&logoColor=white)

![Animated chart comparing hourly XGBoost, TCN, and hybrid solar power forecasts on May 30](docs/forecast-animation.gif)

*Example forecast for May 30 with 20% cloud cover. The hybrid model estimates 2.25 kWh for the day.*

[Dashboard](#dashboard) · [Run locally](#run-locally) · [Forecast pipeline](#forecast-pipeline) · [Dataset and training](#dataset-and-training)

## Dashboard

The React dashboard uses the FastAPI backend to forecast a full day of solar generation.

![Solar Yield dashboard showing forecast inputs, model totals, and hourly power](docs/dashboard.webp)

- Set the forecast date, temperature, wind speed, humidity, and cloud cover.
- Compare hourly XGBoost, TCN, and hybrid forecasts in watts and their daily energy totals in kWh.
- Explore irradiance and compare hybrid yields at 0%, 30%, 60%, and 100% cloud cover.
- Review test-set MAE, RMSE, and R² for all three models.
- Switch between light and dark themes. The dashboard remembers your choice.

## Run locally

Use Python 3.12 and Node.js 22.12 or later. Start the API from the repository root.

```bash
git clone https://github.com/murali0502/solar-yield-forecasting.git
cd solar-yield-forecasting
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt fastapi uvicorn
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the dashboard.

```bash
cd solar-yield-forecasting/frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [the dashboard](http://127.0.0.1:5173) and select **Generate forecast**. The [FastAPI documentation](http://127.0.0.1:8000/docs) lists the available endpoints. Run `npm run build` in `frontend` to build the production bundle.

## Forecast pipeline

```mermaid
flowchart TD
    INPUT["React dashboard<br/>Date and weather inputs"] --> API["FastAPI<br/>POST /api/predict_day"]
    API --> FEATURES["Validate inputs and build hourly features<br/>Estimated irradiance and cyclical time"]
    FEATURES --> ROWS["24 target-day feature rows"]
    FEATURES --> WINDOW["Scaled sequences<br/>24 preceding hours per prediction"]
    ROWS --> XGB["XGBoost<br/>Hourly power"]
    WINDOW --> TCN["Temporal Convolutional Network<br/>Hourly power"]
    XGB -->|"46% weight"| MIX["Hybrid forecast<br/>Weighted hourly power"]
    TCN -->|"54% weight"| MIX
    MIX --> RESPONSE["API response<br/>Hourly power (W) and daily energy (kWh)"]
    RESPONSE --> CHART["Dashboard charts<br/>Model comparison and cloud-cover scenarios"]

    classDef input fill:#23343c,stroke:#7c9ca5,color:#f4f7f5,stroke-width:2px
    classDef features fill:#273146,stroke:#91a3c4,color:#f4f7ff
    classDef tree fill:#173f39,stroke:#6adbc9,color:#edfffa,stroke-width:2px
    classDef temporal fill:#342b4e,stroke:#c3aaff,color:#fbf6ff,stroke-width:2px
    classDef solar fill:#394310,stroke:#eafb8a,color:#f7ffdc,stroke-width:2px
    class INPUT,API,RESPONSE,CHART input
    class FEATURES,ROWS,WINDOW features
    class XGB tree
    class TCN temporal
    class MIX solar
```

XGBoost predicts each target hour from its weather and time features. The TCN predicts that hour from the preceding 24 hourly feature rows. For a daily forecast, the API constructs that context from the supplied weather conditions and estimated irradiance. The ensemble weights come from validation, and the API sums hourly power values and divides by 1,000 to calculate daily energy.

## Dataset and training

| Property | Value |
| --- | --- |
| Observations | 17,520 |
| Sampling interval | Hourly |
| Approximate coverage | Two years |
| Prediction target | Solar output |

The dataset includes timestamps, hour, day of year, temperature, humidity, cloud cover, wind speed, and irradiance. The training pipeline encodes recurring time patterns as `hour_sin`, `hour_cos`, `day_sin`, and `day_cos`.

```mermaid
flowchart TD
    DATA["Hourly weather and solar output"] --> PREP["Validate data and engineer features"]
    PREP --> XGB["Train XGBoost<br/>Structured feature rows"]
    PREP --> TCN["Train TCN<br/>Scaled 24-hour sequences"]
    XGB --> TUNE["Choose ensemble weights<br/>Minimize validation MAE"]
    TCN --> TUNE
    TUNE --> TEST["Evaluate on the test set<br/>MAE, RMSE, and R²"]

    classDef data fill:#23343c,stroke:#7c9ca5,color:#f4f7f5
    classDef tree fill:#173f39,stroke:#6adbc9,color:#edfffa
    classDef temporal fill:#342b4e,stroke:#c3aaff,color:#fbf6ff
    classDef solar fill:#394310,stroke:#eafb8a,color:#f7ffdc
    class DATA,PREP data
    class XGB tree
    class TCN temporal
    class TUNE,TEST solar
```

The dataset supports research and prototyping. Production use should be validated against representative weather and SCADA data from the target solar installation.
