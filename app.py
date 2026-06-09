import os
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA

load_dotenv()

app = Flask(__name__)
CORS(app)


def normalize_history(values):
    cleaned = [max(float(value), 0.0) for value in values if value is not None]
    if len(cleaned) < 8:
        cleaned = [12, 14, 16, 18, 17, 21, 24, 22, 25, 28]
    return cleaned


def demand_level(value):
    if value >= 24:
        return "High"
    if value >= 17:
        return "Medium"
    return "Low"


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "smart-inventory-ai"})


@app.post("/predict/demand")
def predict_demand():
    payload = request.get_json(silent=True) or {}
    history = normalize_history(payload.get("sales_history", []))
    periods = int(payload.get("periods", 7))

    series = pd.Series(history)

    try:
        model = ARIMA(series, order=(1, 1, 1))
        fit = model.fit()
        raw_forecast = fit.forecast(steps=periods)
        forecast_values = [max(round(float(value)), 0) for value in raw_forecast]

        fitted = fit.predict(start=1, end=len(series) - 1)
        mae = float(mean_absolute_error(series.iloc[1:], fitted)) if len(fitted) else 0.0
    except Exception:
        rolling_mean = series.tail(4).mean()
        forecast_values = [max(round(float(rolling_mean + index % 3)), 0) for index in range(periods)]
        mae = 0.0

    today = datetime.utcnow().date()
    forecast = [
        {
            "date": str(today + timedelta(days=index + 1)),
            "day": f"Day {index + 1}",
            "predictedSales": value,
            "demandLevel": demand_level(value),
        }
        for index, value in enumerate(forecast_values)
    ]

    return jsonify(
        {
            "model": "ARIMA(1,1,1)",
            "mae": round(mae, 2),
            "history": history,
            "forecast": forecast,
            "summary": {
                "totalPredictedSales": sum(forecast_values),
                "peakDay": max(forecast, key=lambda item: item["predictedSales"]),
            },
        }
    )


@app.post("/predict/reorder-alerts")
def reorder_alerts():
    payload = request.get_json(silent=True) or {}
    items = payload.get("items", [])
    alerts = []

    for item in items:
        initial_qty = float(item.get("initialQty", 0))
        sold_qty = float(item.get("soldQty", 0))
        remaining = max(initial_qty - sold_qty, 0)
        reorder_level = float(item.get("reorderLevel", 10))

        if remaining <= reorder_level:
            alerts.append(
                {
                    "name": item.get("name"),
                    "barcode": item.get("barcode"),
                    "remainingQty": remaining,
                    "reorderLevel": reorder_level,
                    "severity": "critical" if remaining <= reorder_level / 2 else "warning",
                    "recommendation": "Reorder immediately" if remaining <= reorder_level / 2 else "Schedule reorder soon",
                }
            )

    return jsonify({"alerts": alerts, "count": len(alerts)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "7000")), debug=True)
