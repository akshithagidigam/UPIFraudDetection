# 🛡️ UPI FraudShield — ML-based Fraud Detection System

A Flask web application that uses Machine Learning to detect fraudulent UPI transactions in real-time.

## 📁 Project Structure

```
upi_fraud_detection/
├── app.py                  # Flask application (routes, API, prediction logic)
├── train_model.py          # Data generation + model training script
├── requirements.txt        # Python dependencies
├── models/                 # Saved ML models (generated after training)
│   ├── best_model.pkl
│   ├── isolation_forest.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── feature_cols.pkl
│   └── metadata.pkl
├── data/
│   └── upi_transactions.csv   # Generated synthetic dataset
└── templates/
    ├── base.html
    ├── index.html          # Home page with stats
    ├── detect.html         # Transaction analysis form
    ├── dashboard.html      # Analytics dashboard
    └── about.html          # Model info & API docs
```

## 🚀 Quick Start

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train ML models
```bash
python train_model.py
```
This generates 10,000 synthetic UPI transactions and trains 3 ML models.

### Step 3 — Run the Flask app
```bash
python app.py
```

Open http://localhost:5000 in your browser.

## 🤖 ML Models

| Model | Type | Purpose |
|-------|------|---------|
| Random Forest | Supervised | Primary fraud classifier |
| Gradient Boosting | Supervised | Secondary classifier |
| Isolation Forest | Unsupervised | Anomaly detection |

**Ensemble scoring:** 70% supervised probability + 30% anomaly score = combined risk score

## 🔌 REST API

### POST /api/predict
```json
{
  "amount": 95000,
  "hour": 2,
  "day_of_week": 6,
  "transaction_frequency": 15,
  "distance_from_usual": 120,
  "device_change": 1,
  "failed_pin_attempts": 3,
  "merchant_category": "gambling",
  "is_new_recipient": 1,
  "avg_daily_amount": 4000
}
```

**Response:**
```json
{
  "is_fraud": true,
  "fraud_probability": 94.3,
  "anomaly_score": 1.23,
  "combined_risk_score": 82.5,
  "risk_level": "HIGH",
  "recommendation": "BLOCK",
  "risk_factors": ["Transaction at unusual hour", "High-risk merchant category: gambling"]
}
```

### GET /api/stats
Returns session-level statistics.

### GET /api/logs
Returns last 50 analyzed transactions.

### POST /api/simulate
```json
{ "count": 10 }
```
Simulates N random transactions (for demo/testing).

## 🎯 Risk Levels

| Score | Level | Action |
|-------|-------|--------|
| 0–30% | LOW | ALLOW |
| 30–60% | MEDIUM | REVIEW |
| 60–100% | HIGH | BLOCK |

## 📌 Features Analyzed
1. Transaction amount + ratio to daily average
2. Hour of day (risk flag for midnight–6am)
3. Day of week
4. Transaction frequency today
5. Distance from usual location
6. New/different device flag
7. Failed PIN attempts
8. Merchant category (encoded)
9. New recipient flag
