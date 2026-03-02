"""
UPI Fraud Detection System - Flask Application
Run: python app.py
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
import pickle
import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
import random

app = Flask(__name__)

# ──────────────────────────────────────────────
# Load Models
# ──────────────────────────────────────────────
def load_models():
    models = {}
    try:
        with open('models/best_model.pkl', 'rb') as f:
            models['classifier'] = pickle.load(f)
        with open('models/isolation_forest.pkl', 'rb') as f:
            models['anomaly'] = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            models['scaler'] = pickle.load(f)
        with open('models/label_encoder.pkl', 'rb') as f:
            models['encoder'] = pickle.load(f)
        with open('models/feature_cols.pkl', 'rb') as f:
            models['features'] = pickle.load(f)
        with open('models/metadata.pkl', 'rb') as f:
            models['metadata'] = pickle.load(f)
        print("✅ All models loaded successfully!")
    except FileNotFoundError:
        print("⚠️  Models not found. Run: python train_model.py")
    return models

models = load_models()

# In-memory transaction log (replace with DB in production)
transaction_log = []

MERCHANT_CATEGORIES = ['retail', 'food', 'utilities', 'transport', 'education', 'healthcare', 'unknown', 'gambling', 'crypto', 'foreign']

# ──────────────────────────────────────────────
# Prediction Logic
# ──────────────────────────────────────────────
def predict_fraud(data: dict):
    """Takes raw transaction dict, returns prediction result."""
    if not models:
        return {"error": "Models not loaded"}

    # Encode merchant category
    try:
        merchant_enc = models['encoder'].transform([data['merchant_category']])[0]
    except Exception:
        merchant_enc = 0

    avg_daily = data.get('avg_daily_amount', 5000)
    amount_ratio = data['amount'] / (avg_daily + 1)
    risk_hour = 1 if data['hour'] < 6 or data['hour'] > 22 else 0

    feature_vector = np.array([[
        data['amount'],
        data['hour'],
        data['day_of_week'],
        data['transaction_frequency'],
        data['distance_from_usual'],
        data['device_change'],
        data['failed_pin_attempts'],
        merchant_enc,
        data['is_new_recipient'],
        amount_ratio,
        risk_hour
    ]])

    X_scaled = models['scaler'].transform(feature_vector)

    # Supervised prediction
    fraud_prob = models['classifier'].predict_proba(X_scaled)[0][1]
    pred_label = int(fraud_prob >= 0.5)

    # Anomaly score
    anomaly_score = float(-models['anomaly'].decision_function(X_scaled)[0])
    anomaly_flag = int(models['anomaly'].predict(X_scaled)[0] == -1)

    # Combined risk score (weighted ensemble)
    combined_score = 0.7 * fraud_prob + 0.3 * min(anomaly_score / 3, 1.0)
    combined_score = float(np.clip(combined_score, 0, 1))

    # Risk level
    if combined_score < 0.3:
        risk_level = "LOW"
        risk_color = "success"
    elif combined_score < 0.6:
        risk_level = "MEDIUM"
        risk_color = "warning"
    else:
        risk_level = "HIGH"
        risk_color = "danger"

    # Risk factors
    risk_factors = []
    if risk_hour:
        risk_factors.append("Transaction at unusual hour")
    if data['amount'] > 50000:
        risk_factors.append("Large transaction amount")
    if amount_ratio > 5:
        risk_factors.append("Amount much higher than daily average")
    if data['device_change']:
        risk_factors.append("New/different device used")
    if data['failed_pin_attempts'] >= 2:
        risk_factors.append("Multiple failed PIN attempts")
    if data['is_new_recipient']:
        risk_factors.append("New/unknown recipient")
    if data['distance_from_usual'] > 20:
        risk_factors.append("Transaction from unusual location")
    if data['transaction_frequency'] > 8:
        risk_factors.append("High transaction frequency today")
    if data['merchant_category'] in ['gambling', 'crypto', 'unknown', 'foreign']:
        risk_factors.append(f"High-risk merchant category: {data['merchant_category']}")

    return {
        "is_fraud": bool(pred_label or (anomaly_flag and fraud_prob > 0.3)),
        "fraud_probability": round(float(fraud_prob) * 100, 2),
        "anomaly_score": round(float(anomaly_score), 4),
        "combined_risk_score": round(combined_score * 100, 2),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_factors": risk_factors,
        "recommendation": "BLOCK" if combined_score >= 0.6 else ("REVIEW" if combined_score >= 0.3 else "ALLOW")
    }

# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route('/')
def index():
    stats = get_dashboard_stats()
    return render_template('index.html', stats=stats)

@app.route('/detect', methods=['GET', 'POST'])
def detect():
    if request.method == 'POST':
        return redirect(url_for('index'))
    return render_template('detect.html', categories=MERCHANT_CATEGORIES)

@app.route('/dashboard')
def dashboard():
    stats = get_dashboard_stats()
    return render_template('dashboard.html', stats=stats, logs=transaction_log[-20:][::-1])

@app.route('/about')
def about():
    meta = models.get('metadata', {})
    return render_template('about.html', metadata=meta)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for fraud prediction."""
    try:
        data = request.get_json()

        # Validation
        required = ['amount', 'hour', 'day_of_week', 'transaction_frequency',
                    'distance_from_usual', 'device_change', 'failed_pin_attempts',
                    'merchant_category', 'is_new_recipient']
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # Type conversion
        data['amount'] = float(data['amount'])
        data['hour'] = int(data['hour'])
        data['day_of_week'] = int(data['day_of_week'])
        data['transaction_frequency'] = int(data['transaction_frequency'])
        data['distance_from_usual'] = float(data['distance_from_usual'])
        data['device_change'] = int(data['device_change'])
        data['failed_pin_attempts'] = int(data['failed_pin_attempts'])
        data['is_new_recipient'] = int(data['is_new_recipient'])
        data['avg_daily_amount'] = float(data.get('avg_daily_amount', 5000))

        result = predict_fraud(data)

        # Log transaction
        log_entry = {
            "id": f"TXN{random.randint(100000, 999999)}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "amount": data['amount'],
            "merchant": data['merchant_category'],
            "result": result['risk_level'],
            "fraud_prob": result['fraud_probability'],
            "recommendation": result['recommendation'],
            "risk_factors": result['risk_factors']
        }
        transaction_log.append(log_entry)
        if len(transaction_log) > 200:
            transaction_log.pop(0)

        result['transaction_id'] = log_entry['id']
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/stats')
def api_stats():
    return jsonify(get_dashboard_stats())

@app.route('/api/logs')
def api_logs():
    return jsonify(transaction_log[-50:][::-1])

@app.route('/api/simulate', methods=['POST'])
def api_simulate():
    """Simulate a batch of random transactions for demo."""
    count = int(request.json.get('count', 10))
    results = []
    for _ in range(count):
        is_fraud_sim = random.random() < 0.15
        if is_fraud_sim:
            d = {
                'amount': random.uniform(20000, 200000),
                'hour': random.choice([0, 1, 2, 3, 4, 23]),
                'day_of_week': random.randint(0, 6),
                'transaction_frequency': random.randint(8, 20),
                'distance_from_usual': random.uniform(30, 200),
                'device_change': 1,
                'failed_pin_attempts': random.randint(2, 4),
                'merchant_category': random.choice(['gambling', 'crypto', 'unknown', 'foreign']),
                'is_new_recipient': 1,
                'avg_daily_amount': random.uniform(2000, 8000)
            }
        else:
            d = {
                'amount': random.uniform(100, 10000),
                'hour': random.randint(8, 22),
                'day_of_week': random.randint(0, 6),
                'transaction_frequency': random.randint(1, 5),
                'distance_from_usual': random.uniform(0, 10),
                'device_change': 0,
                'failed_pin_attempts': random.randint(0, 1),
                'merchant_category': random.choice(['retail', 'food', 'utilities', 'transport']),
                'is_new_recipient': 0,
                'avg_daily_amount': random.uniform(3000, 10000)
            }
        result = predict_fraud(d)
        log_entry = {
            "id": f"TXN{random.randint(100000, 999999)}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "amount": d['amount'],
            "merchant": d['merchant_category'],
            "result": result['risk_level'],
            "fraud_prob": result['fraud_probability'],
            "recommendation": result['recommendation'],
            "risk_factors": result['risk_factors']
        }
        transaction_log.append(log_entry)
        results.append(log_entry)
    if len(transaction_log) > 200:
        del transaction_log[:len(transaction_log) - 200]
    return jsonify({"simulated": len(results), "results": results})

def get_dashboard_stats():
    total = len(transaction_log)
    if total == 0:
        return {"total": 0, "fraud": 0, "safe": 0, "review": 0, "fraud_rate": 0}
    fraud = sum(1 for t in transaction_log if t['recommendation'] == 'BLOCK')
    review = sum(1 for t in transaction_log if t['recommendation'] == 'REVIEW')
    safe = total - fraud - review
    return {
        "total": total,
        "fraud": fraud,
        "safe": safe,
        "review": review,
        "fraud_rate": round(fraud / total * 100, 1)
    }

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
