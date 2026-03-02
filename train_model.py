"""
UPI Fraud Detection - Model Training Script
Generates synthetic UPI transaction data and trains ML models.
Run this script once before starting the Flask app.
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ──────────────────────────────────────────────
# 1. Generate Synthetic UPI Transaction Dataset
# ──────────────────────────────────────────────
def generate_dataset(n_samples=10000):
    print("📊 Generating synthetic UPI transaction data...")

    # Legitimate transactions (90%)
    n_legit = int(n_samples * 0.90)
    # Fraudulent transactions (10%)
    n_fraud = n_samples - n_legit

    # --- Legitimate ---
    legit = {
        'amount': np.random.lognormal(mean=6.5, sigma=1.2, size=n_legit),   # ₹100 – ₹50,000
        'hour': np.random.choice(range(8, 23), size=n_legit),                # Daytime
        'day_of_week': np.random.randint(0, 7, size=n_legit),
        'transaction_frequency': np.random.poisson(3, size=n_legit),          # ~3 txns/day
        'distance_from_usual': np.random.exponential(2, size=n_legit),        # Low distance
        'device_change': np.random.choice([0, 1], p=[0.95, 0.05], size=n_legit),
        'failed_pin_attempts': np.random.choice([0, 1, 2], p=[0.9, 0.08, 0.02], size=n_legit),
        'merchant_category': np.random.choice(
            ['retail', 'food', 'utilities', 'transport', 'education', 'healthcare'],
            size=n_legit
        ),
        'is_new_recipient': np.random.choice([0, 1], p=[0.85, 0.15], size=n_legit),
        'avg_daily_amount': np.random.lognormal(6.2, 0.8, size=n_legit),
        'label': 0
    }

    # --- Fraudulent ---
    fraud = {
        'amount': np.random.lognormal(mean=9.5, sigma=1.5, size=n_fraud),     # High amounts
        'hour': np.random.choice(list(range(0, 6)) + list(range(22, 24)), size=n_fraud),  # Odd hours
        'day_of_week': np.random.randint(0, 7, size=n_fraud),
        'transaction_frequency': np.random.poisson(12, size=n_fraud),           # High freq
        'distance_from_usual': np.random.exponential(50, size=n_fraud),          # Far from usual
        'device_change': np.random.choice([0, 1], p=[0.3, 0.7], size=n_fraud),
        'failed_pin_attempts': np.random.choice([0, 1, 2, 3], p=[0.2, 0.2, 0.3, 0.3], size=n_fraud),
        'merchant_category': np.random.choice(
            ['unknown', 'gambling', 'crypto', 'foreign', 'retail', 'food'],
            size=n_fraud
        ),
        'is_new_recipient': np.random.choice([0, 1], p=[0.1, 0.9], size=n_fraud),
        'avg_daily_amount': np.random.lognormal(6.2, 0.8, size=n_fraud),
        'label': 1
    }

    df_legit = pd.DataFrame(legit)
    df_fraud = pd.DataFrame(fraud)
    df = pd.concat([df_legit, df_fraud], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    # Derived features
    df['amount_to_avg_ratio'] = df['amount'] / (df['avg_daily_amount'] + 1)
    df['risk_hour'] = df['hour'].apply(lambda h: 1 if h < 6 or h > 22 else 0)

    # Save raw CSV
    df.to_csv('data/upi_transactions.csv', index=False)
    print(f"   ✅ Dataset saved: {len(df)} rows ({n_legit} legit, {n_fraud} fraud)")
    return df


# ──────────────────────────────────────────────
# 2. Preprocess
# ──────────────────────────────────────────────
def preprocess(df):
    print("🔧 Preprocessing data...")

    le = LabelEncoder()
    df['merchant_category_enc'] = le.fit_transform(df['merchant_category'])

    feature_cols = [
        'amount', 'hour', 'day_of_week', 'transaction_frequency',
        'distance_from_usual', 'device_change', 'failed_pin_attempts',
        'merchant_category_enc', 'is_new_recipient',
        'amount_to_avg_ratio', 'risk_hour'
    ]

    X = df[feature_cols].values
    y = df['label'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Save encoders
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('models/feature_cols.pkl', 'wb') as f:
        pickle.dump(feature_cols, f)

    print(f"   ✅ Features: {feature_cols}")
    return X_scaled, y, feature_cols


# ──────────────────────────────────────────────
# 3. Train Models
# ──────────────────────────────────────────────
def train_models(X, y):
    print("🤖 Training ML models...")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    results = {}

    # ---- Model 1: Random Forest ----
    print("\n   Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_prob)
    results['random_forest'] = {
        'model': rf,
        'auc': rf_auc,
        'report': classification_report(y_test, rf_pred, output_dict=True)
    }
    print(f"   ✅ Random Forest AUC: {rf_auc:.4f}")
    print(classification_report(y_test, rf_pred, target_names=['Legit', 'Fraud']))

    # ---- Model 2: Gradient Boosting ----
    print("   Training Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    gb_prob = gb.predict_proba(X_test)[:, 1]
    gb_auc = roc_auc_score(y_test, gb_prob)
    results['gradient_boosting'] = {
        'model': gb,
        'auc': gb_auc,
        'report': classification_report(y_test, gb_pred, output_dict=True)
    }
    print(f"   ✅ Gradient Boosting AUC: {gb_auc:.4f}")
    print(classification_report(y_test, gb_pred, target_names=['Legit', 'Fraud']))

    # ---- Model 3: Isolation Forest (Anomaly Detection) ----
    print("   Training Isolation Forest (Anomaly Detection)...")
    iso = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
    iso.fit(X_train)
    iso_scores = iso.decision_function(X_test)
    iso_pred = (iso.predict(X_test) == -1).astype(int)
    iso_auc = roc_auc_score(y_test, -iso_scores)
    results['isolation_forest'] = {
        'model': iso,
        'auc': iso_auc,
        'report': classification_report(y_test, iso_pred, output_dict=True)
    }
    print(f"   ✅ Isolation Forest AUC: {iso_auc:.4f}")

    # ---- Save best model ----
    best_name = max(['random_forest', 'gradient_boosting'], key=lambda k: results[k]['auc'])
    best_model = results[best_name]['model']
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('models/isolation_forest.pkl', 'wb') as f:
        pickle.dump(iso, f)

    print(f"\n   🏆 Best supervised model: {best_name} (AUC={results[best_name]['auc']:.4f})")

    # Save model metadata
    metadata = {
        'best_model_name': best_name,
        'random_forest_auc': results['random_forest']['auc'],
        'gradient_boosting_auc': results['gradient_boosting']['auc'],
        'isolation_forest_auc': results['isolation_forest']['auc'],
        'rf_report': results['random_forest']['report'],
        'gb_report': results['gradient_boosting']['report'],
    }
    with open('models/metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)

    return results


if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    df = generate_dataset(10000)
    X, y, features = preprocess(df)
    results = train_models(X, y)

    print("\n✅ Training complete! Models saved in /models/")
    print("   Run: python app.py  →  http://localhost:5000")
