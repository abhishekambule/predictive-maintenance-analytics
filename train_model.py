
"""Train a predictive model for machine failure using sensor data.
Produces a scikit-learn model saved as model.joblib and a scaler.
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'machine_sensor_data.csv')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(OUT_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    X = df[['vibration_rms','temperature_c','pressure_bar','runtime_hours','load_percent','oil_level_pct']]
    y = df['failure']
    return X, y

def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_proba = clf.predict_proba(X_test_s)[:,1]

    print(classification_report(y_test, y_pred))
    try:
        print('ROC AUC:', roc_auc_score(y_test, y_proba))
    except Exception:
        pass

    joblib.dump(clf, os.path.join(OUT_DIR, 'model.joblib'))
    joblib.dump(scaler, os.path.join(OUT_DIR, 'scaler.joblib'))
    print('Saved model and scaler to', OUT_DIR)

if __name__ == '__main__':
    main()
