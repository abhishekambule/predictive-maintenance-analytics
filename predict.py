
"""Simple prediction API script (command-line) that loads a trained model and predicts failure probability for a CSV of sensor readings."""
import pandas as pd
import joblib
import os, sys

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.joblib')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')

def predict_from_csv(csv_path):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError('Model or scaler not found. Run src/train_model.py first.')
    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    X = df[['vibration_rms','temperature_c','pressure_bar','runtime_hours','load_percent','oil_level_pct']]
    Xs = scaler.transform(X)
    proba = clf.predict_proba(Xs)[:,1]
    out = df.copy()
    out['failure_proba'] = proba
    out['predicted_failure'] = (proba>0.5).astype(int)
    return out

def main():
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py <path_to_sensor_csv>')
        sys.exit(1)
    csv = sys.argv[1]
    res = predict_from_csv(csv)
    print(res[['machine_id','timestamp','failure_proba','predicted_failure']].head(20).to_string(index=False))

if __name__ == '__main__':
    main()
