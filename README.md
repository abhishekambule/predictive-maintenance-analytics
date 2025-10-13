
# Predictive Maintenance Analytics for Machines

**Project type:** Mechanical → Business Analyst (Python, Excel)  
**Repo name:** predictive-maintenance-analytics  

## Project Overview
Predictive maintenance analytics using simulated machine sensor data. The project demonstrates data cleaning, EDA, model training (Random Forest), and producing failure probability scores that a Business Analyst can use to trigger maintenance actions or compute KPIs.

## Folder structure
- `data/` - synthetic dataset (CSV)
- `src/` - Python scripts (train_model.py, predict.py, utils.py)
- `models/` - trained model and scaler (generated after running train)
- `notebooks/` - Jupyter notebook for EDA and experiments
- `tests/` - small unit tests and CI integration
- `.github/workflows/` - CI workflow (Python)
- `README.md`, `LICENSE`, `ARCHITECTURE.txt`, `DEMO.md`

## Quickstart (local)
1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python src/train_model.py
   ```
3. Make predictions on the sample CSV:
   ```bash
   python src/predict.py data/machine_sensor_data.csv
   ```

## Deliverables included
- Code scripts to train and predict
- Synthetic dataset (`data/machine_sensor_data.csv`)
- README, MIT license, architecture text, demo steps, and CI workflow
- Resume bullet points and example screenshot plan in `docs/`

## Notes for Business Analysts
- The output adds `failure_proba` and `predicted_failure` to sensor records. Use Excel pivot tables or Python to aggregate risk by machine, shift, or day.
- Use thresholds (e.g., 0.6) to prioritize high-risk machines for maintenance.

