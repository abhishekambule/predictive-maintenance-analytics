
#!/bin/bash
set -e
python src/train_model.py
python src/predict.py data/machine_sensor_data.csv
