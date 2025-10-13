
import pandas as pd, os
def test_data_file_exists():
    assert os.path.exists('data/machine_sensor_data.csv')
def test_csv_has_expected_columns():
    df = pd.read_csv('data/machine_sensor_data.csv')
    for col in ['vibration_rms','temperature_c','pressure_bar','runtime_hours','load_percent','oil_level_pct','failure']:
        assert col in df.columns
