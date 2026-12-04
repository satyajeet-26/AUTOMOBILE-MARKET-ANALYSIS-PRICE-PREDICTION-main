from pathlib import Path
import json
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlflow_project.train import NEW_FEATURES, TARGET, read_data


def test_dataset_schema_and_complete_cases():
    data = read_data(ROOT / "docs" / "data" / "cars.csv")
    assert len(data) >= 20
    assert set(NEW_FEATURES + [TARGET]).issubset(data.columns)
    assert data[NEW_FEATURES + [TARGET]].isna().sum().sum() == 0


def test_champion_artifact_exists_and_predicts():
    model_path = ROOT / "models" / "champion.joblib"
    metadata_path = ROOT / "models" / "champion_metadata.json"
    assert model_path.exists()
    assert metadata_path.exists()

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text())
    assert metadata["target"] == "MSRP"
    assert set(metadata["features"]) == set(NEW_FEATURES) or set(metadata["features"]) == {"Horsepower"}

    prediction = model.predict(pd.DataFrame([{
        "Horsepower": 200,
        "EngineSize": 3.0,
        "Cylinders": 6,
        "Weight": 3500,
        "MPG_City": 20,
        "Wheelbase": 108,
    }])[metadata["features"]])
    assert 0 < float(prediction[0]) < 500_000
