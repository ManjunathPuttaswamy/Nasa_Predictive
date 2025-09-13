import os
from fd004.config import Settings
from fd004.pipeline import Pipeline

def test_pipeline_runs_on_synthetic(tmp_path, monkeypatch):
    # Point to empty dir to trigger synthetic data
    cfg = Settings(data_dir=str(tmp_path), seed=1, save_artifacts=False, sequence_window=10, dl_epochs=1, dl_batch=64)
    p = Pipeline(cfg)
    out = p.run()
    assert 'validation_results' in out
    assert 'official_test_ml' in out
    # prediction file should exist
    pred_csv = os.path.join('data', 'results', 'fd004_official_test_predictions.csv')
    assert os.path.exists(pred_csv)
