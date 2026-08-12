import numpy as np

from maci.probe import ConflictProbe, train_lasso_probe


def test_probe_training_and_serialization(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8)).astype(np.float32)
    y = (x[:, 0] + 0.3 * x[:, 1] > 0).astype(np.int64)
    probe = train_lasso_probe(x[:150], y[:150], x[150:], y[150:], head_names=["L0_H0"])
    assert 0 <= probe.threshold <= 1
    assert probe.validation_metrics["val_auroc"] > 0.9
    path = tmp_path / "probe.pkl"
    probe.save(path)
    loaded = ConflictProbe.load(path)
    assert loaded.predict_proba(x[0]) == probe.predict_proba(x[0])
