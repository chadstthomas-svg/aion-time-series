"""The AutoGluon adapter through a real fit, leaderboard, save and reload."""

from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

ag = pytest.importorskip("autogluon.timeseries")

from aion.integrations import AionAutoGluonModel  # noqa: E402


@pytest.mark.parametrize("n_items", [2, 8])
def test_fit_predict_reload(tmp_path, n_items: int) -> None:
    rng = np.random.default_rng(0)
    t = np.arange(240)
    frames = [
        pd.DataFrame({
            "item_id": f"s{n_items - i}", "timestamp": pd.date_range("2026-01-01", periods=240, freq="h"),
            "target": 50 + 10 * np.sin(2 * np.pi * (t + i) / 24) + rng.normal(size=240),
        })
        for i in range(n_items)
    ]
    data = ag.TimeSeriesDataFrame.from_data_frame(pd.concat(frames))
    predictor = ag.TimeSeriesPredictor(prediction_length=12, eval_metric="MASE", path=str(tmp_path / "ag"), verbosity=0)
    predictor.fit(data, enable_ensemble=False, hyperparameters={
        AionAutoGluonModel: {"model": "tiny", "device_map": "cpu"},
        "Chronos2": {"model_path": "amazon/chronos-2", "device": "cpu", "cross_learning": False},
    })
    score = predictor.leaderboard().set_index("model")["score_val"]
    print(score)
    aion = next(m for m in score.index if m.startswith("Aion"))
    chronos2 = next(m for m in score.index if m.startswith("Chronos"))
    assert np.isfinite(score[aion])
    pred = predictor.predict(data, model=aion)
    if n_items < 6 and int(version("chronos-forecasting")[0]) < 3:
        # Too few series to judge the experts, so AION must match AutoGluon's own Chronos-2.
        assert score[aion] == pytest.approx(score[chronos2], rel=1e-2)
        theirs = predictor.predict(data, model=chronos2)
        np.testing.assert_allclose(pred.to_numpy(), theirs.loc[pred.index, pred.columns].to_numpy(), rtol=1e-2)
    assert set(pred.item_ids) == set(data.item_ids) and len(pred) == 12 * n_items
    assert list(pred.columns) == ["mean", *[str(q / 10) for q in range(1, 10)]]
    assert np.isfinite(pred.to_numpy()).all()
    again = ag.TimeSeriesPredictor.load(predictor.path).predict(data, model=aion)
    np.testing.assert_allclose(again.to_numpy(), pred.to_numpy(), rtol=1e-4)
