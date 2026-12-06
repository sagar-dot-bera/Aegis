import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "evaluate_routing",
    Path(__file__).resolve().parents[1] / "scripts" / "evaluate_routing.py",
)
assert spec is not None and spec.loader is not None
evaluate_routing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_routing)


def test_routing_evaluation_compares_static_baselines(tmp_path, monkeypatch, capsys):
    class Classifier:
        def __init__(self, model_dir):
            pass

        async def classify(self, text):
            return {"simple": 0.1, "complex": 0.9}[text]

    monkeypatch.setattr(evaluate_routing, "TamarilloClassifier", Classifier)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps(
            [
                {"text": "simple", "tier": "efficient"},
                {"text": "complex", "tier": "capable"},
            ]
        ),
        encoding="utf-8",
    )
    asyncio.run(evaluate_routing.evaluate(dataset, tmp_path, 0.3))
    result = json.loads(capsys.readouterr().out)
    assert result["classifier_accuracy"] == 1
    assert result["always_efficient_accuracy"] == 0.5
    assert result["always_capable_accuracy"] == 0.5
    with pytest.raises(ValueError):
        asyncio.run(evaluate_routing.evaluate(dataset, tmp_path, 0))
