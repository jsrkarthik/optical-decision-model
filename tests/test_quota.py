from odm.quota import evaluate, required_quotas


def test_required_quotas_follow_recipe():
    names = [n["name"] for n in required_quotas(
        {"train_instance": "ml.g5.xlarge", "eval_cpu_instance": "ml.c6i.large", "use_spot": True})]
    assert names == [
        "ml.g5.xlarge for spot training job usage",
        "ml.g5.xlarge for processing job usage",
        "ml.c6i.large for processing job usage",
    ]


def test_on_demand_training_name():
    assert required_quotas({"use_spot": False})[0]["name"] == "ml.g5.2xlarge for training job usage"


def test_evaluate_statuses():
    needs = [{"name": "a", "min": 1, "why": ""}, {"name": "b", "min": 1, "why": ""},
             {"name": "c", "min": 1, "why": ""}]
    avail = {"a": {"value": 2.0, "code": "L-1"}, "b": {"value": 0.0, "code": "L-2"}}
    got = {r["name"]: (r["status"], r["quota_code"]) for r in evaluate(needs, avail)}
    assert got == {"a": ("OK", "L-1"), "b": ("REQUEST_INCREASE", "L-2"), "c": ("NOT_FOUND", None)}
