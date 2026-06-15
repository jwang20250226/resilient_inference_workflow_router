from src.baseline import RuleBasedRouter
from src.data_generator import GenerationConfig, generate_workload
from src.model import build_resilient_router
from src.preprocessing import split_features


def test_data_generator_has_expected_columns():
    df = generate_workload(GenerationConfig(n_requests=200, random_state=7))
    expected = {
        "workflow_type",
        "priority",
        "input_tokens",
        "graph_depth",
        "dependency_fanout",
        "cpu_util",
        "gpu_util",
        "queue_depth",
        "recommended_route",
    }
    assert expected.issubset(df.columns)
    assert len(df) == 200
    assert df["recommended_route"].nunique() >= 2


def test_baseline_predicts_one_route_per_row():
    df = generate_workload(GenerationConfig(n_requests=120, random_state=8))
    x_train, x_test, y_train, _ = split_features(df)
    pred = RuleBasedRouter().fit(x_train, y_train).predict(x_test)
    assert len(pred) == len(x_test)


def test_improved_model_can_fit_small_dataset():
    df = generate_workload(GenerationConfig(n_requests=300, random_state=9))
    x_train, x_test, y_train, _ = split_features(df)
    model = build_resilient_router("logistic")
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    assert len(pred) == len(x_test)
