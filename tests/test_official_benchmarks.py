"""Test deterministic sampling and safe answer parsing without downloading models or benchmark datasets."""

from latentmas_official.benchmarks import BenchmarkItem, _sample_stratified, extract_boxed, score_prediction


def test_stratified_sample_is_deterministic_and_balanced():
    rows = [
        {"id": f"{group}-{index}", "group": group}
        for group in ("a", "b", "c")
        for index in range(10)
    ]
    first = _sample_stratified(rows.copy(), 9, 42, "group")
    second = _sample_stratified(rows.copy(), 9, 42, "group")
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert {group: sum(row["group"] == group for row in first) for group in "abc"} == {
        "a": 3,
        "b": 3,
        "c": 3,
    }


def test_nested_boxed_answer_is_extracted():
    assert extract_boxed(r"reasoning \\boxed{\\frac{1}{2}}") == r"\\frac{1}{2}"


def test_cruxeval_literal_comparison_is_safe_and_structural():
    item = BenchmarkItem("1", "cruxeval_o", "output", "q", "[1, 2]", "", "math")
    correct, parsed = score_prediction(item, r"The result is \\boxed{[1,2]}")
    assert correct
    assert parsed == "[1,2]"

