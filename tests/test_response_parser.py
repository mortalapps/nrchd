import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.response_parser import parse_json_response, validate_row


# ── parse_json_response ───────────────────────────────────────────────────────

def test_clean_json_array():
    result = parse_json_response('[{"a": 1}, {"a": 2}]')
    assert result == [{"a": 1}, {"a": 2}]


def test_markdown_fenced_json():
    result = parse_json_response('```json\n[{"a": 1}]\n```')
    assert result == [{"a": 1}]


def test_markdown_fenced_no_lang():
    result = parse_json_response('```\n[{"a": 1}]\n```')
    assert result == [{"a": 1}]


def test_trailing_commentary_returns_first_array():
    """Critical: backwards scan would return second array. Forward scan must return first."""
    text = '[{"a": 1}] Here is some commentary [{"b": 2}]'
    result = parse_json_response(text)
    assert result == [{"a": 1}]


def test_nested_arrays_in_values():
    text = '[{"items": [1, 2, 3], "name": "test"}]'
    result = parse_json_response(text)
    assert result == [{"items": [1, 2, 3], "name": "test"}]


def test_single_dict_wrapped_in_list():
    result = parse_json_response('{"a": 1}')
    assert result == [{"a": 1}]


def test_invalid_input_raises():
    with pytest.raises(ValueError):
        parse_json_response("this is not json at all")


def test_unmatched_bracket_raises():
    with pytest.raises(ValueError):
        parse_json_response('[{"a": 1}')


def test_empty_array():
    result = parse_json_response("[]")
    assert result == []


def test_leading_whitespace_and_text_before_array():
    text = 'Here are the results:\n\n[{"x": 1}]'
    result = parse_json_response(text)
    assert result == [{"x": 1}]


def test_deeply_nested_brackets():
    text = '[{"a": {"b": {"c": [1, 2]}}}]'
    result = parse_json_response(text)
    assert result == [{"a": {"b": {"c": [1, 2]}}}]


# ── validate_row ──────────────────────────────────────────────────────────────

def test_bool_true_variants():
    schema = {"f": "bool"}
    assert validate_row({"f": "true"}, schema)["f"] is True
    assert validate_row({"f": "True"}, schema)["f"] is True
    assert validate_row({"f": "1"}, schema)["f"] is True
    assert validate_row({"f": "yes"}, schema)["f"] is True
    assert validate_row({"f": True}, schema)["f"] is True


def test_bool_false_variants():
    schema = {"f": "bool"}
    assert validate_row({"f": "false"}, schema)["f"] is False
    assert validate_row({"f": False}, schema)["f"] is False
    assert validate_row({"f": "no"}, schema)["f"] is False


def test_bool_none():
    schema = {"f": "bool"}
    assert validate_row({"f": None}, schema)["f"] is None


def test_int_from_float_string():
    """'1.5' should coerce to int 1 without raising."""
    schema = {"score": "int"}
    assert validate_row({"score": "1.5"}, schema)["score"] == 1


def test_int_from_int_string():
    schema = {"score": "int"}
    assert validate_row({"score": "42"}, schema)["score"] == 42


def test_int_none():
    schema = {"score": "int"}
    assert validate_row({"score": None}, schema)["score"] is None


def test_float_coercion():
    schema = {"f": "float"}
    assert validate_row({"f": "3.14"}, schema)["f"] == pytest.approx(3.14)


def test_string_coercion():
    schema = {"label": "string"}
    assert validate_row({"label": 42}, schema)["label"] == "42"


def test_string_none_returns_empty():
    schema = {"label": "string"}
    assert validate_row({"label": None}, schema)["label"] == ""


def test_coercion_failure_records_error_field():
    schema = {"score": "float"}
    result = validate_row({"score": "not-a-number"}, schema)
    assert result["score"] is None
    assert "score" in result.get("_nrchd_coerce_errors", "")


def test_missing_field_returns_empty_string_for_string():
    schema = {"label": "string"}
    result = validate_row({}, schema)
    assert result["label"] == ""


def test_missing_field_returns_none_for_int():
    schema = {"score": "int"}
    result = validate_row({}, schema)
    assert result["score"] is None


def test_multiple_fields_coerced():
    schema = {"is_valid": "bool", "score": "int", "label": "string"}
    result = validate_row({"is_valid": "true", "score": "7", "label": "good"}, schema)
    assert result == {"is_valid": True, "score": 7, "label": "good"}
