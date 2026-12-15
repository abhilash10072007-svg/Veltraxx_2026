
import pytest
from ingestion.table_normalizer import detect_header_rows, normalize_table

def test_register_table():
    raw_rows = [
        ["REGISTER", "ADDRESS", "RESET VALUE", "DESCRIPTION"],
        ["CTRL", "0x00", "0x01", "Control register"],
        ["STATUS", "0x01", "0x00", "Status register"]
    ]

    result = normalize_table(
        raw_rows,
        header_rows=1,
        carry_forward_columns=()
    )

    assert len(result["records"]) == 2
    assert result["records"][0]["values"]["ADDRESS"] == "0x00"


def test_multilevel_header():
    raw_rows = [
        ["SYMBOL", "DEVICE A", None, "DEVICE B", None],
        ["", "Min", "Max", "Min", "Max"],
        ["VCC", "4.5", "5.5", "3.0", "5.0"]
    ]

    result = normalize_table(
        raw_rows,
        header_rows=2,
        carry_forward_columns=()
    )

    assert result["headers"][1] == "DEVICE A Min"
    assert result["headers"][2] == "DEVICE A Max"
    assert result["headers"][3] == "DEVICE B Min"
    assert result["headers"][4] == "DEVICE B Max"


def test_continuation_rows():
    raw_rows = [
        ["SYMBOL", "PARAMETER", "TEST CONDITION", "MIN", "MAX"],
        ["VOS", "Offset voltage", "RS = 0 ohms", "", "5"],
        ["", "", "Tamb = 25 C", "", "7"],
        ["", "", "Tamb = 70 C", "", "9"]
    ]

    result = normalize_table(
        raw_rows,
        header_rows=1,
        carry_forward_columns=(0, 1),
        continuation_trigger_column=2
    )

    records = result["records"]

    assert len(records) == 3
    assert records[1]["values"]["SYMBOL"] == "VOS"
    assert records[1]["values"]["PARAMETER"] == "Offset voltage"
    assert records[1]["values"]["TEST CONDITION"] == "Tamb = 25 C"
    assert records[2]["values"]["SYMBOL"] == "VOS"
    assert records[2]["values"]["MAX"] == "9"


def test_invalid_carry_forward_column():
    raw_rows = [
        ["REGISTER", "ADDRESS"],
        ["CTRL", "0x00"]
    ]

    with pytest.raises(ValueError):
        normalize_table(
            raw_rows,
            header_rows=1,
            carry_forward_columns=(5,)
        )


def test_invalid_trigger_column():
    raw_rows = [
        ["REGISTER", "ADDRESS"],
        ["CTRL", "0x00"]
    ]

    with pytest.raises(ValueError):
        normalize_table(
            raw_rows,
            header_rows=1,
            carry_forward_columns=(),
            continuation_trigger_column=5
        )


def test_detect_simple_header():
    raw_rows = [
        ["REGISTER", "ADDRESS", "RESET VALUE", "DESCRIPTION"],
        ["CTRL", "0x00", "0x01", "Control register"],
        ["STATUS", "0x01", "0x00", "Status register"]
    ]

    result = detect_header_rows(raw_rows)

    assert result["header_rows"] == 1


def test_detect_multilevel_header():
    raw_rows = [
        ["SYMBOL", "DEVICE A", None, "DEVICE B", None],
        ["", "Min", "Max", "Min", "Max"],
        ["VCC", "4.5", "5.5", "3.0", "5.0"]
    ]

    result = detect_header_rows(raw_rows)

    assert result["header_rows"] == 2
    assert result["confidence"] == "high"


def test_normalize_with_auto_header_simple():
    raw_rows = [
        ["REGISTER", "ADDRESS", "RESET VALUE", "DESCRIPTION"],
        ["CTRL", "0x00", "0x01", "Control register"],
        ["STATUS", "0x01", "0x00", "Status register"]
    ]

    result = normalize_table(
        raw_rows,
        header_rows="auto",
        carry_forward_columns=()
    )

    assert len(result["records"]) == 2
    assert result["header_detection"]["header_rows"] == 1


def test_normalize_with_auto_header_multilevel():
    raw_rows = [
        ["SYMBOL", "DEVICE A", None, "DEVICE B", None],
        ["", "Min", "Max", "Min", "Max"],
        ["VCC", "4.5", "5.5", "3.0", "5.0"]
    ]

    result = normalize_table(
        raw_rows,
        header_rows="auto",
        carry_forward_columns=()
    )

    assert result["header_detection"]["header_rows"] == 2
    assert result["headers"][1] == "DEVICE A Min"
    assert result["headers"][4] == "DEVICE B Max"
