"""Tests for source-grounded numeric extraction."""

from frontend.grounded_charts import extract_grounded_values


def _passage(filename: str, document_id: str, chunk: str) -> dict[str, object]:
    return {
        "filename": filename,
        "document_id": document_id,
        "chunk_index": 1,
        "chunk": chunk,
    }


def test_extracts_p101_pressures_and_excludes_other_assets() -> None:
    passages = [
        _passage(
            "01_Utility_Operations_Reference.txt",
            "reference-id",
            """\
UTILITY WATER PUMP P-101 - QUICK REFERENCE
Normal operating pressure: 18 bar
Normal operating temperature: 35 °C
Approved operating pressure for this fictional test scenario: 20 bar
Maximum operating pressure: 25 bar
AIR COMPRESSOR AC-202 - QUICK REFERENCE
Normal operating pressure: 7.5 bar""",
        ),
        _passage(
            "02_P101_Maintenance_Report.docx",
            "report-id",
            """\
Reference values
P-101 normal operating pressure: 18 bar
P-101 approved operating pressure: 20 bar""",
        ),
    ]

    points, error = extract_grounded_values(
        passages,
        "Compare P-101 normal operating pressure and approved operating pressure",
    )

    assert error is None
    by_label = {point["label"]: point for point in points}
    assert by_label["P-101 · Normal operating pressure"]["value"] == 18
    assert by_label["P-101 · Approved operating pressure"]["value"] == 20
    assert {
        source["filename"]
        for point in points
        for source in point["sources"]
    } == {
        "01_Utility_Operations_Reference.txt",
        "02_P101_Maintenance_Report.docx",
    }
    assert len(points) == 2


def test_conflicting_retrieved_values_do_not_produce_chart_points() -> None:
    points, error = extract_grounded_values(
        [
            _passage(
                "reference.txt",
                "source-a",
                "P-101 Normal operating pressure: 18 bar",
            ),
            _passage(
                "report.txt",
                "source-b",
                "P-101 Normal operating pressure: 19 bar",
            ),
            _passage(
                "reference.txt",
                "source-c",
                "P-101 Approved operating pressure: 20 bar",
            ),
        ],
        "Compare P-101 normal and approved operating pressure",
    )

    assert points == []
    assert error is not None
    assert "disagree" in error


def test_insufficient_or_incomparable_values_do_not_produce_chart_points() -> None:
    one_value, missing = extract_grounded_values(
        [
            _passage(
                "reference.txt",
                "source-a",
                "P-101 Normal operating pressure: 18 bar",
            )
        ],
        "Compare P-101 normal operating pressure",
    )
    different_units, units_error = extract_grounded_values(
        [
            _passage(
                "reference.txt",
                "source-a",
                "P-101 Normal operating pressure: 18 bar\n"
                "P-101 Approved operating pressure: 2000 kPa",
            )
        ],
        "Compare P-101 normal and approved operating pressure",
    )

    assert one_value == []
    assert missing is not None and "At least two" in missing
    assert different_units == []
    assert units_error is not None and "different units" in units_error
