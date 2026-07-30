"""Page-selection parsing — pure logic, no PDF or model needed."""

from __future__ import annotations

import pytest

from app.services.pdf_service import PdfError, parse_page_selection


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (None, [1, 2, 3, 4, 5]),
        ("", [1, 2, 3, 4, 5]),
        ("   ", [1, 2, 3, 4, 5]),
        ("3", [3]),
        ("1,3", [1, 3]),
        ("2-4", [2, 3, 4]),
        ("1,3-5", [1, 3, 4, 5]),
        (" 1 , 3 - 4 ", [1, 3, 4]),
        ("2-2", [2]),
        ("5,1", [5, 1]),          # caller order is preserved
        ("1,1,2", [1, 2]),        # duplicates collapse
    ],
)
def test_valid_selections(selection, expected):
    assert parse_page_selection(selection, 5) == expected


@pytest.mark.parametrize("selection", ["0", "6", "1-9", "-2", "abc", "1-", "4-2"])
def test_invalid_selections_raise(selection):
    with pytest.raises(PdfError):
        parse_page_selection(selection, 5)


def test_out_of_range_message_names_the_pages():
    with pytest.raises(PdfError, match="has 3"):
        parse_page_selection("2,7", 3)
