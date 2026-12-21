import io

import pandas as pd
import pytest

from backend.extractor import preview_csv_string
from backend.merger import merge_data_step3


def test_preview_csv_preserves_leading_zeroes_and_blank_values():
    df = preview_csv_string("Statuscode;Reasoncode;Description\n001;03;\n002;;Delivered")

    assert df.to_dict("records") == [
        {"Statuscode": "001", "Reasoncode": "03", "Description": ""},
        {"Statuscode": "002", "Reasoncode": "", "Description": "Delivered"},
    ]


def test_preview_csv_rejects_malformed_rows_instead_of_skipping_them():
    with pytest.raises(ValueError, match="malformed CSV"):
        preview_csv_string("Statuscode;Description\n01;Accepted;extra")


def test_preview_excel_preserves_string_codes_and_blank_reason():
    stream = io.BytesIO()
    pd.DataFrame({"Statuscode": ["001"], "Reasoncode": [""], "Description": ["Accepted"]}).to_excel(stream, index=False)
    stream.seek(0)

    df = preview_csv_string(stream, file_type="excel")

    assert df.iloc[0].to_dict() == {"Statuscode": "001", "Reasoncode": "", "Description": "Accepted"}


def test_separate_lists_default_to_status_only_even_with_arbitrary_reason_text():
    result = merge_data_step3({
        "mode": "separate",
        "status_csv": "Code;Description\n001;Accepted",
        "reasons_csv": "Code;Description\nNONE;Customer supplied free text",
    })

    assert result.to_dict("records") == [
        {"Statuscode": "001", "Reasoncode": "", "Description": "Accepted"}
    ]


def test_separate_cross_join_requires_explicit_opt_in_and_preserves_codes():
    result = merge_data_step3({
        "mode": "separate",
        "separate_strategy": "cross_join",
        "status_csv": "Code;Description\n001;Accepted",
        "reasons_csv": "Code;Description\n03;Recipient absent",
    })

    assert result.to_dict("records") == [
        {"Statuscode": "001", "Reasoncode": "03", "Description": "Accepted - Recipient absent"}
    ]


def test_combined_normalizes_known_headers_to_canonical_output():
    result = merge_data_step3({
        "mode": "combined",
        "combined_csv": "Status Code;Reason Code;Label\n001;03;Recipient absent",
    })

    assert result.to_dict("records") == [
        {"Statuscode": "001", "Reasoncode": "03", "Description": "Recipient absent"}
    ]


def test_combined_rejects_ambiguous_generic_code_header():
    with pytest.raises(ValueError, match="ambiguous"):
        merge_data_step3({
            "mode": "combined",
            "combined_csv": "Code;Description\n001;Accepted",
        })


def test_direct_csv_file_decodes_utf8_and_preserves_codes():
    csv_file = io.BytesIO('Statuscode;Reasoncode;Beschreibung\n001;;Zugestellt'.encode('utf-8-sig'))
    df = preview_csv_string(csv_file)
    assert df.to_dict('records') == [{"Statuscode": "001", "Reasoncode": "", "Beschreibung": "Zugestellt"}]


def test_combined_preserves_blank_reason_codes_and_extra_source_columns():
    result = merge_data_step3({
        "mode": "combined",
        "combined_csv": "Statuscode;Reasoncode;Description;Carrier note\n001;;Accepted;text",
    })
    assert result.to_dict("records") == [
        {"Statuscode": "001", "Reasoncode": "", "Description": "Accepted", "Carrier note": "text"}
    ]


def test_parser_preserves_quoted_delimiters_and_rejects_duplicate_headers():
    df = preview_csv_string('Statuscode;Description\n001;"Accepted; at depot"')
    assert df.iloc[0].to_dict() == {"Statuscode": "001", "Description": "Accepted; at depot"}
    with pytest.raises(ValueError, match="duplicate"):
        preview_csv_string("Statuscode;Statuscode\n001;002")


@pytest.mark.parametrize("strategy,expected_reason", [("status_only", ""), ("cross_join", "03")])
def test_streamlit_merge_strategy_preserves_carrier_codes(real_streamlit, strategy, expected_reason):
    app = real_streamlit.from_file("app.py", default_timeout=60)
    app.session_state["current_step"] = 2
    app.session_state["extraction_res"] = {
        "mode": "separate",
        "status_csv": "Statuscode;Description\n001;Accepted",
        "reasons_csv": "Reasoncode;Description\n03;Recipient absent",
    }
    app.run()
    app.sidebar.text_input[0].input("sk-dummy").run()
    app.radio[0].set_value(strategy).run()
    next(button for button in app.button if button.label.startswith("Continue to Step 3")).click().run()
    assert not app.exception
    merged = app.session_state["df_merged"]
    assert merged.iloc[0]["Statuscode"] == "001"
    assert merged.iloc[0]["Reasoncode"] == expected_reason
