import json
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.merger import TransformationError, apply_ai_transformation


class _Client:
    def __init__(self, output_text):
        self.responses = SimpleNamespace(
            create=lambda **_: SimpleNamespace(
                output_text=output_text,
                usage=SimpleNamespace(input_tokens=11, output_tokens=7),
            )
        )


def test_ai_transform_appends_reason_with_default_without_executing_code():
    df = pd.DataFrame({"Statuscode": ["01", "02"], "Reasoncode": ["A", ""]})
    client = _Client(
        '{"operations": [{"op": "concat", "target": "Statuscode", '
        '"sources": ["Statuscode", "Reasoncode"], "separator": "", '
        '"defaults": {"Reasoncode": "00"}}]}'
    )

    transformed, usage = apply_ai_transformation(client, df, "Append reason code")

    assert transformed["Statuscode"].tolist() == ["01A", "0200"]
    assert df["Statuscode"].tolist() == ["01", "02"]
    assert usage == {"input_tokens": 11, "output_tokens": 7, "model": "gpt-5.4-mini-2026-03-17"}


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ({"op": "copy", "source": "Source", "target": "Copy"}, [" a ", "b"]),
        ({"op": "strip", "column": "Source"}, ["a", "b"]),
        ({"op": "replace", "column": "Source", "old": "a", "new": "x"}, [" x ", "b"]),
    ],
)
def test_ai_transform_applies_supported_column_operations(operation, expected):
    df = pd.DataFrame({"Source": [" a ", "b"]})
    client = _Client('{"operations": [' + json.dumps(operation) + ']}')

    transformed, _ = apply_ai_transformation(client, df, "transform")

    column = "Copy" if operation["op"] == "copy" else "Source"
    assert transformed[column].tolist() == expected


def test_ai_transform_rejects_unknown_column_atomically_with_usage():
    df = pd.DataFrame({"Statuscode": ["01"]})
    client = _Client('{"operations": [{"op": "rename", "from": "Missing", "to": "New"}]}')

    with pytest.raises(TransformationError, match="unknown column 'Missing'") as error:
        apply_ai_transformation(client, df, "rename")

    assert df.columns.tolist() == ["Statuscode"]
    assert error.value.usage["input_tokens"] == 11


def test_ai_transform_rejects_unknown_operation_atomically():
    df = pd.DataFrame({"Statuscode": ["01"]})
    client = _Client('{"operations": [{"op": "unsupported"}]}')

    with pytest.raises(TransformationError, match="Unsupported transformation operation"):
        apply_ai_transformation(client, df, "change")

    assert df["Statuscode"].tolist() == ["01"]


def test_ai_transform_rejects_non_object_operation_atomically():
    df = pd.DataFrame({"Statuscode": ["01"]})
    client = _Client('{"operations": ["concat"]}')

    with pytest.raises(TransformationError, match="must be a JSON object"):
        apply_ai_transformation(client, df, "change")

    assert df["Statuscode"].tolist() == ["01"]


def test_concat_reads_the_original_target_when_it_is_a_later_source():
    df = pd.DataFrame({"Statuscode": ["01"], "Reasoncode": ["A"]})
    client = _Client('{"operations": [{"op": "concat", "target": "Statuscode", "sources": ["Reasoncode", "Statuscode"]}]}')
    transformed, _ = apply_ai_transformation(client, df, "Prepend the reason code")
    assert transformed["Statuscode"].tolist() == ["A01"]


def test_filter_does_not_remove_other_rows_with_the_same_index_label():
    df = pd.DataFrame({"Statuscode": ["01", "02"]}, index=[10, 10])
    client = _Client('{"operations": [{"op": "filter", "column": "Statuscode", "operator": "equals", "value": "01"}]}')
    transformed, _ = apply_ai_transformation(client, df, "Keep 01")
    assert transformed["Statuscode"].tolist() == ["01"]


def test_operation_name_must_be_text():
    df = pd.DataFrame({"Statuscode": ["01"]})
    with pytest.raises(TransformationError):
        apply_ai_transformation(_Client('{"operations": [{"op": []}]}'), df, "Transform")


def test_space_removal_prompt_examples_use_literal_replace_and_real_columns():
    df = pd.DataFrame({"Statuscode": ["27 09", "007 01"], "Reasoncode": ["", "03"]})
    remove_spaces = '{"operations":[{"op":"replace","column":"Statuscode","old":" ","new":""}]}'
    placeholder_concat = '{"operations":[{"op":"concat","target":"Statuscode","sources":["Statuscode"],"defaults":{"column":"fallback"}}]}'

    def fake_create(**kwargs):
        prompt = kwargs["input"][1]["content"]
        # Reproduce the reported placeholder response until the prompt gives
        # the correct operation example and omits the placeholder default.
        text = remove_spaces if remove_spaces in prompt and '"column":"fallback"' not in prompt else placeholder_concat
        return SimpleNamespace(output_text=text, usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    client = SimpleNamespace(responses=SimpleNamespace(create=fake_create))
    transformed, _ = apply_ai_transformation(client, df, "Remove spaces from the Statuscode column.")
    assert transformed["Statuscode"].tolist() == ["2709", "00701"]
    assert transformed["Reasoncode"].tolist() == ["", "03"]
    assert df["Statuscode"].tolist() == ["27 09", "007 01"]


def test_step3_previews_and_applies_literal_space_removal_without_ai(real_streamlit, monkeypatch):
    import backend
    from backend import workflow

    def reject_ai(*args, **kwargs):
        pytest.fail("The direct cleanup must not call the AI assistant.")

    monkeypatch.setattr(backend, "apply_ai_transformation", reject_ai)
    merged = pd.DataFrame({
        "Statuscode": ["27 01", "007 09", "", " 03  02 "],
        "Reasoncode": ["", "03", "", " 04 "],
        "Description": ["one", "two", "three", "four"],
    })
    state = {}
    workflow.record_merged(state, merged)
    workflow.record_final(state, merged.assign(final_code="ARR"))
    app = real_streamlit.from_file("app.py", default_timeout=60)
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    app.sidebar.text_input[0].input("sk-dummy").run()

    def click(label):
        next(button for button in app.button if label in button.label).click().run()
        assert not app.exception

    click("Preview removing spaces from status codes")
    preview = app.session_state["df_merged_transform_preview"]
    assert preview["Statuscode"].tolist() == ["2701", "00709", "", "0302"]
    pd.testing.assert_frame_equal(preview.drop(columns="Statuscode"), merged.drop(columns="Statuscode"))
    pd.testing.assert_frame_equal(app.session_state["df_merged"], merged)
    assert app.session_state["current_step"] == 4
    assert not app.session_state["costs"]

    click("Apply preview")
    assert app.session_state["current_step"] == 3
    assert app.session_state["df_merged"]["Statuscode"].tolist() == ["2701", "00709", "", "0302"]

    click("Undo Last Change")
    pd.testing.assert_frame_equal(app.session_state["df_merged"], merged)


# --- the transformed table must stay mappable --------------------------------

def _merged():
    return pd.DataFrame({"Statuscode": ["27", "28"], "Reasoncode": ["", "A"], "Description": ["x", "y"]})


@pytest.mark.parametrize("operation", [
    {"op": "rename", "from": "Statuscode", "to": "Code"},
    {"op": "rename", "from": "Description", "to": "Text"},
])
def test_ai_transform_cannot_remove_a_standard_column(operation):
    client = _Client(json.dumps({"operations": [operation]}))

    with pytest.raises(TransformationError, match="removes the required column"):
        apply_ai_transformation(client, _merged(), "rename")


def test_ai_transform_cannot_blank_a_status_code():
    client = _Client('{"operations": [{"op": "replace", "column": "Statuscode", "old": "27", "new": ""}]}')

    with pytest.raises(TransformationError, match="blank status code"):
        apply_ai_transformation(client, _merged(), "drop 27")


def test_ai_transform_cannot_remove_every_row():
    client = _Client('{"operations": [{"op": "filter", "column": "Statuscode", "operator": "equals", "value": "99"}]}')

    with pytest.raises(TransformationError, match="every row"):
        apply_ai_transformation(client, _merged(), "keep 99")


def test_ai_transform_rejection_keeps_usage():
    client = _Client('{"operations": [{"op": "replace", "column": "Statuscode", "old": "27", "new": ""}]}')

    with pytest.raises(TransformationError) as error:
        apply_ai_transformation(client, _merged(), "drop 27")
    assert error.value.usage["input_tokens"] == 11
