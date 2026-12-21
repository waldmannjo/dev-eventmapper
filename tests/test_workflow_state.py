"""Workflow revisions keep results tied to the input that produced them."""

import pandas as pd

from backend import workflow


class Uploaded:
    def __init__(self, name, content):
        self.name = name
        self.size = len(content)
        self._content = content

    def getvalue(self):
        return self._content


def test_file_identity_changes_when_contents_change_at_same_name_and_size():
    first = workflow.file_identity([Uploaded("codes.csv", b"AB")])
    replacement = workflow.file_identity([Uploaded("codes.csv", b"CD")])

    assert first != replacement


def test_new_source_invalidates_every_result_from_the_previous_run():
    state = {
        "raw_text": "old", "raw_text_source": "file", "current_step": 4,
        "analysis_res": {"old": True}, "extraction_res": {"old": True},
        "df_status_edit": pd.DataFrame({"code": ["old"]}),
        "df_reasons_edit": pd.DataFrame({"code": ["old"]}),
        "df_merged": pd.DataFrame({"code": ["old"]}),
        "df_merged_backup": pd.DataFrame({"code": ["old"]}),
        "df_final": pd.DataFrame({"code": ["old"]}),
        "df_merged_transform_preview": pd.DataFrame({"code": ["preview"]}),
    }

    changed = workflow.set_source(state, "new", "url", "new-source")

    assert changed is True
    assert state["raw_text"] == "new"
    assert state["raw_text_source"] == "url"
    assert state["current_step"] == 0
    for key in ("analysis_res", "extraction_res", "df_status_edit", "df_reasons_edit",
                "df_merged", "df_merged_backup", "df_final", "df_merged_transform_preview"):
        assert key not in state


def test_step2_tables_reinitialize_only_for_a_new_extraction_revision():
    state = {}
    workflow.initialize(state)
    workflow.record_extraction(state, {"mode": "separate"})
    workflow.record_step2_edits(state, pd.DataFrame({"code": ["edited"]}), pd.DataFrame())

    assert workflow.step2_edits_are_current(state)
    assert state["df_status_edit"].iloc[0]["code"] == "edited"

    workflow.record_extraction(state, {"mode": "separate"})

    assert not workflow.step2_edits_are_current(state)


def test_new_merged_revision_invalidates_final_and_old_undo_snapshot():
    state = {}
    workflow.initialize(state)
    workflow.record_merged(state, pd.DataFrame({"code": ["base"]}))
    workflow.record_transformed(state, pd.DataFrame({"code": ["changed"]}))
    workflow.record_final(state, pd.DataFrame({"code": ["final"]}))

    workflow.record_merged(state, pd.DataFrame({"code": ["replacement"]}))

    assert "df_merged_backup" not in state
    assert "df_final" not in state
    assert not workflow.final_is_current(state)


def test_undo_rejects_snapshot_from_an_older_merged_revision():
    state = {}
    workflow.initialize(state)
    workflow.record_merged(state, pd.DataFrame({"code": ["one"]}))
    workflow.record_transformed(state, pd.DataFrame({"code": ["changed"]}))
    state["workflow_transform_backup_revision"] -= 1

    assert workflow.undo_transform(state) is False


def test_transform_keeps_its_own_undo_snapshot_and_invalidates_final():
    state = {}
    workflow.initialize(state)
    workflow.record_merged(state, pd.DataFrame({"code": ["base"]}))
    workflow.record_final(state, pd.DataFrame({"code": ["final"]}))

    workflow.record_transformed(state, pd.DataFrame({"code": ["changed"]}))

    assert "df_final" not in state
    assert state["current_step"] == 3
    revision_after_transform = state["workflow_merged_revision"]
    workflow.record_final(state, pd.DataFrame({"code": ["remapped"]}))
    assert workflow.undo_transform(state) is True
    assert "df_final" not in state
    assert state["df_merged"].iloc[0]["code"] == "base"
    assert state["current_step"] == 3
    assert state["workflow_merged_revision"] == revision_after_transform + 1
