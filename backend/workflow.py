"""Small, in-memory revision helpers for the Streamlit workflow.

The app owns the data itself.  This module only records which upstream result
produced it, so a rerun cannot display output from an earlier document.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Any, MutableMapping, Sequence


_STAGE_VALUES = (
    ("analysis_res", "stat_candidates_df", "reas_candidates_df"),
    ("extraction_res",),
    ("df_status_edit", "df_reasons_edit", "df_merged"),
    ("df_merged_backup", "df_merged_transform_preview", "df_merged_transform_preview_source", "df_final", "show_save_confirm"),
)


def initialize(state: MutableMapping[str, Any]) -> None:
    """Add workflow bookkeeping without replacing valid session values."""
    state.setdefault("workflow_analysis_revision", 0)
    state.setdefault("workflow_extraction_revision", 0)
    state.setdefault("workflow_merged_revision", 0)
    state.setdefault("workflow_step2_edits_revision", None)
    state.setdefault("workflow_final_revision", None)
    state.setdefault("workflow_transform_backup_revision", None)


def file_identity(files: Sequence[Any]) -> tuple[tuple[str, int, str], ...]:
    """Identify selected uploads by content, not their potentially unchanged metadata."""
    identity = []
    for file in files:
        content = file.getvalue() if hasattr(file, "getvalue") else file.read()
        identity.append((file.name, len(content), sha256(content).hexdigest()))
    return tuple(identity)


def invalidate_from(state: MutableMapping[str, Any], step: int) -> None:
    """Remove output that is no longer derived from the current upstream input."""
    initialize(state)
    for stage_keys in _STAGE_VALUES[step:]:
        for key in stage_keys:
            state.pop(key, None)
    if step <= 2:
        state["workflow_step2_edits_revision"] = None
    state["workflow_transform_backup_revision"] = None
    state["workflow_final_revision"] = None


def set_source(state: MutableMapping[str, Any], text: str, source: str, identity: Any) -> bool:
    """Set source text and clear every result if its identity changed."""
    initialize(state)
    changed = state.get("workflow_source_identity") != identity
    if changed:
        invalidate_from(state, 0)
        state["workflow_source_identity"] = identity
        state["current_step"] = 0
    state["raw_text"] = text
    state["raw_text_source"] = source
    return changed


def clear_source(state: MutableMapping[str, Any]) -> None:
    initialize(state)
    invalidate_from(state, 0)
    state["workflow_source_identity"] = None
    state["raw_text"] = ""
    state["raw_text_source"] = ""
    state["current_step"] = 0


def record_analysis(state: MutableMapping[str, Any], result: Any) -> None:
    initialize(state)
    invalidate_from(state, 1)
    state["analysis_res"] = result
    state["workflow_analysis_revision"] += 1
    state["current_step"] = 1


def record_extraction(state: MutableMapping[str, Any], result: Any) -> None:
    initialize(state)
    invalidate_from(state, 2)
    state["extraction_res"] = result
    state["workflow_extraction_revision"] += 1
    state["current_step"] = 2


def step2_edits_are_current(state: MutableMapping[str, Any]) -> bool:
    initialize(state)
    return state["workflow_step2_edits_revision"] == state["workflow_extraction_revision"]


def record_step2_edits(state: MutableMapping[str, Any], status: Any, reasons: Any) -> None:
    initialize(state)
    state["df_status_edit"] = status
    state["df_reasons_edit"] = reasons
    state["workflow_step2_edits_revision"] = state["workflow_extraction_revision"]


def record_merged(state: MutableMapping[str, Any], merged: Any) -> None:
    initialize(state)
    invalidate_from(state, 3)
    state["df_merged"] = merged
    state["workflow_merged_revision"] += 1
    state["current_step"] = 3


def record_transformed(state: MutableMapping[str, Any], transformed: Any) -> None:
    """Accept a transform, keeping an undo snapshot only for this new revision."""
    initialize(state)
    backup = state["df_merged"].copy()
    record_merged(state, transformed.copy())
    state["df_merged_backup"] = backup
    state["workflow_transform_backup_revision"] = state["workflow_merged_revision"]


def undo_transform(state: MutableMapping[str, Any]) -> bool:
    initialize(state)
    if state.get("workflow_transform_backup_revision") != state["workflow_merged_revision"]:
        state.pop("df_merged_backup", None)
        return False
    backup = state.get("df_merged_backup")
    if backup is None:
        return False
    record_merged(state, backup.copy())
    return True


def record_final(state: MutableMapping[str, Any], final: Any) -> None:
    initialize(state)
    state["df_final"] = final
    state["workflow_final_revision"] = state["workflow_merged_revision"]
    state["current_step"] = 4


def final_is_current(state: MutableMapping[str, Any]) -> bool:
    initialize(state)
    return state.get("workflow_final_revision") == state["workflow_merged_revision"]
