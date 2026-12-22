# Schritt 3: Merge
# Merge der extrahierten Daten.

import pandas as pd
import re
import json
from .extractor import preview_csv_string


def _header_key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


_STATUS_HEADERS = {"statuscode", "status", "eventcode", "event", "scancode"}
_REASON_HEADERS = {"reasoncode", "reason", "substatus", "additional", "qualifier"}
_DESCRIPTION_HEADERS = {"description", "beschreibung", "eventdescription", "desc", "label", "text", "name", "meaning"}


def _find_column(df, accepted, role, allow_generic_code=False):
    matches = [column for column in df.columns if _header_key(column) in accepted]
    if allow_generic_code:
        matches += [column for column in df.columns if _header_key(column) == "code"]
    if len(matches) > 1:
        raise ValueError(f"ambiguous {role} columns: {matches}")
    return matches[0] if matches else None


def _validate_code_column(df, column, role):
    if column is None:
        raise ValueError(f"missing {role} code column")
    if df[column].astype(str).str.strip().eq("").any():
        raise ValueError(f"{role} code contains a blank value")


def _description_column(df, excluded):
    column = _find_column(df, _DESCRIPTION_HEADERS, "description")
    if column:
        return column
    remaining = [column for column in df.columns if column not in excluded]
    if len(remaining) == 1:
        return remaining[0]
    if len(remaining) > 1:
        raise ValueError(f"ambiguous description columns: {remaining}")
    return None


def normalize_code_list(df, role):
    """Normalize individual lists to a shared editor schema so rows can move intact."""
    if df.empty:
        return pd.DataFrame(columns=["Code", "Description"])
    code = _find_column(df, _STATUS_HEADERS | _REASON_HEADERS, role, allow_generic_code=True)
    if code is None and len(df.columns) == 1:
        code = df.columns[0]
    _validate_code_column(df, code, role)
    description = _description_column(df, {code})
    return pd.DataFrame({
        "Code": df[code].astype(str),
        "Description": df[description].astype(str) if description else "",
    })


def normalize_combined_codes(df, *, require_reason=True):
    status = _find_column(df, _STATUS_HEADERS, "status")
    reason = _find_column(df, _REASON_HEADERS, "reason")
    if status is None or (require_reason and reason is None):
        raise ValueError("combined input is ambiguous: verify the Statuscode and Reasoncode headers")
    _validate_code_column(df, status, "status")
    description = _description_column(df, {status, reason})
    column_map = {status: "Statuscode"}
    if reason is not None:
        column_map[reason] = "Reasoncode"
    if description is not None:
        column_map[description] = "Description"
    normalized = df.rename(columns=column_map).copy()
    for field in ("Reasoncode", "Description"):
        if field not in normalized:
            normalized[field] = ""
    standard = ["Statuscode", "Reasoncode", "Description"]
    return normalized[standard + [column for column in normalized if column not in standard]]


def merge_data_step3(extraction_result):
    mode = extraction_result.get("mode")
    if mode == "combined":
        df = preview_csv_string(extraction_result.get("combined_csv", ""))
        return normalize_combined_codes(df) if not df.empty else df
    if mode != "separate":
        raise ValueError("The extraction mode must be combined or separate.")

    statuses = normalize_code_list(preview_csv_string(extraction_result.get("status_csv")), "status")
    statuses = statuses.rename(columns={"Code": "Statuscode"})
    strategy = extraction_result.get("separate_strategy", "status_only")
    if strategy == "status_only":
        statuses["Reasoncode"] = ""
        return statuses[["Statuscode", "Reasoncode", "Description"]]
    if strategy != "cross_join":
        raise ValueError(f"Unknown separate-list merge strategy: {strategy}")

    reasons = normalize_code_list(preview_csv_string(extraction_result.get("reasons_csv")), "reason")
    reasons = reasons.rename(columns={"Code": "Reasoncode"})
    combined = statuses.merge(reasons, how="cross", suffixes=("_status", "_reason"))
    status_text = combined["Description_status"].astype(str)
    reason_text = combined["Description_reason"].astype(str)
    separator = (status_text.ne("") & reason_text.ne("")).map({True: " - ", False: ""})
    combined["Description"] = status_text + separator + reason_text
    return combined[["Statuscode", "Reasoncode", "Description"]]


class TransformationError(ValueError):
    """A model plan could not be safely applied to the current data."""

    def __init__(self, message, usage=None):
        super().__init__(message)
        self.usage = usage or {"input_tokens": 0, "output_tokens": 0, "model": None}


def _usage(response, model_name):
    usage = getattr(response, "usage", None)
    return {
        "input_tokens": getattr(usage, "input_tokens", 0),
        "output_tokens": getattr(usage, "output_tokens", 0),
        "model": model_name,
    }


def _require_column(df, column):
    if not isinstance(column, str) or column not in df.columns:
        raise TransformationError(f"The transformation refers to unknown column '{column}'.")


def _text_values(series, default=None):
    values = series.astype("string").fillna("")
    if default is not None:
        values = values.mask(values.str.strip().eq(""), default)
    return values


def _apply_operation(df, operation):
    if not isinstance(operation, dict):
        raise TransformationError("Each transformation operation must be a JSON object.")
    op = operation.get("op")
    if not isinstance(op, str):
        raise TransformationError("The operation name must be a string.")

    if op == "concat":
        target = operation.get("target")
        sources = operation.get("sources")
        separator = operation.get("separator", "")
        defaults = operation.get("defaults", {})
        if not isinstance(target, str) or not isinstance(sources, list) or not sources:
            raise TransformationError("A concat operation needs a target and a non-empty sources list.")
        if not isinstance(separator, str) or not isinstance(defaults, dict):
            raise TransformationError("Concat separator and defaults must be JSON strings and an object.")
        if any(not isinstance(source, str) for source in sources):
            raise TransformationError("Concat sources must be column names.")
        if any(not isinstance(column, str) or not isinstance(value, str) for column, value in defaults.items()):
            raise TransformationError("Concat defaults must map column names to strings.")
        for source in sources:
            _require_column(df, source)
        unknown_defaults = set(defaults).difference(sources)
        if unknown_defaults:
            raise TransformationError(f"Concat default refers to non-source column '{sorted(unknown_defaults)[0]}'.")
        combined = _text_values(df[sources[0]], defaults.get(sources[0]))
        for source in sources[1:]:
            combined = combined + separator + _text_values(df[source], defaults.get(source))
        df[target] = combined
    elif op == "copy":
        source, target = operation.get("source"), operation.get("target")
        _require_column(df, source)
        if not isinstance(target, str):
            raise TransformationError("A copy operation needs a string target column.")
        df[target] = df[source].copy()
    elif op == "rename":
        source, target = operation.get("from"), operation.get("to")
        _require_column(df, source)
        if not isinstance(target, str):
            raise TransformationError("A rename operation needs a string destination column.")
        if target != source and target in df.columns:
            raise TransformationError(f"Cannot rename '{source}' to existing column '{target}'.")
        df.rename(columns={source: target}, inplace=True)
    elif op in {"strip", "lower", "upper"}:
        column = operation.get("column")
        _require_column(df, column)
        values = _text_values(df[column])
        df[column] = getattr(values.str, op)()
    elif op == "replace":
        column, old, new = operation.get("column"), operation.get("old"), operation.get("new")
        _require_column(df, column)
        if not isinstance(old, str) or not isinstance(new, str):
            raise TransformationError("A replace operation needs string old and new values.")
        df[column] = _text_values(df[column]).str.replace(old, new, regex=False)
    elif op == "filter":
        column, operator = operation.get("column"), operation.get("operator")
        _require_column(df, column)
        values = _text_values(df[column])
        if not isinstance(operator, str):
            raise TransformationError("The filter operator must be a string.")
        if operator == "is_empty":
            keep = values.str.strip().eq("")
        elif operator == "not_empty":
            keep = values.str.strip().ne("")
        else:
            value = operation.get("value")
            if not isinstance(value, str):
                raise TransformationError("This filter operation needs a string value.")
            checks = {
                "equals": values.eq(value),
                "not_equals": values.ne(value),
                "contains": values.str.contains(value, regex=False),
                "not_contains": ~values.str.contains(value, regex=False),
            }
            if operator not in checks:
                raise TransformationError(f"Unsupported filter operator '{operator}'.")
            keep = checks[operator]
        return df.loc[keep].reset_index(drop=True)
    else:
        raise TransformationError(f"Unsupported transformation operation '{op}'.")
    return df


def _apply_transformation_plan(df, response_text):
    try:
        plan = json.loads(response_text)
    except (TypeError, json.JSONDecodeError) as error:
        raise TransformationError("The AI response is not valid JSON; no changes were applied.") from error
    operations = plan.get("operations") if isinstance(plan, dict) else None
    if not isinstance(operations, list) or not operations:
        raise TransformationError("The AI response must contain a non-empty 'operations' list.")
    transformed = df.copy(deep=True)
    for operation in operations:
        transformed = _apply_operation(transformed, operation)
    _check_still_mappable(df, transformed)
    return transformed


_STANDARD_COLUMNS = ("Statuscode", "Reasoncode", "Description")


def _blank_count(df):
    return int(_text_values(df["Statuscode"]).str.strip().eq("").sum())


def _check_still_mappable(before, after):
    """Keep the merge invariants: standard columns stay, no new blank status codes, rows remain."""
    for column in _STANDARD_COLUMNS:
        if column in before.columns and column not in after.columns:
            raise TransformationError(f"The transformation removes the required column '{column}'; no changes were applied.")
    if len(before) and not len(after):
        raise TransformationError("The transformation would remove every row; no changes were applied.")
    if "Statuscode" in before.columns and _blank_count(after) > _blank_count(before):
        raise TransformationError("The transformation would leave a blank status code; no changes were applied.")


def apply_ai_transformation(client, df: pd.DataFrame, instruction: str, model_name: str = "gpt-5.4-mini-2026-03-17") -> tuple[pd.DataFrame, dict]:
    """Ask the model for a validated JSON transformation plan, never executable code."""
    col_info = df.dtypes.to_string()
    sample_data = df.head(3).to_string()
    system_prompt = (
        "Translate the user's request into one JSON object only. Never return Python, "
        "Markdown, prose, or operations outside the allowed schema."
    )
    user_prompt = f"""
Given a Pandas DataFrame with these columns and types:
{col_info}

Sample data:
{sample_data}

User request: {instruction}

Return exactly {{"operations": [...]}}. Allowed operations are:
- concat joins existing columns in `sources` into `target`. `separator` is optional and defaults to an empty string.
  Omit `defaults` unless the request supplies replacement values for blank cells. Each key in `defaults`
  must be the exact name of a column in `sources`.
- copy takes `source` and `target`. Rename takes `from` and `to`.
- strip, lower, and upper take `column`. Strip removes whitespace only at the start and end.
- replace takes `column`, `old`, and `new`. It replaces literal text, including spaces inside a value.
- filter takes `column`, `operator`, and `value` when applicable. Operators: equals, not_equals,
  contains, not_contains, is_empty, and not_empty.

Use the actual column names and select only operations required by the request.

Example request: Remove spaces from the Statuscode column.
{{"operations":[{{"op":"replace","column":"Statuscode","old":" ","new":""}}]}}

Example request: Append Reasoncode to Statuscode and use 00 when Reasoncode is blank.
{{"operations":[{{"op":"concat","target":"Statuscode","sources":["Statuscode","Reasoncode"],"defaults":{{"Reasoncode":"00"}}}}]}}
"""
    response = client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        text={"format": {"type": "json_object"}},
    )
    raw_usage = _usage(response, model_name)
    try:
        transformed = _apply_transformation_plan(df, (response.output_text or "").strip())
    except TransformationError as error:
        error.usage = raw_usage
        raise
    return transformed, raw_usage
