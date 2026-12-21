# Schritt 3: Merge
# Merge der extrahierten Daten.

import json

import pandas as pd
from .extractor import preview_csv_string

def merge_data_step3(extraction_result):
    mode = extraction_result.get("mode")
    
    # FALL A: Bereits kombinierte Liste (Combined Mode)
    if mode == "combined":
        csv_data = extraction_result.get("combined_csv", "")
        df = preview_csv_string(csv_data)
        if not df.empty:
            # Cleanup Spaltennamen
            df.columns = [c.strip() for c in df.columns]
            # Safety check: if "Description" column is missing, use the last column
            if "Description" not in df.columns:
                df["Description"] = df.iloc[:, -1]
        return df

    # FALL B: Getrennte Listen (Separate Mode)
    else:
        status_csv = extraction_result.get("status_csv", "")
        reasons_csv = extraction_result.get("reasons_csv", "")
        
        df_status = preview_csv_string(status_csv)
        df_reasons = preview_csv_string(reasons_csv)
        
        # --- SMART CHECK: Are there real reason codes? ---
        has_real_reasons = False

        if not df_reasons.empty:
            # Check the first row for typical AI "empty" phrases
            first_code = str(df_reasons.iloc[0, 0]).strip().lower()

            # If there is more than one column, also check the description
            first_desc = ""
            if df_reasons.shape[1] > 1:
                first_desc = str(df_reasons.iloc[0, 1]).strip().lower()

            invalid_keywords = ["nicht vorhanden", "keine", "none", "n/a", "not available", "no codes"]

            # Only if NO invalid keyword is found, reasons are considered real
            is_dummy_code = any(k == first_code for k in invalid_keywords)  # Exact match or very close
            is_dummy_desc = any(k in first_desc for k in invalid_keywords)  # Substring match
            
            if not is_dummy_code and not is_dummy_desc:
                has_real_reasons = True

        # --- MERGE LOGIC ---
        if has_real_reasons and not df_status.empty:
            # Cross join (every status with every reason)
            df_status['key'] = 1
            df_reasons['key'] = 1
            df_combined = pd.merge(df_status, df_reasons, on='key').drop("key", axis=1)

            # Normalize columns (we expect 4 relevant columns after merge)
            # Structure now: [StatusCol1, StatusCol2, ReasonCol1, ReasonCol2]
            cols = df_combined.columns.tolist()

            # Assumption: col 0=Status, col 1=StatusDesc, col 2=Reason, col 3=ReasonDesc
            # Rename generically to avoid errors
            if len(cols) >= 4:
                df_combined.columns = ["Statuscode", "StatusDesc", "Reasoncode", "ReasonDesc"] + cols[4:]
                
                # Combine description: "StatusText - ReasonText"
                df_combined["Description"] = df_combined["StatusDesc"].astype(str) + " - " + df_combined["ReasonDesc"].astype(str)

                return df_combined[["Statuscode", "Reasoncode", "Description"]]
            
            # Fallback if column structure is unexpected
            return df_combined

        # --- FALLBACK: STATUS ONLY (when no real reasons are present) ---
        elif not df_status.empty:
            # We expect: col 0 = Code, col 1 = Description
            # If only 1 column exists, duplicate it
            if df_status.shape[1] == 1:
                df_status.columns = ["Statuscode"]
                df_status["Description"] = df_status["Statuscode"]
            else:
                # Take the first two columns
                df_status = df_status.iloc[:, :2]
                df_status.columns = ["Statuscode", "Description"]

            # Explicitly leave Reasoncode empty (NOT "not available")
            df_status["Reasoncode"] = ""

            return df_status[["Statuscode", "Reasoncode", "Description"]]
            
    return pd.DataFrame()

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
    return transformed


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
- concat: {{"op":"concat","target":"column","sources":["column"],"separator":"","defaults":{{"column":"fallback"}}}}
- copy: {{"op":"copy","source":"column","target":"column"}}
- rename: {{"op":"rename","from":"column","to":"column"}}
- strip, lower, upper: {{"op":"strip","column":"column"}}
- replace: {{"op":"replace","column":"column","old":"text","new":"text"}}
- filter: {{"op":"filter","column":"column","operator":"equals|not_equals|contains|not_contains|is_empty|not_empty","value":"text"}}

Use only listed existing columns as sources. For "append reason code to status code; use 00 when empty",
return a concat that targets Statuscode, uses ["Statuscode", "Reasoncode"], and defaults Reasoncode to "00".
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
