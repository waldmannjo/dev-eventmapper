# Step 2: Extraction
# Extract status codes and reason codes from the document.

# Configuration
# LLM_MODEL = "gpt-4o"  # Stronger model recommended for analysis


import json
import io
import csv
import pandas as pd

def extract_data_step2(client, text: str, status_scope: list, reason_scope: list, model_name: str = "gpt-5.4-mini-2026-03-17"):
    """
    Extracts data based on the scope (user selection).
    Prioritizes existing combinations in the text.
    """

    # 1. Format scopes for the prompt
    # If lists are empty, set a placeholder so the prompt is not confused.
    scope_text_status = ", ".join(status_scope) if status_scope else "No specific selection (search generally)"
    scope_text_reason = ", ".join(reason_scope) if reason_scope else "none - leave reasons_csv as an empty string"

    system_prompt = "You are a data extraction assistant. Reply exclusively with valid JSON."

    user_prompt = f"""
    # Task
    Extract status codes and reason codes from the document. Strictly follow the user's selected sources.

    # User Selection (Scope)
    - Use these sources for status codes: {scope_text_status}
    - Use these sources for reason codes: {scope_text_reason}

    # DECISION LOGIC (IMPORTANT):
    Analyze the structure of the selected sources and decide the mode:

    CASE A: COMBINATION FOUND (Mode: "combined")
    - If the selected sources already have status codes and reason codes firmly linked (e.g. a table with columns "Status" and "Reason", or codes like "10-01" where 10 is status and 01 is reason).
    - Or if the user selected the same table for both status and reason and it contains both types of information.
    -> THEN: Extract this exact combination into 'combined_csv'.

    CASE B: SEPARATE LISTS (Mode: "separate")
    - If the selected sources for status and reason are structurally separate (e.g. "Table 8" only status, "Table 12" only reasons).
    - And there is no logical link in the text.
    -> THEN: Extract status codes into 'status_csv' and reason codes into 'reasons_csv'.

    # Output JSON Format
    {{
      "mode": "combined" OR "separate",
      "combined_csv": "Statuscode;Reasoncode;Description",  // Only fill if mode=combined
      "status_csv": "Statuscode;Description",               // Only fill if mode=separate
      "reasons_csv": "Reasoncode;Description"               // Only fill if mode=separate
    }}

    # Formatting Rules
    - Separator: semicolon (;)
    - Include headers in the CSV strings.
    - Use these exact headers when known: Statuscode;Reasoncode;Description for combined data,
      Statuscode;Description for status lists, and Reasoncode;Description for reason lists.
    - Treat every code as text: preserve leading zeroes, letters, and intentionally blank reason
      cells exactly as shown. Never convert a code to a number or replace a blank with "N/A".
    - Each data row must have the same number of semicolon-separated cells as its header.

    Document:
    {text}
    """

    response = client.responses.create(
        model=model_name,
        instructions=system_prompt,
        input=user_prompt,
        text={"format": {"type": "json_object"}}
    )
    raw_usage = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "model": model_name,
    }
    extraction = json.loads(response.output_text)
    if not isinstance(extraction, dict) or extraction.get("mode") not in ("combined", "separate"):
        raise ValueError("The model returned an invalid extraction mode.")
    fields = ("combined_csv",) if extraction["mode"] == "combined" else ("status_csv", "reasons_csv")
    if any(not isinstance(extraction.get(field, ""), str) for field in fields):
        raise ValueError("The model returned a table in an unsupported format.")
    if not extraction.get(fields[0], "").strip():
        raise ValueError("The model returned no data for the selected status sources.")
    return extraction, raw_usage


def preview_csv_string(data, file_type: str = "csv"):
    """Parse tables without coercing identifiers or silently dropping malformed rows."""
    if data is None or data == "":
        return pd.DataFrame()
    try:
        if file_type == "excel":
            return pd.read_excel(data, dtype=str, keep_default_na=False).fillna("")
        if hasattr(data, "read"):
            data = data.read()
        if isinstance(data, bytes):
            data = data.decode("utf-8-sig")
        data = data.removeprefix("\ufeff")
        if not data.strip():
            return pd.DataFrame()
        header = data.lstrip("\r\n").splitlines()[0]
        try:
            delimiter = csv.Sniffer().sniff(header, delimiters=";,|\t").delimiter
        except csv.Error:
            delimiter = max(";,|\t", key=header.count)
        rows = [row for row in csv.reader(io.StringIO(data), delimiter=delimiter, strict=True) if row]
        columns = [name.strip() for name in rows[0]]
        if len(set(columns)) != len(columns):
            raise ValueError("duplicate column names")
        if any(len(row) != len(columns) for row in rows[1:]):
            raise ValueError("rows do not have the same number of columns")
        return pd.DataFrame(rows[1:], columns=columns)
    except (UnicodeDecodeError, csv.Error, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"malformed CSV or spreadsheet input: {exc}") from exc
