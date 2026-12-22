# backend/__init__.py
# First: every importer (app, scripts, tests) gets the corporate-proxy TLS workaround.
from .netcompat import apply_corporate_tls_workaround
apply_corporate_tls_workaround()

from .loader import extract_text_from_file, extract_text_from_files, fetch_text_from_url
from .analyzer import analyze_structure_step1
from .extractor import extract_data_step2, preview_csv_string
from .merger import (
    TransformationError, apply_ai_transformation, merge_data_step3,
    normalize_code_list, normalize_combined_codes,
)
from .mapper import run_mapping_step4
