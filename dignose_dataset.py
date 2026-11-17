import re
import numpy as np
import pandas as pd

# Sentinel strings commonly used as placeholders for missing data
COMMON_SENTINELS = {
    "null", "none", "nan", "n/a", "na", "?", "-", "--", 
    "unknown", "missing", "undefined", ""
}

# Regex patterns for fast type and format heuristics
DATE_PATTERN = re.compile(r"^\d{4}[-/]\d{2}[-/]\d{2}")
CURRENCY_PATTERN = re.compile(r"[$€£]|R\$|,\d{2}")
SNAKE_CASE_PATTERN = re.compile(r"^[a-z0-9_]+$")


def diagnose_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Comprehensive data cleaning diagnostic function implementing Steps 01-12, 14-15
    from the Data Cleaning Framework (excluding domain-specific active filtering & units).
    
    Checks performed:
    - Step 01: Table structure (rows, cols, memory)
    - Step 02: Explicit missing values (NaN/None/NaT)
    - Step 03: Empty & whitespace-only strings
    - Step 04: Hidden sentinel missing values ("N/A", "null", "?", etc.)
    - Step 05: Exact duplicate rows across the whole table
    - Step 06: Primary key candidacy (100% unique column)
    - Step 07: Column name hygiene (spaces, special chars, casing)
    - Step 08: Data type mismatch / datetime candidacy detection
    - Step 09: Numeric / Currency formatting inside string columns
    - Step 10: Untrimmed leading/trailing whitespace in values
    - Step 11: Case inconsistencies in low-cardinality text (e.g., 'SP' vs 'sp')
    - Step 14: Numeric sanity (min, max, zeros, negatives)
    - Step 15: Outlier indicators (p01, median/p50, p99 percentiles)
    """
    total_rows = len(df)
    total_cols = len(df.columns)
    duplicate_rows = df.duplicated().sum()
    total_mem = df.memory_usage(deep=True).sum() / (1024 ** 2)

    print("=" * 85)
    print("DATASET DIAGNOSTIC SUMMARY")
    print(f"Rows: {total_rows:,} | Columns: {total_cols} | Exact Duplicate Rows: {duplicate_rows:,}")
    print(f"Total Memory Usage: {total_mem:.2f} MB")

    # Step 07: Column Name Hygiene Audit
    col_name_issues = []
    for col in df.columns:
        issues = []
        c_str = str(col)
        if c_str.strip() != c_str:
            issues.append("leading/trailing spaces")
        if " " in c_str:
            issues.append("contains inner spaces")
        if not SNAKE_CASE_PATTERN.match(c_str):
            issues.append("non-snake_case or special chars")
        if issues:
            desc = "; ".join(issues)
            col_name_issues.append(f"'{c_str}' ({desc})")

    if col_name_issues:
        print("[!] Column Name Hygiene Issues Detected:")
        for issue in col_name_issues[:5]:
            print(f"    - {issue}")
        if len(col_name_issues) > 5:
            print(f"    ... and {len(col_name_issues) - 5} more columns.")
    else:
        print("[OK] Column Names: All follow clean snake_case conventions.")
    print("=" * 85)

    summary = []

    for col in df.columns:
        s = df[col]
        dtype = s.dtype
        missing_count = s.isna().sum()
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        unique_count = s.nunique(dropna=True)

        blank_count = 0
        hidden_null_count = 0
        has_strip_issues = False
        has_case_collision = False
        type_hint = ""

        # Steps 03, 04, 08, 09, 10, 11: Text & Object Column Diagnostics
        if dtype == "object" or isinstance(dtype, pd.StringDtype):
            clean_str = s.dropna().astype(str)
            if not clean_str.empty:
                # Step 03: Empty & Whitespace-only strings
                blank_count = clean_str.str.strip().eq("").sum()

                # Step 04: Hidden Sentinel Nulls
                lowered = clean_str.str.strip().str.lower()
                hidden_null_count = max(0, lowered.isin(COMMON_SENTINELS).sum() - blank_count)

                # Step 10: Untrimmed leading/trailing spaces
                has_strip_issues = (clean_str.str.strip() != clean_str).any()

                # Step 11: Case collisions for low-cardinality text (e.g., 'SP' vs 'sp')
                if 1 < unique_count < 500:
                    uniq_vals = clean_str.drop_duplicates().tolist()
                    has_case_collision = len(uniq_vals) != len(set(v.lower().strip() for v in uniq_vals))

                # Step 08 & 09 & 12: Format and Datetime Heuristics
                sample_head = clean_str.head(30)
                if sample_head.apply(lambda x: bool(DATE_PATTERN.match(x))).mean() > 0.7:
                    type_hint = "Likely Datetime"
                elif sample_head.apply(lambda x: bool(CURRENCY_PATTERN.search(x))).any():
                    type_hint = "Formatted Currency/Numeric"

        # Steps 14 & 15: Numeric & Datetime Range & Outlier Diagnostics
        min_val, max_val = None, None
        p01, p50, p99 = None, None, None
        zero_count, neg_count = 0, 0
        outlier_count = 0
        outlier_pct = 0.0

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean_num = s.dropna()
            if not clean_num.empty:
                min_val = round(float(clean_num.min()), 2)
                max_val = round(float(clean_num.max()), 2)
                zero_count = int((clean_num == 0).sum())
                neg_count = int((clean_num < 0).sum())

                # Quantiles
                p01 = round(float(clean_num.quantile(0.01)), 2)
                p25 = float(clean_num.quantile(0.25))
                p50 = round(float(clean_num.median()), 2)
                p75 = float(clean_num.quantile(0.75))
                p99 = round(float(clean_num.quantile(0.99)), 2)

                # Step 15: Tukey's 1.5*IQR Outlier Detection
                iqr = p75 - p25
                if iqr > 0:
                    upper_fence = p75 + 1.5 * iqr
                    lower_fence = p25 - 1.5 * iqr
                    outliers = clean_num[(clean_num < lower_fence) | (clean_num > upper_fence)]
                    outlier_count = len(outliers)
                    outlier_pct = round((outlier_count / len(clean_num)) * 100, 2)
        elif pd.api.types.is_datetime64_any_dtype(s):
            clean_dt = s.dropna()
            if not clean_dt.empty:
                min_val = str(clean_dt.min())
                max_val = str(clean_dt.max())

        # Compile actionable status flags
        flags = []
        if unique_count == total_rows and total_rows > 0:
            flags.append("PK Candidate")
        elif unique_count == 1:
            flags.append("Zero Variance (Constant)")

        if has_case_collision:
            flags.append("Case Inconsistent")
        if has_strip_issues:
            flags.append("Untrimmed Spaces")
        if type_hint:
            flags.append(type_hint)
        if neg_count > 0:
            flags.append("Has Negatives")
        if zero_count > 0 and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            flags.append(f"Has Zeros ({zero_count})")
        if outlier_pct > 1.0:
            flags.append(f"Outliers ({outlier_pct}%)")

        sample_vals = s.dropna().drop_duplicates().head(2).tolist()

        summary.append({
            "Column": col,
            "Dtype": str(dtype),
            "Missing": missing_count,
            "Missing %": missing_pct,
            "Blanks": blank_count,
            "Hidden Nulls": hidden_null_count,
            "Unique": unique_count,
            "Min": min_val,
            "p50 (Median)": p50,
            "p99": p99,
            "Max": max_val,
            "Outliers %": f"{outlier_pct}%" if (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)) else "-",
            "Flags": ", ".join(flags) if flags else "OK",
            "Samples": sample_vals
        })

    summary_df = pd.DataFrame(summary)
    return summary_df
