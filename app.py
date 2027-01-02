import io
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="RSP Learning & Training Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean corporate styling + interactive hero & feature cards
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-box {
        background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 58%, #0d9488 100%);
        color: #ffffff;
        padding: 1.8rem 2.1rem;
        border-radius: 16px;
        margin-bottom: 1.15rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.16);
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #e2e8f0;
        margin: 0 0 0.9rem 0;
        max-width: 820px;
    }
    .hero-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #ffffff;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 4px;
    }
    .step-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        height: 100%;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .step-num {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        font-weight: 700;
        font-size: 0.75rem;
        padding: 2px 9px;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .step-title { font-size: 1.02rem; font-weight: 700; color: #0f172a; margin-bottom: 0.3rem; }
    .step-desc { font-size: 0.88rem; color: #475569; margin: 0; line-height: 1.45; }
    .badge-rsp {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: #e6f4ea;
        color: #137333;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .badge-demo {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: #fef3c7;
        color: #92400e;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 13px 15px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        height: 100%;
    }
    .kpi-label { font-size: 0.8rem; color: #475569; font-weight: 600; margin-bottom: 4px; }
    .kpi-value { font-size: 1.5rem; color: #0f172a; font-weight: 800; line-height: 1.2; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Only load columns needed for Executive Learning Hours, Benchmarks & Calling List
NEEDED_KEYWORDS = (
    "tag",
    "employee id",
    "full_name",
    "full name",
    "employee name",
    "designation",
    "group",
    "department",
    "email",
    "phone",
    "content_name",
    "course name",
    "course",
    "content_duration",
    "duration",
    "content_type",
    "status",
    "progress",
    "enrolled_on",
    "enrolled on",
    "enrollment date",
    "completed_on",
    "completed on",
    "completion date",
)


def is_needed_col(col_name: str) -> bool:
    norm = str(col_name).strip().lower()
    if norm == "unenrolled_on":
        return False
    return any(k in norm for k in NEEDED_KEYWORDS)


def find_col(cols, candidates):
    """Find the first matching column name (case-insensitive, space/underscore agnostic)."""
    normalized = {str(c).strip().lower().replace("_", " "): c for c in cols}
    for cand in candidates:
        key = cand.strip().lower().replace("_", " ")
        if key in normalized:
            return normalized[key]
    for cand in candidates:
        key = cand.strip().lower().replace("_", " ")
        for norm_name, original in normalized.items():
            if key in norm_name:
                return original
    return None


def fast_parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates up to 50x faster by parsing ONLY unique date strings and mapping back."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    uniques = series.dropna().unique()
    if len(uniques) == 0:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    try:
        parsed_uniques = pd.to_datetime(uniques, format="mixed", dayfirst=True, errors="coerce")
    except TypeError:
        parsed_uniques = pd.to_datetime(uniques, dayfirst=True, errors="coerce")
    return series.map(dict(zip(uniques, parsed_uniques)))


def _parse_single_duration_to_hours(val) -> float:
    """Convert Content_Duration ('HH:MM:SS', 'HH:MM', '>24:00:00', or numeric hours) safely to float hours."""
    if pd.isna(val):
        return 0.0
    if isinstance(val, pd.Timedelta):
        return max(val.total_seconds() / 3600.0, 0.0)
    if isinstance(val, (int, float)):
        return max(float(val), 0.0)
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "-", "na", "n/a"}:
        return 0.0
    # Handle Excel time serial / datetime strings (e.g., '1900-01-01 02:30:00')
    if " " in s and ":" in s:
        s = s.split(" ")[-1]
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 3:
                h, m, sec = float(parts[0]), float(parts[1]), float(parts[2])
                return max(h + m / 60.0 + sec / 3600.0, 0.0)
            if len(parts) == 2:
                h, m = float(parts[0]), float(parts[1])
                return max(h + m / 60.0, 0.0)
        except ValueError:
            return 0.0
    try:
        return max(float(s), 0.0)
    except ValueError:
        return 0.0


def fast_parse_duration_hours(series: pd.Series) -> pd.Series:
    """Parse Content_Duration to hours fast by converting only unique values and mapping back."""
    uniques = series.dropna().unique()
    if len(uniques) == 0:
        return pd.Series(0.0, index=series.index, dtype="float32")
    mapping = {u: _parse_single_duration_to_hours(u) for u in uniques}
    return series.map(mapping).fillna(0.0).astype("float32")


def vectorized_normalize_status(series: pd.Series) -> pd.Series:
    """Fast vectorized status normalization (blanks stay Unknown, never invented)."""
    s = series.astype(str).str.strip().str.lower()
    out = pd.Series("Other", index=series.index, dtype="object")
    out[series.isna() | s.isin({"nan", "none", ""})] = "Unknown"
    out[s.isin({"completed", "complete", "done", "finished", "pass"})] = "Completed"
    out[s.str.contains("progress", na=False) | s.isin({"ongoing", "started", "active"})] = "In Progress"
    out[s.str.contains("not", na=False) | s.isin({"pending", "enrolled"})] = "Not Started"
    return out


def clean_phone_series(series: pd.Series) -> pd.Series:
    """Clean phone numbers safely as text without trailing .0 decimals."""
    s = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return s.mask(series.isna() | s.isin(["nan", "NaN", "None", ""]), pd.NA)


def fast_read_csv_filtered(file_bytes: bytes):
    """High-speed CSV reader with safe multi-encoding retry (UTF-8, CP1252, Latin-1) & chunked RSP filter."""
    size_mb = len(file_bytes) / (1024 * 1024)
    encodings = [
        ("utf-8-sig", "strict"),
        ("utf-8", "strict"),
        ("cp1252", "strict"),
        ("latin1", "strict"),
        ("utf-8", "replace"),
    ]
    last_err = None

    for enc, err_mode in encodings:
        try:
            buf = io.BytesIO(file_bytes)
            header_df = pd.read_csv(buf, nrows=0, encoding=enc, encoding_errors=err_mode)
            all_cols = header_df.columns.tolist()
            keep_cols = [c for c in all_cols if is_needed_col(c)] or all_cols
            tag_col = find_col(keep_cols, ["Tag"])

            buf.seek(0)
            if size_mb > 20 and tag_col:
                chunks = []
                original_rows = 0
                rsp_found = False
                for chunk in pd.read_csv(
                    buf,
                    usecols=keep_cols,
                    encoding=enc,
                    encoding_errors=err_mode,
                    chunksize=100_000,
                    low_memory=False,
                ):
                    original_rows += len(chunk)
                    mask = chunk[tag_col].astype(str).str.strip().str.upper() == "RSP"
                    if mask.any():
                        rsp_found = True
                        chunks.append(chunk.loc[mask])
                if rsp_found and chunks:
                    return pd.concat(chunks, ignore_index=True), original_rows, True
                buf.seek(0)
                df = pd.read_csv(buf, usecols=keep_cols, encoding=enc, encoding_errors=err_mode, low_memory=False)
                return df, len(df), False

            if enc in ("utf-8-sig", "utf-8") and err_mode == "strict":
                try:
                    df = pd.read_csv(buf, usecols=keep_cols, encoding=enc, engine="pyarrow")
                    return df, len(df), False
                except Exception:
                    buf.seek(0)
            df = pd.read_csv(buf, usecols=keep_cols, encoding=enc, encoding_errors=err_mode, low_memory=False)
            return df, len(df), False
        except UnicodeDecodeError as e:
            last_err = e
            continue

    raise last_err if last_err else ValueError("Unable to decode CSV file encoding.")


def fast_read_excel(file_bytes: bytes):
    """Use Rust-powered python-calamine (10-20x faster than openpyxl) with safe fallback."""
    buf = io.BytesIO(file_bytes)
    try:
        return pd.read_excel(buf, usecols=is_needed_col, engine="calamine")
    except Exception:
        buf.seek(0)
        return pd.read_excel(buf, usecols=is_needed_col, engine="openpyxl")


def build_clean_pipeline(df: pd.DataFrame, original_rows_override=None, prefiltered_rsp=False):
    """Clean uploaded data and compute exact monthly learning hours matching HRDC/iGOT rules."""
    original_rows = original_rows_override if original_rows_override is not None else len(df)
    df.columns = [str(c).strip() for c in df.columns]
    cols = df.columns.tolist()

    col_tag = find_col(cols, ["Tag"])
    col_emp_id = find_col(cols, ["Employee Id", "Employee ID", "Organization Employee Id"])
    col_name = find_col(cols, ["Full_Name", "Full Name", "Employee Name"])
    col_desig = find_col(cols, ["Designation"])
    col_group = find_col(cols, ["Group"])
    col_dept = find_col(cols, ["Department"])
    col_email = find_col(cols, ["Email"])
    col_phone = find_col(cols, ["Phone_Number", "Phone_no", "Phone"])
    col_course = find_col(cols, ["Content_Name", "Course Name", "Course"])
    col_duration = find_col(cols, ["Content_Duration", "Duration"])
    col_status = find_col(cols, ["Status", "Course Status"])
    col_progress = find_col(cols, ["Content_Progress_Percentage", "Progress Percentage", "Progress"])
    col_enrolled = find_col(cols, ["Enrolled_On", "Enrolled On", "Enrollment Date"])
    col_completed = find_col(cols, ["Completed_On", "Completed On", "Completion Date"])

    rsp_filtered = prefiltered_rsp
    if col_tag and not prefiltered_rsp:
        mask = df[col_tag].astype(str).str.strip().str.upper() == "RSP"
        if mask.any():
            df = df.loc[mask].copy()
            rsp_filtered = True

    if col_emp_id:
        s = df[col_emp_id].astype(str).str.strip().str.upper()
        df[col_emp_id] = s.mask(df[col_emp_id].isna() | s.isin(["NAN", "NONE", ""]))

    if col_name:
        s = df[col_name].astype(str).str.strip().str.title()
        df[col_name] = s.mask(df[col_name].isna() | s.isin(["Nan", "None", ""]))

    if col_desig:
        s = df[col_desig].astype(str).str.strip().str.title()
        df[col_desig] = s.mask(df[col_desig].isna() | s.isin(["Nan", "None", ""]), "Unspecified").astype("category")

    if col_group:
        s = df[col_group].astype(str).str.strip()
        df[col_group] = s.mask(df[col_group].isna() | s.isin(["nan", "None", ""]), "Unspecified").astype("category")

    if col_email:
        s = df[col_email].astype(str).str.strip().str.lower()
        df[col_email] = s.mask(df[col_email].isna() | s.isin(["nan", "none", ""]), pd.NA)

    if col_phone:
        df[col_phone] = clean_phone_series(df[col_phone])

    if col_course:
        df[col_course] = df[col_course].astype(str).str.strip()

    if col_enrolled:
        df[col_enrolled] = fast_parse_dates(df[col_enrolled])
    if col_completed:
        df[col_completed] = fast_parse_dates(df[col_completed])

    # Remove ONLY exact duplicates without dropping valid multiple courses per employee
    dedup_subset = [c for c in [col_emp_id, col_course, col_enrolled] if c is not None]
    before_dedup = len(df)
    if dedup_subset:
        df = df.drop_duplicates(subset=dedup_subset, keep="first")
    duplicates_removed = before_dedup - len(df)

    if col_status:
        df["Clean_Status"] = vectorized_normalize_status(df[col_status]).astype("category")
    else:
        df["Clean_Status"] = pd.Series("Unknown", index=df.index, dtype="category")

    df["_is_completed"] = (df["Clean_Status"] == "Completed").astype("int8")
    df["_is_in_progress"] = (df["Clean_Status"] == "In Progress").astype("int8")
    df["_is_not_started"] = (df["Clean_Status"] == "Not Started").astype("int8")

    # Progress % (0..100 scale)
    if col_progress:
        prog = pd.to_numeric(df[col_progress], errors="coerce")
        p_max = prog.dropna().max()
        if pd.notna(p_max) and 0 < p_max <= 1.0:
            prog = prog * 100
        df["Clean_Progress"] = prog.clip(lower=0, upper=100).astype("float32")
    else:
        df["Clean_Progress"] = pd.Series(pd.NA, index=df.index, dtype="float32")

    # Official Course Duration in Hours (handles HH:MM:SS, HH:MM, >24:00:00, and numeric hours!)
    if col_duration:
        df["Duration_Hours"] = fast_parse_duration_hours(df[col_duration])
    else:
        df["Duration_Hours"] = pd.Series(0.0, index=df.index, dtype="float32")

    # Exact HRDC/iGOT Learning Hours credit rules:
    # - Completed course: full Content_Duration, credited to Completed_On month
    # - In-progress course: Content_Duration * (Progress % / 100), credited to Enrolled_On month
    prog_ratio = df["Clean_Progress"].fillna(0.0) / 100.0
    df["_hrs_completed"] = (df["Duration_Hours"] * df["_is_completed"]).astype("float32")
    df["_hrs_in_progress"] = (df["Duration_Hours"] * prog_ratio * df["_is_in_progress"]).astype("float32")

    # Separate Month keys for exact attribution
    if col_completed:
        df["Completed_YM"] = df[col_completed].dt.strftime("%b-%Y")
        df["Completed_YM_Sort"] = (df[col_completed].dt.year * 100 + df[col_completed].dt.month).astype("float32")
    else:
        df["Completed_YM"] = pd.NA
        df["Completed_YM_Sort"] = pd.NA

    if col_enrolled:
        df["Enrolled_YM"] = df[col_enrolled].dt.strftime("%b-%Y")
        df["Enrolled_YM_Sort"] = (df[col_enrolled].dt.year * 100 + df[col_enrolled].dt.month).astype("float32")
    else:
        df["Enrolled_YM"] = pd.NA
        df["Enrolled_YM_Sort"] = pd.NA

    # Activity month: Completed_On if completed, otherwise Enrolled_On (keeps pending employees visible!)
    if col_completed and col_enrolled:
        activity_dt = df[col_completed].fillna(df[col_enrolled])
    elif col_completed:
        activity_dt = df[col_completed]
    elif col_enrolled:
        activity_dt = df[col_enrolled]
    else:
        activity_dt = pd.Series(pd.NaT, index=df.index)

    df["Activity_YM"] = activity_dt.dt.strftime("%b-%Y")
    df["Activity_YM_Sort"] = (activity_dt.dt.year * 100 + activity_dt.dt.month).astype("float32")

    # Days pending since enrollment
    if col_enrolled:
        today = pd.Timestamp.today().normalize()
        pending_days = (today - df[col_enrolled].dt.normalize()).dt.days
        df["Days_Since_Enrolled"] = pending_days.where(df["_is_completed"] == 0, pd.NA)
    else:
        df["Days_Since_Enrolled"] = pd.NA

    meta = {
        "original_rows": original_rows,
        "rsp_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "rsp_filtered": rsp_filtered,
        "has_duration": col_duration is not None,
        "col_emp_id": col_emp_id,
        "col_name": col_name,
        "col_desig": col_desig,
        "col_group": col_group,
        "col_dept": col_dept,
        "col_email": col_email,
        "col_phone": col_phone,
        "col_course": col_course,
        "col_duration": col_duration,
        "col_status": col_status,
        "col_completed": col_completed,
        "col_enrolled": col_enrolled,
    }
    return df, meta


def compute_employee_period_status(
    df: pd.DataFrame,
    meta: dict,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
):
    """
    Unique employee-level completion status and learning hours for a selected date window
    (e.g., Jan 1 -> Till Now or All Time).
    Every unique employee falls into ONE mutually exclusive status bucket so counts sum to Total Unique Employees:
      - Completed (≥1 Course): completed >= 1 course with Completed_On in [start_date, end_date]
      - In Progress Only: 0 completions in period, but >= 1 In Progress course (Enrolled_On <= end_date when dated)
      - Not Started / No Activity: 0 completions in period and 0 In Progress courses
    Also calculates:
      - total_courses_completed_period (exact total Courses Completed in selected window)
      - Learning Hours (Selected Period) per employee (completed hours + in-progress hours)
      - less_than_1hr_employees (unique employees with < 1.0 total learning hour in selected period)
    """
    col_emp_id = meta.get("col_emp_id")
    if not col_emp_id or df.empty:
        return pd.DataFrame(), {}

    col_completed = meta.get("col_completed")
    col_enrolled = meta.get("col_enrolled")
    col_name = meta.get("col_name")
    col_group = meta.get("col_group")
    col_desig = meta.get("col_desig")
    col_phone = meta.get("col_phone")

    base = df[df[col_emp_id].notna()].copy()
    if base.empty:
        return pd.DataFrame(), {}

    has_hrs_comp = "_hrs_completed" in base.columns
    has_hrs_ip = "_hrs_in_progress" in base.columns

    # Employee base & profile lookup
    emp_df = base.groupby(col_emp_id, as_index=False, observed=True).agg(
        all_time_completed=("_is_completed", "sum"),
        not_started_courses=("_is_not_started", "sum"),
    )
    agg_profile = {}
    for c in [col_name, col_group, col_desig, col_phone]:
        if c and c in base.columns:
            agg_profile[c] = "first"
    if agg_profile:
        prof = base.groupby(col_emp_id, as_index=False, observed=True).agg(agg_profile)
        emp_df = emp_df.merge(prof, on=col_emp_id, how="left")

    # Period-completed courses & completed hours (by Completed_On)
    comp_mask = base["_is_completed"] == 1
    if col_completed and (start_date is not None or end_date is not None):
        cdt = base[col_completed]
        comp_mask = comp_mask & cdt.notna()
        if start_date is not None:
            comp_mask = comp_mask & (cdt >= start_date)
        if end_date is not None:
            comp_mask = comp_mask & (cdt <= end_date)

    comp_agg_spec = {"completed_in_period": ("_is_completed", "sum")}
    if has_hrs_comp:
        comp_agg_spec["hrs_comp_period"] = ("_hrs_completed", "sum")
    if col_completed:
        comp_agg_spec["latest_completed_on"] = (col_completed, "max")

    comp_period = (
        base[comp_mask]
        .groupby(col_emp_id, as_index=False, observed=True)
        .agg(**comp_agg_spec)
    )
    emp_df = emp_df.merge(comp_period, on=col_emp_id, how="left")
    emp_df["completed_in_period"] = emp_df["completed_in_period"].fillna(0).astype(int)
    emp_df["all_time_completed"] = emp_df["all_time_completed"].fillna(0).astype(int)
    emp_df["not_started_courses"] = emp_df["not_started_courses"].fillna(0).astype(int)
    emp_df["hrs_comp_period"] = emp_df["hrs_comp_period"].fillna(0.0).astype(float) if "hrs_comp_period" in emp_df.columns else 0.0

    # In-progress courses & hours credited to [start_date, end_date] (matches official RSP Excel rule:
    # status is 'in-progress', Progress % > 0, and Enrolled_On falls inside [start_date, end_date])
    ip_mask = base["_is_in_progress"] == 1
    if "Clean_Progress" in base.columns:
        ip_mask = ip_mask & (base["Clean_Progress"].fillna(0) > 0)
    if col_enrolled and (start_date is not None or end_date is not None):
        edt = base[col_enrolled]
        ip_mask = ip_mask & edt.notna()
        if start_date is not None:
            ip_mask = ip_mask & (edt >= start_date)
        if end_date is not None:
            ip_mask = ip_mask & (edt <= end_date)

    ip_agg_spec = {"in_progress_courses": ("_is_in_progress", "sum")}
    if has_hrs_ip:
        ip_agg_spec["hrs_ip_period"] = ("_hrs_in_progress", "sum")

    ip_period = (
        base[ip_mask]
        .groupby(col_emp_id, as_index=False, observed=True)
        .agg(**ip_agg_spec)
    )
    emp_df = emp_df.merge(ip_period, on=col_emp_id, how="left")
    emp_df["in_progress_courses"] = emp_df["in_progress_courses"].fillna(0).astype(int)
    emp_df["hrs_ip_period"] = emp_df["hrs_ip_period"].fillna(0.0).astype(float) if "hrs_ip_period" in emp_df.columns else 0.0

    # Total learning hours in period per employee
    emp_df["learning_hours_period"] = (emp_df["hrs_comp_period"] + emp_df["hrs_ip_period"]).round(2)

    # Assign mutually exclusive status bucket (pure pandas)
    emp_df["Period Status"] = "Not Started / No Activity"
    emp_df.loc[emp_df["in_progress_courses"] > 0, "Period Status"] = "In Progress Only"
    emp_df.loc[emp_df["completed_in_period"] > 0, "Period Status"] = "Completed (≥1 Course)"

    total_emp = int(len(emp_df))
    total_courses_comp_period = int(emp_df["completed_in_period"].sum())
    comp_emp = int((emp_df["Period Status"] == "Completed (≥1 Course)").sum())
    ip_emp = int((emp_df["Period Status"] == "In Progress Only").sum())
    ns_emp = int((emp_df["Period Status"] == "Not Started / No Activity").sum())
    not_comp_emp = ip_emp + ns_emp
    lt1_emp = int((emp_df["learning_hours_period"] < 1.0).sum())

    # Build clean display columns
    out_cols = [col_emp_id]
    rename_map = {col_emp_id: "Employee ID"}
    for orig, nice in [
        (col_name, "Full Name"),
        (col_group, "Group"),
        (col_desig, "Designation"),
        (col_phone, "Phone Number"),
    ]:
        if orig and orig in emp_df.columns:
            out_cols.append(orig)
            rename_map[orig] = nice

    out_cols.extend([
        "Period Status",
        "completed_in_period",
        "all_time_completed",
        "in_progress_courses",
        "not_started_courses",
        "learning_hours_period",
    ])
    rename_map.update({
        "completed_in_period": "Completed (Selected Period)",
        "all_time_completed": "Completed (All-Time)",
        "in_progress_courses": "In-Progress Courses",
        "not_started_courses": "Not Started Courses",
        "learning_hours_period": "Learning Hours (Selected Period)",
    })
    if "latest_completed_on" in emp_df.columns:
        emp_df["latest_completed_on"] = pd.to_datetime(emp_df["latest_completed_on"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
        out_cols.append("latest_completed_on")
        rename_map["latest_completed_on"] = "Latest Completed On"

    display = emp_df[out_cols].rename(columns=rename_map).sort_values(
        by=["Period Status", "Completed (Selected Period)", "Learning Hours (Selected Period)"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    counts = {
        "total_employees": total_emp,
        "total_courses_completed_period": total_courses_comp_period,
        "completed_employees": comp_emp,
        "in_progress_only": ip_emp,
        "not_started_only": ns_emp,
        "not_completed_total": not_comp_emp,
        "less_than_1hr_employees": lt1_emp,
    }
    return display, counts


def compute_daily_eod_progress(
    df: pd.DataFrame,
    meta: dict,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    target_employees: int | None = None,
    target_courses: int | None = None,
):
    """
    Accurate Day-by-Day End-of-Day (EOD) cumulative progress tracker from start_date to end_date.
    For each calendar day D in [start_date, end_date]:
      - Courses Completed (On Day): courses with Completed_On == D
      - Cumulative Courses: running total of completions in [start_date, D]
      - Unique Employees Completed (Cum.): TRUE unique employees with >=1 completion in [start_date, D]
      - In Progress Only (Cum.): unique employees with 0 completions in [start_date, D] and >=1 In Progress course (Enrolled_On <= D when dated)
      - Not Started / No Activity: Total Unique Employees - Completed (Cum.) - In Progress Only (Cum.)
    Every day's three buckets ALWAYS sum exactly to Total Unique Employees.
    """
    col_emp_id = meta.get("col_emp_id")
    col_completed = meta.get("col_completed")
    col_enrolled = meta.get("col_enrolled")
    if not col_emp_id or df.empty:
        return pd.DataFrame()

    base = df[df[col_emp_id].notna()].copy()
    if base.empty:
        return pd.DataFrame()

    all_emp_ids = set(base[col_emp_id].unique())
    total_emp = len(all_emp_ids)

    start_norm = pd.Timestamp(start_date).normalize()
    end_norm = pd.Timestamp(end_date).normalize()
    if start_norm > end_norm:
        start_norm, end_norm = end_norm, start_norm

    # Cap range at 366 days so charts/tables stay fast even if user picks All Time
    if (end_norm - start_norm).days > 365:
        start_norm = end_norm - pd.Timedelta(days=365)

    days = pd.date_range(start_norm, end_norm, freq="D")

    # Pre-filter completed rows in window
    if col_completed and col_completed in base.columns:
        c_rows = base[(base["_is_completed"] == 1) & base[col_completed].notna()].copy()
        c_rows["_c_day"] = c_rows[col_completed].dt.normalize()
        c_rows = c_rows[(c_rows["_c_day"] >= start_norm) & (c_rows["_c_day"] <= end_norm)]
        # Earliest completion day per employee inside [start_norm, end_norm]
        first_comp_day = c_rows.groupby(col_emp_id, observed=True)["_c_day"].min()
        daily_courses_map = c_rows.groupby("_c_day", observed=True)["_is_completed"].sum().to_dict()
    else:
        first_comp_day = pd.Series(dtype="datetime64[ns]")
        daily_courses_map = {}

    # Pre-filter in-progress rows credited inside [start_norm, end_norm] with Progress % > 0
    ip_cond = base["_is_in_progress"] == 1
    if "Clean_Progress" in base.columns:
        ip_cond = ip_cond & (base["Clean_Progress"].fillna(0) > 0)
    ip_rows = base[ip_cond].copy()
    if not ip_rows.empty and col_enrolled and col_enrolled in ip_rows.columns:
        ip_rows = ip_rows[ip_rows[col_enrolled].notna()].copy()
        ip_rows["_ip_day"] = ip_rows[col_enrolled].dt.normalize()
        ip_rows = ip_rows[(ip_rows["_ip_day"] >= start_norm) & (ip_rows["_ip_day"] <= end_norm)]
        first_ip_day = ip_rows.groupby(col_emp_id, observed=True)["_ip_day"].min()
    else:
        first_ip_day = pd.Series(dtype="datetime64[ns]")

    rows = []
    cum_courses = 0
    for d in days:
        day_courses = int(daily_courses_map.get(d, 0))
        cum_courses += day_courses

        comp_set = set(first_comp_day[first_comp_day <= d].index) if not first_comp_day.empty else set()
        ip_set = set(first_ip_day[first_ip_day <= d].index) if not first_ip_day.empty else set()
        ip_only_set = ip_set - comp_set

        comp_cnt = len(comp_set)
        ip_cnt = len(ip_only_set)
        ns_cnt = total_emp - comp_cnt - ip_cnt
        pct_comp = round((comp_cnt / total_emp * 100.0) if total_emp > 0 else 0.0, 2)

        row = {
            "Date": d.strftime("%d %b %Y"),
            "Total Unique Employees": total_emp,
            "Courses Completed (Day)": day_courses,
            "Cumulative Courses": cum_courses,
            "Completed (≥1, Cum.)": comp_cnt,
            "In Progress Only": ip_cnt,
            "Not Started Yet": ns_cnt,
            "% Employees Completed": pct_comp,
        }
        if target_employees is not None and target_employees > 0:
            row["Target Gap (Emp.)"] = max(0, int(target_employees) - comp_cnt)
        if target_courses is not None and target_courses > 0:
            row["Target Gap (Courses)"] = max(0, int(target_courses) - cum_courses)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_monthly_executive_summary(df: pd.DataFrame, col_emp_id: str | None):
    """
    Build the exact executive monthly summary matching HRDC/iGOT reporting rules:
    - Courses Completed: count of completed courses credited to Completed_On month
    - Hours – Completed Courses: full Content_Duration credited to Completed_On month
    - Hours – In-Progress Courses: Content_Duration * Progress% credited to Enrolled_On month
    - Total Learning Hours: Completed Hours + In-Progress Hours
    - Employees Learning: unique employees who completed a course OR enrolled in a course with progress > 0% in that month
    - Employees Completing ≥1 Course: unique employees who completed ≥1 course in that month
    - Cumulative Courses & Cumulative Learning Hours: running totals across months
    - Total row: sums courses & hours, and shows TRUE unique employee counts (not double-counted sums!)
    """
    # 1. Completed metrics grouped by Completed_On month
    comp_df = df[(df["_is_completed"] == 1) & df["Completed_YM_Sort"].notna()]
    comp_agg = (
        comp_df.groupby(["Completed_YM_Sort", "Completed_YM"], as_index=False, observed=True)
        .agg(
            courses_completed=("_is_completed", "sum"),
            hours_completed=("_hrs_completed", "sum"),
            emp_completed=(col_emp_id, "nunique") if col_emp_id else ("_is_completed", "sum"),
        )
        .rename(columns={"Completed_YM_Sort": "ym_sort", "Completed_YM": "Month"})
    )

    # 2. In-Progress hours grouped by Enrolled_On month
    inprog_df = df[(df["_is_in_progress"] == 1) & df["Enrolled_YM_Sort"].notna()]
    inprog_agg = (
        inprog_df.groupby(["Enrolled_YM_Sort", "Enrolled_YM"], as_index=False, observed=True)
        .agg(hours_in_progress=("_hrs_in_progress", "sum"))
        .rename(columns={"Enrolled_YM_Sort": "ym_sort", "Enrolled_YM": "Month"})
    )

    # 3. Employees Learning per month:
    #    completed in month M (via Completed_On) OR enrolled in month M (via Enrolled_On) with progress > 0%
    if col_emp_id:
        e_comp = comp_df[[col_emp_id, "Completed_YM_Sort", "Completed_YM"]].dropna(subset=[col_emp_id]).rename(
            columns={"Completed_YM_Sort": "ym_sort", "Completed_YM": "Month"}
        )
        prog_pos = df[(df["Clean_Progress"].fillna(0) > 0) & df["Enrolled_YM_Sort"].notna() & df[col_emp_id].notna()]
        e_prog = prog_pos[[col_emp_id, "Enrolled_YM_Sort", "Enrolled_YM"]].rename(
            columns={"Enrolled_YM_Sort": "ym_sort", "Enrolled_YM": "Month"}
        )
        e_all = pd.concat([e_comp, e_prog], ignore_index=True).drop_duplicates()
        emp_learn_agg = (
            e_all.groupby(["ym_sort", "Month"], as_index=False, observed=True)
            .agg(employees_learning=(col_emp_id, "nunique"))
        )
        total_emp_learning = int(e_all[col_emp_id].nunique())
        total_emp_completed = int(comp_df[col_emp_id].nunique(dropna=True))
    else:
        emp_learn_agg = pd.DataFrame(columns=["ym_sort", "Month", "employees_learning"])
        total_emp_learning = 0
        total_emp_completed = 0

    # Merge all monthly frames cleanly
    summary = comp_agg.merge(inprog_agg, on=["ym_sort", "Month"], how="outer")
    summary = summary.merge(emp_learn_agg, on=["ym_sort", "Month"], how="outer")
    if summary.empty:
        return pd.DataFrame(), {}

    for c in ["courses_completed", "hours_completed", "hours_in_progress", "employees_learning", "emp_completed"]:
        if c not in summary.columns:
            summary[c] = 0
        summary[c] = summary[c].fillna(0)

    summary = summary.sort_values("ym_sort").reset_index(drop=True)
    summary["courses_completed"] = summary["courses_completed"].astype(int)
    summary["employees_learning"] = summary["employees_learning"].astype(int)
    summary["emp_completed"] = summary["emp_completed"].astype(int)
    summary["hours_completed"] = summary["hours_completed"].round(1)
    summary["hours_in_progress"] = summary["hours_in_progress"].round(1)
    summary["total_learning_hours"] = (summary["hours_completed"] + summary["hours_in_progress"]).round(1)
    summary["cumulative_courses"] = summary["courses_completed"].cumsum()
    summary["cumulative_learning_hours"] = summary["total_learning_hours"].cumsum().round(1)

    display = summary.rename(
        columns={
            "courses_completed": "Courses Completed",
            "hours_completed": "Hours – Completed Courses",
            "hours_in_progress": "Hours – In-Progress Courses",
            "total_learning_hours": "Total Learning Hours",
            "employees_learning": "Employees Learning",
            "emp_completed": "Employees Completing ≥1 Course",
            "cumulative_courses": "Cumulative Courses",
            "cumulative_learning_hours": "Cumulative Learning Hours",
        }
    )[
        [
            "Month",
            "Courses Completed",
            "Hours – Completed Courses",
            "Hours – In-Progress Courses",
            "Total Learning Hours",
            "Employees Learning",
            "Employees Completing ≥1 Course",
            "Cumulative Courses",
            "Cumulative Learning Hours",
        ]
    ]

    totals = {
        "Courses Completed": int(summary["courses_completed"].sum()),
        "Hours – Completed Courses": round(float(summary["hours_completed"].sum()), 1),
        "Hours – In-Progress Courses": round(float(summary["hours_in_progress"].sum()), 1),
        "Total Learning Hours": round(float(summary["total_learning_hours"].sum()), 1),
        "Employees Learning": total_emp_learning,
        "Employees Completing ≥1 Course": total_emp_completed,
    }
    return display, totals


@st.cache_data(show_spinner=False, ttl=3600, max_entries=2)
def load_and_clean_data(file_bytes: bytes, file_name: str):
    t0 = time.perf_counter()
    lower_name = file_name.lower()

    if lower_name.endswith(".csv"):
        df, orig_rows, prefiltered = fast_read_csv_filtered(file_bytes)
        df, meta = build_clean_pipeline(df, original_rows_override=orig_rows, prefiltered_rsp=prefiltered)
    elif lower_name.endswith(".parquet"):
        buf = io.BytesIO(file_bytes)
        df = pd.read_parquet(buf)
        keep = [c for c in df.columns if is_needed_col(c)]
        if keep:
            df = df[keep]
        df, meta = build_clean_pipeline(df)
    else:
        df = fast_read_excel(file_bytes)
        df, meta = build_clean_pipeline(df)

    meta["load_seconds"] = round(time.perf_counter() - t0, 2)
    return df, meta


@st.cache_data(show_spinner=False)
def generate_demo_data():
    """Illustrative sample RSP dataset covering Aug–Jan with Content_Duration hours."""
    rows = []
    employees = [
        ("RSP101", "Employee A", "Junior Engineer", "Group B", "employee.a@example.com", "9000000101"),
        ("RSP102", "Employee B", "Assistant Manager", "Group A", "employee.b@example.com", "9000000102"),
        ("RSP103", "Employee C", "Junior Engineering Associate", "Group C", "employee.c@example.com", "9000000103"),
        ("RSP104", "Employee D", "Senior Manager", "Group A", "employee.d@example.com", "9000000104"),
        ("RSP105", "Employee E", "Engineering Associate", "Group C", "employee.e@example.com", "9000000105"),
        ("RSP106", "Employee F", "Section Officer", "Group B", "employee.f@example.com", "9000000106"),
    ]
    plan = [
        ("Plant Orientation", "05-08-2026", "14-08-2026", "completed", 100.0, "01:30:00"),
        ("Safety Standards", "08-09-2026", "18-09-2026", "completed", 100.0, "02:00:00"),
        ("Induction & Compliance", "05-10-2026", "", "in-progress", 45.0, "03:00:00"),
        ("Workplace Safety Fundamentals", "04-11-2026", "12-11-2026", "completed", 100.0, "01:45:00"),
        ("Behavioral Based Safety", "08-11-2026", "18-11-2026", "completed", 100.0, "01:15:00"),
        ("AI for Presentations", "02-12-2026", "09-12-2026", "completed", 100.0, "00:50:00"),
        ("Total Quality Management", "05-12-2026", "14-12-2026", "completed", 100.0, "02:30:00"),
        ("Cyber Scams & Awareness", "10-12-2026", "", "in-progress", 40.0, "01:00:00"),
        ("Responsible Use of AI", "14-12-2026", "", "not-started", 0.0, "01:20:00"),
    ]
    for i, (eid, name, desig, grp, email, phone) in enumerate(employees):
        for j, (course, enr, comp, st_val, prog, dur) in enumerate(plan):
            if i in (2, 5) and j >= 6:
                status, prog_v, comp_v = "not-started", 0.0, ""
            elif i == 1 and j == 4:
                status, prog_v, comp_v = "in-progress", 60.0, ""
            else:
                status, prog_v, comp_v = st_val, prog, comp
            rows.append(
                {
                    "Employee Id": eid,
                    "Full_Name": name,
                    "Designation": desig,
                    "Group": grp,
                    "Tag": "RSP",
                    "Email": email,
                    "Phone_Number": phone,
                    "Content_Name": course,
                    "Content_Duration": dur,
                    "Status": status,
                    "Content_Progress_Percentage": prog_v,
                    "Enrolled_On": enr,
                    "Completed_On": comp_v,
                }
            )
    rows.append(rows[0].copy())
    df, meta = build_clean_pipeline(pd.DataFrame(rows))
    meta["load_seconds"] = 0.04
    return df, meta


if "demo_mode" not in st.session_state:
    st.session_state["demo_mode"] = False

# ---------- Hero Banner ----------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📊 RSP Learning &amp; Training Analytics</div>
        <div class="hero-sub">
            Executive monthly training summary, learning hours tracking, custom benchmarks, and employee follow-up lists —
            built for instant leadership reporting.
        </div>
        <span class="hero-pill">⏱️ Completed &amp; In-Progress Hours</span>
        <span class="hero-pill">📈 Cumulative Courses &amp; Hours</span>
        <span class="hero-pill">🎯 Month-wise Benchmarks</span>
        <span class="hero-pill">📞 Follow-Up Calling List</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- File Uploader ----------
uploaded_file = st.file_uploader(
    "Upload your training report (CSV / Parquet / Excel)",
    type=["csv", "xlsx", "xls", "parquet"],
    help="Automatically calculates Completed Hours, In-Progress Hours, Total Learning Hours, Employees Learning, and Cumulative trends.",
)

if uploaded_file is not None:
    st.session_state["demo_mode"] = False

# ---------- Interactive Front Page ----------
if uploaded_file is None and not st.session_state["demo_mode"]:
    col_demo, col_note = st.columns([1.25, 2.45])
    with col_demo:
        if st.button("🚀 Try Interactive Demo Dashboard", type="primary", use_container_width=True):
            st.session_state["demo_mode"] = True
            st.rerun()
    with col_note:
        st.caption("Preview the **Monthly Learning Hours Table**, **Cumulative Trends**, **Benchmarks**, and **Calling List** with sample placeholder data.")

    st.write("")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">TAB 1</span>
                <div class="step-title">Monthly Summary &amp; Hours</div>
                <p class="step-desc">Exact monthly table showing <b>Courses Completed</b>, <b>Hours (Completed &amp; In-Progress)</b>, <b>Total Learning Hours</b>, <b>Employees Learning</b>, <b>Employees Completing ≥1 Course</b>, and <b>Cumulative</b> totals.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">TAB 2</span>
                <div class="step-title">Benchmarks &amp; Progress %</div>
                <p class="step-desc">Set custom course targets per month and track every employee's <b>Oct → Nov → Dec Progress %</b> side-by-side with trend chart and CSV export.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">TAB 3</span>
                <div class="step-title">Follow-Up &amp; Calling List</div>
                <p class="step-desc">Filter any month and status (<b>Not Started</b> / <b>In Progress</b>) with phone, email, days pending, and one-click Calling List CSV export.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    t1, t2, t3 = st.tabs(["📐 How Learning Hours Are Counted", "📋 Supported Columns", "🔒 Data Privacy"])
    with t1:
        st.markdown(
            """
            * **Completed Course:** Full official `Content_Duration` credited to the month of **`Completed_On`**.
            * **In-Progress Course:** `Content_Duration × (Progress % / 100)` credited to the month of **`Enrolled_On`**.
            * **Total Learning Hours:** Completed Hours + In-Progress Hours.
            * **Employees Learning:** Unique employees who completed a course **or** enrolled in a course with progress > 0% in that month.
            * **Employees Completing ≥1 Course:** Unique employees who completed at least 1 course in that month.
            * **Totals Row:** Sums courses & hours, and counts **true unique employees** across all months (never double-counted).
            """
        )
    with t2:
        st.markdown(
            """
            * **Employee & Contact:** `Employee Id`, `Full_Name`, `Designation`, `Group`, `Tag`, `Department`, `Email`, `Phone_Number`
            * **Training:** `Content_Name`, `Content_Duration`, `Status`, `Content_Progress_Percentage`
            * **Dates:** `Enrolled_On`, `Completed_On` *(Indian `DD-MM-YYYY` supported)*
            """
        )
    with t3:
        st.markdown(
            """
            * Uploaded files are **never saved to GitHub** or written permanently to disk.
            * Data is processed strictly in memory during your active browser session.
            """
        )
    st.stop()

# ---------- Load Data ----------
is_demo = uploaded_file is None and st.session_state["demo_mode"]

if is_demo:
    df, meta = generate_demo_data()
    source_name = "Sample Demo Dataset (Illustrative Placeholders)"
else:
    with st.spinner("Processing report & calculating monthly learning hours..."):
        try:
            df, meta = load_and_clean_data(uploaded_file.getvalue(), uploaded_file.name)
            source_name = uploaded_file.name
        except Exception as e:
            st.error(f"Could not read this file: {e}")
            st.stop()

if df.empty:
    st.warning("No usable rows were found in the uploaded file.")
    st.stop()

load_time = meta.get("load_seconds", 0)
if is_demo:
    c_warn, c_exit = st.columns([4, 1])
    with c_warn:
        st.warning(
            f"**{source_name}** · **{meta['original_rows']:,}** rows → "
            f"**{meta['rsp_rows']:,}** clean rows · **{meta['duplicates_removed']:,}** exact duplicates removed"
        )
    with c_exit:
        if st.button("Exit Demo", use_container_width=True):
            st.session_state["demo_mode"] = False
            st.rerun()
else:
    st.success(
        f"**{source_name}** processed in **{load_time}s** · **{meta['original_rows']:,}** raw rows → "
        f"**{meta['rsp_rows']:,}** clean rows · **{meta['duplicates_removed']:,}** exact duplicates removed"
    )

if not meta["has_duration"]:
    st.info("Note: No `Content_Duration` column was detected in this file, so Learning Hours are shown as `0.0`.")

# Ordered Activity Year-Months (newest first)
ym_df = (
    df[["Activity_YM_Sort", "Activity_YM"]]
    .dropna()
    .drop_duplicates()
    .sort_values("Activity_YM_Sort", ascending=False)
)
ordered_yms = ym_df["Activity_YM"].tolist()

# ---------- Sidebar Global Filters ----------
with st.sidebar:
    st.header("Global Filters")
    if is_demo:
        st.markdown('<span class="badge-demo">Demo Sample Data</span>', unsafe_allow_html=True)
    else:
        filter_label = "Tag: RSP Auto-Filtered" if meta["rsp_filtered"] else "No RSP tag filter needed"
        st.markdown(f'<span class="badge-rsp">{filter_label}</span>', unsafe_allow_html=True)

    filtered = df

    if ordered_yms:
        sel_yms = st.multiselect("Month-Year", ordered_yms, default=[])
        if sel_yms:
            filtered = filtered[filtered["Activity_YM"].isin(sel_yms)]

    if meta["col_group"]:
        groups = sorted(filtered[meta["col_group"]].dropna().astype(str).unique().tolist())
        sel_groups = st.multiselect("Group", groups, default=[])
        if sel_groups:
            filtered = filtered[filtered[meta["col_group"]].astype(str).isin(sel_groups)]

    avail_statuses = df["Clean_Status"].astype(str).unique().tolist()
    statuses = [s for s in ["Completed", "In Progress", "Not Started", "Unknown"] if s in avail_statuses]
    extra_statuses = [s for s in avail_statuses if s not in statuses]
    sel_status = st.multiselect("Status", statuses + extra_statuses, default=[])
    if sel_status:
        filtered = filtered[filtered["Clean_Status"].astype(str).isin(sel_status)]

    if meta["col_desig"]:
        desigs = sorted(filtered[meta["col_desig"]].dropna().astype(str).unique().tolist())
        sel_desigs = st.multiselect("Designation", desigs, default=[])
        if sel_desigs:
            filtered = filtered[filtered[meta["col_desig"]].astype(str).isin(sel_desigs)]

    col_emp_id = meta["col_emp_id"]
    col_name = meta["col_name"]
    if col_emp_id:
        emp_query = st.text_input("Filter Employee (ID or Name)", placeholder="e.g. RSP101 or name...")
        if emp_query.strip():
            q = emp_query.strip().lower()
            m_emp = filtered[col_emp_id].astype(str).str.lower().str.contains(q, na=False)
            if col_name:
                m_emp = m_emp | filtered[col_name].astype(str).str.lower().str.contains(q, na=False)
            filtered = filtered[m_emp]

    st.divider()
    st.caption("Completed hours credit to `Completed_On` month. In-progress hours credit to `Enrolled_On` month.")

# ---------- Main Navigation Tabs ----------
tab_overview, tab_benchmark, tab_followup = st.tabs(
    ["📊 Monthly Summary & Hours", "🎯 Benchmarks & Progress %", "📞 Follow-Up & Calling List"]
)

# ==============================================================================
# TAB 1: EXECUTIVE MONTHLY SUMMARY & LEARNING HOURS (EXACT BLUE-HEADER METRICS)
# ==============================================================================
with tab_overview:
    # ---------- EMPLOYEE-LEVEL COMPLETION TRACKER (EXACT 5 KPIs + 2 EXPORT BUTTONS) ----------
    if col_emp_id and not filtered.empty:
        st.subheader("Employee Completion & Learning Hours Tracker")
        st.caption("Track Total Unique Employees, Total Courses Completed, filter-wise status (Completed / In Progress / Not Started), employees with < 1 learning hour, and download completed vs. pending lists.")

        # Current IST timestamp ("Till Now")
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
        today_ist = now_ist.date()

        all_dates = []
        if meta.get("col_completed"):
            all_dates.append(filtered[meta["col_completed"]].dropna())
        if meta.get("col_enrolled"):
            all_dates.append(filtered[meta["col_enrolled"]].dropna())
        non_empty_dates = [d for d in all_dates if not d.empty]
        if non_empty_dates:
            min_dt = min(d.min() for d in non_empty_dates).date()
            data_max_ts = max(d.max() for d in non_empty_dates)
            data_max_dt = data_max_ts.date()
        else:
            min_dt = today_ist
            data_max_ts = now_ist
            data_max_dt = today_ist

        # Allow selecting up to TODAY (IST) even if uploaded CSV snapshot ended earlier
        picker_max_dt = max(data_max_dt, today_ist)

        st.caption(
            f"🕒 **Current time (IST):** {now_ist.strftime('%d %b %Y, %I:%M %p')}  ·  "
            f"**Latest record in uploaded file:** {data_max_ts.strftime('%d %b %Y')}"
        )

        default_jan1 = pd.Timestamp(year=picker_max_dt.year, month=1, day=1).date()
        if default_jan1 < min_dt:
            default_jan1 = min_dt

        fc1, fc2, fc3 = st.columns([1.4, 1, 1])
        with fc1:
            period_mode = st.radio(
                "Period Filter",
                ["From Jan 1 → Till Now", "All Time", "Custom Date Range"],
                horizontal=True,
                key="emp_period_mode",
            )
        if period_mode == "All Time":
            p_start, p_end = None, None
            period_label = "All Time"
        elif period_mode == "From Jan 1 → Till Now":
            with fc2:
                start_pick = st.date_input("From Date", value=default_jan1, min_value=min_dt, max_value=picker_max_dt, key="emp_jan_start")
            with fc3:
                end_pick = st.date_input("To Date (Till)", value=picker_max_dt, min_value=min_dt, max_value=picker_max_dt, key="emp_jan_end")
            if start_pick > end_pick:
                start_pick, end_pick = end_pick, start_pick
            p_start = pd.Timestamp(start_pick)
            p_end = pd.Timestamp(end_pick) + pd.Timedelta(hours=23, minutes=59, seconds=59)
            period_label = f"{start_pick.strftime('%d %b %Y')} → {end_pick.strftime('%d %b %Y')}"
        else:
            with fc2:
                start_pick = st.date_input("From Date", value=min_dt, min_value=min_dt, max_value=picker_max_dt, key="emp_custom_start")
            with fc3:
                end_pick = st.date_input("To Date (Till)", value=picker_max_dt, min_value=min_dt, max_value=picker_max_dt, key="emp_custom_end")
            if start_pick > end_pick:
                start_pick, end_pick = end_pick, start_pick
            p_start = pd.Timestamp(start_pick)
            p_end = pd.Timestamp(end_pick) + pd.Timedelta(hours=23, minutes=59, seconds=59)
            period_label = f"{start_pick.strftime('%d %b %Y')} → {end_pick.strftime('%d %b %Y')}"

        if p_end is not None and end_pick > data_max_dt:
            st.info(
                f"You selected through **{end_pick.strftime('%d %b %Y')}**, but the uploaded report only has records up to **{data_max_dt.strftime('%d %b %Y')}**. "
                f"Upload a newer iGOT CSV export to see completions after {data_max_dt.strftime('%d %b %Y')}."
            )

        emp_status_df, emp_counts = compute_employee_period_status(filtered, meta, p_start, p_end)

        if emp_counts and emp_counts["total_employees"] > 0:
            tot_e = emp_counts["total_employees"]
            tot_crs_p = emp_counts["total_courses_completed_period"]
            comp_e = emp_counts["completed_employees"]
            ip_e = emp_counts["in_progress_only"]
            ns_e = emp_counts["not_started_only"]
            not_comp_e = emp_counts["not_completed_total"]
            lt1_e = emp_counts["less_than_1hr_employees"]

            # 5 EXACT TOP KPI CARDS
            ek1, ek2, ek3, ek4, ek5 = st.columns(5)
            for widget, lbl, val, sub in [
                (ek1, "Total Unique Employees", f"{tot_e:,}", "100% of filtered RSP list"),
                (ek2, "Total Courses Completed", f"{tot_crs_p:,}", f"{period_label}"),
                (ek3, "Completed (≥1 Course)", f"{comp_e:,}", f"{comp_e / tot_e * 100:.1f}% · In Progress: {ip_e:,}"),
                (ek4, "Still Left / Not Started", f"{ns_e:,}", f"{ns_e / tot_e * 100:.1f}% · Total Pending: {not_comp_e:,}"),
                (ek5, "Less Than 1 Hour (<1 hr)", f"{lt1_e:,}", f"{lt1_e / tot_e * 100:.1f}% of unique employees"),
            ]:
                with widget:
                    st.markdown(
                        f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                        f'<div class="kpi-value">{val}</div>'
                        f'<div style="font-size:0.73rem;color:#64748b;margin-top:3px;">{sub}</div></div>',
                        unsafe_allow_html=True,
                    )

            st.write("")
            # Split datasets for direct one-click downloads (Completed vs All Except Completed vs <1 Hr)
            completed_only_df = emp_status_df[emp_status_df["Period Status"] == "Completed (≥1 Course)"]
            except_completed_df = emp_status_df[emp_status_df["Period Status"] != "Completed (≥1 Course)"]
            lt1_only_df = emp_status_df[emp_status_df["Learning Hours (Selected Period)"] < 1.0]

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    label=f"⬇️ Completed Employees CSV ({len(completed_only_df):,})",
                    data=completed_only_df.to_csv(index=False).encode("utf-8"),
                    file_name="rsp_completed_employees.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_emp_completed_csv",
                )
            with dl2:
                st.download_button(
                    label=f"⬇️ All Except Completed CSV ({len(except_completed_df):,})",
                    data=except_completed_df.to_csv(index=False).encode("utf-8"),
                    file_name="rsp_pending_except_completed_employees.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_emp_except_completed_csv",
                )
            with dl3:
                st.download_button(
                    label=f"⬇️ Less Than 1 Hour CSV ({len(lt1_only_df):,})",
                    data=lt1_only_df.to_csv(index=False).encode("utf-8"),
                    file_name="rsp_less_than_1hr_employees.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_emp_lt1hr_csv",
                )

            st.write("")
            ev_chart, ev_tbl = st.columns([1, 1.8])
            with ev_chart:
                b_df = pd.DataFrame([
                    {"Status": "Completed (≥1 Course)", "Employees": comp_e},
                    {"Status": "In Progress Only", "Employees": ip_e},
                    {"Status": "Not Started / No Activity", "Employees": ns_e},
                ])
                fig_emp_split = px.pie(
                    b_df,
                    names="Status",
                    values="Employees",
                    hole=0.56,
                    color="Status",
                    color_discrete_map={
                        "Completed (≥1 Course)": "#0d9488",
                        "In Progress Only": "#f59e0b",
                        "Not Started / No Activity": "#64748b",
                    },
                )
                fig_emp_split.update_traces(textinfo="percent+value")
                fig_emp_split.update_layout(
                    height=265,
                    margin=dict(l=5, r=5, t=10, b=5),
                    legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
                    annotations=[
                        dict(text=f"<b>{tot_e:,}</b><br>Employees", x=0.5, y=0.5, font_size=13, showarrow=False)
                    ],
                )
                st.plotly_chart(fig_emp_split, use_container_width=True)

            with ev_tbl:
                view_opt = st.selectbox(
                    "Filter employee list by status:",
                    [
                        "All Except Completed (Not Completed Yet)",
                        "Not Started / No Activity",
                        "In Progress Only",
                        "Completed (≥1 Course)",
                        "Less Than 1 Hour (<1 hr)",
                        "All Unique Employees",
                    ],
                    key="emp_status_list_filter",
                )
                if view_opt == "All Except Completed (Not Completed Yet)":
                    show_emp_df = except_completed_df
                elif view_opt == "Less Than 1 Hour (<1 hr)":
                    show_emp_df = lt1_only_df
                elif view_opt == "All Unique Employees":
                    show_emp_df = emp_status_df
                else:
                    show_emp_df = emp_status_df[emp_status_df["Period Status"] == view_opt]

                st.dataframe(show_emp_df.head(500).astype(str), use_container_width=True, hide_index=True, height=240)
                if len(show_emp_df) > 500:
                    st.caption(f"Showing first 500 of {len(show_emp_df):,} employees. Use the download buttons above for the full CSV.")

        st.write("")
        st.subheader("Daily End-of-Day Progress & Benchmark Tracker")
        st.caption("Tracks true cumulative unique employees and courses at the end of every single day from your chosen start date through your end date (e.g., 1 Jan 2027 → 2 Jan 2027).")

        b_start_default = start_pick if period_mode != "All Time" else default_jan1
        b_end_default = end_pick if period_mode != "All Time" else picker_max_dt

        bc1, bc2, bc3, bc4 = st.columns([1, 1, 1, 1])
        with bc1:
            eod_start = st.date_input(
                "Benchmark Start Date",
                value=b_start_default,
                min_value=min_dt,
                max_value=picker_max_dt,
                key="eod_start_dt",
            )
        with bc2:
            eod_end = st.date_input(
                "Benchmark End Date",
                value=b_end_default,
                min_value=min_dt,
                max_value=picker_max_dt,
                key="eod_end_dt",
            )
        with bc3:
            tgt_emp = st.number_input(
                "Target Unique Employees",
                min_value=0,
                value=int(tot_e),
                step=50,
                key="eod_tgt_emp",
            )
        with bc4:
            tgt_crs = st.number_input(
                "Target Total Courses",
                min_value=0,
                value=int(max(100, tot_e)),
                step=50,
                key="eod_tgt_crs",
            )

        daily_eod_df = compute_daily_eod_progress(
            filtered,
            meta,
            pd.Timestamp(eod_start),
            pd.Timestamp(eod_end),
            target_employees=int(tgt_emp) if tgt_emp > 0 else None,
            target_courses=int(tgt_crs) if tgt_crs > 0 else None,
        )

        if not daily_eod_df.empty:
            latest_row = daily_eod_df.iloc[-1]
            c_done = int(latest_row["Completed (≥1, Cum.)"])
            c_ip = int(latest_row["In Progress Only"])
            c_ns = int(latest_row["Not Started Yet"])
            c_crs = int(latest_row["Cumulative Courses"])

            st.success(
                f"**As of End of {latest_row['Date']}:** "
                f"**{c_done:,} / {tot_e:,}** unique employees completed (**{latest_row['% Employees Completed']:.2f}%**)  ·  "
                f"**{c_ip:,}** in progress only  ·  **{c_ns:,}** not started yet  ·  "
                f"**{c_crs:,}** cumulative courses completed"
                + (f"  ·  **Target Gap:** {max(0, int(tgt_emp) - c_done):,} employees" if tgt_emp > 0 else "")
            )

            dc1, dc2 = st.columns([1.3, 1])
            with dc1:
                st.download_button(
                    label="⬇️ Download Daily End-of-Day Report CSV",
                    data=daily_eod_df.to_csv(index=False).encode("utf-8"),
                    file_name="rsp_daily_eod_progress.csv",
                    mime="text/csv",
                    key="dl_daily_eod_csv",
                )
                st.dataframe(daily_eod_df, use_container_width=True, hide_index=True, height=260)
            with dc2:
                fig_eod = go.Figure()
                fig_eod.add_trace(
                    go.Bar(
                        x=daily_eod_df["Date"],
                        y=daily_eod_df["Courses Completed (Day)"],
                        name="Courses Completed (Day)",
                        marker_color="#0284c7",
                    )
                )
                fig_eod.add_trace(
                    go.Scatter(
                        x=daily_eod_df["Date"],
                        y=daily_eod_df["Completed (≥1, Cum.)"],
                        name="Unique Emp. Completed (Cum.)",
                        mode="lines+markers",
                        yaxis="y2",
                        line=dict(color="#0d9488", width=2.5),
                    )
                )
                fig_eod.update_layout(
                    height=305,
                    margin=dict(l=5, r=5, t=20, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    yaxis=dict(title="Courses / Day"),
                    yaxis2=dict(title="Cum. Unique Emp.", overlaying="y", side="right", showgrid=False),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_eod, use_container_width=True)

        st.divider()

    exec_table, exec_totals = compute_monthly_executive_summary(filtered, col_emp_id)

    if exec_totals:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        for widget, label, val in [
            (k1, "Courses Completed", f"{exec_totals['Courses Completed']:,}"),
            (k2, "Hours – Completed", f"{exec_totals['Hours – Completed Courses']:,.1f}"),
            (k3, "Hours – In-Progress", f"{exec_totals['Hours – In-Progress Courses']:,.1f}"),
            (k4, "Total Learning Hours", f"{exec_totals['Total Learning Hours']:,.1f}"),
            (k5, "Employees Learning", f"{exec_totals['Employees Learning']:,}"),
            (k6, "Completed ≥1 Course", f"{exec_totals['Employees Completing ≥1 Course']:,}"),
        ]:
            with widget:
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-value">{val}</div></div>',
                    unsafe_allow_html=True,
                )

        st.write("")
        st.subheader("Monthly Learning Performance Summary")

        # Add clean Total row (with true unique employee counts, NOT summed!)
        total_row = pd.DataFrame(
            [
                {
                    "Month": "Total",
                    "Courses Completed": exec_totals["Courses Completed"],
                    "Hours – Completed Courses": exec_totals["Hours – Completed Courses"],
                    "Hours – In-Progress Courses": exec_totals["Hours – In-Progress Courses"],
                    "Total Learning Hours": exec_totals["Total Learning Hours"],
                    "Employees Learning": exec_totals["Employees Learning"],
                    "Employees Completing ≥1 Course": exec_totals["Employees Completing ≥1 Course"],
                    "Cumulative Courses": exec_totals["Courses Completed"],
                    "Cumulative Learning Hours": exec_totals["Total Learning Hours"],
                }
            ]
        )
        export_exec = pd.concat([exec_table, total_row], ignore_index=True)

        st.download_button(
            label="⬇️ Download Monthly Executive Summary CSV",
            data=export_exec.to_csv(index=False).encode("utf-8"),
            file_name="rsp_monthly_learning_summary.csv",
            mime="text/csv",
        )

        st.dataframe(
            export_exec,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Courses Completed": st.column_config.NumberColumn(format="%d"),
                "Hours – Completed Courses": st.column_config.NumberColumn(format="%.1f"),
                "Hours – In-Progress Courses": st.column_config.NumberColumn(format="%.1f"),
                "Total Learning Hours": st.column_config.NumberColumn(format="%.1f"),
                "Employees Learning": st.column_config.NumberColumn(format="%d"),
                "Employees Completing ≥1 Course": st.column_config.NumberColumn(format="%d"),
                "Cumulative Courses": st.column_config.NumberColumn(format="%d"),
                "Cumulative Learning Hours": st.column_config.NumberColumn(format="%.1f"),
            },
        )

        with st.expander("How these numbers are counted"):
            st.markdown(
                """
                * **Completed course:** Full `Content_Duration`, credited to the month of **`Completed_On`**.
                * **In-progress course:** `Content_Duration × Content_Progress_Percentage`, credited to the month of **`Enrolled_On`**.
                * **Courses Completed** includes all content types (Course, Curated Program, External Content).
                * **Employees Learning** = unique employees who completed a course OR enrolled in a course with progress above 0% in that month.
                * **Total row** shows **true unique employees** across the whole period (not double-counted monthly sums).
                """
            )

        st.write("")
        # Side-by-side Executive Charts
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Monthly & Cumulative Learning Hours")
            fig_hrs = go.Figure()
            fig_hrs.add_trace(
                go.Bar(
                    x=exec_table["Month"],
                    y=exec_table["Hours – Completed Courses"],
                    name="Completed Hours",
                    marker_color="#0d9488",
                )
            )
            fig_hrs.add_trace(
                go.Bar(
                    x=exec_table["Month"],
                    y=exec_table["Hours – In-Progress Courses"],
                    name="In-Progress Hours",
                    marker_color="#f59e0b",
                )
            )
            fig_hrs.add_trace(
                go.Scatter(
                    x=exec_table["Month"],
                    y=exec_table["Cumulative Learning Hours"],
                    name="Cumulative Hours",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="#1e3a8a", width=2.5),
                )
            )
            fig_hrs.update_layout(
                barmode="stack",
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis=dict(title="Monthly Hours"),
                yaxis2=dict(title="Cumulative Hours", overlaying="y", side="right", showgrid=False),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_hrs, use_container_width=True)

        with c_right:
            st.subheader("Monthly & Cumulative Courses Completed")
            fig_crs = go.Figure()
            fig_crs.add_trace(
                go.Bar(
                    x=exec_table["Month"],
                    y=exec_table["Courses Completed"],
                    name="Courses Completed",
                    marker_color="#0284c7",
                )
            )
            fig_crs.add_trace(
                go.Scatter(
                    x=exec_table["Month"],
                    y=exec_table["Cumulative Courses"],
                    name="Cumulative Courses",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="#0f172a", width=2.5),
                )
            )
            fig_crs.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis=dict(title="Monthly Courses"),
                yaxis2=dict(title="Cumulative Courses", overlaying="y", side="right", showgrid=False),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_crs, use_container_width=True)

        # Second row: Employees Learning vs Completing >=1 Course + Status Donut
        c_emp, c_don = st.columns([1.4, 1])
        with c_emp:
            st.subheader("Employees Learning vs Completing ≥1 Course")
            fig_emp = go.Figure()
            fig_emp.add_trace(
                go.Bar(
                    x=exec_table["Month"],
                    y=exec_table["Employees Learning"],
                    name="Employees Learning",
                    marker_color="#1d4ed8",
                )
            )
            fig_emp.add_trace(
                go.Bar(
                    x=exec_table["Month"],
                    y=exec_table["Employees Completing ≥1 Course"],
                    name="Completing ≥1 Course",
                    marker_color="#14b8a6",
                )
            )
            fig_emp.update_layout(
                barmode="group",
                height=320,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis=dict(title="Unique Employees"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_emp, use_container_width=True)

        with c_don:
            st.subheader("Overall Course Status")
            status_counts = filtered["Clean_Status"].astype(str).value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig_donut = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.58,
                color="Status",
                color_discrete_map={
                    "Completed": "#14b8a6",
                    "In Progress": "#f59e0b",
                    "Not Started": "#64748b",
                    "Unknown": "#cbd5e1",
                    "Other": "#94a3b8",
                },
            )
            fig_donut.update_traces(textinfo="percent+label")
            fig_donut.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=20, b=10),
                showlegend=False,
                annotations=[
                    dict(text=f"<b>{len(filtered):,}</b><br>Total", x=0.5, y=0.5, font_size=14, showarrow=False)
                ],
            )
            st.plotly_chart(fig_donut, use_container_width=True)
    else:
        st.info("No date-stamped training records found for the current filter selection.")

    with st.expander("View Cleaned RSP Data Preview (first 200 rows)"):
        preview_cols = [c for c in filtered.columns if not c.startswith("_")]
        st.dataframe(filtered[preview_cols].head(200).astype(str), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: MONTH-WISE BENCHMARKS & EMPLOYEE PROGRESS % MATRIX
# ==============================================================================
with tab_benchmark:
    st.subheader("🎯 Custom Month-wise Benchmarks")
    st.caption(
        "Set a **different completed-course target for each month** (for example: Nov-2026 = 2, Dec-2026 = 3). "
        "Every employee is grouped strictly by **`Employee Id`** (1 employee = 1 row) and graded against that month's benchmark."
    )

    if not ordered_yms or not col_emp_id:
        st.info("Date columns (`Completed_On` / `Enrolled_On`) and `Employee Id` are required for monthly benchmarks.")
    else:
        default_bench_rows = [
            {"Month-Year": ym, "Target Completed Courses": 3 if ym.startswith("Dec") else 2}
            for ym in ordered_yms
        ]
        bench_init_df = pd.DataFrame(default_bench_rows)

        with st.expander("Edit Monthly Benchmark Targets (click to customize per month)", expanded=True):
            edited_bench = st.data_editor(
                bench_init_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Month-Year": st.column_config.TextColumn("Month-Year", disabled=True),
                    "Target Completed Courses": st.column_config.NumberColumn(
                        "Target Courses (Benchmark)",
                        min_value=1,
                        max_value=50,
                        step=1,
                    ),
                },
                key="monthly_benchmark_editor",
            )
        bench_map = dict(zip(edited_bench["Month-Year"], edited_bench["Target Completed Courses"]))

        focus_month = st.selectbox("Select Month to Evaluate Employees", ordered_yms, index=0)
        month_target = int(bench_map.get(focus_month, 2))
        month_df = filtered[filtered["Activity_YM"] == focus_month]

        if month_df.empty:
            st.warning(f"No records found for **{focus_month}** with the current sidebar filters.")
        else:
            info_cols = [c for c in [col_name, meta["col_desig"], meta["col_group"], meta["col_phone"], meta["col_email"]] if c]
            agg_dict = {c: (c, "first") for c in info_cols}
            agg_dict.update(
                {
                    "Completed": ("_is_completed", "sum"),
                    "In_Progress": ("_is_in_progress", "sum"),
                    "Not_Started": ("_is_not_started", "sum"),
                    "Total_Records": ("_is_completed", "size"),
                    "Avg_Progress": ("Clean_Progress", "mean"),
                }
            )
            emp_month = month_df.groupby(col_emp_id, dropna=False, as_index=False).agg(**agg_dict)
            emp_month["Avg_Progress"] = emp_month["Avg_Progress"].round(1)
            emp_month["Benchmark"] = month_target
            emp_month["Shortfall"] = (month_target - emp_month["Completed"]).clip(lower=0)

            emp_month["Benchmark_Status"] = "🔴 Action Required"
            emp_month.loc[emp_month["Completed"] > 0, "Benchmark_Status"] = "⚠️ Below Target"
            emp_month.loc[emp_month["Completed"] >= month_target, "Benchmark_Status"] = "✅ Target Met"

            met_cnt = int((emp_month["Benchmark_Status"] == "✅ Target Met").sum())
            below_cnt = int((emp_month["Benchmark_Status"] == "⚠️ Below Target").sum())
            action_cnt = int((emp_month["Benchmark_Status"] == "🔴 Action Required").sum())

            b1, b2, b3, b4 = st.columns(4)
            for w, lbl, val in [
                (b1, f"{focus_month} Benchmark", f"{month_target} courses"),
                (b2, "✅ Target Met", f"{met_cnt:,}"),
                (b3, "⚠️ Below Target", f"{below_cnt:,}"),
                (b4, "🔴 Action Required", f"{action_cnt:,}"),
            ]:
                with w:
                    st.markdown(
                        f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                        f'<div class="kpi-value">{val}</div></div>',
                        unsafe_allow_html=True,
                    )

            st.write("")
            sel_grade = st.multiselect(
                "Filter Benchmark Status",
                ["🔴 Action Required", "⚠️ Below Target", "✅ Target Met"],
                default=[],
            )
            view_bench = emp_month[emp_month["Benchmark_Status"].isin(sel_grade)] if sel_grade else emp_month
            view_bench = view_bench.sort_values(by=["Shortfall", "Avg_Progress"], ascending=[False, True])

            st.download_button(
                label=f"⬇️ Download {focus_month} Benchmark Report CSV",
                data=view_bench.to_csv(index=False).encode("utf-8"),
                file_name=f"rsp_benchmark_{focus_month}.csv",
                mime="text/csv",
            )

            st.dataframe(
                view_bench,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Avg_Progress": st.column_config.ProgressColumn("Avg Progress %", format="%.1f%%", min_value=0, max_value=100),
                    "In_Progress": "In Progress",
                    "Not_Started": "Not Started",
                    "Total_Records": "Total",
                    "Benchmark_Status": "Status vs Target",
                },
            )

        # ---- Month-wise Employee Progress % Matrix ----
        st.write("")
        st.subheader("📈 Employee Month-wise Progress % Matrix")
        st.caption(
            "Track every employee's average course progress percentage side-by-side across months "
            "(e.g., **Oct-2026: 45%**, **Nov-2026: 5%**, **Dec-2026: 25%**). Blank cells mean no activity in that month."
        )

        chrono_yms = (
            df[["Activity_YM_Sort", "Activity_YM"]]
            .dropna()
            .drop_duplicates()
            .sort_values("Activity_YM_Sort", ascending=True)["Activity_YM"]
            .tolist()
        )
        valid_prog_df = filtered.dropna(subset=["Activity_YM", col_emp_id])
        if valid_prog_df.empty or not chrono_yms:
            st.info("Need `Employee Id`, dates, and `Content_Progress_Percentage` to build the month-wise matrix.")
        else:
            m_info_cols = [c for c in [col_name, meta["col_desig"], meta["col_group"]] if c]
            m_agg = {c: (c, "first") for c in m_info_cols}
            m_agg["Overall_Avg_%"] = ("Clean_Progress", "mean")
            emp_base = valid_prog_df.groupby(col_emp_id, dropna=False, as_index=False).agg(**m_agg)
            emp_base["Overall_Avg_%"] = emp_base["Overall_Avg_%"].round(1)

            piv = valid_prog_df.pivot_table(
                index=col_emp_id,
                columns="Activity_YM",
                values="Clean_Progress",
                aggfunc="mean",
                observed=True,
            ).round(1)
            present_months = [m for m in chrono_yms if m in piv.columns]
            piv = piv[present_months].reset_index()
            matrix_df = emp_base.merge(piv, on=col_emp_id, how="left")

            m_search = st.text_input(
                "Search Employee for Month-wise % Trend",
                placeholder="Type Employee ID or Name (e.g. RSP101)...",
                key="matrix_emp_search",
            )
            view_matrix = matrix_df
            if m_search.strip():
                mq = m_search.strip().lower()
                mm = view_matrix[col_emp_id].astype(str).str.lower().str.contains(mq, na=False)
                if col_name:
                    mm = mm | view_matrix[col_name].astype(str).str.lower().str.contains(mq, na=False)
                view_matrix = view_matrix[mm]

            if len(view_matrix) == 1 and present_months:
                emp_row = view_matrix.iloc[0]
                emp_label = f"{emp_row[col_emp_id]}" + (f" — {emp_row[col_name]}" if col_name and pd.notna(emp_row[col_name]) else "")
                trend_vals = [emp_row[m] if pd.notna(emp_row[m]) else None for m in present_months]
                fig_emp_t = go.Figure()
                fig_emp_t.add_trace(
                    go.Scatter(
                        x=present_months,
                        y=trend_vals,
                        mode="lines+markers+text",
                        text=[f"{v:.1f}%" if v is not None else "" for v in trend_vals],
                        textposition="top center",
                        line=dict(color="#0d9488", width=3),
                        marker=dict(size=9),
                        connectgaps=False,
                    )
                )
                fig_emp_t.update_layout(
                    title=f"Monthly Progress % Journey: {emp_label}",
                    height=260,
                    margin=dict(l=10, r=10, t=40, b=10),
                    yaxis=dict(title="Avg Progress %", range=[0, 110]),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_emp_t, use_container_width=True)

            col_cfg = {
                "Overall_Avg_%": st.column_config.ProgressColumn("Overall Avg %", format="%.1f%%", min_value=0, max_value=100)
            }
            for m in present_months:
                col_cfg[m] = st.column_config.NumberColumn(m, format="%.1f%%")

            st.download_button(
                label="⬇️ Download Month-wise Progress % Matrix CSV",
                data=view_matrix.to_csv(index=False).encode("utf-8"),
                file_name="rsp_monthwise_progress_matrix.csv",
                mime="text/csv",
            )
            st.dataframe(
                view_matrix.sort_values("Overall_Avg_%", ascending=False, na_position="last"),
                use_container_width=True,
                hide_index=True,
                column_config=col_cfg,
            )

# ==============================================================================
# TAB 3: EMPLOYEE FOLLOW-UP & CALLING LIST
# ==============================================================================
with tab_followup:
    st.subheader("📞 Employee Follow-Up & Calling List")
    st.caption(
        "Separate list of **Not Started** and **In Progress** course records — filter by **month**, **status**, "
        "or **individual employee** so your team can call/email and ask why learning is pending."
    )

    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    with f1:
        fu_status = st.radio(
            "Follow-Up Status",
            ["Not Started Only", "In Progress Only", "Both Pending"],
            horizontal=False,
        )
    with f2:
        month_opts = ["All Months"] + ordered_yms
        fu_month = st.selectbox("Follow-Up Month", month_opts, index=0)
    with f3:
        fu_search = st.text_input(
            "Search Specific Employee or Course",
            placeholder="Type Employee ID, Name, or Course...",
        )

    if fu_status == "Not Started Only":
        pending_df = filtered[filtered["_is_not_started"] == 1]
    elif fu_status == "In Progress Only":
        pending_df = filtered[filtered["_is_in_progress"] == 1]
    else:
        pending_df = filtered[filtered["_is_completed"] == 0]

    if fu_month != "All Months":
        pending_df = pending_df[pending_df["Activity_YM"] == fu_month]

    if fu_search.strip():
        q = fu_search.strip().lower()
        m_q = pd.Series(False, index=pending_df.index)
        for search_col in [col_emp_id, col_name, meta["col_course"]]:
            if search_col:
                m_q = m_q | pending_df[search_col].astype(str).str.lower().str.contains(q, na=False)
        pending_df = pending_df[m_q]

    pending_emp_cnt = int(pending_df[col_emp_id].nunique(dropna=True)) if col_emp_id else 0
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Pending Course Records</div>'
            f'<div class="kpi-value">{len(pending_df):,}</div></div>',
            unsafe_allow_html=True,
        )
    with c_p2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Employees to Follow Up</div>'
            f'<div class="kpi-value">{pending_emp_cnt:,}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    display_cols = [
        c
        for c in [
            "Activity_YM",
            col_emp_id,
            col_name,
            meta["col_desig"],
            meta["col_group"],
            meta["col_phone"],
            meta["col_email"],
            meta["col_course"],
            "Clean_Status",
            "Clean_Progress",
            meta["col_enrolled"],
            "Days_Since_Enrolled",
        ]
        if c and c in pending_df.columns
    ]

    export_df = pending_df[display_cols]
    if "Days_Since_Enrolled" in export_df.columns:
        export_df = export_df.sort_values("Days_Since_Enrolled", ascending=False)

    st.download_button(
        label="⬇️ Download Calling / Follow-Up List CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="rsp_followup_calling_list.csv",
        mime="text/csv",
    )

    st.dataframe(
        export_df.head(5000),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Activity_YM": "Month-Year",
            "Clean_Status": "Status",
            "Clean_Progress": st.column_config.ProgressColumn("Progress %", format="%.1f%%", min_value=0, max_value=100),
            "Days_Since_Enrolled": "Days Pending",
        },
    )
    if len(export_df) > 5000:
        st.caption("Showing top 5,000 rows in browser for speed — use the **Download CSV** button for all rows.")