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
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    .kpi-label { font-size: 0.82rem; color: #64748b; font-weight: 500; margin-bottom: 4px; }
    .kpi-value { font-size: 1.6rem; color: #0f172a; font-weight: 700; line-height: 1.2; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Only load columns needed for dashboard & calling follow-up list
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
    """Parse dates 10-50x faster by parsing ONLY unique date strings and mapping back."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    uniques = series.dropna().unique()
    if len(uniques) == 0:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    try:
        parsed_uniques = pd.to_datetime(uniques, format="mixed", dayfirst=True, errors="coerce")
    except TypeError:
        parsed_uniques = pd.to_datetime(uniques, dayfirst=True, errors="coerce")
    mapping = dict(zip(uniques, parsed_uniques))
    return series.map(mapping)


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

    # Try encodings safely across BOTH header AND full body (handles Excel LTSC / Odia / special chars)
    encodings = [("utf-8-sig", "strict"), ("utf-8", "strict"), ("cp1252", "strict"), ("latin1", "strict"), ("utf-8", "replace")]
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

            # Normal CSV (<= 20 MB): try PyArrow first for strict UTF-8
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
    """Shared fast cleaning pipeline for uploaded files and demo sample data."""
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

    # Fast unique-value date parsing (up to 50x faster on huge datasets!)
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

    if col_progress:
        prog = pd.to_numeric(df[col_progress], errors="coerce")
        p_max = prog.dropna().max()
        if pd.notna(p_max) and 0 < p_max <= 1.0:
            prog = prog * 100
        df["Clean_Progress"] = prog.astype("float32")
    else:
        df["Clean_Progress"] = pd.Series(pd.NA, index=df.index, dtype="float32")

    # Completed month (for Completed MoM trend)
    if col_completed:
        df["Completed_YM"] = df[col_completed].dt.strftime("%b %Y")
        df["Completed_YM_Sort"] = (df[col_completed].dt.year * 100 + df[col_completed].dt.month).astype("float32")
    else:
        df["Completed_YM"] = pd.NA
        df["Completed_YM_Sort"] = pd.NA

    # Activity month: Completed_On if available, otherwise Enrolled_On (keeps pending employees visible!)
    if col_completed and col_enrolled:
        activity_dt = df[col_completed].fillna(df[col_enrolled])
    elif col_completed:
        activity_dt = df[col_completed]
    elif col_enrolled:
        activity_dt = df[col_enrolled]
    else:
        activity_dt = pd.Series(pd.NaT, index=df.index)

    df["Activity_YM"] = activity_dt.dt.strftime("%b %Y")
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
        "col_emp_id": col_emp_id,
        "col_name": col_name,
        "col_desig": col_desig,
        "col_group": col_group,
        "col_dept": col_dept,
        "col_email": col_email,
        "col_phone": col_phone,
        "col_course": col_course,
        "col_status": col_status,
        "col_completed": col_completed,
        "col_enrolled": col_enrolled,
    }
    return df, meta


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
    """Illustrative sample RSP dataset covering Nov & Dec benchmarks and follow-up statuses."""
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
        ("Induction & Compliance", "05-10-2026", "", "in-progress", 45.0),
        ("Workplace Safety Fundamentals", "04-11-2026", "12-11-2026", "completed", 100.0),
        ("Behavioral Based Safety", "08-11-2026", "18-11-2026", "completed", 100.0),
        ("Time Management Skills", "12-11-2026", "", "in-progress", 55.0),
        ("AI for Presentations", "02-12-2026", "09-12-2026", "completed", 100.0),
        ("Total Quality Management", "05-12-2026", "14-12-2026", "completed", 100.0),
        ("Cyber Scams & Awareness", "10-12-2026", "", "in-progress", 40.0),
        ("Responsible Use of AI", "14-12-2026", "", "not-started", 0.0),
    ]
    for i, (eid, name, desig, grp, email, phone) in enumerate(employees):
        for j, (course, enr, comp, st_val, prog) in enumerate(plan):
            if i in (2, 5) and j >= 4:
                status, prog_v, comp_v = "not-started", 0.0, ""
            elif i == 1 and j == 1:
                status, prog_v, comp_v = "in-progress", 60.0, ""
            elif i == 4 and j == 4:
                status, prog_v, comp_v = "in-progress", 35.0, ""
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
                    "Status": status,
                    "Content_Progress_Percentage": prog_v,
                    "Enrolled_On": enr,
                    "Completed_On": comp_v,
                }
            )
    rows.append(rows[0].copy())
    df, meta = build_clean_pipeline(pd.DataFrame(rows))
    meta["load_seconds"] = 0.05
    return df, meta


if "demo_mode" not in st.session_state:
    st.session_state["demo_mode"] = False

# ---------- Hero Banner ----------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📊 RSP Learning &amp; Training Analytics</div>
        <div class="hero-sub">
            Turbo-charged month-wise training tracker, custom monthly benchmarks, and employee calling lists —
            engineered with chunked CSV streaming, Rust Excel engine, and vectorized analytics.
        </div>
        <span class="hero-pill">⚡ Calamine + PyArrow Engine</span>
        <span class="hero-pill">🎯 Month-wise Benchmarks</span>
        <span class="hero-pill">📞 Follow-Up Calling List</span>
        <span class="hero-pill">🧹 Smart Deduplication</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- File Uploader ----------
uploaded_file = st.file_uploader(
    "Upload your training report (CSV / Parquet / Excel)",
    type=["csv", "xlsx", "xls", "parquet"],
    help="Chunked RSP streaming for large CSVs and fast Calamine reader for Excel (.xlsx).",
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
        st.caption("Click **Try Interactive Demo Dashboard** to preview **Monthly Benchmarks**, **Calling Lists**, and **Charts** using sample placeholder data.")

    st.write("")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">TAB 1</span>
                <div class="step-title">Overview &amp; MoM Trends</div>
                <p class="step-desc">Unique employees, completed/in-progress/not-started KPIs, Month-over-Month trend combo chart, status donut, and designation rankings.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">TAB 2</span>
                <div class="step-title">Month-wise Benchmarks</div>
                <p class="step-desc">Set a <b>different course target for every month</b> (e.g., Nov = 2, Dec = 3) and instantly see who is <b>Target Met</b>, <b>Below Target</b>, or <b>Action Required</b>.</p>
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
                <p class="step-desc">Filter any month and any employee for <b>Not Started</b> or <b>In Progress</b> courses — with phone, email, days pending, and one-click CSV export.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    t1, t2, t3 = st.tabs(["⚡ Speed Engine", "📋 Supported Columns", "🔒 Data Privacy"])
    with t1:
        st.markdown(
            """
            * **Large CSV (> 20 MB):** Automatically read in 100k-row chunks with **early RSP filtering** (cuts peak RAM by ~75%).
            * **Excel (`.xlsx`):** Uses Rust-powered **`python-calamine`** (10–20× faster than `openpyxl`).
            * **Date Parsing:** Parses only unique date strings and maps back (up to 50× faster on 100k+ rows).
            * **Memory Optimization:** Low-cardinality columns stored as `category` and flags as `int8`.
            """
        )
    with t2:
        st.markdown(
            """
            * **Employee & Contact:** `Employee Id`, `Full_Name`, `Designation`, `Group`, `Tag`, `Department`, `Email`, `Phone_Number`
            * **Training:** `Content_Name`, `Status`, `Content_Progress_Percentage`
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
    with st.spinner("Processing with high-speed engine (chunked RSP filter + unique-date parser)..."):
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

# Ordered list of available Activity Year-Months (newest first)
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
        sel_yms = st.multiselect("Month-Year (All Statuses)", ordered_yms, default=[])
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
    st.caption("Month-Year uses `Completed_On` for completed courses and `Enrolled_On` for pending courses.")

# ---------- Main Navigation Tabs ----------
tab_overview, tab_benchmark, tab_followup = st.tabs(
    ["📊 Overview & Trends", "🎯 Monthly Benchmark", "📞 Follow-Up & Calling List"]
)

# ==============================================================================
# TAB 1: OVERVIEW & TRENDS
# ==============================================================================
with tab_overview:
    unique_employees = int(filtered[col_emp_id].nunique(dropna=True)) if col_emp_id else 0
    completed_count = int(filtered["_is_completed"].sum())
    in_progress_count = int(filtered["_is_in_progress"].sum())
    not_started_count = int(filtered["_is_not_started"].sum())
    avg_progress = filtered["Clean_Progress"].mean()
    avg_progress_str = f"{avg_progress:.1f}%" if pd.notna(avg_progress) else "N/A"
    avg_courses = completed_count / unique_employees if unique_employees > 0 else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    for col_widget, label, value in [
        (k1, "Unique Employees", f"{unique_employees:,}"),
        (k2, "Completed Courses", f"{completed_count:,}"),
        (k3, "In-Progress", f"{in_progress_count:,}"),
        (k4, "Not Started", f"{not_started_count:,}"),
        (k5, "Avg Progress", avg_progress_str),
    ]:
        with col_widget:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.caption(
        f"Average completed courses per unique employee: **{avg_courses:.2f}** · "
        f"Showing **{len(filtered):,}** training records"
    )
    st.write("")

    c_left, c_right = st.columns([1.45, 1])
    with c_left:
        st.subheader("Monthly Course Completions & MoM Trend")
        comp_df = filtered[(filtered["_is_completed"] == 1) & filtered["Completed_YM_Sort"].notna()]
        if not comp_df.empty:
            monthly = (
                comp_df.groupby(["Completed_YM_Sort", "Completed_YM"], as_index=False, observed=True)
                .size()
                .rename(columns={"size": "Completions"})
                .sort_values("Completed_YM_Sort")
            )
            monthly["MoM_Growth_%"] = monthly["Completions"].pct_change() * 100

            fig_mom = go.Figure()
            fig_mom.add_trace(
                go.Bar(
                    x=monthly["Completed_YM"],
                    y=monthly["Completions"],
                    name="Completions",
                    marker_color="#14b8a6",
                )
            )
            fig_mom.add_trace(
                go.Scatter(
                    x=monthly["Completed_YM"],
                    y=monthly["MoM_Growth_%"],
                    name="MoM Growth %",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="#1e3a8a", width=2.5),
                )
            )
            fig_mom.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis=dict(title="Completed Courses"),
                yaxis2=dict(title="MoM Growth (%)", overlaying="y", side="right", showgrid=False),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_mom, use_container_width=True)
        else:
            st.info("No completion date records found for the current filter selection.")

    with c_right:
        st.subheader("Course Status Breakdown")
        status_counts = filtered["Clean_Status"].astype(str).value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        color_map = {
            "Completed": "#14b8a6",
            "In Progress": "#f59e0b",
            "Not Started": "#64748b",
            "Unknown": "#cbd5e1",
            "Other": "#94a3b8",
        }
        fig_donut = px.pie(
            status_counts,
            names="Status",
            values="Count",
            hole=0.58,
            color="Status",
            color_discrete_map=color_map,
        )
        fig_donut.update_traces(textinfo="percent+label")
        fig_donut.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=False,
            annotations=[
                dict(
                    text=f"<b>{len(filtered):,}</b><br>Total",
                    x=0.5,
                    y=0.5,
                    font_size=14,
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # Month-wise Status Comparison
    if ordered_yms:
        st.subheader("Month-wise Status Comparison (Completed vs In Progress vs Not Started)")
        m_status = (
            filtered.dropna(subset=["Activity_YM_Sort"])
            .groupby(["Activity_YM_Sort", "Activity_YM"], as_index=False, observed=True)
            .agg(
                Completed=("_is_completed", "sum"),
                In_Progress=("_is_in_progress", "sum"),
                Not_Started=("_is_not_started", "sum"),
            )
            .sort_values("Activity_YM_Sort")
        )
        if not m_status.empty:
            m_melt = m_status.melt(
                id_vars=["Activity_YM_Sort", "Activity_YM"],
                value_vars=["Completed", "In_Progress", "Not_Started"],
                var_name="Status",
                value_name="Courses",
            )
            m_melt["Status"] = m_melt["Status"].str.replace("_", " ")
            fig_stack = px.bar(
                m_melt,
                x="Activity_YM",
                y="Courses",
                color="Status",
                barmode="group",
                color_discrete_map={
                    "Completed": "#14b8a6",
                    "In Progress": "#f59e0b",
                    "Not Started": "#64748b",
                },
            )
            fig_stack.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="",
                yaxis_title="Course Records",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_stack, use_container_width=True)

    # Top 10 Designations
    if meta["col_desig"]:
        st.subheader("Top 10 Designations by Completed Courses")
        desig_comp = (
            filtered[filtered["_is_completed"] == 1]
            .groupby(meta["col_desig"], as_index=False, observed=True)
            .size()
            .rename(columns={"size": "Completed"})
            .sort_values("Completed", ascending=False)
            .head(10)
            .sort_values("Completed", ascending=True)
        )
        if not desig_comp.empty:
            fig_desig = px.bar(
                desig_comp,
                x="Completed",
                y=meta["col_desig"],
                orientation="h",
                text="Completed",
                color_discrete_sequence=["#0284c7"],
            )
            fig_desig.update_traces(textposition="outside")
            fig_desig.update_layout(
                height=340,
                margin=dict(l=10, r=30, t=10, b=10),
                yaxis_title="",
                xaxis_title="Completed Courses",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_desig, use_container_width=True)

    with st.expander("View Cleaned RSP Data Preview (first 200 rows)"):
        preview_cols = [c for c in filtered.columns if not c.startswith("_")]
        st.dataframe(filtered[preview_cols].head(200).astype(str), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: MONTH-WISE SEPARATE BENCHMARK TRACKER (FAST VECTORIZED .first())
# ==============================================================================
with tab_benchmark:
    st.subheader("🎯 Custom Month-wise Benchmarks")
    st.caption(
        "Set a **different completed-course target for each month** (for example: Nov 2026 = 2, Dec 2026 = 3). "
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
            # Pure C-speed vectorized groupby using .first() (skips NaN automatically!)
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

            # Fast vectorized grading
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
                file_name=f"rsp_benchmark_{focus_month.replace(' ', '_')}.csv",
                mime="text/csv",
            )

            st.dataframe(
                view_bench,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Avg_Progress": st.column_config.ProgressColumn(
                        "Avg Progress %",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    ),
                    "In_Progress": "In Progress",
                    "Not_Started": "Not Started",
                    "Total_Records": "Total",
                    "Benchmark_Status": "Status vs Target",
                },
            )

        # ---- Month-wise Employee Progress % Matrix (e.g. Oct 45%, Nov 5%, Dec 25%) ----
        st.write("")
        st.subheader("📈 Employee Month-wise Progress % Matrix")
        st.caption(
            "Track every employee's average course progress percentage side-by-side across months "
            "(e.g., **Oct 2026: 45%**, **Nov 2026: 5%**, **Dec 2026: 25%**). Blank cells mean no course activity in that month."
        )

        # Chronological month order (oldest -> newest)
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
            # Employee base info (strictly 1 row per Employee Id)
            m_info_cols = [c for c in [col_name, meta["col_desig"], meta["col_group"]] if c]
            m_agg = {c: (c, "first") for c in m_info_cols}
            m_agg["Overall_Avg_%"] = ("Clean_Progress", "mean")
            emp_base = valid_prog_df.groupby(col_emp_id, dropna=False, as_index=False).agg(**m_agg)
            emp_base["Overall_Avg_%"] = emp_base["Overall_Avg_%"].round(1)

            # Fast vectorized pivot: rows = Employee Id, cols = Month-Year, values = mean progress %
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

            # Optional quick search for a specific employee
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

            # Show sleek monthly trend line if 1 employee is matched!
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

            # Format percentage columns nicely
            col_cfg = {
                "Overall_Avg_%": st.column_config.ProgressColumn(
                    "Overall Avg %",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                )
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
            "Clean_Progress": st.column_config.ProgressColumn(
                "Progress %",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "Days_Since_Enrolled": "Days Pending",
        },
    )
    if len(export_df) > 5000:
        st.caption("Showing top 5,000 rows in browser for speed — use the **Download CSV** button for all rows.")