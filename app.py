import io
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
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.16);
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 1.0rem;
        color: #e2e8f0;
        margin: 0 0 1rem 0;
        max-width: 780px;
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
    .kpi-value { font-size: 1.65rem; color: #0f172a; font-weight: 700; line-height: 1.2; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Only load columns needed for the dashboard (cuts RAM & load time drastically)
NEEDED_KEYWORDS = (
    "tag",
    "employee id",
    "full_name",
    "full name",
    "employee name",
    "designation",
    "group",
    "department",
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


def vectorized_normalize_status(series: pd.Series) -> pd.Series:
    """Fast vectorized status normalization (no slow row-by-row .apply)."""
    s = series.astype(str).str.strip().str.lower()
    out = pd.Series("Other", index=series.index)
    out[s.isin({"completed", "complete", "done", "finished", "pass"})] = "Completed"
    out[s.str.contains("progress", na=False) | s.isin({"ongoing", "started", "active"})] = "In Progress"
    out[s.str.contains("not", na=False) | s.isin({"pending", "enrolled", "nan", "none", ""})] = "Not Started"
    return out


def build_clean_pipeline(df: pd.DataFrame):
    """Shared cleaning pipeline for both uploaded files and demo sample data."""
    original_rows = len(df)
    df.columns = [str(c).strip() for c in df.columns]
    cols = df.columns.tolist()

    col_tag = find_col(cols, ["Tag"])
    col_emp_id = find_col(cols, ["Employee Id", "Employee ID", "Organization Employee Id"])
    col_name = find_col(cols, ["Full_Name", "Full Name", "Employee Name"])
    col_desig = find_col(cols, ["Designation"])
    col_group = find_col(cols, ["Group"])
    col_dept = find_col(cols, ["Department"])
    col_course = find_col(cols, ["Content_Name", "Course Name", "Course"])
    col_status = find_col(cols, ["Status", "Course Status"])
    col_progress = find_col(cols, ["Content_Progress_Percentage", "Progress Percentage", "Progress"])
    col_enrolled = find_col(cols, ["Enrolled_On", "Enrolled On", "Enrollment Date"])
    col_completed = find_col(cols, ["Completed_On", "Completed On", "Completion Date"])

    rsp_filtered = False
    if col_tag:
        mask = df[col_tag].astype(str).str.strip().str.upper() == "RSP"
        if mask.any():
            df = df.loc[mask].copy()
            rsp_filtered = True

    if col_emp_id:
        s = df[col_emp_id].astype(str).str.strip().str.upper()
        df[col_emp_id] = s.mask(s.isin(["NAN", "NONE", ""]))

    if col_name:
        s = df[col_name].astype(str).str.strip().str.title()
        df[col_name] = s.mask(s.isin(["Nan", "None", ""]))

    if col_desig:
        s = df[col_desig].astype(str).str.strip().str.title()
        df[col_desig] = s.mask(s.isin(["Nan", "None", ""]), "Unspecified")

    if col_group:
        s = df[col_group].astype(str).str.strip()
        df[col_group] = s.mask(s.isin(["nan", "None", ""]), "Unspecified")

    if col_course:
        df[col_course] = df[col_course].astype(str).str.strip()

    if col_enrolled:
        df[col_enrolled] = pd.to_datetime(df[col_enrolled], errors="coerce", dayfirst=True)
    if col_completed:
        df[col_completed] = pd.to_datetime(df[col_completed], errors="coerce", dayfirst=True)

    dedup_subset = [c for c in [col_emp_id, col_course, col_enrolled] if c is not None]
    before_dedup = len(df)
    if dedup_subset:
        df = df.drop_duplicates(subset=dedup_subset, keep="first")
    duplicates_removed = before_dedup - len(df)

    if col_status:
        df["Clean_Status"] = vectorized_normalize_status(df[col_status])
    else:
        df["Clean_Status"] = "Unknown"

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
        df["Clean_Progress"] = pd.NA

    if col_completed:
        df["Completed_Year"] = df[col_completed].dt.year
        df["Completed_Month"] = df[col_completed].dt.strftime("%b")
        df["Year_Month"] = df[col_completed].dt.strftime("%b %Y")
        df["Year_Month_Sort"] = df[col_completed].dt.year * 100 + df[col_completed].dt.month
    else:
        df["Completed_Year"] = pd.NA
        df["Completed_Month"] = pd.NA
        df["Year_Month"] = pd.NA
        df["Year_Month_Sort"] = pd.NA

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
        "col_course": col_course,
        "col_status": col_status,
        "col_completed": col_completed,
        "col_enrolled": col_enrolled,
    }
    return df, meta


@st.cache_data(show_spinner=False, ttl=3600, max_entries=3)
def load_and_clean_data(file_bytes: bytes, file_name: str):
    lower_name = file_name.lower()
    buf = io.BytesIO(file_bytes)

    if lower_name.endswith(".csv"):
        try:
            df = pd.read_csv(buf, usecols=is_needed_col, low_memory=False)
        except UnicodeDecodeError:
            buf.seek(0)
            df = pd.read_csv(buf, usecols=is_needed_col, encoding="latin1", low_memory=False)
    elif lower_name.endswith(".parquet"):
        df = pd.read_parquet(buf)
        keep = [c for c in df.columns if is_needed_col(c)]
        if keep:
            df = df[keep]
    else:
        df = pd.read_excel(buf, usecols=is_needed_col)

    return build_clean_pipeline(df)


@st.cache_data(show_spinner=False)
def generate_demo_data():
    """Illustrative sample RSP dataset so visitors can preview interactivity without uploading a file."""
    rows = []
    employees = [
        ("RSP101", "Employee A", "Junior Engineer", "Group B"),
        ("RSP102", "Employee B", "Assistant Manager", "Group A"),
        ("RSP103", "Employee C", "Junior Engineering Associate", "Group C"),
        ("RSP104", "Employee D", "Senior Manager", "Group A"),
        ("RSP105", "Employee E", "Engineering Associate", "Group C"),
        ("RSP106", "Employee F", "Section Officer", "Group B"),
        ("RSP107", "Employee G", "Technical Associate", "Group C"),
        ("RSP108", "Employee H", "General Manager", "Group A"),
    ]
    courses = [
        "Workplace Safety Fundamentals",
        "AI for Presentations",
        "Total Quality Management",
        "Cyber Scams & Awareness",
        "Behavioral Based Safety",
        "Time Management Skills",
    ]
    months = [
        ("15-01-2026", "20-01-2026"),
        ("10-02-2026", "18-02-2026"),
        ("05-03-2026", "14-03-2026"),
        ("12-04-2026", "22-04-2026"),
        ("08-05-2026", "19-05-2026"),
        ("11-06-2026", "24-06-2026"),
    ]
    for i, (eid, name, desig, grp) in enumerate(employees):
        for j, course in enumerate(courses):
            enr, comp = months[(i + j) % len(months)]
            if (i + j) % 7 == 0:
                status, prog, comp_dt = "in-progress", 55.0, ""
            elif (i + j) % 9 == 0:
                status, prog, comp_dt = "not-started", 0.0, ""
            else:
                status, prog, comp_dt = "completed", 100.0, comp
            rows.append(
                {
                    "Employee Id": eid,
                    "Full_Name": name,
                    "Designation": desig,
                    "Group": grp,
                    "Tag": "RSP",
                    "Content_Name": course,
                    "Status": status,
                    "Content_Progress_Percentage": prog,
                    "Enrolled_On": enr,
                    "Completed_On": comp_dt,
                }
            )
    # Add 2 intentional exact duplicates to demonstrate auto-deduplication
    rows.append(rows[0].copy())
    rows.append(rows[1].copy())
    return build_clean_pipeline(pd.DataFrame(rows))


# Manage Demo Mode state
if "demo_mode" not in st.session_state:
    st.session_state["demo_mode"] = False

# ---------- Hero Banner (Always Clean & Executive) ----------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📊 RSP Learning &amp; Training Analytics</div>
        <div class="hero-sub">
            Transform raw training reports into clean, executive-ready insights in seconds —
            zero manual Excel cleanup, zero formula errors, automatic RSP filtering.
        </div>
        <span class="hero-pill">⚡ Fast CSV &amp; Parquet Engine</span>
        <span class="hero-pill">🧹 Smart Deduplication</span>
        <span class="hero-pill">📈 MoM Growth Trends</span>
        <span class="hero-pill">⬇️ Clean CSV Export</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- File Uploader ----------
uploaded_file = st.file_uploader(
    "Upload your training report (CSV recommended for fastest speed)",
    type=["csv", "xlsx", "xls", "parquet"],
    help="No code changes required — upload ConsumptionReport.csv, RSP_Clean_Data.csv, or RSP_Training_Clean.xlsx.",
)

if uploaded_file is not None:
    st.session_state["demo_mode"] = False

# ---------- Interactive Front Page (Shown Before File Upload) ----------
if uploaded_file is None and not st.session_state["demo_mode"]:
    col_demo, col_note = st.columns([1.2, 2.5])
    with col_demo:
        if st.button("🚀 Try Interactive Demo Dashboard", type="primary", use_container_width=True):
            st.session_state["demo_mode"] = True
            st.rerun()
    with col_note:
        st.caption("Want to preview the charts and filters first? Click **Try Interactive Demo Dashboard** — sample placeholder data will load instantly.")

    st.write("")

    # 3-Step Pipeline Cards
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 1</span>
                <div class="step-title">Upload Any Report</div>
                <p class="step-desc">Drag &amp; drop your latest <b>.csv</b>, <b>.xlsx</b>, or <b>.parquet</b> file. Only dashboard columns are read for low memory and fast speed.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 2</span>
                <div class="step-title">Auto-Clean &amp; Deduplicate</div>
                <p class="step-desc">Filters <b>Tag = RSP</b>, trims extra spaces, standardizes casing, parses Indian dates, and removes only exact duplicates — keeping all valid courses.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 3</span>
                <div class="step-title">Analyze &amp; Export</div>
                <p class="step-desc">Explore KPI cards, Month-over-Month completion trends, status breakdown, designation rankings, and download the cleaned employee summary CSV.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Interactive Guide Tabs
    t1, t2, t3 = st.tabs(["⚡ Speed Tip (Excel → CSV)", "📋 Supported Columns", "🔒 Data Privacy"])
    with t1:
        st.markdown(
            """
            Large `.xlsx` files (100+ MB) take longer to parse on cloud servers. For **10× faster upload & load**:
            1. Open your workbook in Excel and click the **`RSP_Clean_Data`** sheet.
            2. Press **`F12`** (`Save As`) → choose **`CSV (Comma delimited) (*.csv)`**.
            3. Upload that smaller `.csv` file here — dashboard loads in just a few seconds!
            """
        )
    with t2:
        st.markdown(
            """
            Columns are matched automatically (case-insensitive):
            * **Employee:** `Employee Id`, `Full_Name`, `Designation`, `Group`, `Tag`, `Department`
            * **Training:** `Content_Name`, `Status`, `Content_Progress_Percentage`
            * **Dates:** `Enrolled_On`, `Completed_On` *(Indian `DD-MM-YYYY` supported)*
            """
        )
    with t3:
        st.markdown(
            """
            * Your uploaded files are **never saved to GitHub** or written permanently to disk.
            * Files are processed safely in memory only for your active browser session.
            """
        )
    st.stop()

# ---------- Load Either Uploaded File or Demo Sample Data ----------
is_demo = uploaded_file is None and st.session_state["demo_mode"]

if is_demo:
    df, meta = generate_demo_data()
    source_name = "Sample Demo Dataset (Illustrative Placeholders)"
else:
    with st.spinner("Cleaning data & building dashboard..."):
        try:
            df, meta = load_and_clean_data(uploaded_file.getvalue(), uploaded_file.name)
            source_name = uploaded_file.name
        except Exception as e:
            st.error(f"Could not read this file: {e}")
            st.stop()

if df.empty:
    st.warning("No usable rows were found in the uploaded file.")
    st.stop()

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
        f"**{source_name}** loaded · **{meta['original_rows']:,}** raw rows → "
        f"**{meta['rsp_rows']:,}** clean rows · **{meta['duplicates_removed']:,}** exact duplicates removed"
    )

# ---------- Sidebar Filters ----------
with st.sidebar:
    st.header("Filters")
    if is_demo:
        st.markdown('<span class="badge-demo">Demo Sample Data</span>', unsafe_allow_html=True)
    else:
        filter_label = "Tag: RSP Auto-Filtered" if meta["rsp_filtered"] else "No RSP tag filter needed"
        st.markdown(f'<span class="badge-rsp">{filter_label}</span>', unsafe_allow_html=True)

    filtered = df

    if meta["col_completed"]:
        years = sorted(df["Completed_Year"].dropna().astype(int).unique().tolist(), reverse=True)
        sel_years = st.multiselect("Year (Completed)", years, default=[])
        if sel_years:
            filtered = filtered[filtered["Completed_Year"].isin(sel_years)]

    if meta["col_completed"]:
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        avail_months = [m for m in month_order if m in filtered["Completed_Month"].dropna().unique().tolist()]
        sel_months = st.multiselect("Month (Completed)", avail_months, default=[])
        if sel_months:
            filtered = filtered[filtered["Completed_Month"].isin(sel_months)]

    if meta["col_group"]:
        groups = sorted(filtered[meta["col_group"]].dropna().unique().tolist())
        sel_groups = st.multiselect("Group", groups, default=[])
        if sel_groups:
            filtered = filtered[filtered[meta["col_group"]].isin(sel_groups)]

    statuses = [s for s in ["Completed", "In Progress", "Not Started"] if s in df["Clean_Status"].unique().tolist()]
    extra_statuses = [s for s in df["Clean_Status"].unique().tolist() if s not in statuses]
    sel_status = st.multiselect("Status", statuses + extra_statuses, default=[])
    if sel_status:
        filtered = filtered[filtered["Clean_Status"].isin(sel_status)]

    if meta["col_desig"]:
        desigs = sorted(filtered[meta["col_desig"]].dropna().unique().tolist())
        sel_desigs = st.multiselect("Designation", desigs, default=[])
        if sel_desigs:
            filtered = filtered[filtered[meta["col_desig"]].isin(sel_desigs)]

    st.divider()
    st.caption("Tip: CSV files load 10× faster than large Excel (.xlsx) files.")

# ---------- KPI Cards ----------
col_emp_id = meta["col_emp_id"]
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

# ---------- Row 1 Charts: MoM Trend + Status Donut ----------
c_left, c_right = st.columns([1.45, 1])

with c_left:
    st.subheader("Monthly Course Completions & MoM Trend")
    comp_df = filtered[(filtered["_is_completed"] == 1) & filtered["Year_Month_Sort"].notna()]

    if not comp_df.empty:
        monthly = (
            comp_df.groupby(["Year_Month_Sort", "Year_Month"], as_index=False)
            .size()
            .rename(columns={"size": "Completions"})
            .sort_values("Year_Month_Sort")
        )
        monthly["MoM_Growth_%"] = monthly["Completions"].pct_change() * 100

        fig_mom = go.Figure()
        fig_mom.add_trace(
            go.Bar(
                x=monthly["Year_Month"],
                y=monthly["Completions"],
                name="Completions",
                marker_color="#14b8a6",
            )
        )
        fig_mom.add_trace(
            go.Scatter(
                x=monthly["Year_Month"],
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
    status_counts = filtered["Clean_Status"].value_counts().reset_index()
    status_counts.columns = ["Status", "Count"]
    color_map = {
        "Completed": "#14b8a6",
        "In Progress": "#f59e0b",
        "Not Started": "#64748b",
        "Unknown": "#cbd5e1",
        "Other": "#cbd5e1",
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

# ---------- Row 2: Top Designations Bar Chart ----------
if meta["col_desig"]:
    st.subheader("Top 10 Designations by Completed Courses")
    desig_comp = (
        filtered[filtered["_is_completed"] == 1]
        .groupby(meta["col_desig"], as_index=False)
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

# ---------- Employee Progress Summary Table (Fast Vectorized!) ----------
st.subheader("Employee Progress Summary")

if col_emp_id:
    group_cols = [col_emp_id]
    if meta["col_name"]:
        group_cols.append(meta["col_name"])
    if meta["col_desig"]:
        group_cols.append(meta["col_desig"])
    if meta["col_group"]:
        group_cols.append(meta["col_group"])

    emp_summary = (
        filtered.groupby(group_cols, dropna=False, as_index=False)
        .agg(
            Completed=("_is_completed", "sum"),
            In_Progress=("_is_in_progress", "sum"),
            Not_Started=("_is_not_started", "sum"),
            Total_Courses=("Clean_Status", "count"),
            Avg_Progress=("Clean_Progress", "mean"),
        )
    )
    emp_summary["Avg_Progress"] = emp_summary["Avg_Progress"].round(1)
    emp_summary = emp_summary.sort_values(
        by=["Completed", "Avg_Progress"], ascending=[False, False]
    )

    search_emp = st.text_input("Search by Employee ID or Name", placeholder="Type name or ID...")
    if search_emp:
        q = search_emp.strip().lower()
        mask = emp_summary[col_emp_id].astype(str).str.lower().str.contains(q, na=False)
        if meta["col_name"]:
            mask = mask | emp_summary[meta["col_name"]].astype(str).str.lower().str.contains(q, na=False)
        emp_summary = emp_summary[mask]

    st.download_button(
        label="⬇️ Download Employee Summary CSV",
        data=emp_summary.to_csv(index=False).encode("utf-8"),
        file_name="rsp_employee_progress_summary.csv",
        mime="text/csv",
    )

    st.dataframe(
        emp_summary,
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
            "Total_Courses": "Total Records",
        },
    )
else:
    st.warning("No `Employee Id` column detected — please check your uploaded file columns.")

# Safe string-cast preview (prevents PyArrow OverflowError on huge IDs like mdoid / Batch_Id)
with st.expander("View Cleaned RSP Data Preview (first 200 rows)"):
    preview_cols = [c for c in filtered.columns if not c.startswith("_")]
    preview_df = filtered[preview_cols].head(200).astype(str)
    st.dataframe(preview_df, use_container_width=True, hide_index=True)