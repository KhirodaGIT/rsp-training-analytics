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

# Subtle professional corporate styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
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


def normalize_status(val):
    s = str(val).strip().lower()
    if s in {"completed", "complete", "done", "finished", "pass"}:
        return "Completed"
    if "progress" in s or s in {"ongoing", "in progress", "started", "active"}:
        return "In Progress"
    if "not" in s or s in {"not-started", "not started", "pending", "enrolled", "nan", "none", ""}:
        return "Not Started"
    return s.title()


@st.cache_data(show_spinner=False)
def load_and_clean_data(file_bytes: bytes, file_name: str):
    """Read uploaded CSV or Excel file, filter RSP rows, clean fields, and deduplicate safely."""
    lower_name = file_name.lower()
    buf = io.BytesIO(file_bytes)

    if lower_name.endswith(".csv"):
        try:
            df = pd.read_csv(buf, low_memory=False)
        except UnicodeDecodeError:
            buf.seek(0)
            df = pd.read_csv(buf, encoding="latin1", low_memory=False)
    else:
        df = pd.read_excel(buf)

    original_rows = len(df)
    df.columns = [str(c).strip() for c in df.columns]
    cols = df.columns.tolist()

    # Map known columns from ConsumptionReport / RSP_Clean_Data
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

    # Filter RSP only if Tag column exists
    rsp_filtered = False
    if col_tag:
        mask = df[col_tag].astype(str).str.strip().str.upper() == "RSP"
        if mask.any():
            df = df[mask].copy()
            rsp_filtered = True
        else:
            df = df.copy()
    else:
        df = df.copy()

    # Standardize text formatting (no invented values; keep blanks as blanks)
    if col_emp_id:
        df[col_emp_id] = df[col_emp_id].astype(str).str.strip().str.upper()
        df.loc[df[col_emp_id].isin(["NAN", "NONE", ""]), col_emp_id] = pd.NA

    if col_name:
        df[col_name] = df[col_name].astype(str).str.strip().str.title()
        df.loc[df[col_name].isin(["Nan", "None", ""]), col_name] = pd.NA

    if col_desig:
        df[col_desig] = df[col_desig].astype(str).str.strip().str.title()
        df.loc[df[col_desig].isin(["Nan", "None", ""]), col_desig] = "Unspecified"

    if col_group:
        df[col_group] = df[col_group].astype(str).str.strip()
        df.loc[df[col_group].isin(["nan", "None", ""]), col_group] = "Unspecified"

    if col_course:
        df[col_course] = df[col_course].astype(str).str.strip()

    # Parse dates safely (Indian DD-MM-YYYY format)
    if col_enrolled:
        df[col_enrolled] = pd.to_datetime(df[col_enrolled], errors="coerce", dayfirst=True)
    if col_completed:
        df[col_completed] = pd.to_datetime(df[col_completed], errors="coerce", dayfirst=True)

    # Remove ONLY exact duplicates without dropping valid multiple courses per employee
    dedup_subset = [c for c in [col_emp_id, col_course, col_enrolled] if c is not None]
    before_dedup = len(df)
    if dedup_subset:
        df = df.drop_duplicates(subset=dedup_subset, keep="first")
    duplicates_removed = before_dedup - len(df)

    # Normalize status & progress
    if col_status:
        df["Clean_Status"] = df[col_status].apply(normalize_status)
    else:
        df["Clean_Status"] = "Unknown"

    if col_progress:
        df["Clean_Progress"] = pd.to_numeric(df[col_progress], errors="coerce")
        # If values are stored as 0..1 scale, convert to 0..100
        if df["Clean_Progress"].dropna().max() <= 1.0 and df["Clean_Progress"].dropna().max() > 0:
            df["Clean_Progress"] = df["Clean_Progress"] * 100
    else:
        df["Clean_Progress"] = pd.NA

    # Extract Year / Month / YearMonth from Completed_On (fallback Enrolled_On only for slicing indicator)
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


# ---------- Header ----------
st.title("📊 RSP Learning & Training Analytics")
st.caption("Upload any updated Excel or CSV training report — data cleans and dashboard refreshes automatically.")

# ---------- File Uploader ----------
uploaded_file = st.file_uploader(
    "Upload your Excel or CSV file",
    type=["csv", "xlsx", "xls"],
    help="Upload ConsumptionReport.csv or RSP_Training_Clean.xlsx (no code changes required).",
)

if uploaded_file is None:
    st.info("👆 Start by uploading your **`.csv`**, **`.xlsx`**, or **`.xls`** file above to generate the live dashboard.")
    with st.expander("What happens automatically after upload?"):
        st.markdown(
            """
            1. **Auto-Filter:** Keeps only **`Tag = RSP`** rows (works on both full SAIL reports and pre-filtered RSP files).
            2. **Safe Cleaning:** Trims extra spaces, standardizes casing (`Designation`, `Full_Name`, `Employee Id`), and parses Indian dates (`DD-MM-YYYY`).
            3. **Smart Deduplication:** Removes only exact duplicates on **`Employee Id + Content_Name + Enrolled_On`** so multiple valid courses per employee are preserved.
            4. **Live Analytics:** Displays KPI cards, MoM completion trend, status breakdown, designation analysis, and downloadable employee progress summary.
            """
        )
    st.stop()

with st.spinner("Cleaning data & building dashboard..."):
    try:
        df, meta = load_and_clean_data(uploaded_file.getvalue(), uploaded_file.name)
    except Exception as e:
        st.error(f"Could not read this file: {e}")
        st.stop()

if df.empty:
    st.warning("No usable rows were found in the uploaded file.")
    st.stop()

# Status pill showing cleaning outcome
filter_label = "Tag: RSP Auto-Filtered" if meta["rsp_filtered"] else "No RSP tag filter needed"
st.success(
    f"**{uploaded_file.name}** loaded · **{meta['original_rows']:,}** raw rows → "
    f"**{meta['rsp_rows']:,}** clean rows · **{meta['duplicates_removed']:,}** exact duplicates removed"
)

# ---------- Sidebar Filters ----------
with st.sidebar:
    st.header("Filters")
    st.markdown(f'<span class="badge-rsp">{filter_label}</span>', unsafe_allow_html=True)

    filtered = df.copy()

    # Year filter
    if meta["col_completed"]:
        years = sorted(df["Completed_Year"].dropna().astype(int).unique().tolist(), reverse=True)
        sel_years = st.multiselect("Year (Completed)", years, default=[])
        if sel_years:
            filtered = filtered[filtered["Completed_Year"].isin(sel_years)]

    # Month filter
    if meta["col_completed"]:
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        avail_months = [m for m in month_order if m in filtered["Completed_Month"].dropna().unique().tolist()]
        sel_months = st.multiselect("Month (Completed)", avail_months, default=[])
        if sel_months:
            filtered = filtered[filtered["Completed_Month"].isin(sel_months)]

    # Group filter
    if meta["col_group"]:
        groups = sorted(filtered[meta["col_group"]].dropna().unique().tolist())
        sel_groups = st.multiselect("Group", groups, default=[])
        if sel_groups:
            filtered = filtered[filtered[meta["col_group"]].isin(sel_groups)]

    # Status filter
    statuses = [s for s in ["Completed", "In Progress", "Not Started"] if s in df["Clean_Status"].unique().tolist()]
    extra_statuses = [s for s in df["Clean_Status"].unique().tolist() if s not in statuses]
    sel_status = st.multiselect("Status", statuses + extra_statuses, default=[])
    if sel_status:
        filtered = filtered[filtered["Clean_Status"].isin(sel_status)]

    # Designation filter
    if meta["col_desig"]:
        desigs = sorted(filtered[meta["col_desig"]].dropna().unique().tolist())
        sel_desigs = st.multiselect("Designation", desigs, default=[])
        if sel_desigs:
            filtered = filtered[filtered[meta["col_desig"]].isin(sel_desigs)]

    st.divider()
    st.caption("Tip: Upload a newer CSV/Excel file at any time to refresh all numbers.")

# ---------- KPI Cards ----------
col_emp_id = meta["col_emp_id"]
unique_employees = int(filtered[col_emp_id].nunique(dropna=True)) if col_emp_id else 0
completed_count = int((filtered["Clean_Status"] == "Completed").sum())
in_progress_count = int((filtered["Clean_Status"] == "In Progress").sum())
not_started_count = int((filtered["Clean_Status"] == "Not Started").sum())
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
    comp_df = filtered[
        (filtered["Clean_Status"] == "Completed") & filtered["Year_Month_Sort"].notna()
    ].copy()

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
    status_counts = (
        filtered["Clean_Status"].value_counts().reset_index()
    )
    status_counts.columns = ["Status", "Count"]
    color_map = {
        "Completed": "#14b8a6",
        "In Progress": "#f59e0b",
        "Not Started": "#64748b",
        "Unknown": "#cbd5e1",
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
        filtered[filtered["Clean_Status"] == "Completed"]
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

# ---------- Employee Progress Summary Table ----------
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
        filtered.groupby(group_cols, dropna=False)
        .agg(
            Completed=("Clean_Status", lambda s: (s == "Completed").sum()),
            In_Progress=("Clean_Status", lambda s: (s == "In Progress").sum()),
            Not_Started=("Clean_Status", lambda s: (s == "Not Started").sum()),
            Total_Courses=("Clean_Status", "count"),
            Avg_Progress=("Clean_Progress", "mean"),
        )
        .reset_index()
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

with st.expander("View Cleaned RSP Data Preview (first 200 rows)"):
    preview_df = filtered.head(200).astype(str)
    st.dataframe(preview_df, use_container_width=True, hide_index=True)