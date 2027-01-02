import io
from datetime import datetime, date, timedelta, timezone
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="RSP iGOT Learning Analytics",
    page_icon="📊",
    layout="wide",
)

IST = timezone(timedelta(hours=5, minutes=30))
NOW_IST = datetime.now(IST)
TODAY_IST = NOW_IST.date()


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------
def parse_duration_to_hours(val) -> float:
    """Safely parse duration strings (HH:MM:SS, >24h like 32:15:00, HH:MM, numeric) to decimal hours."""
    if pd.isna(val) or str(val).strip() == "":
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            hours = float(parts[0])
            minutes = float(parts[1]) if len(parts) > 1 else 0.0
            seconds = float(parts[2]) if len(parts) > 2 else 0.0
            return hours + minutes / 60.0 + seconds / 3600.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read CSV (with multi-encoding retry for Excel LTSC exports) or Excel file ephemerally."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))

    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1", "iso-8859-1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not decode CSV file. Last error: {last_err}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common iGOT / RSP column variations into standard internal names."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    col_map = {}
    for c in df.columns:
        cl = c.lower().replace(" ", "_")
        if cl in ("employee_id", "emp_id", "plno", "sail_plno"):
            col_map[c] = "Employee_Id"
        elif cl in ("full_name", "name", "employee_name", "user_name"):
            col_map[c] = "Full_Name"
        elif cl in ("phone", "phone_number", "mobile", "mobile_number", "contact"):
            col_map[c] = "Phone"
        elif cl in ("department", "dept", "division", "unit"):
            col_map[c] = "Department"
        elif cl in ("content_name", "course_name", "title"):
            col_map[c] = "Content_Name"
        elif cl in ("content_status", "status", "course_status"):
            col_map[c] = "Status"
        elif cl in ("content_duration", "duration", "course_duration"):
            col_map[c] = "Content_Duration"
        elif cl in ("content_progress_percentage", "progress_percentage", "progress_pct", "progress"):
            col_map[c] = "Progress_Pct"
        elif cl in ("completed_on", "completion_date", "completed_date"):
            col_map[c] = "Completed_On"
        elif cl in ("enrolled_on", "enrollment_date", "enrolled_date", "created_on"):
            col_map[c] = "Enrolled_On"

    df = df.rename(columns=col_map)

    if "Employee_Id" not in df.columns:
        st.error("Missing Employee ID column (expected `Employee_Id`, `SAIL_PLNO`, or `PLNO`).")
        st.stop()

    df["Employee_Id"] = df["Employee_Id"].astype(str).str.strip().str.upper()

    for opt_col, default in [
        ("Full_Name", ""),
        ("Phone", ""),
        ("Department", ""),
        ("Content_Name", ""),
        ("Status", ""),
        ("Content_Duration", 0),
        ("Progress_Pct", 0),
    ]:
        if opt_col not in df.columns:
            df[opt_col] = default

    df["Duration_Hours"] = df["Content_Duration"].apply(parse_duration_to_hours)
    df["Progress_Pct"] = pd.to_numeric(df["Progress_Pct"], errors="coerce").fillna(0.0)
    if df["Progress_Pct"].max() > 1.0:
        df["Progress_Ratio"] = (df["Progress_Pct"] / 100.0).clip(0.0, 1.0)
    else:
        df["Progress_Ratio"] = df["Progress_Pct"].clip(0.0, 1.0)

    df["Status_Norm"] = df["Status"].astype(str).str.strip().str.lower()
    df["Is_Completed"] = df["Status_Norm"].str.contains("complet") | (df["Progress_Ratio"] >= 1.0)

    df["Completed_On"] = pd.to_datetime(df.get("Completed_On"), errors="coerce")
    df["Enrolled_On"] = pd.to_datetime(df.get("Enrolled_On"), errors="coerce")

    df["Completed_Hours"] = df["Duration_Hours"].where(df["Is_Completed"], 0.0)
    df["InProgress_Hours"] = (df["Duration_Hours"] * df["Progress_Ratio"]).where(
        (~df["Is_Completed"]) & (df["Progress_Ratio"] > 0), 0.0
    )

    return df


# ---------------------------------------------------------------------
# UI Header & Sidebar Upload
# ---------------------------------------------------------------------
st.title("📊 RSP iGOT Learning & Training Analytics")
st.caption(
    f"Current Time (IST): **{NOW_IST.strftime('%Y-%m-%d %I:%M %p')}** · "
    "Privacy mode: uploaded files are processed strictly in memory and never saved."
)

with st.sidebar:
    st.header("1. Upload Fresh iGOT Report")
    uploaded = st.file_uploader(
        "Upload CSV or Excel report",
        type=["csv", "xlsx", "xls"],
        help="Upload your latest iGOT export to see updated completion status and download fresh CSV lists.",
    )
    st.markdown("---")
    st.info(
        "All calculations run locally in RAM during your session. "
        "Nothing is stored on any database or disk."
    )

if uploaded is None:
    st.warning("Upload your latest iGOT CSV or Excel report from the left sidebar to begin.")
    st.stop()

with st.spinner("Processing report..."):
    raw_df = load_uploaded_file(uploaded)
    df = normalize_columns(raw_df)

all_emps = (
    df.groupby("Employee_Id", as_index=False)
    .agg(
        Full_Name=("Full_Name", lambda s: next((x for x in s if str(x).strip()), "")),
        Phone=("Phone", lambda s: next((x for x in s if str(x).strip()), "")),
        Department=("Department", lambda s: next((x for x in s if str(x).strip()), "")),
        All_Time_Completed=("Is_Completed", "sum"),
        Latest_Completed_Date=("Completed_On", "max"),
    )
)
TOTAL_UNIQUE_EMPS = len(all_emps)

latest_comp_dt = df["Completed_On"].max()
latest_enr_dt = df["Enrolled_On"].max()
latest_data_dt = max(
    [d for d in [latest_comp_dt, latest_enr_dt] if pd.notna(d)],
    default=None,
)

if latest_data_dt is not None:
    st.info(
        f"**Latest record in uploaded file:** {latest_data_dt.strftime('%Y-%m-%d %I:%M %p')} · "
        f"**Total Unique Employees:** {TOTAL_UNIQUE_EMPS:,} · **Total Rows:** {len(df):,}"
    )

# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------
tab1, tab2 = st.tabs(["📅 Employee Status & Monthly Summary", "📈 Daily End-of-Day & Benchmark"])

with tab1:
    st.subheader("Unique Employee Completion Status (Date Range)")

    mode = st.radio(
        "Select Period",
        ["From Jan 1 → Till Now", "All Time", "Custom Date Range"],
        horizontal=True,
    )

    min_date = date(2026, 1, 1)
    if mode == "From Jan 1 → Till Now":
        start_date = date(TODAY_IST.year, 1, 1)
        end_date = TODAY_IST
    elif mode == "All Time":
        earliest = pd.concat([df["Completed_On"], df["Enrolled_On"]]).dropna().min()
        start_date = earliest.date() if pd.notna(earliest) else min_date
        end_date = TODAY_IST
    else:
        c1, c2 = st.columns(2)
        start_date = c1.date_input("From Date", value=date(TODAY_IST.year, 1, 1))
        end_date = c2.date_input("To Date (Till)", value=TODAY_IST)

    if start_date > end_date:
        st.error("From Date cannot be after To Date.")
        st.stop()

    if latest_data_dt is not None and end_date > latest_data_dt.date():
        st.caption(
            f"Note: Selected To Date (**{end_date}**) is newer than the uploaded file "
            f"(**{latest_data_dt.date()}**). Counts reflect data available in this file."
        )

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)

    comp_mask = df["Is_Completed"] & df["Completed_On"].between(start_ts, end_ts)
    inprog_mask = (
        (~df["Is_Completed"])
        & (df["Progress_Ratio"] > 0)
        & df["Enrolled_On"].between(start_ts, end_ts)
    )

    period_comp = (
        df.loc[comp_mask]
        .groupby("Employee_Id", as_index=False)
        .agg(
            Period_Completed_Courses=("Is_Completed", "sum"),
            Period_Completed_Hours=("Completed_Hours", "sum"),
        )
    )
    period_inprog = (
        df.loc[inprog_mask]
        .groupby("Employee_Id", as_index=False)
        .agg(
            Period_InProgress_Courses=("Employee_Id", "size"),
            Period_InProgress_Hours=("InProgress_Hours", "sum"),
        )
    )

    emp_status = (
        all_emps.merge(period_comp, on="Employee_Id", how="left")
        .merge(period_inprog, on="Employee_Id", how="left")
    )
    emp_status["Period_Completed_Courses"] = emp_status["Period_Completed_Courses"].fillna(0).astype(int)
    emp_status["Period_InProgress_Courses"] = emp_status["Period_InProgress_Courses"].fillna(0).astype(int)
    emp_status["Period_Completed_Hours"] = emp_status["Period_Completed_Hours"].fillna(0.0)
    emp_status["Period_InProgress_Hours"] = emp_status["Period_InProgress_Hours"].fillna(0.0)
    emp_status["Total_Period_Hours"] = (
        emp_status["Period_Completed_Hours"] + emp_status["Period_InProgress_Hours"]
    )

    def classify_status(row):
        if row["Period_Completed_Courses"] >= 1:
            return "Completed (≥1 Course)"
        if row["Period_InProgress_Courses"] >= 1:
            return "In Progress Only"
        return "Not Started / No Activity"

    emp_status["Period_Status"] = emp_status.apply(classify_status, axis=1)

    total_courses_comp = int(comp_mask.sum())
    completed_emps = emp_status[emp_status["Period_Status"] == "Completed (≥1 Course)"]
    inprog_emps = emp_status[emp_status["Period_Status"] == "In Progress Only"]
    not_started_emps = emp_status[emp_status["Period_Status"] == "Not Started / No Activity"]
    all_except_comp = emp_status[emp_status["Period_Status"] != "Completed (≥1 Course)"]
    under_1hr_emps = emp_status[emp_status["Total_Period_Hours"] < 1.0]

    # 5 Executive KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Unique Employees", f"{TOTAL_UNIQUE_EMPS:,}")
    k2.metric("Total Courses Completed", f"{total_courses_comp:,}")
    k3.metric(
        "Completed (≥1 Course)",
        f"{len(completed_emps):,}",
        f"In Progress Only: {len(inprog_emps):,}",
        delta_color="off",
    )
    k4.metric(
        "Still Left / Not Started",
        f"{len(not_started_emps):,}",
        f"Total Pending: {len(all_except_comp):,}",
        delta_color="off",
    )
    k5.metric(
        "Less Than 1 Hour (<1 hr)",
        f"{len(under_1hr_emps):,}",
        f"{(len(under_1hr_emps)/TOTAL_UNIQUE_EMPS*100):.1f}% of total" if TOTAL_UNIQUE_EMPS else "",
        delta_color="off",
    )

    # One-Click Split CSV Download Buttons
    st.markdown("#### Download Updated Employee Lists (CSV)")
    b1, b2, b3 = st.columns(3)
    b1.download_button(
        f"⬇️ Completed Employees CSV ({len(completed_emps):,})",
        data=completed_emps.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"RSP_Completed_{start_date}_to_{end_date}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    b2.download_button(
        f"⬇️ All Except Completed CSV ({len(all_except_comp):,})",
        data=all_except_comp.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"RSP_Not_Completed_{start_date}_to_{end_date}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    b3.download_button(
        f"⬇️ Less Than 1 Hour CSV ({len(under_1hr_emps):,})",
        data=under_1hr_emps.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"RSP_Under_1hr_{start_date}_to_{end_date}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("---")
    left_col, right_col = st.columns([1, 2])

    with left_col:
        donut_df = pd.DataFrame(
            {
                "Status": ["Completed (≥1 Course)", "In Progress Only", "Not Started / No Activity"],
                "Employees": [len(completed_emps), len(inprog_emps), len(not_started_emps)],
            }
        )
        fig_donut = px.pie(
            donut_df,
            names="Status",
            values="Employees",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "Completed (≥1 Course)": "#16a34a",
                "In Progress Only": "#f59e0b",
                "Not Started / No Activity": "#ef4444",
            },
            title="Employee Status Breakdown",
        )
        fig_donut.update_layout(margin=dict(t=40, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig_donut, use_container_width=True)

    with right_col:
        filter_choice = st.selectbox(
            "Filter employee list by status:",
            [
                "All Except Completed (Not Completed Yet)",
                "Completed (≥1 Course)",
                "In Progress Only",
                "Not Started / No Activity",
                "Less Than 1 Hour (<1 hr)",
                "All Unique Employees",
            ],
        )
        if filter_choice == "All Except Completed (Not Completed Yet)":
            view_df = all_except_comp
        elif filter_choice == "Completed (≥1 Course)":
            view_df = completed_emps
        elif filter_choice == "In Progress Only":
            view_df = inprog_emps
        elif filter_choice == "Not Started / No Activity":
            view_df = not_started_emps
        elif filter_choice == "Less Than 1 Hour (<1 hr)":
            view_df = under_1hr_emps
        else:
            view_df = emp_status

        st.dataframe(view_df, use_container_width=True, height=340)

    # Monthly Summary Table
    st.markdown("---")
    st.subheader("Monthly Summary & Learning Hours")

    comp_rows = df[df["Is_Completed"] & df["Completed_On"].notna()].copy()
    comp_rows["Month_Period"] = comp_rows["Completed_On"].dt.to_period("M")

    inp_rows = df[(~df["Is_Completed"]) & (df["Progress_Ratio"] > 0) & df["Enrolled_On"].notna()].copy()
    inp_rows["Month_Period"] = inp_rows["Enrolled_On"].dt.to_period("M")

    all_months = sorted(set(comp_rows["Month_Period"]).union(set(inp_rows["Month_Period"])))
    monthly_records = []
    cum_courses = 0
    cum_hours = 0.0

    for m in all_months:
        cm = comp_rows[comp_rows["Month_Period"] == m]
        im = inp_rows[inp_rows["Month_Period"] == m]

        courses_comp = len(cm)
        hrs_comp = float(cm["Completed_Hours"].sum())
        hrs_inp = float(im["InProgress_Hours"].sum())
        total_hrs = hrs_comp + hrs_inp

        emps_comp = set(cm["Employee_Id"])
        emps_learning = emps_comp.union(set(im["Employee_Id"]))

        cum_courses += courses_comp
        cum_hours += total_hrs

        monthly_records.append(
            {
                "Month": m.strftime("%b-%Y"),
                "Courses Completed": courses_comp,
                "Hours – Completed Courses": round(hrs_comp, 1),
                "Hours – In-Progress Courses": round(hrs_inp, 1),
                "Total Learning Hours": round(total_hrs, 1),
                "Employees Learning": len(emps_learning),
                "Employees Completing ≥1 Course": len(emps_comp),
                "Cumulative Courses": cum_courses,
                "Cumulative Learning Hours": round(cum_hours, 1),
            }
        )

    monthly_df = pd.DataFrame(monthly_records)
    if not monthly_df.empty:
        total_row = {
            "Month": "Total",
            "Courses Completed": int(monthly_df["Courses Completed"].sum()),
            "Hours – Completed Courses": round(float(monthly_df["Hours – Completed Courses"].sum()), 1),
            "Hours – In-Progress Courses": round(float(monthly_df["Hours – In-Progress Courses"].sum()), 1),
            "Total Learning Hours": round(float(monthly_df["Total Learning Hours"].sum()), 1),
            "Employees Learning": len(
                set(comp_rows["Employee_Id"]).union(set(inp_rows["Employee_Id"]))
            ),
            "Employees Completing ≥1 Course": len(set(comp_rows["Employee_Id"])),
            "Cumulative Courses": int(monthly_df["Cumulative Courses"].iloc[-1]),
            "Cumulative Learning Hours": round(float(monthly_df["Cumulative Learning Hours"].iloc[-1]), 1),
        }
        display_monthly = pd.concat([monthly_df, pd.DataFrame([total_row])], ignore_index=True)
        st.dataframe(display_monthly, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Monthly Summary CSV",
            data=display_monthly.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"RSP_Monthly_Summary_{TODAY_IST}.csv",
            mime="text/csv",
        )

with tab2:
    st.subheader("Daily End-of-Day Progress & Benchmark Tracker")
    bc1, bc2, bc3, bc4 = st.columns(4)
    b_start = bc1.date_input("Benchmark Start Date", value=date(TODAY_IST.year, 1, 1), key="b_start")
    b_end = bc2.date_input("Benchmark End Date", value=TODAY_IST, key="b_end")
    target_emps = bc3.number_input("Target Unique Employees", min_value=1, value=TOTAL_UNIQUE_EMPS)
    target_courses = bc4.number_input("Target Total Courses", min_value=1, value=max(TOTAL_UNIQUE_EMPS, 1))

    if b_start > b_end:
        st.error("Benchmark Start Date cannot be after End Date.")
        st.stop()

    dates = pd.date_range(b_start, b_end, freq="D").date
    b_start_ts = pd.Timestamp(b_start)

    daily_rows = []
    for d in dates:
        day_start = pd.Timestamp(d)
        day_end = day_start + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)

        day_comp = df[df["Is_Completed"] & df["Completed_On"].between(day_start, day_end)]
        cum_comp = df[df["Is_Completed"] & df["Completed_On"].between(b_start_ts, day_end)]
        cum_inp = df[
            (~df["Is_Completed"])
            & (df["Progress_Ratio"] > 0)
            & df["Enrolled_On"].between(b_start_ts, day_end)
        ]

        comp_emp_set = set(cum_comp["Employee_Id"])
        inp_only_set = set(cum_inp["Employee_Id"]) - comp_emp_set
        not_started_cnt = TOTAL_UNIQUE_EMPS - len(comp_emp_set) - len(inp_only_set)

        daily_rows.append(
            {
                "Date": d.strftime("%Y-%m-%d"),
                "Total Unique Employees": TOTAL_UNIQUE_EMPS,
                "Courses Completed (Day)": len(day_comp),
                "Cumulative Courses": len(cum_comp),
                "Completed (≥1, Cum.)": len(comp_emp_set),
                "In Progress Only": len(inp_only_set),
                "Not Started Yet": not_started_cnt,
                "% Employees Completed": round((len(comp_emp_set) / TOTAL_UNIQUE_EMPS) * 100, 2)
                if TOTAL_UNIQUE_EMPS
                else 0.0,
                "Target Gap (Emp.)": int(target_emps - len(comp_emp_set)),
                "Target Gap (Courses)": int(target_courses - len(cum_comp)),
            }
        )

    daily_df = pd.DataFrame(daily_rows)
    last = daily_df.iloc[-1]
    st.success(
        f"**As of End of {last['Date']}:** "
        f"Completed (≥1): **{last['Completed (≥1, Cum.)']:,}** · "
        f"In Progress Only: **{last['In Progress Only']:,}** · "
        f"Not Started Yet: **{last['Not Started Yet']:,}** · "
        f"Cumulative Courses: **{last['Cumulative Courses']:,}**"
    )

    fig_daily = go.Figure()
    fig_daily.add_bar(x=daily_df["Date"], y=daily_df["Courses Completed (Day)"], name="Courses Completed (Day)")
    fig_daily.add_scatter(
        x=daily_df["Date"],
        y=daily_df["Completed (≥1, Cum.)"],
        mode="lines+markers",
        name="Completed Employees (Cum.)",
    )
    fig_daily.update_layout(title="Daily Courses vs. Cumulative Unique Employees", height=360)
    st.plotly_chart(fig_daily, use_container_width=True)

    st.dataframe(daily_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Daily End-of-Day Report CSV",
        data=daily_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"RSP_Daily_Benchmark_{b_start}_to_{b_end}.csv",
        mime="text/csv",
    )