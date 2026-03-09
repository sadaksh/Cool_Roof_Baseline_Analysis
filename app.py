import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="ISBT Cool Roof Baseline Dashboard",
    layout="wide"
)

st.title("ISBT Cool Roof Baseline Dashboard")
st.caption("Baseline analysis")

# -----------------------------
# Config
# -----------------------------
DEFAULT_FILE = "master_dataframe.xlsx"
SHEET_NAME = "main"

COL_TIMESTAMP = "Timestamp"
COL_INDOOR_TEMP = "Indoor_Police_Chocky_CCTVroom_Temperature"
COL_INDOOR_RH = "Indoor_Police_Chocky_CCTVroom_Humidity"
COL_SURFACE_6F = "SurfaceTemp_6th_floor_CCTV_Temperature (°C)"
COL_SURFACE_TERRACE = "SurfaceTemp_CCTV_Terrace_Temperature (°C)"
COL_IRRADIANCE = "All sky surface shortwave downward irradiance"
COL_ALBEDO = "All sky Albedo"


# -----------------------------
# Helpers
# -----------------------------
@st.cache_data
def load_data(file_path: str, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(file_path, sheet_name=sheet_name)

    required_cols = [
        COL_TIMESTAMP,
        COL_INDOOR_TEMP,
        COL_INDOOR_RH,
        COL_SURFACE_6F,
        COL_SURFACE_TERRACE,
        COL_IRRADIANCE,
        COL_ALBEDO,
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[required_cols].copy()
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP], errors="coerce")

    for c in required_cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[COL_TIMESTAMP]).sort_values(COL_TIMESTAMP).reset_index(drop=True)

    df["date"] = df[COL_TIMESTAMP].dt.date
    df["month"] = df[COL_TIMESTAMP].dt.to_period("M").astype(str)
    df["hour"] = df[COL_TIMESTAMP].dt.hour

    # Derived fields
    df["surface6f_minus_indoor"] = df[COL_SURFACE_6F] - df[COL_INDOOR_TEMP]
    df["terrace_minus_indoor"] = df[COL_SURFACE_TERRACE] - df[COL_INDOOR_TEMP]

    return df


def fmt_num(x, decimals=1):
    if pd.isna(x):
        return "NA"
    return f"{x:.{decimals}f}"


def fmt_int(x):
    if pd.isna(x):
        return "NA"
    return f"{int(round(x)):,}"


def metric_card(title: str, value: str, inference: str, color: str = "#0F766E"):
    st.markdown(
        f"""
        <div style="
            background-color: white;
            padding: 16px 18px 12px 18px;
            border-radius: 14px;
            border: 1px solid #E5E7EB;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
            min-height: 170px;">
            <div style="font-size: 14px; color: #6B7280; margin-bottom: 8px;">{title}</div>
            <div style="font-size: 30px; font-weight: 700; color: {color}; margin-bottom: 10px;">{value}</div>
            <div style="font-size: 13px; color: #374151; line-height: 1.45;">{inference}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def count_hours_above(series: pd.Series, threshold: float) -> int:
    return int((series > threshold).sum())


def safe_corr(x: pd.Series, y: pd.Series):
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < 3:
        return np.nan
    return d.iloc[:, 0].corr(d.iloc[:, 1])


def describe_strength(r):
    if pd.isna(r):
        return "insufficient"
    ar = abs(r)
    if ar >= 0.7:
        return "strong"
    if ar >= 0.4:
        return "moderate"
    if ar >= 0.2:
        return "weak"
    return "very weak"


def infer_indoor_mean(v):
    return (
        f"The selected period records an average indoor temperature of {fmt_num(v)}°C. "
        f"This represents the overall baseline indoor condition for the CCTV room."
    )


def infer_indoor_max(v):
    return (
        f"The indoor temperature peaks at {fmt_num(v)}°C in the selected period, "
        f"indicating the highest observed overheating condition before cool-roof implementation."
    )


def infer_mean_rh(v):
    return (
        f"The average indoor relative humidity is {fmt_num(v)}%, showing the typical moisture condition indoors. "
        f"When paired with higher temperatures, this can worsen thermal discomfort."
    )


def infer_hours_gt(hours, threshold):
    return (
        f"The room remains above {threshold}°C for {fmt_int(hours)} hours in the selected period, "
        f"indicating the duration of elevated thermal stress."
    )


def infer_hours_gt_rh(hours, threshold):
    return (
        f"Indoor humidity stays above {threshold}% for {fmt_int(hours)} hours, "
        f"showing that warm and humid conditions persist for a substantial duration."
    )


def infer_terrace_max(v):
    return (
        f"The terrace surface reaches a maximum of {fmt_num(v)}°C, indicating intense solar heating of the exposed roof surface."
        if not pd.isna(v)
        else "Terrace surface temperature is unavailable for the selected interval, so the roof heating peak cannot be confirmed."
    )


def infer_peak_irradiance(v):
    return (
        f"Peak irradiance reaches {fmt_num(v)} W/m², confirming strong solar exposure during the selected period."
        if not pd.isna(v)
        else "Irradiance data is unavailable for the selected interval."
    )


def plot_inference_time_series(dff):
    max_temp = dff[COL_INDOOR_TEMP].max()
    max_irrad = dff[COL_IRRADIANCE].max()
    return (
        f"The time series shows how indoor temperature, humidity, surface temperature, and irradiance evolve together over time. "
        f"In this interval, indoor temperature reaches {fmt_num(max_temp)}°C while irradiance peaks at {fmt_num(max_irrad)} W/m², "
        f"supporting a solar-driven thermal pattern."
    )


def plot_inference_monthly(monthly_df):
    if monthly_df.empty:
        return "Monthly aggregation is unavailable for the selected period."
    hottest_month = monthly_df.loc[monthly_df["Indoor Mean Temp (°C)"].idxmax(), "month"]
    hottest_val = monthly_df["Indoor Mean Temp (°C)"].max()
    return (
        f"The monthly average chart shows seasonal variation in indoor heat conditions. "
        f"The highest monthly average indoor temperature occurs in {hottest_month} at {fmt_num(hottest_val)}°C."
    )


def plot_inference_daily_max(daily_df):
    if daily_df.empty:
        return "Daily maximum indoor temperature is unavailable for the selected period."
    peak_day = daily_df.loc[daily_df["Daily Max Indoor Temp (°C)"].idxmax(), "date"]
    peak_val = daily_df["Daily Max Indoor Temp (°C)"].max()
    return (
        f"The daily maximum chart highlights peak heat days. "
        f"The highest daily indoor maximum is {fmt_num(peak_val)}°C on {peak_day}."
    )


def plot_inference_scatter(dff, xcol, ycol, xname, yname):
    corr = safe_corr(dff[xcol], dff[ycol])
    strength = describe_strength(corr)
    if pd.isna(corr):
        return f"The relationship between {xname} and {yname} cannot be inferred because of limited overlapping data."
    direction = "positive" if corr >= 0 else "negative"
    return (
        f"The scatter shows a {strength} {direction} relationship between {xname} and {yname} "
        f"(correlation = {corr:.2f})."
    )


def plot_inference_temp_diff(dff):
    mean_6f = dff["surface6f_minus_indoor"].mean()
    mean_terrace = dff["terrace_minus_indoor"].mean()
    terrace_text = (
        f"The terrace surface is on average {fmt_num(mean_terrace)}°C above indoor temperature."
        if not pd.isna(mean_terrace)
        else "Terrace differential is unavailable due to missing terrace temperature data."
    )
    return (
        f"The temperature differential plot compares surface heating against indoor air conditions. "
        f"The 6th floor surface differs from indoor temperature by an average of {fmt_num(mean_6f)}°C. "
        f"{terrace_text}"
    )


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Input")

uploaded_file = st.sidebar.file_uploader("Upload Excel file", type=["xlsx"])
file_path = uploaded_file if uploaded_file is not None else DEFAULT_FILE

try:
    df = load_data(file_path, SHEET_NAME)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

min_date = df[COL_TIMESTAMP].min().date()
max_date = df[COL_TIMESTAMP].max().date()

st.sidebar.subheader("1. Date Interval Range Selection")
date_range = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

dff = df[
    (df[COL_TIMESTAMP].dt.date >= start_date) &
    (df[COL_TIMESTAMP].dt.date <= end_date)
].copy()

st.sidebar.markdown("---")
st.sidebar.write(f"Rows in selected range: **{len(dff):,}**")

if dff.empty:
    st.warning("No data available in the selected date range.")
    st.stop()

# -----------------------------
# Header summary
# -----------------------------
st.markdown(
    f"""
    **Selected Interval:** {start_date} to {end_date}  
    **Records:** {len(dff):,}
    """
)

# -----------------------------
# KPI calculations
# -----------------------------
indoor_mean = dff[COL_INDOOR_TEMP].mean()
indoor_max = dff[COL_INDOOR_TEMP].max()
mean_rh = dff[COL_INDOOR_RH].mean()
hours_gt_30 = count_hours_above(dff[COL_INDOOR_TEMP], 30)
hours_gt_32 = count_hours_above(dff[COL_INDOOR_TEMP], 32)
hours_gt_70rh = count_hours_above(dff[COL_INDOOR_RH], 70)
terrace_max = dff[COL_SURFACE_TERRACE].max()
peak_irradiance = dff[COL_IRRADIANCE].max()

# -----------------------------
# 2. KPI Cards
# -----------------------------
st.header("2. KPI Cards")

kpi_cols_1 = st.columns(4)
with kpi_cols_1[0]:
    metric_card("Indoor Mean Temp", f"{fmt_num(indoor_mean)} °C", infer_indoor_mean(indoor_mean))
with kpi_cols_1[1]:
    metric_card("Indoor Max Temp", f"{fmt_num(indoor_max)} °C", infer_indoor_max(indoor_max))
with kpi_cols_1[2]:
    metric_card("Mean RH", f"{fmt_num(mean_rh)} %", infer_mean_rh(mean_rh))
with kpi_cols_1[3]:
    metric_card("Hours > 30°C", fmt_int(hours_gt_30), infer_hours_gt(hours_gt_30, 30))

kpi_cols_2 = st.columns(4)
with kpi_cols_2[0]:
    metric_card("Hours > 32°C", fmt_int(hours_gt_32), infer_hours_gt(hours_gt_32, 32))
with kpi_cols_2[1]:
    metric_card("Hours > 70% RH", fmt_int(hours_gt_70rh), infer_hours_gt_rh(hours_gt_70rh, 70))
with kpi_cols_2[2]:
    metric_card("Terrace Max Temp", f"{fmt_num(terrace_max)} °C", infer_terrace_max(terrace_max))
with kpi_cols_2[3]:
    metric_card("Peak Irradiance", f"{fmt_num(peak_irradiance)} W/m²", infer_peak_irradiance(peak_irradiance))

# -----------------------------
# 3. Thermal Baseline Trends
# -----------------------------
st.header("3. Thermal Baseline Trends")

tab1, tab2, tab3 = st.tabs(
    ["Full Time Series", "Monthly Average Chart", "Daily Max Indoor Temperature"]
)

# Full time series
with tab1:
    plot_df = dff[
        [
            COL_TIMESTAMP,
            COL_INDOOR_TEMP,
            COL_INDOOR_RH,
            COL_SURFACE_6F,
            COL_SURFACE_TERRACE,
            COL_IRRADIANCE,
        ]
    ].copy()

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=plot_df[COL_TIMESTAMP], y=plot_df[COL_INDOOR_TEMP],
        mode="lines", name="Indoor Temp (°C)"
    ))
    fig_ts.add_trace(go.Scatter(
        x=plot_df[COL_TIMESTAMP], y=plot_df[COL_INDOOR_RH],
        mode="lines", name="Indoor RH (%)", yaxis="y2"
    ))
    fig_ts.add_trace(go.Scatter(
        x=plot_df[COL_TIMESTAMP], y=plot_df[COL_SURFACE_6F],
        mode="lines", name="6th Floor Surface Temp (°C)"
    ))
    fig_ts.add_trace(go.Scatter(
        x=plot_df[COL_TIMESTAMP], y=plot_df[COL_SURFACE_TERRACE],
        mode="lines", name="Terrace Surface Temp (°C)"
    ))
    fig_ts.add_trace(go.Scatter(
        x=plot_df[COL_TIMESTAMP], y=plot_df[COL_IRRADIANCE],
        mode="lines", name="Irradiance (W/m²)", yaxis="y3"
    ))

    fig_ts.update_layout(
        title="Full Time Series: Indoor, Surface and Solar Variables",
        xaxis_title="Timestamp",
        yaxis=dict(title="Temperature (°C)"),
        yaxis2=dict(
            title="Relative Humidity (%)",
            overlaying="y",
            side="right",
            showgrid=False,
            position=0.95,
        ),
        yaxis3=dict(
            title="Irradiance (W/m²)",
            overlaying="y",
            side="right",
            showgrid=False,
            anchor="free",
            position=1.0,
        ),
        height=520,
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_ts, use_container_width=True)
    st.info(plot_inference_time_series(dff))

# Monthly average chart
with tab2:
    monthly = (
        dff.groupby("month", as_index=False)
        .agg(
            **{
                "Indoor Mean Temp (°C)": (COL_INDOOR_TEMP, "mean"),
                "Indoor Max Temp (°C)": (COL_INDOOR_TEMP, "max"),
                "Mean Irradiance (W/m²)": (COL_IRRADIANCE, "mean"),
            }
        )
    )

    fig_month = go.Figure()
    fig_month.add_trace(go.Bar(
        x=monthly["month"], y=monthly["Indoor Mean Temp (°C)"],
        name="Indoor Mean Temp (°C)"
    ))
    fig_month.add_trace(go.Scatter(
        x=monthly["month"], y=monthly["Indoor Max Temp (°C)"],
        mode="lines+markers", name="Indoor Max Temp (°C)"
    ))
    fig_month.add_trace(go.Scatter(
        x=monthly["month"], y=monthly["Mean Irradiance (W/m²)"],
        mode="lines+markers", name="Mean Irradiance (W/m²)", yaxis="y2"
    ))

    fig_month.update_layout(
        title="Monthly Average Indoor Temperature and Irradiance",
        xaxis_title="Month",
        yaxis=dict(title="Temperature (°C)"),
        yaxis2=dict(
            title="Irradiance (W/m²)",
            overlaying="y",
            side="right",
            showgrid=False
        ),
        height=500,
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_month, use_container_width=True)
    st.info(plot_inference_monthly(monthly))

# Daily max indoor temperature
with tab3:
    daily = (
        dff.groupby("date", as_index=False)
        .agg(
            **{
                "Daily Max Indoor Temp (°C)": (COL_INDOOR_TEMP, "max"),
                "Daily Max Irradiance (W/m²)": (COL_IRRADIANCE, "max"),
            }
        )
    )

    fig_daily = go.Figure()
    fig_daily.add_trace(go.Scatter(
        x=daily["date"], y=daily["Daily Max Indoor Temp (°C)"],
        mode="lines", name="Daily Max Indoor Temp (°C)"
    ))
    fig_daily.add_trace(go.Scatter(
        x=daily["date"], y=daily["Daily Max Irradiance (W/m²)"],
        mode="lines", name="Daily Max Irradiance (W/m²)", yaxis="y2"
    ))
    fig_daily.update_layout(
        title="Daily Maximum Indoor Temperature",
        xaxis_title="Date",
        yaxis=dict(title="Indoor Temperature (°C)"),
        yaxis2=dict(
            title="Irradiance (W/m²)",
            overlaying="y",
            side="right",
            showgrid=False
        ),
        height=500,
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_daily, use_container_width=True)
    st.info(plot_inference_daily_max(daily))

# -----------------------------
# 4. Solar and Surface Response
# -----------------------------
st.header("4. Solar and Surface Response")

tab4, tab5, tab6, tab7 = st.tabs(
    [
        "Indoor Temp vs Irradiance",
        "Terrace Temp vs Irradiance",
        "Surface vs Indoor",
        "Temperature Differential"
    ]
)

# Indoor temp vs irradiance
with tab4:
    scatter1 = dff[[COL_IRRADIANCE, COL_INDOOR_TEMP]].dropna()
    fig_sc1 = px.scatter(
        scatter1,
        x=COL_IRRADIANCE,
        y=COL_INDOOR_TEMP,
        trendline="ols",
        labels={
            COL_IRRADIANCE: "Irradiance (W/m²)",
            COL_INDOOR_TEMP: "Indoor Temperature (°C)"
        },
        title="Indoor Temperature vs Irradiance"
    )
    fig_sc1.update_layout(height=500)
    st.plotly_chart(fig_sc1, use_container_width=True)
    st.info(plot_inference_scatter(
        dff, COL_IRRADIANCE, COL_INDOOR_TEMP, "irradiance", "indoor temperature"
    ))

# Terrace temp vs irradiance
with tab5:
    scatter2 = dff[[COL_IRRADIANCE, COL_SURFACE_TERRACE]].dropna()
    fig_sc2 = px.scatter(
        scatter2,
        x=COL_IRRADIANCE,
        y=COL_SURFACE_TERRACE,
        trendline="ols",
        labels={
            COL_IRRADIANCE: "Irradiance (W/m²)",
            COL_SURFACE_TERRACE: "Terrace Surface Temperature (°C)"
        },
        title="Terrace Surface Temperature vs Irradiance"
    )
    fig_sc2.update_layout(height=500)
    st.plotly_chart(fig_sc2, use_container_width=True)
    st.info(plot_inference_scatter(
        dff, COL_IRRADIANCE, COL_SURFACE_TERRACE, "irradiance", "terrace surface temperature"
    ))

# Surface vs indoor
with tab6:
    left, right = st.columns(2)

    with left:
        sc_6f = dff[[COL_INDOOR_TEMP, COL_SURFACE_6F]].dropna()
        fig_sc3a = px.scatter(
            sc_6f,
            x=COL_INDOOR_TEMP,
            y=COL_SURFACE_6F,
            trendline="ols",
            labels={
                COL_INDOOR_TEMP: "Indoor Temperature (°C)",
                COL_SURFACE_6F: "6th Floor Surface Temperature (°C)"
            },
            title="6th Floor Surface vs Indoor Temperature"
        )
        fig_sc3a.update_layout(height=450)
        st.plotly_chart(fig_sc3a, use_container_width=True)
        st.info(plot_inference_scatter(
            dff, COL_INDOOR_TEMP, COL_SURFACE_6F, "indoor temperature", "6th floor surface temperature"
        ))

    with right:
        sc_terr = dff[[COL_INDOOR_TEMP, COL_SURFACE_TERRACE]].dropna()
        fig_sc3b = px.scatter(
            sc_terr,
            x=COL_INDOOR_TEMP,
            y=COL_SURFACE_TERRACE,
            trendline="ols",
            labels={
                COL_INDOOR_TEMP: "Indoor Temperature (°C)",
                COL_SURFACE_TERRACE: "Terrace Surface Temperature (°C)"
            },
            title="Terrace Surface vs Indoor Temperature"
        )
        fig_sc3b.update_layout(height=450)
        st.plotly_chart(fig_sc3b, use_container_width=True)
        st.info(plot_inference_scatter(
            dff, COL_INDOOR_TEMP, COL_SURFACE_TERRACE, "indoor temperature", "terrace surface temperature"
        ))

# Temperature differential
with tab7:
    diff_df = dff[[COL_TIMESTAMP, "surface6f_minus_indoor", "terrace_minus_indoor"]].copy()

    fig_diff = go.Figure()
    fig_diff.add_trace(go.Scatter(
        x=diff_df[COL_TIMESTAMP], y=diff_df["surface6f_minus_indoor"],
        mode="lines", name="6F Surface - Indoor (°C)"
    ))
    fig_diff.add_trace(go.Scatter(
        x=diff_df[COL_TIMESTAMP], y=diff_df["terrace_minus_indoor"],
        mode="lines", name="Terrace - Indoor (°C)"
    ))
    fig_diff.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_diff.update_layout(
        title="Temperature Differential Plot",
        xaxis_title="Timestamp",
        yaxis_title="Temperature Differential (°C)",
        height=500,
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_diff, use_container_width=True)
    st.info(plot_inference_temp_diff(dff))