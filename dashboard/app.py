"""ENERGIA — one-hour electricity demand forecasting and model analytics."""
from pathlib import Path
from html import escape
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from inference import FrozenModel, forecast, prepare_history

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODEL = ROOT / "model"
TEAL, NAVY, BLUE, GOLD, MUTED = "#0F766E", "#172D3B", "#4276A4", "#D49138", "#667989"
GRID = "#E5EBEF"

st.set_page_config(page_title="ENERGIA | Energy Forecasting", page_icon="⚡", layout="wide")
st.markdown("""
<style>
.stApp {background:#F7F9FA;}
.block-container {max-width: 1320px; padding: 2.4rem 3rem 3.5rem;}
[data-testid="stSidebar"] {background:#102C35; border-right:1px solid #173A43;}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {
  color:#E3F0F0 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#9DB9BE!important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.5rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.58rem .7rem; border-radius:.5rem;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#22514F;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1B4245;}
[data-testid="stSidebar"] hr {border-color:#345058;}
h1 {font-size:2.1rem!important; font-weight:720!important; letter-spacing:-.045em; line-height:1.18!important;}
h2 {font-size:1.35rem!important;letter-spacing:-.025em;}
h3 {font-size:1.06rem!important;letter-spacing:-.015em;}
[data-testid="stMetric"] {background:#fff;border:1px solid #E0E7EA; border-radius:14px; padding:19px 19px 17px; min-height:118px;}
[data-testid="stMetricValue"] {font-size:1.9rem;color:#143A3C; font-weight:700; letter-spacing:-.04em;}
[data-testid="stMetricLabel"] {font-weight:550;color:#566C79;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#455D6B!important;opacity:1!important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#BDD3D7!important;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#BDD3D7!important;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-color:#E0E7EA!important; border-radius:14px!important;}
[data-testid="stTabs"] [role="tablist"] {gap:.9rem;}
[data-testid="stTabs"] button {font-weight:600;}
[data-testid="stForm"] {background:#fff;border:1px solid #E0E7EA;border-radius:14px;}
.stButton button, .stDownloadButton button {border-radius:9px; font-weight:600;}
.energia-brand {font-size:1.7rem;font-weight:750;letter-spacing:-.06em;color:#F4FAFA;line-height:1.1;margin:6px 0 4px;}
.energia-brand .mark {color:#5EE0BA;}
.energia-hero {background:linear-gradient(115deg,#113B40,#17645D);border-radius:16px;padding:23px 26px;color:#fff; margin:2px 0 8px;}
.energia-hero .eyebrow {color:#A4E4D5;font-size:.74rem;font-weight:650;letter-spacing:.10em;text-transform:uppercase;}
.energia-hero .number {font-size:2.6rem;font-weight:700;letter-spacing:-.045em;margin:8px 0 2px;line-height:1.15;}
.energia-hero .unit {font-size:1rem;font-weight:500;color:#C4E4DE;margin-left:4px;}
.energia-hero .detail {color:#CFE5E4;font-size:.9rem;}
@media(max-width:800px) {.block-container {padding:1.5rem 1rem 2.5rem;}.energia-hero{padding:18px;}h1{font-size:1.7rem!important;}[data-testid="stMetricValue"] {font-size:1.5rem;}}
@media(prefers-reduced-motion:reduce) {* {scroll-behavior:auto!important;}}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def table(name, index_col=None):
    return pd.read_csv(ASSETS / name, index_col=index_col)

@st.cache_data
def read_series(name):
    return pd.read_csv(ASSETS / name, parse_dates=["timestamp"])

@st.cache_resource
def load_model():
    return FrozenModel()

def exists(name):
    return (ASSETS / name).is_file()

def meta(name, folder=ASSETS):
    return json.loads((folder / name).read_text())

def section(title, subtitle):
    st.title(title)
    st.caption(subtitle)

def plot(fig, *, height=310, x_title=None, y_title=None):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        height=height, margin=dict(l=12,r=20,t=26,b=14),
        font=dict(color=NAVY, size=12, family="Arial, sans-serif"),
        legend=dict(orientation="h", x=0, y=1.12, font=dict(color=NAVY)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, title_text=x_title, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, title_text=y_title, tickfont=dict(color=MUTED))
    st.plotly_chart(fig, width="stretch", config={"displaylogo":False,"modeBarButtonsToRemove":["lasso2d","select2d"]})

def show_table(frame, decimals=4, *, hide_index=False):
    display=frame.copy()
    for column in display.select_dtypes(include="number"):
        display[column]=display[column].round(decimals)
    st.dataframe(display, width="stretch", hide_index=hide_index)

def chart_image(name, caption=None):
    if exists(name):
        st.image(str(ASSETS / name), caption=caption, width="stretch")

def kpis(items):
    for col, (label, value, help_text) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=help_text)

def download(frame, filename, label):
    st.download_button(label,frame.to_csv(index=False).encode(),filename,"text/csv")

def observed_chart(frame):
    frame=frame[["timestamp","actual_kwh","prediction_kwh"]].set_index("timestamp").sort_index()
    full=frame.reindex(pd.date_range(frame.index.min(),frame.index.max(),freq="h"))
    fig=go.Figure()
    fig.add_scatter(x=full.index,y=full.actual_kwh,name="Observed",line=dict(color=BLUE,width=1.8),connectgaps=False)
    fig.add_scatter(x=full.index,y=full.prediction_kwh,name="Forecast",line=dict(color=TEAL,width=2),connectgaps=False)
    plot(fig,y_title="Energy (kWh)",height=330)

def benchmark_chart():
    df=metrics.reset_index(names="Model").sort_values("RMSE",ascending=False)
    fig=go.Figure(go.Bar(x=df.RMSE,y=df.Model,orientation="h",
        marker_color=[TEAL if name=="Dense neural network" else "#9BB6C6" for name in df.Model],
        text=[f"{x:.3f}" for x in df.RMSE],textposition="outside",cliponaxis=False,
        hovertemplate="%{y}<br>RMSE %{x:.4f} kWh<extra></extra>"))
    fig.update_xaxes(range=[0,float(df.RMSE.max())*1.18])
    plot(fig,height=310,x_title="RMSE (kWh) · lower is better")

def demo_data():
    if exists("sample_hourly.csv"):
        return table("sample_hourly.csv"), "Historical example"
    # Synthetic demonstration when the private source data are not distributed.
    dates=pd.date_range("2026-01-15 00:00",periods=24,freq="h")
    values=np.round(0.65+0.35*np.sin((np.arange(24)-7)*2*np.pi/24)+0.15*(np.arange(24)>=17),4)
    return pd.DataFrame({"timestamp":dates,"consumption_kwh":values}), "Synthetic example"

metrics=table("verified_test_metrics.csv",0)
summary=meta("integrated_evaluation_summary.json") if exists("integrated_evaluation_summary.json") else meta("evaluation_summary.json")
split=meta("split_config.json")
frozen=meta("frozen_selection.json",MODEL)
dnn=metrics.loc["Dense neural network"]

def open_forecast():
    st.session_state.navigation="Forecast"

def overview():
    section("Energy overview","Next-hour demand forecasting and historical model performance.")
    example, kind=demo_data()
    date,value,history=forecast(example,load_model())
    left,right=st.columns([1.05,1],gap="large")
    with left:
        st.markdown(f'<div class="energia-hero"><div class="eyebrow">{escape(kind)} · Next hour</div>'
                    f'<div class="number">{value:.3f}<span class="unit">kWh</span></div>'
                    f'<div class="detail">{date:%d %b %Y, %H:%M} · {escape(kind.lower())}, not a live meter</div></div>',
                    unsafe_allow_html=True)
        st.button("Forecast your consumption",type="primary",width="stretch",on_click=open_forecast)
    with right:
        with st.container(border=True):
            st.subheader("Forecast profile")
            st.write("One hour ahead")
            st.caption("24 consecutive hourly energy readings · 34 model inputs · frozen neural network")
            st.caption("Point forecast. No live connection or uncertainty interval.")
    kpis([("Test MAE",f"{dnn.MAE:.3f} kWh","Mean absolute error on the archived holdout."),
          ("Test RMSE",f"{dnn.RMSE:.3f} kWh","Root mean squared error on identical held-out timestamps."),
          ("RMSE reduction",f"{summary['rmse_improvement_vs_linear_percent']:.2f}%","Relative to linear regression; not energy savings."),
          ("Test observations",f"{summary['test_samples']:,}","Previously evaluated chronological test period.")])
    a,b=st.columns([1.45,1],gap="large")
    with a:
        with st.container(border=True):
            if exists("test_predictions.csv"):
                st.subheader("Observed vs forecast")
                pred=read_series("test_predictions.csv")
                count=st.selectbox("Historical test window", [24,168,336,720],index=1,format_func=lambda x:f"First {x} eligible hours")
                observed_chart(pred.head(count))
                st.caption("Observed previous-hour history was available at each forecast origin. Gaps are retained.")
            else:
                st.subheader("Example forecast")
                fig=go.Figure()
                fig.add_scatter(x=history.timestamp,y=history.consumption_kwh,name="Synthetic history",mode="lines",line=dict(color=BLUE,width=2))
                fig.add_scatter(x=[history.timestamp.iloc[-1],date],y=[history.consumption_kwh.iloc[-1],value],name="Next-hour forecast",mode="lines+markers",line=dict(color=TEAL,dash="dash",width=3))
                plot(fig,y_title="Energy (kWh)",height=330)
                st.caption("Synthetic demonstration. Observation-level historical test data are not published in this edition.")
    with b:
        with st.container(border=True):
            st.subheader("Model benchmark")
            st.caption("All models evaluated on the same test timestamps.")
            benchmark_chart()
    st.caption("Source: UCI household electricity consumption data · France, 2006–2010. Historical evaluation, not a prediction for every household.")

def prediction():
    section("Forecast","Estimate the next hour of household energy use from completed hourly readings.")
    sample, label=demo_data()
    with st.container(border=True):
        left,right=st.columns([1.5,1],gap="medium")
        with left:
            st.subheader("Your consumption history")
            st.caption("Provide 24 consecutive, completed hourly energy readings in kWh. Use local hour-start timestamps.")
        with right:
            if exists("demo_upload_hourly.csv"):
                st.download_button("Download historical demo CSV",(ASSETS/"demo_upload_hourly.csv").read_bytes(),
                    "energia_demo_readings.csv","text/csv",width="stretch",on_click="ignore")
                st.caption("Real UCI readings from a different date than the built-in example.")
        source=st.radio("Input source",[label,"Upload CSV / Excel","Enter 24 readings"],horizontal=True)
        if source==label:
            raw=sample.copy()
            st.caption("Demonstration readings only. The forecast is not a live meter value.")
        elif source=="Upload CSV / Excel":
            file=st.file_uploader("Upload hourly energy readings",type=["csv","xlsx"])
            st.caption("Required columns: timestamp, consumption_kwh. Files with earlier history are accepted; the newest 24 complete hours are used.")
            if file is None:
                st.download_button("Download CSV template",sample.to_csv(index=False).encode(),"energia_hourly_template.csv","text/csv",on_click="ignore")
                return
            try:
                raw=pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file,engine="openpyxl")
            except Exception:
                st.error("This file could not be read. Check that it is a valid CSV or XLSX file and try again.")
                return
        else:
            initial=pd.to_datetime(sample.timestamp.iloc[-1])
            a,b=st.columns(2)
            day=a.date_input("Date of last completed hour",initial.date())
            hour=b.number_input("Start of last completed hour",min_value=0,max_value=23,value=initial.hour)
            dates=pd.date_range(pd.Timestamp(day)+pd.Timedelta(hours=int(hour))-pd.Timedelta(hours=23),periods=24,freq="h")
            raw=st.data_editor(pd.DataFrame({"timestamp":dates,"consumption_kwh":sample.consumption_kwh.tolist()}),
                disabled=["timestamp"],column_config={"consumption_kwh":st.column_config.NumberColumn("Observed energy (kWh)",min_value=0.0,format="%.4f")},
                hide_index=True,width="stretch")
        try:
            validated=prepare_history(raw)
        except (ValueError,TypeError,OverflowError) as exc:
            st.error(f"Input not ready: {exc}")
            st.caption(f"Rows received: {len(raw):,}. Correct your readings before forecasting.")
            return
        next_hour=validated.timestamp.iloc[-1]+pd.Timedelta(hours=1)
        st.success(f"Ready to forecast · {len(raw):,} rows received · 24 consecutive hourly readings verified")
        st.caption(f"Input window: {validated.timestamp.iloc[0]:%d %b %Y %H:%M} to {validated.timestamp.iloc[-1]:%d %b %Y %H:%M} (hour starts).")
        st.caption(f"Forecast interval: {next_hour:%d %b %Y %H:%M} to {next_hour+pd.Timedelta(hours=1):%d %b %Y %H:%M}.")
        if source!="Enter 24 readings":
            st.dataframe(validated,hide_index=True,width="stretch",height=200,
                column_config={"consumption_kwh":st.column_config.NumberColumn("Observed energy (kWh)",format="%.4f")})
        run=st.button("Predict next hour",type="primary",width="stretch")
    if run:
        try:
            with st.spinner("Running the frozen neural network…"):
                date,value,history=forecast(validated,load_model())
            if not np.isfinite(value):
                raise ValueError("The model returned a non-finite estimate. Check the input scale and units.")
        except (ValueError,TypeError,OverflowError) as exc:
            st.error(str(exc))
            return
        end=date+pd.Timedelta(hours=1)
        st.subheader(f"Forecast · {date:%d %b %Y, %H:%M}")
        st.caption(f"Predicted interval: {date:%d %b %Y %H:%M} – {end:%d %b %Y %H:%M}")
        last=float(history.consumption_kwh.iloc[-1])
        mean=float(history.consumption_kwh.mean())
        kpis([("Predicted energy",f"{value:.4f} kWh","Raw point forecast."),("Last observed hour",f"{last:.4f} kWh",None),
              ("24-hour mean",f"{mean:.3f} kWh",None)])
        if value < 0:
            st.warning("The model returned a negative raw estimate. It is not physically valid and has not been silently clipped.")
        else:
            delta=value-last
            direction="higher than" if delta>0 else "lower than" if delta<0 else "equal to"
            description=f"The next-hour estimate is {abs(delta):.4f} kWh {direction} the last observed hour." if delta else "The estimate equals the last observed hour."
            if last>0 and delta:
                description+=f" ({abs(delta/last)*100:.1f}% difference.)"
            st.info(description+" This is a forecast comparison, not measured savings.")
        with st.container(border=True):
            fig=go.Figure()
            fig.add_scatter(x=history.timestamp,y=history.consumption_kwh,name="Observed",mode="lines+markers",line=dict(color=BLUE,width=2))
            fig.add_scatter(x=[history.timestamp.iloc[-1],date],y=[last,value],name="Forecast",mode="lines+markers",line=dict(color=TEAL,width=3,dash="dash"))
            plot(fig,y_title="Energy (kWh)",height=350)
            exported=pd.DataFrame({"timestamp":[date],"interval_end":[end],"prediction_kwh":[value],
                "last_observed_kwh":[last],"history_mean_kwh":[mean],"history_start":[history.timestamp.iloc[0]],
                "history_end":[history.timestamp.iloc[-1]],"model":["Frozen Dense DNN"]})
            st.download_button("Download forecast",exported.to_csv(index=False).encode(),"energia_forecast.csv","text/csv",on_click="ignore")
        st.caption("One-hour point estimate. The model has not been validated for your household and does not supply a prediction interval.")

def consumption():
    section("Consumption patterns","Explore the historical dataset and the inputs used to train the model.")
    q=split["quality_counts"]
    kpis([("Minute observations",f"{q['raw_rows']:,}",None),
          ("Complete hours",f"{q['complete_hours']:,}",None),
          ("Eligible model samples",f"{sum(split['counts'].values()):,}",None),
          ("Model features",str(split["feature_count"]),None)])
    if exists("processed_hourly.csv"):
        data=read_series("processed_hourly.csv")
        valid=data.dropna(subset=["consumption_kwh"])
        daily=valid.set_index("timestamp").consumption_kwh.resample("D").mean().rename("Mean kWh").reset_index()
        with st.container(border=True):
            st.subheader("Daily average consumption")
            period=st.date_input("Date range",(daily.timestamp.min().date(),daily.timestamp.max().date()),
                 min_value=daily.timestamp.min().date(),max_value=daily.timestamp.max().date())
            filtered=daily[daily.timestamp.dt.date.between(period[0],period[1])] if isinstance(period,(tuple,list)) and len(period)==2 else daily
            plot(px.line(filtered,x="timestamp",y="Mean kWh",render_mode="svg",color_discrete_sequence=[TEAL]),y_title="Mean kWh",height=340)
            st.caption("Development observations only; incomplete days are not treated as zero.")
        a,b=st.columns(2,gap="large")
        with a:
            with st.container(border=True):
                st.subheader("Typical hour of day")
                hours=valid.groupby(valid.timestamp.dt.hour).consumption_kwh.mean().rename("Mean kWh").reset_index().rename(columns={"timestamp":"Hour"})
                plot(px.bar(hours,x="Hour",y="Mean kWh",color_discrete_sequence=[TEAL]),y_title="Mean kWh")
        with b:
            with st.container(border=True):
                st.subheader("Energy distribution")
                plot(px.histogram(valid,x="consumption_kwh",nbins=50,color_discrete_sequence=[BLUE]),x_title="kWh",y_title="Observations")
    else:
        st.info("Observation-level development records are not distributed in this edition. The aggregate data audit and split remain available.")
    with st.container(border=True):
        st.subheader("Chronological data split")
        df=pd.DataFrame({"Split":list(split["counts"]),"Eligible samples":list(split["counts"].values())})
        fig=go.Figure(go.Bar(x=df["Eligible samples"],y=df.Split,orientation="h",marker_color=[TEAL,BLUE,GOLD],text=df["Eligible samples"],textposition="outside"))
        fig.update_xaxes(range=[0,max(df["Eligible samples"])*1.2])
        plot(fig,height=220,x_title="Eligible model samples")
        st.caption("Missing hours are kept as gaps before creating lag features. Scaling is fit on the training portion.")
    with st.expander("Data quality and source"):
        if exists("raw_audit.csv"):
            show_table(table("raw_audit.csv",0))
        st.write("Source: [UCI Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54).")

def performance():
    section("Model performance","Evaluate the frozen model against historical baselines and inspect error patterns.")
    kpis([("MAE",f"{dnn.MAE:.4f} kWh",None),("RMSE",f"{dnn.RMSE:.4f} kWh",None),
          ("R²",f"{dnn.R2:.4f}","Regression coefficient of determination, not classification accuracy."),
          ("Samples",f"{summary['test_samples']:,}",None)])
    with st.container(border=True):
        st.subheader("Benchmark comparison")
        benchmark_chart()
        show_table(metrics)
        download(metrics.reset_index(names="Model"),"test_benchmark.csv","Download metrics")
    if exists("test_predictions.csv"):
        frame=read_series("test_predictions.csv")
        with st.container(border=True):
            st.subheader("Inspect a forecast window")
            span=st.select_slider("Observations",options=[24,168,336,720,4805],value=168)
            start=st.slider("Start observation",0,max(1,len(frame)-span),0,disabled=span==len(frame))
            observed_chart(frame.iloc[start:start+span])
        a,b=st.columns(2,gap="large")
        with a:
            with st.container(border=True):
                st.subheader("Observed vs predicted")
                fig=px.scatter(frame,x="actual_kwh",y="prediction_kwh",render_mode="svg",opacity=.3,color_discrete_sequence=[TEAL])
                lo=min(frame.actual_kwh.min(),frame.prediction_kwh.min()); hi=max(frame.actual_kwh.max(),frame.prediction_kwh.max())
                fig.add_scatter(x=[lo,hi],y=[lo,hi],name="Perfect forecast",line=dict(color=GOLD,dash="dash"))
                plot(fig,x_title="Observed (kWh)",y_title="Predicted (kWh)")
        with b:
            with st.container(border=True):
                st.subheader("Residual distribution")
                plot(px.histogram(frame,x="residual_kwh",nbins=50,color_discrete_sequence=[BLUE]),x_title="Observed − predicted (kWh)",y_title="Count")
        download(frame,"test_predictions.csv","Download historical predictions")
    peak=table("peak_metrics.csv",0)
    with st.container(border=True):
        st.subheader("Performance during high demand")
        a,b=st.columns([1,1],gap="large")
        with a:
            plot(px.bar(peak.reset_index(names="Period"),x="Period",y="MAE",color="Period",color_discrete_sequence=[GOLD,TEAL]),y_title="MAE (kWh)")
        with b:
            st.metric("Peak-hour MAE",f"{peak.loc['Peak','MAE']:.3f} kWh")
            st.caption(f"Peak definition: actual demand above {summary['peak_threshold_kwh']:.3f} kWh, the development 90th percentile.")
            st.metric("Non-peak MAE",f"{peak.loc['Non-peak','MAE']:.3f} kWh")
        st.caption("Peak demand produces larger forecast errors. Results describe one historical household only.")

def experiments():
    section("Model lab","Training, generalization and validation diagnostics.")
    st.caption("Frozen architecture: 34 inputs → Dense 64 → Dense 32 → linear output. ReLU · Dropout 0.2 · SGD 0.01 · MSE · batch 64 · 40 epochs.")
    a,b,c,d,e=st.tabs(["Optimization","Fitting","Regularization","Validation","Model integrity"])
    with a:
        st.subheader("Gradient descent strategies")
        st.caption("Same initial weights, 1,024 development samples, four epochs and learning rate. Equal epochs do not mean equal update counts.")
        opt=table("optimization.csv")
        x,y=st.columns(2)
        with x:
            plot(px.bar(opt,x="method",y="RMSE",color="method",color_discrete_sequence=[BLUE,GOLD,TEAL]),y_title="Validation RMSE (kWh)")
        with y:
            plot(px.bar(opt,x="method",y="seconds",color="method",color_discrete_sequence=[BLUE,GOLD,TEAL]),y_title="Training time (seconds)")
        show_table(opt)
        chart_image("optimization.png","Archived learning curves.")
    with b:
        st.subheader("Underfitting, fitting and overfitting")
        st.caption("Capacity and epoch budget comparison on a 1,024-example training subset.")
        chart_image("fit_states.png")
        show_table(table("fit_states.csv"))
        st.caption("Interpret the actual validation curves and generalization gap rather than the candidate labels alone.")
    with c:
        st.subheader("Dropout and EarlyStopping")
        st.caption("Four original regularization settings. Both original EarlyStopping runs reached the 40-epoch cap.")
        show_table(table("regularization.csv"))
        chart_image("regularization.png")
        st.subheader("Extended EarlyStopping demonstration")
        st.caption("Exploratory, development-only run after the original test. Patience 6; restore best weights. Frozen model unchanged.")
        show_table(table("early_stopping_validation.csv"))
        chart_image("early_stopping_validation.png")
    with d:
        st.subheader("Traditional K-Fold vs chronological validation")
        if exists("cv_comparison_folds.csv"):
            folds=table("cv_comparison_folds.csv")
            summary_cv=folds.groupby("strategy").agg(mean_MAE=("MAE","mean"),mean_RMSE=("RMSE","mean"),mean_R2=("R2","mean"),future_folds=("future_train_rows",lambda x:int((x>0).sum())))
            show_table(summary_cv)
            fig=px.line(folds,x="fold",y="RMSE",color="strategy",markers=True,render_mode="svg",color_discrete_sequence=[GOLD,TEAL])
            plot(fig,y_title="Validation RMSE (kWh)",x_title="Fold")
            chart_image("cv_split_comparison.png","Training and validation periods for both strategies.")
            st.caption("Ordinary K-Fold trains on future samples in four of five folds; TimeSeriesSplit does so in none. Different fold dates and training sizes make scores descriptive, not directly comparable causal estimates. No test observations were used in this comparison.")
            with st.expander("Fold details"):
                show_table(folds,hide_index=True)
                download(folds,"cv_folds.csv","Download CV results")
        else:
            cv=table("cross_validation.csv")
            plot(px.line(cv,x="fold",y="RMSE",markers=True,render_mode="svg",color_discrete_sequence=[TEAL]),y_title="Validation RMSE (kWh)")
            show_table(cv)
        st.caption("Temporal validation is the appropriate information flow for forward forecasting. The original frozen model is unchanged.")
    with e:
        proof=meta("inference_verification.json")
        kpis([("Verified prediction rows",f"{proof['rows_verified']:,}",None),("Maximum difference",f"{proof['maximum_prediction_difference_kwh']:.2e} kWh",None)])
        st.write("The NumPy forward pass uses the frozen weights and scaling parameters. Dropout is inactive at inference.")
        st.subheader("Limitations")
        st.markdown("- One historical household; limited generalization.\n- Actual preceding hourly readings are needed.\n- Gaps reduce sample coverage.\n- Peak demand is harder to forecast.\n- No prediction interval or measured electricity savings.")
        st.caption("Future evaluation: new households, more recent independent test data, additional external features and multiple training seeds.")

with st.sidebar:
    st.markdown('<div class="energia-brand"><span class="mark">◉</span> ENERGIA</div>',unsafe_allow_html=True)
    st.caption("Energy forecasting")
    st.divider()
    page=st.radio("Navigation",["Overview","Forecast","Consumption","Performance","Model lab"],key="navigation",label_visibility="collapsed")
    st.divider()
    st.caption("Forecast horizon · 1 hour")
    st.caption("Model · Frozen DNN")
    st.caption("Data · Historical evaluation")

{"Overview":overview,"Forecast":prediction,"Consumption":consumption,"Performance":performance,"Model lab":experiments}[page]()
