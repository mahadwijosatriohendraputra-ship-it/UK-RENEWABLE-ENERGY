import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="UK Renewable Energy", page_icon="⚡", layout="wide")

TARGET = "Energy from renewable & waste sources"
FRAC = "Fraction from renewable sources and waste"
TEAL, AMBER, ROSE = "#2dd4bf", "#fbbf24", "#fb7185"
PALETTE = ["#2dd4bf", "#60a5fa", "#fbbf24", "#fb7185", "#a78bfa", "#34d399"]

st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:1300px}
[data-testid="stMetric"]{background:#131c2e;border:1px solid #22304a;border-radius:14px;padding:14px 18px}
[data-testid="stMetricLabel"]{opacity:.7}
.hero{background:linear-gradient(135deg,#0f766e 0%,#1d4ed8 100%);padding:26px 30px;border-radius:18px;margin-bottom:18px}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:6px 0 0;color:#dbeafe}
.pred{background:#131c2e;border:1px solid #22304a;border-radius:14px;padding:18px;text-align:center}
.pred h2{margin:0;color:#2dd4bf}.pred span{opacity:.7;font-size:.85rem}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return (pd.read_csv("UK_Renewable_Energy_ML_Dashboard.csv"),
            pd.read_csv("Model_Evaluation_Regression.csv"),
            pd.read_csv("Model_Evaluation_Classification.csv"))


@st.cache_resource
def load_models():
    try:
        return joblib.load("model_bundle.joblib")
    except Exception:
        return None


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
                      margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    fig.update_xaxes(gridcolor="#22304a")
    fig.update_yaxes(gridcolor="#22304a")
    return fig


df, reg_eval, clf_eval = load_data()
bundle = load_models()

st.markdown(f"""<div class="hero"><h1>⚡ UK Renewable Energy Dashboard</h1>
<p>Analisis tren, clustering era, dan pemodelan prediktif energi terbarukan Inggris
({int(df.Year.min())}–{int(df.Year.max())})</p></div>""", unsafe_allow_html=True)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("🎛️ Filter")
    y0, y1 = int(df.Year.min()), int(df.Year.max())
    yr = st.slider("Rentang tahun", y0, y1, (y0, y1))
    cl_all = sorted(df.Energy_Cluster_KMeans.unique())
    cl = st.multiselect("Cluster K-Means", cl_all, default=cl_all)
    st.caption("Filter berlaku untuk tab Ringkasan, Tren, dan Kontribusi.")

d = df[df.Year.between(*yr) & df.Energy_Cluster_KMeans.isin(cl)].sort_values("Year")
if d.empty:
    st.warning("Tidak ada data untuk filter ini.")
    st.stop()

tabs = st.tabs(["📊 Ringkasan", "📈 Tren & Cluster", "🧩 Kontribusi", "🤖 Evaluasi Model", "🔮 Prediksi"])

# ---------------- Ringkasan ----------------
with tabs[0]:
    first, last = d.iloc[0], d.iloc[-1]
    delta = (last[TARGET] / first[TARGET] - 1) * 100 if first[TARGET] else 0
    c = st.columns(4)
    c[0].metric("Rata-rata energi terbarukan", f"{d[TARGET].mean():,.2f}")
    c[1].metric(f"Nilai {int(last.Year)}", f"{last[TARGET]:,.2f}", f"{delta:+.1f}% vs {int(first.Year)}")
    c[2].metric("Fraksi terbarukan (rata-rata)", f"{d[FRAC].mean():.2f}%")
    c[3].metric("Tahun 'High Renewable Era'", f"{int(d.High_Renewable_Era.sum())} / {len(d)}")

    a, b = st.columns([3, 2])
    with a:
        f = px.area(d, x="Year", y=TARGET, title="Energi terbarukan per tahun")
        f.update_traces(line_color=TEAL, fillcolor="rgba(45,212,191,.25)")
        st.plotly_chart(style(f), use_container_width=True)
    with b:
        dec = d.groupby("Decade")[TARGET].mean().reset_index()
        dec["Decade"] = dec.Decade.astype(int).astype(str) + "s"
        f = px.bar(dec, x="Decade", y=TARGET, title="Rata-rata per dekade", text_auto=".1f")
        f.update_traces(marker_color=TEAL)
        st.plotly_chart(style(f), use_container_width=True)

# ---------------- Tren & Cluster ----------------
with tabs[1]:
    d2 = d.assign(Cluster=d.Energy_Cluster_KMeans.astype(str))
    f = px.scatter(d2, x="Year", y=TARGET, color="Cluster", size_max=14,
                   title="Clustering K-Means: era transisi energi terbarukan")
    f.update_traces(marker=dict(size=12, line=dict(width=1, color="#0b1220")))
    st.plotly_chart(style(f, 420), use_container_width=True)

    opts = [c for c in ["Hydroelectric power", "Wind, wave, tidal", "Solar photovoltaic", "Biomass",
                        "Wood", "Landfill gas"] if c in d.columns]
    pick = st.multiselect("Bandingkan sumber energi", opts, default=opts[:3])
    if pick:
        f = px.line(d, x="Year", y=pick, title="Tren per sumber energi", markers=True)
        st.plotly_chart(style(f, 400), use_container_width=True)

    g = [c for c in ["Renewable Energy Growth (%)", "Primary Energy Consumption Growth (%)"] if c in d.columns]
    if g:
        f = px.bar(d, x="Year", y=g, barmode="group", title="Pertumbuhan tahunan (%)")
        st.plotly_chart(style(f, 360), use_container_width=True)

# ---------------- Kontribusi ----------------
with tabs[2]:
    cc = [c for c in d.columns if c.endswith("Contribution (%)")]
    m = d[cc].mean().sort_values()
    m.index = [i.replace(" Contribution (%)", "") for i in m.index]
    a, b = st.columns(2)
    with a:
        f = px.bar(m, orientation="h", title="Rata-rata kontribusi (%)")
        f.update_traces(marker_color=TEAL)
        f.update_layout(showlegend=False, xaxis_title="%", yaxis_title="")
        st.plotly_chart(style(f, 480), use_container_width=True)
    with b:
        top = m.sort_values(ascending=False).head(6)
        rest = m.sum() - top.sum()
        top["Lainnya"] = max(rest, 0)
        f = px.pie(values=top.values, names=top.index, hole=.55, title="Komposisi (Top 6 + Lainnya)")
        st.plotly_chart(style(f, 480), use_container_width=True)

# ---------------- Evaluasi ----------------
with tabs[3]:
    a, b = st.columns(2)
    with a:
        st.subheader("Regresi")
        st.dataframe(reg_eval, use_container_width=True, hide_index=True)
        f = px.bar(reg_eval, x="Algorithm", y="RMSE", title="RMSE (lebih kecil = lebih baik)")
        f.update_traces(marker_color=ROSE)
        st.plotly_chart(style(f, 340), use_container_width=True)
    with b:
        st.subheader("Klasifikasi")
        st.dataframe(clf_eval, use_container_width=True, hide_index=True)
        f = px.bar(clf_eval, x="Algorithm", y=["F1-Score", "ROC-AUC"], barmode="group",
                   title="F1-Score & ROC-AUC")
        st.plotly_chart(style(f, 340), use_container_width=True)

    f = go.Figure()
    f.add_scatter(x=d.Year, y=d[TARGET], name="Aktual", line=dict(color="#e6edf7", width=3))
    f.add_scatter(x=d.Year, y=d.Predicted_Renewable_SVR, name="SVR (tuned)", line=dict(color=TEAL, dash="dash"))
    f.add_scatter(x=d.Year, y=d.Predicted_Renewable_LR, name="Linear Reg.", line=dict(color=AMBER, dash="dot"))
    f.update_layout(title="Aktual vs Prediksi")
    st.plotly_chart(style(f, 400), use_container_width=True)

# ---------------- Prediksi ----------------
with tabs[4]:
    if bundle is None:
        st.info("File `model_bundle.joblib` belum ada. Jalankan cell terakhir notebook "
                "(12. Simpan Model) lalu taruh file-nya di folder yang sama dengan app.py.")
    else:
        feats = bundle["feature_cols"]
        decades = sorted(df.Decade.unique())
        med = df[[f for f in feats if f in df.columns]].median()
        st.caption("Atur nilai fitur. Fitur yang tidak ditampilkan memakai nilai median data.")
        key = [f for f in ["Year", "Total energy consumption of primary fuels and equivalents",
                           "Hydroelectric power", "Wind, wave, tidal", "Solar photovoltaic", "Biomass"]
               if f in feats]
        vals = {}
        cols = st.columns(3)
        for i, f in enumerate(key):
            lo, hi = float(df[f].min()), float(df[f].max())
            if f == "Year":
                vals[f] = cols[i % 3].slider(f, int(lo), int(hi) + 10, int(med[f]))
            else:
                vals[f] = cols[i % 3].slider(f, lo, hi if hi > lo else lo + 1, float(med[f]))
        with st.expander("Fitur lainnya"):
            oc = st.columns(3)
            for i, f in enumerate([f for f in feats if f not in key and f != "Decade_Encoded"]):
                lo, hi = float(df[f].min()), float(df[f].max())
                vals[f] = oc[i % 3].number_input(f, value=float(med[f]), min_value=lo - abs(hi - lo),
                                                 max_value=hi + abs(hi - lo) + 1.0)
        dec = (int(vals["Year"]) // 10) * 10
        vals["Decade_Encoded"] = float(decades.index(dec)) if dec in decades else float(len(decades) - 1) + (dec - decades[-1]) / 10
        row = pd.DataFrame([[vals[f] for f in feats]], columns=feats)

        p_svr = bundle["svr"].predict(bundle["scaler"].transform(row))[0]
        p_lr = bundle["lr"].predict(bundle["scaler"].transform(row))[0]
        prob = bundle["clf"].predict_proba(bundle["scaler_clf"].transform(row))[0, 1]

        st.markdown("### Hasil prediksi")
        r = st.columns(3)
        r[0].markdown(f'<div class="pred"><span>Energi terbarukan (SVR)</span><h2>{p_svr:,.2f}</h2></div>', unsafe_allow_html=True)
        r[1].markdown(f'<div class="pred"><span>Energi terbarukan (Linear Reg.)</span><h2>{p_lr:,.2f}</h2></div>', unsafe_allow_html=True)
        label = "High Renewable Era" if prob >= .5 else "Low Renewable Era"
        r[2].markdown(f'<div class="pred"><span>Klasifikasi era</span><h2>{label}</h2><span>peluang High: {prob*100:.1f}%</span></div>', unsafe_allow_html=True)

with st.expander("🗂️ Data mentah"):
    st.dataframe(d, use_container_width=True)
    st.download_button("Download CSV (terfilter)", d.to_csv(index=False).encode(), "filtered.csv", "text/csv")
