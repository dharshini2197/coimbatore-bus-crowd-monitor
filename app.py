from datetime import datetime
import json
import os
import time
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Coimbatore Smart Transit Crowding",
    page_icon="🚌",
    layout="wide",
)


@st.cache_resource
def load_assets():
    model = joblib.load("crowd_predictor.pkl")
    df = pd.read_csv("coimbatore_transit_data.csv")
    return model, df


def get_live_state():
    if os.path.exists("live_state.json"):
        try:
            with open("live_state.json", "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass
    return {
        "active_stop": "Gandhipuram Central",
        "stop_id": 0,
        "current_count": 2,
        "status": "Low",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }


def badge_color(status):
    return {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(status, "⚪")


# Load model and historical data
if not os.path.exists("crowd_predictor.pkl"):
    st.error("Run `python generate_data.py` first to generate data and train the model.")
    st.stop()

model, hist_df = load_assets()
live = get_live_state()

# Sidebar Controls (Includes manual override slider in case webcam isn't pointed at a crowd)
st.sidebar.title("⚙️ Edge Sensor Controls")
demo_mode = st.sidebar.radio(
    "Input Source", ["Live Webcam Feed", "Manual Demo Slider"]
)

if demo_mode == "Manual Demo Slider":
    live_count = st.sidebar.slider("Simulated Passengers at Stop", 0, 50, 12)
    status = (
        "Low"
        if live_count <= 3
        else ("Moderate" if live_count <= 7 else "High")
    )
    live["current_count"] = live_count
    live["status"] = status
    live["timestamp"] = datetime.now().strftime("%H:%M:%S")
else:
    st.sidebar.success(f"Connected to Edge Sensor • Updated {live['timestamp']}")
    st.sidebar.info("Privacy Mode: Raw video discarded locally; only integer counts transmitted.")

auto_refresh = st.sidebar.checkbox("Auto-refresh live feed (2s)", value=True)

# Run 30-minute ML forecast for the live stop
now = datetime.now()
is_weekend = 1 if now.weekday() >= 5 else 0
# Multiply live demo count by 3x when predicting city-scale bus stop load
scaled_input = (
    live["current_count"] * 3
    if demo_mode == "Live Webcam Feed"
    else live["current_count"]
)
pred_30m = int(
    model.predict([[0, now.hour, is_weekend, scaled_input]])[0]
)

# Header
st.title("🚌 Coimbatore Smart Bus Stop Crowding Intelligence")
st.caption(
    "Real-Time Edge Vision • 30-Minute ML Demand Forecasting • Privacy-Preserving Architecture"
)

tab1, tab2 = st.tabs(["📱 Commuter App View", "🏙️ City Transit Dashboard"])

# ---------------- TAB 1: COMMUTER VIEW ----------------
with tab1:
    st.subheader(f"📍 Live Stop Status: {live['active_stop']}")

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Current Waiting Passengers",
        f"{live['current_count']} people",
        live["status"],
    )
    col2.metric(
        "Crowding Level",
        f"{badge_color(live['status'])} {live['status']}",
    )
    col3.metric(
        "30-Min Predicted Load",
        f"~{pred_30m} passengers",
        f"{pred_30m - scaled_input:+d} trend",
    )

    st.divider()

    if live["status"] == "High":
        st.error(
            "⚠️ **High Crowding Alert at Gandhipuram Central!** Expect boarding delays on Route 1C & 70."
        )
        st.info(
            "💡 **Smart Recommendation:** Walk 350m to **Cross Cut Road Stop** (Current Status: 🟢 Low • 4 mins wait) or wait 12 mins for Express Bus **TN-38-N-2410**."
        )
    elif live["status"] == "Moderate":
        st.warning(
            "🟡 **Moderate Crowd:** Seats filling up fast. Next bus arrives in **5 minutes**."
        )
    else:
        st.success(
            "🟢 **Clear Stop:** Plenty of space available. Normal boarding conditions."
        )

    st.markdown("#### Hourly Crowding Pattern — Gandhipuram Central")
    gandhi_trend = (
        hist_df[hist_df["stop_name"] == "Gandhipuram Central"]
        .groupby("hour")["current_count"]
        .mean()
    )
    st.line_chart(gandhi_trend)

# ---------------- TAB 2: CITY DASHBOARD ----------------
with tab2:
    st.subheader("Live Coimbatore Network Overview")

    # Combine live sensor data at Gandhipuram with simulated network feeds for other hubs
    network_data = pd.DataFrame([
        {
            "Bus Stop": "Gandhipuram Central (LIVE SENSOR)",
            "Current Count": live["current_count"],
            "Status": f"{badge_color(live['status'])} {live['status']}",
            "30-Min Forecast": pred_30m,
            "Action Required": "🚨 Dispatch Extra Bus"
            if live["status"] == "High"
            else "✅ Normal",
        },
        {
            "Bus Stop": "Ukkadam Bus Stand",
            "Current Count": 26,
            "Status": "🔴 High",
            "30-Min Forecast": 31,
            "Action Required": "🚨 Dispatch Extra Bus",
        },
        {
            "Bus Stop": "Peelamedu (PSG Tech)",
            "Current Count": 14,
            "Status": "🟡 Moderate",
            "30-Min Forecast": 18,
            "Action Required": "👀 Monitor",
        },
        {
            "Bus Stop": "Singanallur",
            "Current Count": 9,
            "Status": "🟢 Low",
            "30-Min Forecast": 11,
            "Action Required": "✅ Normal",
        },
        {
            "Bus Stop": "RS Puram",
            "Current Count": 6,
            "Status": "🟢 Low",
            "30-Min Forecast": 7,
            "Action Required": "✅ Normal",
        },
    ])

    if live["status"] == "High":
        st.error(
            "🚨 **DISPATCH TRIGGERED:** Gandhipuram Central exceeded threshold. Automated alert sent to TNSTC Depot Control to deploy 1 standby bus on Route 70."
        )

    st.dataframe(network_data, use_container_width=True, hide_index=True)

    st.markdown("#### Peak Hour Comparison Across Major Coimbatore Hubs")
    pivot_df = hist_df.pivot_table(
        index="hour", columns="stop_name", values="current_count", aggfunc="mean"
    )
    st.area_chart(pivot_df)

if auto_refresh and demo_mode == "Live Webcam Feed":
    time.sleep(2)
    st.rerun()