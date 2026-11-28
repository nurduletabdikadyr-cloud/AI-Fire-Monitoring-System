import io
import gzip
import hashlib
import html
from datetime import datetime

import requests
import numpy as np
import pandas as pd
import streamlit as st
import folium

from folium.plugins import FastMarkerCluster
from streamlit_folium import st_folium
from streamlit_autorefresh import st_autorefresh

from shapely.geometry import shape
from shapely import points
from shapely.strtree import STRtree

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DISASTER EYE",
    page_icon="🔥",
    layout="wide"
)

MAP_POINT_LIMIT = 10_000
NASA_DAYS = 5
REFRESH_MINUTES = 15

FIRMS_SOURCES = [
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT"
]

COUNTRY_GEOJSON_URL = (
    "https://raw.githubusercontent.com/"
    "nvkelso/natural-earth-vector/master/"
    "geojson/ne_110m_admin_0_countries.geojson"
)

# ============================================================
# DESIGN
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

div[data-testid="stMetric"] {
    background: #172235;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #29374c;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SECRETS
# ============================================================

def get_secret(section, key):
    try:
        return st.secrets[section][key]
    except Exception:
        return None


NASA_MAP_KEY = get_secret("nasa", "map_key")
TELEGRAM_TOKEN = get_secret("telegram", "bot_token")
TELEGRAM_CHAT_ID = get_secret("telegram", "chat_id")


# ============================================================
# TELEGRAM
# ============================================================

def telegram_send_message(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_TOKEN}/sendMessage"
    )

    try:
        response = requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message,
                "parse_mode": "HTML"
            },
            timeout=30
        )

        return response.ok

    except requests.RequestException:
        return False


def telegram_send_file(file_bytes, filename):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_TOKEN}/sendDocument"
    )

    try:
        response = requests.post(
            url,
            data={"chat_id": TELEGRAM_CHAT_ID},
            files={
                "document": (
                    filename,
                    file_bytes,
                    "application/gzip"
                )
            },
            timeout=180
        )

        return response.ok

    except requests.RequestException:
        return False


# ============================================================
# NASA FIRMS DATA
# ============================================================

@st.cache_data(ttl=900, show_spinner=False)
def load_nasa_data(map_key):
    all_data = []

    for satellite in FIRMS_SOURCES:

        url = (
            "https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
            f"{map_key}/{satellite}/world/{NASA_DAYS}"
        )

        try:

            response = requests.get(
                url,
                timeout=120
            )

            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code}: "
                    f"{response.text[:500]}"
                )

            if "Invalid MAP_KEY" in response.text:
                raise RuntimeError(
                    "NASA MAP_KEY жарамсыз."
                )

            df = pd.read_csv(
                io.StringIO(response.text)
            )

            if not df.empty:
                df["source"] = satellite
                all_data.append(df)

        except Exception as error:

            st.warning(
                f"{satellite}: деректер жүктелмеді. {error}"
            )

    if not all_data:
        return pd.DataFrame()

    data = pd.concat(
        all_data,
        ignore_index=True
    )

    required_columns = [
        "latitude",
        "longitude",
        "bright_ti4",
        "confidence",
        "frp",
        "acq_date",
        "acq_time"
    ]

    for column in required_columns:

        if column not in data.columns:
            data[column] = np.nan

    for column in [
        "latitude",
        "longitude",
        "bright_ti4",
        "frp"
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["frp"] = data["frp"].fillna(0)
    data["bright_ti4"] = data["bright_ti4"].fillna(300)

    data = data.dropna(
        subset=["latitude", "longitude"]
    )

    data = data[
        data["latitude"].between(-90, 90)
        & data["longitude"].between(-180, 180)
        ]

    data = data.drop_duplicates(
        subset=[
            "latitude",
            "longitude",
            "acq_date",
            "acq_time"
        ]
    )

    return data.reset_index(drop=True)


# ============================================================
# RISK CALCULATION
# ============================================================

def calculate_risk(data):
    df = data.copy()

    confidence = (
        df["confidence"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    confidence_score = confidence.map({
        "h": 100,
        "high": 100,
        "n": 65,
        "nominal": 65,
        "l": 35,
        "low": 35
    }).fillna(50)

    frp_score = (
            np.log1p(df["frp"].clip(lower=0))
            / np.log1p(300)
            * 100
    ).clip(0, 100)

    brightness_score = (
            (df["bright_ti4"] - 300) / 100 * 100
    ).clip(0, 100)

    df["risk"] = (
            confidence_score * 0.50
            + frp_score * 0.35
            + brightness_score * 0.15
    ).clip(0, 100).round(1)

    df["risk_level"] = np.select(
        [
            df["risk"] >= 75,
            df["risk"] >= 45
        ],
        [
            "HIGH",
            "MEDIUM"
        ],
        default="LOW"
    )

    return df


# ============================================================
# COUNTRY DATABASE
# ============================================================

@st.cache_resource
def load_country_database():
    response = requests.get(
        COUNTRY_GEOJSON_URL,
        timeout=60
    )

    response.raise_for_status()

    geojson = response.json()

    polygons = []
    names = []

    for feature in geojson["features"]:
        polygons.append(
            shape(feature["geometry"])
        )

        names.append(
            feature["properties"].get("ADMIN", "Unknown")
        )

    tree = STRtree(polygons)

    return polygons, names, tree


def add_country_names(data):
    df = data.copy()
    df["country"] = "Unassigned"

    try:

        polygons, names, tree = load_country_database()

        country_array = np.full(
            len(df),
            "Unassigned",
            dtype=object
        )

        names_array = np.array(names, dtype=object)

        chunk_size = 50_000

        for start in range(0, len(df), chunk_size):

            end = min(
                start + chunk_size,
                len(df)
            )

            chunk = df.iloc[start:end]

            point_array = points(
                chunk["longitude"].to_numpy(),
                chunk["latitude"].to_numpy()
            )

            matches = tree.query(
                point_array,
                predicate="within"
            )

            if matches.size == 0:
                continue

            point_indexes = matches[0]
            polygon_indexes = matches[1]

            country_array[
                start + point_indexes
                ] = names_array[polygon_indexes]

        df["country"] = country_array

    except Exception as error:

        st.warning(
            f"Елдер деректері жүктелмеді: {error}"
        )

    return df


# ============================================================
# FIRE ID
# ============================================================

def create_fire_id(row):
    raw = (
        f"{row['latitude']:.4f}_"
        f"{row['longitude']:.4f}_"
        f"{row['acq_date']}_"
        f"{row['acq_time']}"
    )

    return hashlib.md5(
        raw.encode()
    ).hexdigest()


# ============================================================
# MAP
# ============================================================

def create_fire_map(data):
    center = st.session_state.get(
        "map_center",
        [20, 0]
    )

    zoom = st.session_state.get(
        "map_zoom",
        2
    )

    m = folium.Map(
        location=center,
        zoom_start=zoom,
        min_zoom=2,
        max_zoom=12,
        tiles="CartoDB positron",
        control_scale=True,
        prefer_canvas=True
    )

    marker_data = []

    for _, row in data.iterrows():

        risk = float(row["risk"])

        if risk >= 75:
            color = "#ff2020"
        elif risk >= 45:
            color = "#ff9900"
        else:
            color = "#f5d442"

        popup = (
            f"Risk: {risk}/100 | "
            f"Level: {row['risk_level']} | "
            f"Country: {row['country']} | "
            f"FRP: {row['frp']} MW"
        )

        marker_data.append([
            row["latitude"],
            row["longitude"],
            color,
            popup
        ])

    # JavaScript cluster markers
    FastMarkerCluster(
        data=[
            [x[0], x[1]]
            for x in marker_data
        ],
        name="NASA Fire Detections"
    ).add_to(m)

    folium.LayerControl().add_to(m)

    return m


# ============================================================
# AUTOMATIC TELEGRAM ALERTS
# ============================================================

def send_new_fire_alerts(data):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return

    if "sent_fire_ids" not in st.session_state:
        st.session_state.sent_fire_ids = set()

        st.session_state.sent_fire_ids.update(
            data.apply(create_fire_id, axis=1)
        )

        return

    high_risk = data[
        data["risk"] >= 75
        ].copy()

    high_risk["fire_id"] = high_risk.apply(
        create_fire_id,
        axis=1
    )

    sent_ids = st.session_state.sent_fire_ids

    new_fires = high_risk[
        ~high_risk["fire_id"].isin(sent_ids)
    ]

    if new_fires.empty:
        return

    message = (
        "🔥 <b>DISASTER EYE ALERT</b>\n\n"
        f"New high-risk detections: {len(new_fires)}\n\n"
    )

    for _, row in new_fires.head(10).iterrows():
        message += (
            f"🌍 {html.escape(str(row['country']))}\n"
            f"Risk: {row['risk']}/100\n"
            f"FRP: {row['frp']} MW\n"
            f"Coordinates: "
            f"{row['latitude']:.3f}, "
            f"{row['longitude']:.3f}\n\n"
        )

    if telegram_send_message(message):
        sent_ids.update(
            new_fires["fire_id"].tolist()
        )


# ============================================================
# SEND REMAINING DATA
# ============================================================

def send_remaining_data(data):
    remaining = data.iloc[MAP_POINT_LIMIT:].copy()

    if remaining.empty:
        st.info("Қосымша деректер жоқ.")
        return

    chunk_size = 20_000

    total_parts = (
                          len(remaining) + chunk_size - 1
                  ) // chunk_size

    progress = st.progress(0)

    for part, start in enumerate(
            range(0, len(remaining), chunk_size),
            start=1
    ):

        chunk = remaining.iloc[
            start:start + chunk_size
        ]

        csv_data = chunk.to_csv(
            index=False
        ).encode("utf-8")

        compressed = gzip.compress(csv_data)

        if len(compressed) > 45 * 1024 * 1024:
            st.error(
                "Файл 45 MB шегінен асты."
            )
            return

        success = telegram_send_file(
            compressed,
            f"disaster_eye_part_{part}.csv.gz"
        )

        if not success:
            st.error(
                f"{part}-бөлік жіберілмеді."
            )
            return

        progress.progress(
            part / total_parts
        )

    st.success(
        f"{total_parts} файл Telegram-ға жіберілді!"
    )


# ============================================================
# HEADER
# ============================================================

st.title("🔥 DISASTER EYE")

st.caption(
    "Global Satellite Fire Monitoring System"
)

st.markdown("---")

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ Control Panel")

    st.write("🛰️ VIIRS NOAA-20")
    st.write("🛰️ VIIRS NOAA-21")

    st.write(f"🗺️ Map limit: {MAP_POINT_LIMIT:,}")
    st.write(f"🔄 Refresh: {REFRESH_MINUTES} minutes")

    if st.button("Refresh data now"):
        load_nasa_data.clear()
        st.rerun()

    st.markdown("---")

    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        st.success("Telegram configured")
    else:
        st.warning("Telegram not configured")

# ============================================================
# NASA KEY CHECK
# ============================================================

if not NASA_MAP_KEY:
    st.error(
        "NASA MAP KEY табылмады. "
        ".streamlit/secrets.toml файлын тексер."
    )

    st.stop()

# ============================================================
# AUTO REFRESH
# ============================================================

st_autorefresh(
    interval=REFRESH_MINUTES * 60 * 1000,
    key="disaster_eye_refresh"
)

# ============================================================
# LOAD NASA DATA
# ============================================================

with st.spinner("NASA FIRMS деректері жүктелуде..."):
    fires = load_nasa_data(NASA_MAP_KEY)

if fires.empty:
    st.error(
        "NASA FIRMS деректері жүктелмеді. "
        "Жоғарыдағы NASA API қатесін тексер."
    )

    st.stop()

# ============================================================
# PROCESS DATA
# ============================================================

fires = calculate_risk(fires)
fires = add_country_names(fires)

fires["fire_id"] = fires.apply(
    create_fire_id,
    axis=1
)

# ============================================================
# STATISTICS
# ============================================================

total_fires = len(fires)

high_count = int(
    (fires["risk"] >= 75).sum()
)

medium_count = int(
    (
            (fires["risk"] >= 45)
            & (fires["risk"] < 75)
    ).sum()
)

low_count = int(
    (fires["risk"] < 45).sum()
)

average_risk = round(
    fires["risk"].mean(),
    1
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "🔥 Total detections",
    f"{total_fires:,}"
)

col2.metric(
    "🔴 High risk",
    f"{high_count:,}"
)

col3.metric(
    "🟠 Medium risk",
    f"{medium_count:,}"
)

col4.metric(
    "📊 Average risk",
    f"{average_risk}/100"
)

# ============================================================
# COUNTRY STATISTICS
# ============================================================

st.markdown("---")
st.subheader("🌍 Country Statistics")

country_stats = (
    fires.groupby("country")
    .agg(
        detections=("latitude", "count"),
        average_risk=("risk", "mean"),
        high_risk=("risk", lambda x: (x >= 75).sum())
    )
    .reset_index()
    .sort_values(
        "detections",
        ascending=False
    )
)

country_stats["average_risk"] = (
    country_stats["average_risk"].round(1)
)

st.dataframe(
    country_stats,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# SELECT MAP POINTS
# ============================================================

map_data = fires.sort_values(
    ["risk", "frp"],
    ascending=False
).head(MAP_POINT_LIMIT)

# ============================================================
# GLOBAL MAP
# ============================================================

st.markdown("---")
st.subheader("🗺️ GLOBAL FIRE MAP")

st.caption(
    f"Map: {len(map_data):,} detections | "
    f"Total: {total_fires:,}"
)

fire_map = create_fire_map(map_data)

map_result = st_folium(
    fire_map,
    width=1200,
    height=650,
    key="disaster_eye_global_map",
    returned_objects=["center", "zoom"]
)

if map_result:

    if map_result.get("center"):
        st.session_state["map_center"] = [
            map_result["center"]["lat"],
            map_result["center"]["lng"]
        ]

    if map_result.get("zoom"):
        st.session_state["map_zoom"] = (
            map_result["zoom"]
        )

# ============================================================
# LEGEND
# ============================================================

st.markdown("""
### 🔎 Risk Legend

🔴 HIGH — 75–100

🟠 MEDIUM — 45–74

🟡 LOW — 0–44
""")

# ============================================================
# HIGH RISK TABLE
# ============================================================

st.markdown("---")
st.subheader("🚨 High Risk Detections")

high_risk_data = fires[
    fires["risk"] >= 75
    ].sort_values(
    "risk",
    ascending=False
)

st.dataframe(
    high_risk_data[
        [
            "latitude",
            "longitude",
            "country",
            "risk",
            "risk_level",
            "frp",
            "acq_date",
            "source"
        ]
    ].head(100),
    use_container_width=True,
    hide_index=True
)

# ============================================================
# TELEGRAM
# ============================================================

st.markdown("---")
st.subheader("📡 Telegram")

if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:

    if st.button("📨 Send test message"):

        if telegram_send_message(
                "🔥 DISASTER EYE\n\nTelegram connection successful!"
        ):
            st.success("Telegram жұмыс істеп тұр!")
        else:
            st.error("Telegram хабарламасы жіберілмеді.")

    if st.button("📤 Send remaining fire data"):
        send_remaining_data(fires)

    send_new_fire_alerts(fires)

else:

    st.warning(
        "Telegram secrets.toml баптауларын тексер."
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "DISASTER EYE | NASA FIRMS | Global Monitoring"
)

st.caption(
    "Satellite detections are thermal anomalies, "
    "not individually confirmed forest fires. "
    "Risk score is a heuristic indicator, "
    "not an official fire-spread forecast."
)

st.caption(
    "Last update: "
    + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
)
