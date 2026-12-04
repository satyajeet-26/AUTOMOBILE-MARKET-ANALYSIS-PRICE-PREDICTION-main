from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "docs" / "data" / "cars.csv"
MODEL_PATH = ROOT / "models" / "champion.joblib"
METADATA_PATH = ROOT / "models" / "champion_metadata.json"


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data["Cylinders"] = data["Cylinders"].fillna(6)
    return data


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


st.set_page_config(page_title="MarketIQ", page_icon="M", layout="wide")
st.markdown(
    "<style>[data-testid='stSidebar']{background:#111c2e}[data-testid='stSidebar'] *{color:#e8eef8}</style>",
    unsafe_allow_html=True,
)

data = load_data()
model, metadata = load_model()

page = st.sidebar.radio(
    "MarketIQ",
    [
        "Home",
        "Market Overview",
        "Vehicle Performance",
        "Fuel Efficiency",
        "Price Analysis",
        "Price Prediction",
        "Model Comparison",
        "Model Performance",
        "Model Version History",
        "About",
    ],
)

st.sidebar.caption("Verified local model artifact")
st.sidebar.metric("Observations", f"{len(data):,}")
st.sidebar.metric("Champion", metadata["model_name"].replace("_", " ").title())

if page == "Home":
    st.title("MarketIQ")
    st.subheader("Automobile market analysis and MSRP prediction")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vehicles", f"{len(data):,}")
    c2.metric("Manufacturers", data["Make"].nunique())
    c3.metric("Average MSRP", f"${data['MSRP'].mean():,.0f}")
    c4.metric("Average MPG", f"{data['MPG_City'].mean():.1f}")
    st.info("This application uses the bundled 2004 SASHELP.CARS dataset and a reproducible scikit-learn linear regression model.")

elif page == "Market Overview":
    st.title("Market Overview")
    origin = st.selectbox("Origin", ["All"] + sorted(data["Origin"].dropna().unique()))
    filtered = data if origin == "All" else data[data["Origin"] == origin]
    st.plotly_chart(px.histogram(filtered, x="Make", title="Vehicle records by manufacturer").update_xaxes(categoryorder="total descending"), use_container_width=True)
    st.plotly_chart(px.box(filtered, x="Type", y="MSRP", title="MSRP by vehicle type"), use_container_width=True)

elif page == "Vehicle Performance":
    st.title("Vehicle Performance")
    st.plotly_chart(px.scatter(data, x="Weight", y="Horsepower", color="Type", hover_data=["Make", "Model"], title="Weight vs horsepower"), use_container_width=True)

elif page == "Fuel Efficiency":
    st.title("Fuel Efficiency")
    st.plotly_chart(px.scatter(data, x="Weight", y="MPG_City", color="Type", hover_data=["Make", "Model"], title="Weight vs city MPG"), use_container_width=True)

elif page == "Price Analysis":
    st.title("Price Analysis")
    st.plotly_chart(px.histogram(data, x="MSRP", nbins=30, title="MSRP distribution"), use_container_width=True)
    st.plotly_chart(px.scatter(data, x="Horsepower", y="MSRP", color="Type", hover_data=["Make", "Model"], title="Horsepower vs MSRP"), use_container_width=True)

elif page == "Price Prediction":
    st.title("Automobile Price Prediction")
    st.caption("Enter complete vehicle characteristics, then generate an MSRP estimate.")
    values = {}
    c1, c2 = st.columns(2)
    defaults = {
        "Horsepower": 200,
        "EngineSize": 3.0,
        "Cylinders": 6,
        "Weight": 3500,
        "MPG_City": 20,
        "Wheelbase": 108,
    }
    ranges = {
        "Horsepower": (1, 2000),
        "EngineSize": (0.5, 12.0),
        "Cylinders": (2, 16),
        "Weight": (1000, 10000),
        "MPG_City": (1, 100),
        "Wheelbase": (50, 180),
    }
    for i, feature in enumerate(metadata["features"]):
        low, high = ranges[feature]
        container = c1 if i % 2 == 0 else c2
        values[feature] = container.number_input(feature, min_value=float(low), max_value=float(high), value=float(defaults[feature]), step=1.0)

    if st.button("Predict Price", type="primary"):
        invalid = [name for name, value in values.items() if value < ranges[name][0] or value > ranges[name][1]]
        if invalid:
            st.error("Invalid value for: " + ", ".join(invalid))
        else:
            sample = pd.DataFrame([values])[metadata["features"]]
            predicted = float(model.predict(sample)[0])
            st.success(f"Estimated MSRP: ${predicted:,.0f}")
            st.caption(f"Model: {metadata['model_name']} | Artifact version: {metadata['model_version']} | Estimate only")
            st.json(metadata["metrics"])

elif page == "Model Comparison":
    st.title("Model Comparison")
    metrics = metadata["metrics"]
    baseline_mae = None
    st.info("The approved artifact is the real lower-MAE model selected from the seeded holdout comparison. The comparison is described below.")
    st.write(pd.DataFrame([metrics]))

elif page == "Model Performance":
    st.title("Model Performance")
    st.json(metadata["metrics"])
    st.caption("Metrics are evaluated on the held-out test split, not training predictions.")

elif page == "Model Version History":
    st.title("Model Version History")
    st.write({
        "Approved model": metadata["model_name"],
        "Artifact version": metadata["model_version"],
        "Seed": metadata["seed"],
        "Holdout fraction": metadata["test_size"],
    })

elif page == "About":
    st.title("About the Project")
    st.markdown(
        """
        MarketIQ combines SAS Viya analysis programs, a reproducible Python/scikit-learn
        price pipeline, MLflow experiment tracking, automated validation, and this
        interactive deployment application.

        **Data:** 2004 SASHELP.CARS sample, 428 observations.
        **Target:** MSRP.
        **Features:** Horsepower, Engine Size, Cylinders, Weight, MPG City, Wheelbase.
        **Scope:** Browser and model estimates are for academic demonstration and do not
        reproduce SAS Viya execution or guarantee future market prices.
        """
    )
