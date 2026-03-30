import streamlit as st
import numpy as np
import joblib
import pandas as pd  

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="🌱 Bean Classifier",
    page_icon="🌾",
    layout="wide"
)

# -----------------------------
# LOAD MODEL & SCALER
# -----------------------------
model = joblib.load("bean_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# CUSTOM CSS (UI IMPROVEMENT)
# -----------------------------
st.markdown("""
<style>

/* Force all sidebar text visible */
section[data-testid="stSidebar"] {
    color: white !important;
}

/* Slider labels */
div[data-baseweb="slider"] span {
    color: white !important;
    font-size: 14px;
}
            
/* ONLY change the filled (red) part */
div[data-baseweb="slider"] > div > div:first-child {
    background-color: #2e7d32 !important;
}


/* Slider min/max values */
div[data-baseweb="slider"] div {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.title("🌱 Dry Bean Classification App")
st.markdown("### AI-powered Bean Type Predictor")
st.write("Enter bean characteristics to predict its type.")

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("🧾 Input Features")

def user_input():
    Area = st.sidebar.slider("Area", 0.0, 200000.0, 50000.0)
    Perimeter = st.sidebar.slider("Perimeter", 0.0, 2000.0, 500.0)
    MajorAxisLength = st.sidebar.slider("Major Axis Length", 0.0, 1000.0, 300.0)
    MinorAxisLength = st.sidebar.slider("Minor Axis Length", 0.0, 1000.0, 200.0)
    AspectRatio = st.sidebar.slider("Aspect Ratio", 0.0, 5.0, 1.5)
    Eccentricity = st.sidebar.slider("Eccentricity", 0.0, 1.0, 0.7)
    ConvexArea = st.sidebar.slider("Convex Area", 0.0, 200000.0, 60000.0)
    EquivDiameter = st.sidebar.slider("Equivalent Diameter", 0.0, 1000.0, 300.0)
    Extent = st.sidebar.slider("Extent", 0.0, 1.0, 0.7)
    Solidity = st.sidebar.slider("Solidity", 0.0, 1.0, 0.9)
    Roundness = st.sidebar.slider("Roundness", 0.0, 1.0, 0.8)
    Compactness = st.sidebar.slider("Compactness", 0.0, 1.0, 0.8)
    ShapeFactor1 = st.sidebar.slider("ShapeFactor1", 0.0, 1.0, 0.5)
    ShapeFactor2 = st.sidebar.slider("ShapeFactor2", 0.0, 1.0, 0.5)
    ShapeFactor3 = st.sidebar.slider("ShapeFactor3", 0.0, 1.0, 0.5)
    ShapeFactor4 = st.sidebar.slider("ShapeFactor4", 0.0, 1.0, 0.5)

    import pandas as pd

    feature_names = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"
]

    data = pd.DataFrame([[
    Area, Perimeter, MajorAxisLength, MinorAxisLength,
    AspectRatio, Eccentricity, ConvexArea, EquivDiameter,
    Extent, Solidity, Roundness, Compactness,
    ShapeFactor1, ShapeFactor2, ShapeFactor3, ShapeFactor4
]], columns=feature_names)
    
    return data

input_data = user_input()

# -----------------------------
# MAIN LAYOUT
# -----------------------------
col1, col2 = st.columns([2,1], gap="large",)

with col1:
    st.subheader("📊 Input Summary")
    st.write(input_data)

with col2:
    st.image("dry_bean.png", width="stretch")

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔍 Predict Bean Type"):

    scaled_data = scaler.transform(input_data)

    scaled_data = pd.DataFrame(
    scaled_data,
    columns=input_data.columns
)
    prediction = model.predict(scaled_data)
    
    try:
        probs = model.predict_proba(scaled_data)
        confidence = np.max(probs)
    except:
        confidence = None

    encoder = joblib.load("encoder.pkl")

    prediction = model.predict(scaled_data)
    prediction_label = encoder.inverse_transform(prediction)

    st.success(f"🌟 Predicted Bean Type: **{prediction_label[0]}**")

    if confidence:
        st.info(f"📈 Confidence: {confidence*100:.2f}%")


import pandas as pd
import matplotlib.pyplot as plt

st.markdown("## 📊 Feature Importance")

# Works only for tree models (RandomForest)
if hasattr(model, "feature_importances_"):
    
    feature_names = [
        "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
        "AspectRatio", "Eccentricity", "ConvexArea", "EquivDiameter",
        "Extent", "Solidity", "Roundness", "Compactness",
        "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"
    ]

    importance = model.feature_importances_

    df_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    import seaborn as sns

    plt.figure(figsize=(8,5))
    sns.barplot(x="Importance", y="Feature", data=df_imp)

    st.pyplot(plt)

else:
    st.info("Feature importance available only for tree-based models.")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("Developed by Aatequa Ansari | Machine Learning Project")