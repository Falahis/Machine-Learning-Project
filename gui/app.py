import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"

st.set_page_config(page_title="Machine Learning Studio", page_icon="🧠", layout="wide")

@st.cache_resource
def load_artifacts():
    def load(project, filename):
        path = MODELS_DIR / project / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path.relative_to(BASE_DIR)}. Run the artifact-saving cell in the matching notebook.")
        return joblib.load(path)

    images_models = {
        "pca": load("images", "pca_100.joblib"),
        "scaler": load("images", "scaler_lr.joblib"),
        "logistic": load("images", "logistic_regression.joblib"),
        "knn": load("images", "knn.joblib"),
        "pca_300": load("images", "pca_300.joblib"),
        "kmeans": load("images", "kmeans.joblib"),
        "mapping": load("images", "cluster_mapping.joblib"),
        "metadata": load("images", "metadata.joblib"),
    }
    text_models = {
        "vectorizer": load("text", "tfidf_vectorizer.joblib"),
        "logistic": load("text", "logistic_regression.joblib"),
        "svm": load("text", "linear_svm.joblib"),
        "metadata": load("text", "metadata.joblib"),
    }
    numerical_models = {
        "preprocessor": load("numerical", "preprocessor.joblib"),
        "linear": load("numerical", "linear_regression.joblib"),
        "knn": load("numerical", "knn_regressor.joblib"),
        "voting": load("numerical", "voting_regressor.joblib"),
        "scratch": load("numerical", "scratch_model.joblib",) if (MODELS_DIR / "numerical" / "scratch_model.joblib").exists() else None,
        "metadata": load("numerical", "metadata.joblib"),
    }
    return images_models, text_models, numerical_models

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def prepare_car_input(values):
    raw = pd.DataFrame([values])
    engine_text = raw["engine"].fillna("").astype(str).str.upper()

    raw["engine_displacement"] = pd.to_numeric(
        engine_text.str.extract(r"(\d+(?:\.\d+)?)\s*L\b", expand=False),
        errors="coerce"
    )
    raw["engine_layout"] = engine_text.str.extract(
        r"\b(V|I|W|H|FLAT)\s*\d+\b", expand=False
    )
    cylinder_from_layout = engine_text.str.extract(
        r"\b(?:V|I|W|H|FLAT)\s*(\d+)\b", expand=False
    )
    cylinder_from_text = engine_text.str.extract(
        r"\b(\d+)\s*CYL(?:INDER)?S?\b", expand=False
    )
    raw["engine_cylinders"] = pd.to_numeric(
        cylinder_from_layout.fillna(cylinder_from_text), errors="coerce"
    )
    raw["horsepower"] = pd.to_numeric(
        engine_text.str.extract(r"(\d+(?:\.\d+)?)\s*HP\b", expand=False),
        errors="coerce"
    )
    raw["is_turbo"] = engine_text.str.contains(
        r"\bTURBO\b", regex=True
    ).astype(int)
    raw["mileage_per_year"] = (
        raw["milage"] / (2026 - raw["model_year"].clip(lower=1))
    )
    raw.drop(columns=["engine"], inplace=True)

    raw["accident"] = raw["accident"].fillna("unknown")
    for col in ["brand", "model", "ext_col", "int_col", "accident"]:
        raw[col] = raw[col].astype("string").str.strip().str.lower()

    raw["clean_title"] = raw["clean_title"].astype(int)
    ordered = [
        "brand", "model", "model_year", "milage", "fuel_type",
        "transmission", "ext_col", "int_col", "accident", "clean_title",
        "engine_displacement", "engine_layout", "engine_cylinders",
        "horsepower", "is_turbo", "mileage_per_year"
    ]
    return raw[ordered]

def main():
    st.title("Machine Learning Studio")
    st.caption("A unified interface for three trained machine-learning projects.")
    page = st.sidebar.radio(
        "Choose a project",
        ["Used Car Price Prediction", "Flowers Image Classification", "SMS Spam Detection"]
    )
    try:
        images_models, sms, cars = load_artifacts()
    except Exception as exc:
        st.error(str(exc))
        st.info("Your notebooks should export the fitted artifacts into the models folders. Execute each notebook through its final training cells, then run its export cell and restart this app.")
        st.stop()

    if page == "Flowers Image Classification":
        st.header("Flowers Image Classification")
        st.write("Upload a flower image and classify it using one of the fitted models.")
        model_name = st.selectbox("Model", ["Logistic Regression", "KNN", "K-Means"])
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded:
            try:
                with Image.open(uploaded) as img:
                    image = ImageOps.pad(
                        img.convert("RGB"), (320, 240),
                        method=Image.Resampling.LANCZOS,
                        color=(0, 0, 0), centering=(0.5, 0.5)
                    )
                left, right = st.columns([1, 1])
                with left:
                    st.image(image, caption="Input image", use_container_width=True)
                pixels = np.asarray(image, dtype=np.float32).flatten() / 255.0
                sample = pixels.reshape(1, -1)
                with right:
                    if model_name in ("Logistic Regression", "KNN"):
                        features = images_models["scaler"].transform(images_models["pca"].transform(sample))
                        model = images_models["logistic"] if model_name == "Logistic Regression" else images_models["knn"]
                        prediction = model.predict(features)[0]
                        st.metric("Predicted flower", str(prediction).title())
                        if model_name == "Logistic Regression" and hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(features)[0]
                            st.write("Class probabilities")
                            st.dataframe(
                                pd.DataFrame({"Class": model.classes_, "Probability": probabilities})
                                .sort_values("Probability", ascending=False).reset_index(drop=True),
                                hide_index=True, use_container_width=True
                            )
                    else:
                        pca_input = np.ascontiguousarray(
                            sample,
                            dtype=images_models["pca_300"].components_.dtype
                        )
                        cluster_features = images_models["pca_300"].transform(pca_input)
                        cluster_features = np.ascontiguousarray(
                            cluster_features,
                            dtype=images_models["kmeans"].cluster_centers_.dtype
                        )
                        cluster = int(images_models["kmeans"].predict(cluster_features)[0])
                        prediction = images_models["mapping"][cluster]
                        st.metric("Mapped flower class", str(prediction).title())
                        st.caption(f"K-Means is a clustering model. Cluster {cluster} is displayed as {prediction} using the notebook's cluster-to-class mapping.")
            except Exception as exc:
                st.error(f"Could not process this image: {exc}")

    elif page == "SMS Spam Detection":
        st.header("SMS Spam Detection")
        st.write("Enter a message to predict whether it is ham or spam.")
        model_name = st.selectbox("Model", ["Logistic Regression", "Linear SVM"])
        message = st.text_area("SMS message", height=160, placeholder="Type or paste an SMS message...")
        if st.button("Classify message", type="primary", disabled=not message.strip()):
            cleaned = clean_text(message)
            vector = sms["vectorizer"].transform([cleaned])
            model = sms["logistic"] if model_name == "Logistic Regression" else sms["svm"]
            prediction = model.predict(vector)[0]
            st.subheader("Prediction")
            st.success(str(prediction).upper() if prediction == "ham" else str(prediction).upper())
            st.caption(f"Model: {model_name}")
            if model_name == "Logistic Regression" and hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(vector)[0]
                st.write("Model probability estimates")
                st.dataframe(
                    pd.DataFrame({"Class": model.classes_, "Probability": probabilities})
                    .sort_values("Probability", ascending=False).reset_index(drop=True),
                    hide_index=True, use_container_width=True
                )
            else:
                st.caption("Linear SVM does not provide probability estimates in this notebook.")

    else:
        st.header("Used Car Price Prediction")
        st.write("Enter the original vehicle details. Engine-derived features are calculated automatically.")
        with st.form("car_form"):
            c1, c2 = st.columns(2)
            with c1:
                brand = st.text_input("Brand")
                model = st.text_input("Model")
                model_year = st.number_input("Model year", min_value=1, max_value=2100, value=2020, step=1)
                mileage = st.number_input("Mileage (miles)", min_value=0.0, value=30000.0, step=1000.0)
                fuel_type = st.text_input("Fuel type")
                engine = st.text_input("Engine description", placeholder="e.g. 300.0HP 3.7L V6 Cylinder Engine")
            with c2:
                transmission = st.text_input("Transmission")
                exterior = st.text_input("Exterior color")
                interior = st.text_input("Interior color")
                accident = st.text_input("Accident history", placeholder="Leave blank if unknown")
                clean_title = st.selectbox("Clean title", ["Yes", "No / Unknown"])
                selected_model = st.selectbox(
                    "Prediction model",
                    ["Linear Regression", "KNN Regressor", "Voting Regressor"] +
                    (["Linear Regression (from Scratch)"] if cars["scratch"] is not None else [])
                )
            submitted = st.form_submit_button("Predict car price", type="primary")
        if submitted:
            try:
                values = {
                    "brand": brand if brand.strip() else np.nan,
                    "model": model if model.strip() else np.nan,
                    "model_year": float(model_year),
                    "milage": float(mileage),
                    "fuel_type": fuel_type if fuel_type.strip() else np.nan,
                    "engine": engine if engine.strip() else np.nan,
                    "transmission": transmission if transmission.strip() else np.nan,
                    "ext_col": exterior if exterior.strip() else np.nan,
                    "int_col": interior if interior.strip() else np.nan,
                    "accident": accident if accident.strip() else np.nan,
                    "clean_title": 1 if clean_title == "Yes" else 0,
                }
                features = prepare_car_input(values)
                transformed = cars["preprocessor"].transform(features)
                if selected_model == "Linear Regression":
                    prediction = cars["linear"].predict(transformed)[0]
                elif selected_model == "KNN Regressor":
                    prediction = cars["knn"].predict(transformed)[0]
                elif selected_model == "Voting Regressor":
                    prediction = cars["voting"].predict(transformed)[0]
                else:
                    scratch = cars["scratch"]
                    dense = transformed.toarray().astype(np.float64)
                    standardized = (dense - scratch["X_mean"]) / scratch["X_std"]
                    prediction = (standardized @ scratch["weights"] + scratch["bias"])[0] * 1000
                prediction = max(float(prediction), 0.0)
                st.subheader("Estimated car price")
                st.metric("Predicted price", f"${prediction:,.2f}")
                st.caption(f"Model: {selected_model}")
            except Exception as exc:
                st.error(f"Could not generate a prediction: {exc}")

if __name__ == "__main__":
    main()
