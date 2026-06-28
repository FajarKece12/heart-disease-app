from io import BytesIO
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


st.set_page_config(page_title="Heart Disease Classification", layout="wide")

DATA_PATH = "heart.csv"
TARGET_COL = "HeartDisease"

# Fitur numerik kontinu yang dinormalisasi
NUMERIC_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]

# Fitur biner, tidak dinormalisasi dan tidak di-one-hot encoding
BINARY_COLS = ["FastingBS"]

# Fitur kategorikal yang di-one-hot encoding
CAT_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

ACTIVE_SPLIT_LABEL = "70:30"
ACTIVE_TEST_SIZE = 0.3

BEST_MODEL_PARAMS = {
    "colsample_bytree": 0.7,
    "learning_rate": 0.01,
    "max_depth": 5,
    "min_child_weight": 3,
    "n_estimators": 200,
    "subsample": 0.7,
}


default_states = {
    "raw_df": None,
    "processed_df": None,
    "active_model": None,
    "active_model_name": None,
    "active_split": None,
    "active_scaler": None,
    "feature_columns": None,
    "evaluation_summary": pd.DataFrame(),
    "evaluation_details": {},
    "trained_model": None,
    "best_params": BEST_MODEL_PARAMS,
}

for key, value in default_states.items():
    if key not in st.session_state:
        st.session_state[key] = value


@st.cache_data
def load_data(path=DATA_PATH):
    return pd.read_csv(path)



@st.cache_resource
def load_model_package():
    return joblib.load("heart_disease_model_best.joblib")

@st.cache_data
def preprocess_data(df):
    df = df.copy()

    chol_median = df.loc[df["Cholesterol"] != 0, "Cholesterol"].median()
    bp_median = df.loc[df["RestingBP"] != 0, "RestingBP"].median()

    df["Cholesterol"] = df["Cholesterol"].replace(0, chol_median)
    df["RestingBP"] = df["RestingBP"].replace(0, bp_median)

    # FastingBS tidak dimasukkan ke CAT_COLS, sehingga tetap 0 atau 1
    df_encoded = pd.get_dummies(df, columns=CAT_COLS, drop_first=False)

    return df_encoded


def split_and_scale(df, split_ratio):
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=split_ratio,
        stratify=y,
        random_state=42,
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()

    # Hanya fitur numerik kontinu yang dinormalisasi
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    return X_train, X_test, y_train, y_test, scaler


def get_preprocessing_audit(df, processed_df):
    chol_median = df.loc[df["Cholesterol"] != 0, "Cholesterol"].median()
    bp_median = df.loc[df["RestingBP"] != 0, "RestingBP"].median()

    steps = pd.DataFrame(
        [
            {
                "Langkah": "Load dataset lokal",
                "Detail": f"Membaca {DATA_PATH}",
                "Output": f"{df.shape[0]} baris, {df.shape[1]} kolom",
            },
            {
                "Langkah": "Cek missing value",
                "Detail": "Menghitung nilai kosong pada semua kolom",
                "Output": f"{int(df.isnull().sum().sum())} missing value",
            },
            {
                "Langkah": "Deteksi nilai 0 tidak valid",
                "Detail": "Cholesterol dan RestingBP tidak boleh bernilai 0",
                "Output": (
                    f"Cholesterol: {(df['Cholesterol'] == 0).sum()} baris, "
                    f"RestingBP: {(df['RestingBP'] == 0).sum()} baris"
                ),
            },
            {
                "Langkah": "Imputasi median",
                "Detail": "Nilai 0 diganti median dari nilai non-zero",
                "Output": (
                    f"Median Cholesterol: {chol_median:.2f}, "
                    f"Median RestingBP: {bp_median:.2f}"
                ),
            },
            {
                "Langkah": "One-hot encoding",
                "Detail": ", ".join(CAT_COLS),
                "Output": f"Jumlah fitur menjadi {processed_df.shape[1] - 1}",
            },
            {
                "Langkah": "Normalisasi StandardScaler",
                "Detail": "Normalisasi hanya pada Age, RestingBP, Cholesterol, MaxHR, dan Oldpeak",
                "Output": "FastingBS tidak dinormalisasi karena merupakan fitur biner 0/1",
            },
        ]
    )

    zero_summary = pd.DataFrame(
        {
            "Kolom": ["Cholesterol", "RestingBP"],
            "Jumlah 0 Sebelum": [
                int((df["Cholesterol"] == 0).sum()),
                int((df["RestingBP"] == 0).sum()),
            ],
            "Jumlah 0 Sesudah": [
                int((processed_df["Cholesterol"] == 0).sum()),
                int((processed_df["RestingBP"] == 0).sum()),
            ],
            "Nilai Imputasi": [chol_median, bp_median],
        }
    )

    return steps, zero_summary


def build_best_model():
    return XGBClassifier(
        **BEST_MODEL_PARAMS,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_test, y_prob),
        "y_test": y_test.to_numpy(),
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def train_best_model(df):
    feature_columns = df.drop(TARGET_COL, axis=1).columns.tolist()

    X_train, X_test, y_train, y_test, scaler = split_and_scale(
        df,
        ACTIVE_TEST_SIZE,
    )

    model = build_best_model()
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    summary = pd.DataFrame(
        [
            {
                "Model": "XGBoost Best Parameter",
                "Split": ACTIVE_SPLIT_LABEL,
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "F1": metrics["F1"],
                "AUC": metrics["AUC"],
            }
        ]
    )

    return summary, metrics, model, scaler, feature_columns


def prepare_prediction_input(input_df, feature_columns, scaler):
    processed = preprocess_data(input_df)

    processed = processed.reindex(columns=feature_columns, fill_value=0)

    # Hanya fitur numerik kontinu yang dinormalisasi
    processed[NUMERIC_COLS] = scaler.transform(processed[NUMERIC_COLS])

    # FastingBS tetap bernilai 0 atau 1
    return processed


def format_metric_df(df):
    return df.style.format(
        {
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1": "{:.4f}",
            "AUC": "{:.4f}",
        }
    )


try:
    raw_df = load_data()
    processed_df = preprocess_data(raw_df)
    st.session_state.raw_df = raw_df
    st.session_state.processed_df = processed_df

    model_package = load_model_package()
    best_model = model_package["model"]
    best_scaler = model_package["scaler"]
    feature_columns = model_package["feature_columns"]
    model_name = model_package["model_name"]
    split = model_package["split"]

    st.session_state.active_model = best_model
    st.session_state.active_scaler = best_scaler
    st.session_state.feature_columns = feature_columns
    st.session_state.active_model_name = model_name
    st.session_state.active_split = split

    X_train, X_test, y_train, y_test, _ = split_and_scale(
        processed_df,
        ACTIVE_TEST_SIZE,
    )

    details = evaluate_model(best_model, X_test, y_test)

    summary = pd.DataFrame(
        [{
            "Model": model_name,
            "Split": split,
            "Accuracy": details["Accuracy"],
            "Precision": details["Precision"],
            "Recall": details["Recall"],
            "F1": details["F1"],
            "AUC": details["AUC"],
        }]
    )

    st.session_state.evaluation_summary = summary
    st.session_state.evaluation_details = {
        (model_name, split): details
    }

except FileNotFoundError:
    raw_df = None
    processed_df = None


st.sidebar.markdown("## 🫀 Heart Disease App")
st.sidebar.caption("XGBoost Best Parameter | Split 70:30")

page = st.sidebar.radio(
    "Menu Navigasi",
    [
        "🏠 Dashboard & EDA",
        "🧹 Preprocessing",
        "🚀 Training Model",
        "📊 Evaluasi Model",
        "🔎 Feature Importance & Prediksi",
    ],
)


if page == "🏠 Dashboard & EDA":
    st.title("Dashboard & EDA")

    if raw_df is None:
        st.error(f"File {DATA_PATH} tidak ditemukan.")
    else:
        st.success(f"Dataset otomatis dibaca dari {DATA_PATH}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Jumlah Baris", raw_df.shape[0])
        col2.metric("Jumlah Kolom", raw_df.shape[1])
        col3.metric("Missing Values", int(raw_df.isnull().sum().sum()))

        st.subheader("Preview Dataset")
        st.dataframe(raw_df.head(), use_container_width=True)

        st.subheader("Statistik Deskriptif")
        st.dataframe(raw_df.describe(), use_container_width=True)

        fig = px.pie(raw_df, names=TARGET_COL, title="Distribusi Target")
        st.plotly_chart(fig, use_container_width=True)


elif page == "🧹 Preprocessing":
    st.title("Preprocessing")

    if raw_df is None:
        st.error(f"File {DATA_PATH} tidak ditemukan.")
    else:
        steps_df, zero_summary = get_preprocessing_audit(raw_df, processed_df)

        st.subheader("Langkah Preprocessing")
        st.dataframe(steps_df, use_container_width=True, hide_index=True)

        st.subheader("Audit Nilai 0 Tidak Valid")
        st.dataframe(zero_summary, use_container_width=True, hide_index=True)

        before_after = pd.DataFrame(
            {
                "Cholesterol Sebelum": raw_df["Cholesterol"].describe(),
                "Cholesterol Sesudah": processed_df["Cholesterol"].describe(),
                "RestingBP Sebelum": raw_df["RestingBP"].describe(),
                "RestingBP Sesudah": processed_df["RestingBP"].describe(),
            }
        )

        st.subheader("Perbandingan Statistik Sebelum dan Sesudah Imputasi")
        st.dataframe(before_after, use_container_width=True)

        st.subheader("Kolom Setelah One-hot Encoding")
        encoded_cols = [col for col in processed_df.columns if col not in raw_df.columns]
        st.dataframe(
            pd.DataFrame({"Fitur Baru": encoded_cols}),
            use_container_width=True,
        )

        st.subheader("Informasi Fitur Biner")
        st.info(
            "FastingBS merupakan fitur biner dengan nilai 0 dan 1, "
            "sehingga tidak dilakukan normalisasi dan tidak dilakukan one-hot encoding."
        )

        fasting_summary = pd.DataFrame(
            {
                "Fitur": ["FastingBS"],
                "Tipe": ["Biner"],
                "Nilai": ["0 dan 1"],
                "Perlakuan": ["Tidak dinormalisasi"],
            }
        )
        st.dataframe(fasting_summary, use_container_width=True, hide_index=True)

        st.subheader("Normalisasi StandardScaler")

        X_train, X_test, y_train, y_test, scaler = split_and_scale(
            processed_df,
            ACTIVE_TEST_SIZE,
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Fitur Dinormalisasi", len(NUMERIC_COLS))
        col2.metric("Metode", "StandardScaler")
        col3.metric("Split Training", "70%")

        st.info(
            "Normalisasi dilakukan setelah pembagian data 70:30. "
            "Nilai mean (μ) dan standar deviasi (σ) hanya dihitung dari data training, "
            "kemudian diterapkan pada data testing dan input prediksi pasien baru. "
            "FastingBS tidak dinormalisasi karena merupakan fitur biner."
        )

        scaler_info = pd.DataFrame(
            {
                "Fitur": NUMERIC_COLS,
                "Mean (μ) Data Training": scaler.mean_,
                "Standar Deviasi (σ) Data Training": scaler.scale_,
            }
        )

        st.dataframe(
            scaler_info.style.format(
                {
                    "Mean (μ) Data Training": "{:.4f}",
                    "Standar Deviasi (σ) Data Training": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Contoh Data Sebelum dan Sesudah Normalisasi")

        X_before = processed_df.drop(TARGET_COL, axis=1)

        X_train_original, _, _, _ = train_test_split(
            X_before,
            processed_df[TARGET_COL],
            test_size=ACTIVE_TEST_SIZE,
            stratify=processed_df[TARGET_COL],
            random_state=42,
        )

        normalization_compare = pd.DataFrame()

        for col in NUMERIC_COLS:
            normalization_compare[f"{col} Sebelum"] = (
                X_train_original[col].head(5).reset_index(drop=True)
            )
            normalization_compare[f"{col} Sesudah"] = (
                X_train[col].head(5).reset_index(drop=True)
            )

        # Tambahkan FastingBS agar terlihat tetap 0/1
        normalization_compare["FastingBS Tetap"] = (
            X_train_original["FastingBS"].head(5).reset_index(drop=True)
        )

        st.dataframe(
            normalization_compare.style.format("{:.4f}"),
            use_container_width=True,
        )

        st.subheader("Dataset Hasil Preprocessing")
        st.dataframe(processed_df.head(), use_container_width=True)

        csv = processed_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Dataset Preprocessed",
            csv,
            "preprocessed.csv",
            "text/csv",
        )


elif page == "🚀 Training Model":
    st.title("Training Model")

    if processed_df is None:
        st.error(f"File {DATA_PATH} tidak ditemukan.")
    else:
        st.info(
            "Aplikasi ini menggunakan satu model saja, yaitu XGBoost Best Parameter "
            "hasil optimasi pada rasio data 70:30."
        )

        col1, col2 = st.columns([1, 2])

        with col1:
            st.metric("Rasio Split", ACTIVE_SPLIT_LABEL)
            st.metric("Data Uji", "30%")

        with col2:
            st.subheader("Best Parameter yang Digunakan")
            st.json(BEST_MODEL_PARAMS)

        st.success(f"Model {st.session_state.active_model_name} dimuat dari heart_disease_model_best.joblib")

        if False and st.button("Train Model Best Parameter", type="primary"):
            with st.spinner("Melatih model XGBoost..."):
                start = time.time()

                summary, details, model, scaler, feature_columns = train_best_model(
                    processed_df
                )

                elapsed = time.time() - start

                st.session_state.evaluation_summary = summary
                st.session_state.evaluation_details = {
                    ("XGBoost Best Parameter", ACTIVE_SPLIT_LABEL): details
                }
                st.session_state.trained_model = {
                    "model": model,
                    "scaler": scaler,
                }
                st.session_state.feature_columns = feature_columns
                st.session_state.active_model = model
                st.session_state.active_scaler = scaler
                st.session_state.active_model_name = "XGBoost Best Parameter"
                st.session_state.active_split = ACTIVE_SPLIT_LABEL

            st.success(f"Training selesai dalam {elapsed:.2f} detik")

        if not st.session_state.evaluation_summary.empty:
            st.subheader("Ringkasan Evaluasi Model")
            st.dataframe(
                format_metric_df(st.session_state.evaluation_summary),
                use_container_width=True,
                hide_index=True,
            )


elif page == "📊 Evaluasi Model":
    st.title("Evaluasi Model")

    if st.session_state.evaluation_summary.empty:
        st.warning("Model belum dilatih.")
    else:
        summary = st.session_state.evaluation_summary

        st.subheader("Tabel Ringkasan Model")
        st.dataframe(
            format_metric_df(summary),
            use_container_width=True,
            hide_index=True,
        )

        model_name = st.session_state.active_model_name
        split = st.session_state.active_split
        key = (model_name, split)

        if key not in st.session_state.evaluation_details:
            st.error(
                f"Evaluasi untuk model {model_name} ({split}) tidak ditemukan."
            )
            st.write("Key yang tersedia:", list(st.session_state.evaluation_details.keys()))
            st.stop()

        details = st.session_state.evaluation_details[key]

        st.subheader("Metrik Evaluasi Detail")
        metrics_df = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Precision", "Recall", "F1", "AUC"],
                "Value": [
                    details["Accuracy"],
                    details["Precision"],
                    details["Recall"],
                    details["F1"],
                    details["AUC"],
                ],
            }
        )

        st.dataframe(
            metrics_df.style.format({"Value": "{:.4f}"}),
            use_container_width=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            cm = details["confusion_matrix"]
            cm_df = pd.DataFrame(
                cm,
                index=["Actual 0", "Actual 1"],
                columns=["Predicted 0", "Predicted 1"],
            )
            fig = px.imshow(
                cm_df,
                text_auto=True,
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("ROC Curve")
            fpr, tpr, _ = roc_curve(details["y_test"], details["y_prob"])

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name="ROC",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random",
                    line={"dash": "dash"},
                )
            )
            fig.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            st.plotly_chart(fig, use_container_width=True)


elif page == "🔎 Feature Importance & Prediksi":
    tab1, tab2 = st.tabs(["Feature Importance", "Prediksi Individu"])

    with tab1:
        st.title("Feature Importance")

        if st.session_state.active_model is None:
            st.warning("Latih model terlebih dahulu.")
        else:
            model = st.session_state.active_model
            feature_columns = st.session_state.feature_columns

            imp_df = pd.DataFrame(
                {
                    "Feature": feature_columns,
                    "Importance": model.feature_importances_,
                }
            ).sort_values(by="Importance", ascending=False)

            fig = px.bar(
                imp_df.head(15),
                x="Importance",
                y="Feature",
                orientation="h",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                imp_df,
                use_container_width=True,
                hide_index=True,
            )

    with tab2:
        st.title("Prediksi Individu")

        model = st.session_state.active_model
        scaler = st.session_state.active_scaler
        feature_columns = st.session_state.feature_columns

        if model is None or scaler is None or feature_columns is None:
            st.warning("Latih model terlebih dahulu.")
        else:
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.number_input("Age", min_value=20, max_value=100, value=50)
                sex = st.selectbox("Sex", ["M", "F"])
                chest_pain = st.selectbox(
                    "ChestPainType",
                    ["TA", "ATA", "NAP", "ASY"],
                )
                resting_bp = st.number_input(
                    "RestingBP",
                    min_value=0,
                    max_value=250,
                    value=120,
                )

            with col2:
                cholesterol = st.number_input(
                    "Cholesterol",
                    min_value=0,
                    max_value=700,
                    value=200,
                )
                fasting_bs = st.selectbox("FastingBS", [0, 1])
                resting_ecg = st.selectbox(
                    "RestingECG",
                    ["Normal", "ST", "LVH"],
                )
                max_hr = st.number_input(
                    "MaxHR",
                    min_value=50,
                    max_value=250,
                    value=150,
                )

            with col3:
                exercise_angina = st.selectbox("ExerciseAngina", ["N", "Y"])
                oldpeak = st.number_input(
                    "Oldpeak",
                    min_value=-3.0,
                    max_value=7.0,
                    value=0.0,
                    step=0.1,
                )
                st_slope = st.selectbox("ST_Slope", ["Up", "Flat", "Down"])

            if st.button("Prediksi"):
                input_df = pd.DataFrame(
                    [
                        {
                            "Age": age,
                            "Sex": sex,
                            "ChestPainType": chest_pain,
                            "RestingBP": resting_bp,
                            "Cholesterol": cholesterol,
                            "FastingBS": fasting_bs,
                            "RestingECG": resting_ecg,
                            "MaxHR": max_hr,
                            "ExerciseAngina": exercise_angina,
                            "Oldpeak": oldpeak,
                            "ST_Slope": st_slope,
                            TARGET_COL: 0,
                        }
                    ]
                )

                X_input = prepare_prediction_input(
                    input_df,
                    feature_columns,
                    scaler,
                )

                prob = float(model.predict_proba(X_input)[0, 1])
                pred = int(prob >= 0.5)

                if pred == 1:
                    st.error("Prediksi: Ada Penyakit Jantung")
                else:
                    st.success("Prediksi: Tidak Ada Penyakit Jantung")

                # st.metric("Probabilitas Penyakit Jantung", f"{prob:.2%}")
                # st.progress(int(prob * 100))

                st.subheader("Input Setelah Preprocessing")
                st.dataframe(X_input, use_container_width=True)