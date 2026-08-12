import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PlacementAI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# FILE SETTINGS
# ============================================================

MODEL_PATH = "model.pkl"

# Change ONLY this filename if your CSV has a different name.
DATASET_PATH = "student_placement_synthetic.csv"


# ============================================================
# SESSION STATE
# ============================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_email" not in st.session_state:
    st.session_state.user_email = ""

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"

if "history" not in st.session_state:
    st.session_state.history = []


# ============================================================
# PROFESSIONAL STREAMLIT STYLE
#
# This does NOT create HTML boxes/components.
# It only adjusts Streamlit's appearance.
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1400px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,0.18);
            border-radius: 12px;
            padding: 16px;
        }

        .stButton > button {
            border-radius: 9px;
            min-height: 42px;
            font-weight: 600;
        }

        div[data-baseweb="tab-list"] {
            gap: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOGIN USERS
# ============================================================

def get_users():
    """
    Uses Streamlit secrets when available.

    .streamlit/secrets.toml

    [users]
    admin@gmail.com = "admin123"
    student@gmail.com = "student123"
    """

    try:
        if "users" in st.secrets:
            return dict(st.secrets["users"])
    except Exception:
        pass

    # Default accounts.
    # Change these before deploying publicly.
    return {
        "admin@gmail.com": "admin123",
        "student@gmail.com": "student123",
    }


# ============================================================
# MODEL LOADER
# ============================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


# ============================================================
# DATASET LOADER
# ============================================================

@st.cache_data
def load_dataset():
    if not os.path.exists(DATASET_PATH):
        return None

    try:
        return pd.read_csv(DATASET_PATH)
    except Exception:
        return None


model = load_model()
dataset = load_dataset()


# ============================================================
# MODEL FEATURE DETECTION
# ============================================================

def get_model_features():
    """
    Attempts to find the exact features used by the model.
    Works with many sklearn estimators and pipelines.
    """

    if model is None:
        return []

    # Standard sklearn model
    if hasattr(model, "feature_names_in_"):
        try:
            return list(model.feature_names_in_)
        except Exception:
            pass

    # sklearn Pipeline
    if hasattr(model, "named_steps"):
        try:
            for _, step in model.named_steps.items():
                if hasattr(step, "feature_names_in_"):
                    return list(step.feature_names_in_)
        except Exception:
            pass

    return []


# ============================================================
# TARGET COLUMN DETECTION
# ============================================================

def get_target_column(df):
    if df is None:
        return None

    possible_targets = [
        "Placed",
        "placed",
        "Placement",
        "placement",
        "PlacementStatus",
        "placement_status",
        "Status",
        "status",
        "Target",
        "target",
        "Label",
        "label",
        "Outcome",
        "outcome",
    ]

    for column in possible_targets:
        if column in df.columns:
            return column

    return None


# ============================================================
# CONVERT RESULT TO PLACED / NOT PLACED
# ============================================================

def result_is_placed(value):
    text = str(value).strip().lower()

    return text in {
        "1",
        "yes",
        "y",
        "true",
        "placed",
        "selected",
        "pass",
        "passed",
        "successful",
    }


# ============================================================
# PREPARE DATA FOR MODEL
# ============================================================

def prepare_model_input(dataframe):
    frame = dataframe.copy()

    target = get_target_column(frame)

    if target is not None and target in frame.columns:
        frame = frame.drop(columns=[target])

    features = get_model_features()

    if features:

        # Add missing features
        for feature in features:
            if feature not in frame.columns:
                frame[feature] = 0

        # Exact model order
        frame = frame[features]

    return frame


# ============================================================
# PREDICT
# ============================================================

def predict_dataframe(dataframe):
    if model is None:
        raise RuntimeError(
            "model.pkl was not found."
        )

    prepared = prepare_model_input(dataframe)

    predictions = model.predict(prepared)

    probabilities = None

    if hasattr(model, "predict_proba"):
        try:
            probabilities = np.max(
                model.predict_proba(prepared),
                axis=1,
            )
        except Exception:
            probabilities = None

    return predictions, probabilities


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(
    method,
    result,
    probability=None,
):
    if result_is_placed(result):
        status = "Placed"
    else:
        status = "Not Placed"

    if probability is None:
        confidence = "N/A"
    else:
        confidence = f"{float(probability) * 100:.2f}%"

    st.session_state.history.append(
        {
            "Date": datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),
            "Method": method,
            "Prediction": status,
            "Confidence": confidence,
        }
    )


# ============================================================
# LOGIN PAGE
# ============================================================

def login_page():

    st.title("🎓 PlacementAI")

    st.caption(
        "Student Placement Prediction System"
    )

    st.write("")
    st.write("")

    left, center, right = st.columns(
        [1, 1.25, 1]
    )

    with center:

        st.subheader("Welcome back")

        st.write(
            "Sign in to continue to your dashboard."
        )

        with st.form("login_form"):

            email = st.text_input(
                "Email",
                placeholder="name@example.com",
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password",
            )

            submitted = st.form_submit_button(
                "Sign in",
                type="primary",
                use_container_width=True,
            )

        if submitted:

            email = email.strip().lower()

            users = get_users()

            if (
                email in users
                and str(users[email]) == password
            ):

                st.session_state.logged_in = True
                st.session_state.user_email = email
                st.session_state.current_page = "Dashboard"

                st.rerun()

            else:

                st.error(
                    "Incorrect email or password."
                )

        st.caption(
            "Authorized users only"
        )


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        st.title("🎓 PlacementAI")

        st.caption(
            "Student Intelligence Platform"
        )

        st.divider()

        st.caption("WORKSPACE")

        if st.button(
            "🏠  Dashboard",
            use_container_width=True,
        ):
            st.session_state.current_page = "Dashboard"
            st.rerun()

        if st.button(
            "🎯  Prediction",
            use_container_width=True,
        ):
            st.session_state.current_page = "Prediction"
            st.rerun()

        if st.button(
            "📜  History",
            use_container_width=True,
        ):
            st.session_state.current_page = "History"
            st.rerun()

        st.divider()

        st.caption("ACCOUNT")

        st.write(
            f"👤 {st.session_state.user_email}"
        )

        if st.button(
            "🚪  Sign out",
            use_container_width=True,
        ):
            st.session_state.logged_in = False
            st.session_state.user_email = ""
            st.session_state.current_page = "Dashboard"
            st.rerun()


# ============================================================
# DASHBOARD
# ============================================================

def dashboard_page():

    st.title("Dashboard")

    st.caption(
        f"Welcome back, {st.session_state.user_email}"
    )

    st.divider()

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    history = st.session_state.history

    total_predictions = len(history)

    placed = sum(
        item["Prediction"] == "Placed"
        for item in history
    )

    not_placed = total_predictions - placed

    if total_predictions:
        placement_rate = (
            placed / total_predictions
        ) * 100
    else:
        placement_rate = 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Predictions",
            total_predictions,
        )

    with c2:
        st.metric(
            "Students Placed",
            placed,
        )

    with c3:
        st.metric(
            "Not Placed",
            not_placed,
        )

    with c4:
        st.metric(
            "Placement Rate",
            f"{placement_rate:.1f}%",
        )

    st.write("")
    st.divider()
    st.write("")

    # --------------------------------------------------------
    # QUICK ACTIONS
    # --------------------------------------------------------

    st.subheader("Prediction workspace")

    st.caption(
        "Choose the workflow you want to use."
    )

    st.write("")

    a, b, c = st.columns(3)

    with a:

        with st.container(border=True):

            st.subheader(
                "👨‍🎓 Single Student"
            )

            st.write(
                "Enter student details manually."
            )

            if st.button(
                "Open",
                key="dashboard_single",
                use_container_width=True,
            ):
                st.session_state.current_page = "Prediction"
                st.session_state.prediction_tab = 0
                st.rerun()

    with b:

        with st.container(border=True):

            st.subheader(
                "📂 Dataset Student"
            )

            st.write(
                "Select a student from your existing CSV."
            )

            if st.button(
                "Open",
                key="dashboard_dataset",
                use_container_width=True,
            ):
                st.session_state.current_page = "Prediction"
                st.session_state.prediction_tab = 1
                st.rerun()

    with c:

        with st.container(border=True):

            st.subheader(
                "📁 Batch CSV"
            )

            st.write(
                "Upload a CSV and predict everyone."
            )

            if st.button(
                "Open",
                key="dashboard_batch",
                use_container_width=True,
            ):
                st.session_state.current_page = "Prediction"
                st.session_state.prediction_tab = 2
                st.rerun()

    st.write("")
    st.divider()
    st.write("")

    # --------------------------------------------------------
    # SYSTEM STATUS
    # --------------------------------------------------------

    st.subheader("System status")

    s1, s2 = st.columns(2)

    with s1:

        with st.container(border=True):

            st.subheader("🤖 ML Model")

            if model is not None:

                st.success(
                    "Model loaded successfully"
                )

                features = get_model_features()

                if features:
                    st.write(
                        f"Features detected: **{len(features)}**"
                    )

            else:

                st.error(
                    "model.pkl not found"
                )

    with s2:

        with st.container(border=True):

            st.subheader("📊 Student Dataset")

            if dataset is not None:

                st.success(
                    "Dataset loaded successfully"
                )

                st.write(
                    f"Students: **{len(dataset):,}**"
                )

                st.write(
                    f"Columns: **{len(dataset.columns)}**"
                )

            else:

                st.error(
                    f"{DATASET_PATH} not found"
                )

    st.write("")
    st.divider()
    st.write("")

    # --------------------------------------------------------
    # RECENT ACTIVITY
    # --------------------------------------------------------

    st.subheader("Recent activity")

    if history:

        recent = pd.DataFrame(
            history[-10:]
        )

        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No predictions have been made yet."
        )


# ============================================================
# CREATE INPUT WIDGET
# ============================================================

def create_student_inputs():

    features = get_model_features()

    if not features:

        st.error(
            "The model does not expose feature names."
        )

        return None

    values = {}

    columns = st.columns(2)

    for index, feature in enumerate(features):

        with columns[index % 2]:

            # Dataset gives us information about
            # numeric/categorical fields.
            if (
                dataset is not None
                and feature in dataset.columns
            ):

                series = dataset[feature]

                # Numeric field
                if pd.api.types.is_numeric_dtype(
                    series
                ):

                    numeric = pd.to_numeric(
                        series,
                        errors="coerce",
                    )

                    median = numeric.median()

                    if pd.isna(median):
                        median = 0.0

                    minimum = numeric.min()
                    maximum = numeric.max()

                    if pd.isna(minimum):
                        minimum = 0.0

                    if pd.isna(maximum):
                        maximum = 1000000.0

                    # Avoid invalid min/max situations.
                    if minimum > maximum:
                        minimum, maximum = maximum, minimum

                    values[feature] = st.number_input(
                        feature,
                        value=float(median),
                        key=f"input_{feature}",
                    )

                # Categorical field
                else:

                    options = (
                        series
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if options:

                        values[feature] = st.selectbox(
                            feature,
                            options,
                            key=f"input_{feature}",
                        )

                    else:

                        values[feature] = st.text_input(
                            feature,
                            key=f"input_{feature}",
                        )

            else:

                values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    key=f"input_{feature}",
                )

    return values


# ============================================================
# SINGLE STUDENT PREDICTION
# ============================================================

def single_student_page():

    st.subheader(
        "👨‍🎓 Single Student"
    )

    st.caption(
        "Enter the student's information manually."
    )

    if model is None:

        st.error(
            "model.pkl was not found."
        )

        return

    features = get_model_features()

    if not features:

        st.error(
            "Unable to determine the model features."
        )

        st.info(
            "Your model may have been trained without feature names."
        )

        return

    values = create_student_inputs()

    if values is None:
        return

    st.write("")

    if st.button(
        "🔮 Predict Placement",
        type="primary",
        use_container_width=True,
    ):

        try:

            input_df = pd.DataFrame(
                [values]
            )

            predictions, probabilities = (
                predict_dataframe(input_df)
            )

            result = predictions[0]

            probability = None

            if probabilities is not None:
                probability = probabilities[0]

            save_history(
                "Single Student",
                result,
                probability,
            )

            st.divider()

            if result_is_placed(result):

                st.balloons()

                st.success(
                    "🎉 Student is predicted to be PLACED!"
                )

            else:

                st.warning(
                    "Student is predicted to be NOT PLACED."
                )

            if probability is not None:

                st.metric(
                    "Model Confidence",
                    f"{float(probability) * 100:.2f}%",
                )

        except Exception as error:

            st.error(
                "Prediction could not be completed."
            )

            st.exception(error)


# ============================================================
# DATASET STUDENT
# ============================================================

def dataset_student_page():

    st.subheader(
        "📂 Dataset Student"
    )

    st.caption(
        "Select an existing student from your CSV."
    )

    if dataset is None:

        st.error(
            f"Dataset not found: {DATASET_PATH}"
        )

        return

    if dataset.empty:

        st.warning(
            "The dataset contains no students."
        )

        return

    student_number = st.selectbox(
        "Select student",
        options=list(range(len(dataset))),
        format_func=lambda x:
        f"Student {x + 1}",
    )

    student = dataset.iloc[
        student_number
    ]

    target = get_target_column(
        dataset
    )

    display_student = student.copy()

    if (
        target is not None
        and target in display_student.index
    ):
        display_student = display_student.drop(
            target
        )

    st.write("")

    st.subheader(
        "Student information"
    )

    st.dataframe(
        display_student.to_frame("Value"),
        use_container_width=True,
        hide_index=False,
    )

    st.write("")

    if st.button(
        "🔮 Predict Selected Student",
        type="primary",
        use_container_width=True,
    ):

        try:

            input_df = pd.DataFrame(
                [student.to_dict()]
            )

            predictions, probabilities = (
                predict_dataframe(input_df)
            )

            result = predictions[0]

            probability = None

            if probabilities is not None:
                probability = probabilities[0]

            save_history(
                "Dataset Student",
                result,
                probability,
            )

            st.divider()

            if result_is_placed(result):

                st.balloons()

                st.success(
                    "🎉 Student is predicted to be PLACED!"
                )

            else:

                st.warning(
                    "Student is predicted to be NOT PLACED."
                )

            if probability is not None:

                st.metric(
                    "Model Confidence",
                    f"{float(probability) * 100:.2f}%",
                )

        except Exception as error:

            st.error(
                "Prediction could not be completed."
            )

            st.exception(error)


# ============================================================
# BATCH CSV
# ============================================================

def batch_prediction_page():

    st.subheader(
        "📁 Batch CSV"
    )

    st.caption(
        "Upload a CSV and predict every student."
    )

    uploaded_file = st.file_uploader(
        "Upload student CSV",
        type=["csv"],
    )

    if uploaded_file is None:

        st.info(
            "Upload a CSV file to begin."
        )

        return

    try:

        uploaded_df = pd.read_csv(
            uploaded_file
        )

    except Exception as error:

        st.error(
            "The CSV could not be read."
        )

        st.exception(error)

        return

    st.success(
        f"{len(uploaded_df):,} students loaded."
    )

    st.dataframe(
        uploaded_df.head(10),
        use_container_width=True,
        hide_index=True,
    )

    st.write("")

    if st.button(
        "🔮 Predict Everyone",
        type="primary",
        use_container_width=True,
    ):

        if model is None:

            st.error(
                "model.pkl was not found."
            )

            return

        try:

            predictions, probabilities = (
                predict_dataframe(uploaded_df)
            )

            result_df = uploaded_df.copy()

            readable_predictions = []

            for prediction in predictions:

                if result_is_placed(prediction):
                    readable_predictions.append(
                        "Placed"
                    )
                else:
                    readable_predictions.append(
                        "Not Placed"
                    )

            result_df["Prediction"] = (
                readable_predictions
            )

            if probabilities is not None:

                result_df["Confidence"] = [
                    f"{float(value) * 100:.2f}%"
                    for value in probabilities
                ]

            placed_count = sum(
                value == "Placed"
                for value in readable_predictions
            )

            not_placed_count = (
                len(readable_predictions)
                - placed_count
            )

            st.success(
                "Batch prediction completed successfully."
            )

            c1, c2, c3 = st.columns(3)

            with c1:

                st.metric(
                    "Students",
                    len(result_df),
                )

            with c2:

                st.metric(
                    "Placed",
                    placed_count,
                )

            with c3:

                st.metric(
                    "Not Placed",
                    not_placed_count,
                )

            st.write("")

            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True,
            )

            # Save summary to history
            st.session_state.history.append(
                {
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),
                    "Method": "Batch CSV",
                    "Prediction": (
                        f"{placed_count} Placed / "
                        f"{not_placed_count} Not Placed"
                    ),
                    "Confidence": "Multiple",
                }
            )

            st.write("")

            output_csv = result_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Prediction Results",
                data=output_csv,
                file_name="placement_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        except Exception as error:

            st.error(
                "Batch prediction failed."
            )

            st.exception(error)


# ============================================================
# PREDICTION PAGE
# ============================================================

def prediction_page():

    st.title("Prediction")

    st.caption(
        "Choose how you want to evaluate student placement."
    )

    st.divider()

    if "prediction_tab" not in st.session_state:
        st.session_state.prediction_tab = 0

    single_tab, dataset_tab, batch_tab = st.tabs(
        [
            "👨‍🎓 Single Student",
            "📂 Dataset Student",
            "📁 Batch CSV",
        ]
    )

    with single_tab:
        single_student_page()

    with dataset_tab:
        dataset_student_page()

    with batch_tab:
        batch_prediction_page()


# ============================================================
# HISTORY PAGE
# ============================================================

def history_page():

    st.title("Prediction History")

    st.caption(
        "Review predictions made during this session."
    )

    st.divider()

    history = st.session_state.history

    if not history:

        st.info(
            "No predictions have been made yet."
        )

        return

    history_df = pd.DataFrame(
        history
    )

    total = len(history_df)

    placed = sum(
        history_df["Prediction"] == "Placed"
    )

    not_placed = total - placed

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Predictions",
            total,
        )

    with c2:
        st.metric(
            "Placed",
            placed,
        )

    with c3:
        st.metric(
            "Not Placed",
            not_placed,
        )

    st.write("")

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
    )

    st.write("")

    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    st.write("")

    if st.button(
        "🗑️ Clear History"
    ):

        st.session_state.history = []

        st.rerun()


# ============================================================
# MAIN
# ============================================================

if not st.session_state.logged_in:

    login_page()

else:

    render_sidebar()

    if (
        st.session_state.current_page
        == "Dashboard"
    ):

        dashboard_page()

    elif (
        st.session_state.current_page
        == "Prediction"
    ):

        prediction_page()

    elif (
        st.session_state.current_page
        == "History"
    ):

        history_page()