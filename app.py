import io
import re
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ModelCare",
    page_icon="🩺",
    layout="wide"
)

st.title("ModelCare")
st.subheader("Machine Learning Model Evaluation and Improvement System")

st.write(
    "Upload a dataset, check its quality, compare machine learning models, "
    "identify possible weaknesses, and test whether an improvement helps."
)

st.divider()




def make_one_hot_encoder():
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=2,
            max_categories=50
        )
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore")


def is_id_column(column_name):

    name = str(column_name).strip().lower()
    compact = re.sub(r"[^a-z0-9]", "", name)

    return (
        compact in {
            "id", "slno", "serialno", "index",
            "rowid", "recordid"
        }
        or compact.startswith("unnamed")
        or compact in {
            "customerid", "userid", "studentid",
            "employeeid", "productid",
            "businessid", "reviewid"
        }
    )


def detect_text_columns(data):

    text_columns = []

    preferred_words = (
        "text", "review", "comment",
        "description", "feedback", "message"
    )

    for col in data.columns:

        if (
            pd.api.types.is_object_dtype(data[col])
            or pd.api.types.is_string_dtype(data[col])
        ):

            name = str(col).lower()
            non_null = data[col].dropna().astype(str)

            if non_null.empty:
                continue

            avg_length = non_null.str.len().mean()
            unique_ratio = non_null.nunique() / max(len(non_null), 1)

            if (
                any(word in name for word in preferred_words)
                or (avg_length >= 35 and unique_ratio > 0.05)
            ):
                text_columns.append(col)

    return text_columns[:1]


def auto_select_features(data, target):

    excluded = {target}

    for col in data.columns:

        if is_id_column(col):
            excluded.add(col)

    target_name = str(target).strip().lower().replace(" ", "_")

    # Avoid direct sentiment target leakage in Yelp dataset.
    if target_name in {
        "rating_review",
        "sentiment",
        "sentiment_label"
    }:

        for col in data.columns:

            if str(col).strip().lower().replace(" ", "_") in {
                "stars_review",
                "review_stars"
            }:
                excluded.add(col)

    # Exclude obvious target/label columns.
    target_tokens = {
        "target", "label", "class",
        "result", "outcome"
    }

    for col in data.columns:

        normalized = str(col).strip().lower()

        if col != target and normalized in target_tokens:
            excluded.add(col)

    return [
        col for col in data.columns
        if col not in excluded
    ]


def prepare_feature_frame(frame, feature_columns, text_column):

    X = frame[feature_columns].copy()

    if text_column and text_column in X.columns:

        X[text_column] = (
            X[text_column]
            .fillna("")
            .astype(str)
        )

    return X


def build_preprocessor(X_train, text_column):

    numeric_columns = X_train.select_dtypes(
        include=[np.number, "bool"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X_train.columns
        if col not in numeric_columns
        and col != text_column
    ]

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler(with_mean=False)
                )
            ]
        )

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    make_one_hot_encoder()
                )
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if text_column and text_column in X_train.columns:

        text_pipeline = Pipeline(
            steps=[
                (
                    "flatten",
                    FunctionTransformer(np.ravel, validate=False)
                ),
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=1000,
                        ngram_range=(1, 2),
                        stop_words="english"
                    )
                )
            ]
        )

        transformers.append(
            ("text", text_pipeline, [text_column])
        )

    if not transformers:

        raise ValueError(
            "No usable feature columns were found."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3
    )


def get_metrics(y_true, y_pred):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision (Macro)": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Recall (Macro)": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


def create_models():

    return {

        "Logistic Regression": LogisticRegression(
            max_iter=500,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            min_samples_leaf=2
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42
        )
    }


def create_improvement_candidates(model_name):

    if model_name == "Logistic Regression":

        return [

            (
                "Balanced Logistic Regression",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    C=0.5,
                    random_state=42
                )
            ),

            (
                "Regularized Balanced Logistic Regression",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    C=1.0,
                    random_state=42
                )
            )
        ]

    if model_name == "Decision Tree":

        return [

            (
                "Balanced Decision Tree (depth 10)",
                DecisionTreeClassifier(
                    max_depth=10,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42
                )
            ),

            (
                "Balanced Decision Tree (depth 20)",
                DecisionTreeClassifier(
                    max_depth=20,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]

    return [

        (
            "Balanced Random Forest (depth 15)",
            RandomForestClassifier(
                n_estimators=50,
                max_depth=15,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            )
        ),

        (
            "Balanced Random Forest (depth 25)",
            RandomForestClassifier(
                n_estimators=50,
                max_depth=25,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            )
        )
    ]


def find_weaknesses(
    y_train,
    train_pred,
    y_val,
    val_pred
):

    notes = []

    train_accuracy = accuracy_score(
        y_train,
        train_pred
    )

    val_accuracy = accuracy_score(
        y_val,
        val_pred
    )

    val_macro_f1 = f1_score(
        y_val,
        val_pred,
        average="macro",
        zero_division=0
    )

    gap = train_accuracy - val_accuracy

    if gap > 0.12:

        notes.append(
            (
                "Possible overfitting",

                f"Training accuracy is {train_accuracy:.1%} "
                f"and validation accuracy is {val_accuracy:.1%}. "
                f"The gap is {gap:.1%}.",

                "Try controlling model complexity or regularization."
            )
        )

    report = classification_report(
        y_val,
        val_pred,
        output_dict=True,
        zero_division=0
    )

    weak_classes = []

    for label, values in report.items():

        if (
            label in {
                "accuracy",
                "macro avg",
                "weighted avg"
            }
            or not isinstance(values, dict)
        ):
            continue

        if values.get("recall", 1.0) < 0.60:

            weak_classes.append(
                (
                    str(label),
                    values.get("recall", 0.0)
                )
            )

    if weak_classes:

        names = ", ".join(
            f"{label} ({recall:.1%} recall)"
            for label, recall in weak_classes
        )

        notes.append(
            (
                "Low class recall",

                f"The model is missing a noticeable share "
                f"of these classes: {names}.",

                "Class weighting may help the model pay more attention to weaker classes."
            )
        )

    if val_macro_f1 < 0.65:

        notes.append(
            (
                "Low overall class balance",

                f"Validation Macro F1 is {val_macro_f1:.1%}, "
                "suggesting uneven performance across classes.",

                "Try a balanced model and compare Macro F1."
            )
        )

    counts = pd.Series(y_train).value_counts()

    if len(counts) > 1 and counts.max() / counts.min() >= 3:

        notes.append(
            (
                "Class imbalance in dataset",

                f"The largest class is "
                f"{counts.max() / counts.min():.1f} times "
                "the smallest class.",

                "Balanced class weights are a suitable first experiment."
            )
        )

    if not notes:

        notes.append(
            (
                "No major weakness detected",

                "The selected model did not cross the warning thresholds used by this basic check.",

                "Still review the class-wise scores before using the model."
            )
        )

    return notes, train_accuracy, val_accuracy



#  Daset upload


st.header("1. Dataset Upload")

uploaded_file = st.file_uploader(
    "Upload your CSV or Excel dataset",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:

    st.info("Upload a dataset to start the ModelCare workflow.")
    st.stop()


try:

    if uploaded_file.name.lower().endswith(".csv"):

        raw_df = pd.read_csv(uploaded_file)

    else:

        raw_df = pd.read_excel(uploaded_file)

except Exception as error:

    st.error(f"The file could not be read: {error}")
    st.stop()


if raw_df.empty:

    st.error("The uploaded dataset is empty.")
    st.stop()


st.success(
    f"Dataset loaded successfully: "
    f"{raw_df.shape[0]:,} rows and "
    f"{raw_df.shape[1]:,} columns."
)


# 2. Dataset configuration


st.header("2. Dataset Configuration")

possible_targets = raw_df.columns.tolist()

default_target_index = (
    possible_targets.index("rating_review")
    if "rating_review" in possible_targets
    else len(possible_targets) - 1
)

target_column = st.selectbox(
    "Select the target column (the value you want the model to predict)",
    possible_targets,
    index=default_target_index
)

feature_columns = auto_select_features(
    raw_df,
    target_column
)

text_columns = (
    detect_text_columns(raw_df[feature_columns])
    if feature_columns
    else []
)

text_column = (
    text_columns[0]
    if text_columns
    else None
)

if not feature_columns:

    st.error(
        "No usable feature columns were found after "
        "automatically excluding the target and ID columns."
    )

    st.stop()


st.write(
    f"**Features selected automatically:** "
    f"{len(feature_columns)} columns"
)

with st.expander("See which columns ModelCare will use"):

    st.write(", ".join(map(str, feature_columns)))

    if text_column:

        st.caption(
            f"Text column detected automatically: {text_column}"
        )



# dataset analysis

st.header("3. Dataset Analysis")

missing_total = int(
    raw_df.isna().sum().sum()
)

duplicate_total = int(
    raw_df.duplicated().sum()
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Records",
    f"{len(raw_df):,}"
)

col2.metric(
    "Missing Values",
    f"{missing_total:,}"
)

col3.metric(
    "Duplicate Records",
    f"{duplicate_total:,}"
)


analysis_df = raw_df.dropna(
    subset=[target_column]
).copy()

if analysis_df.empty:

    st.error(
        "The selected target column contains no usable values."
    )

    st.stop()


class_counts = analysis_df[target_column].value_counts(
    dropna=False
)

if len(class_counts) < 2:

    st.error(
        "The target column must contain at least two classes for classification."
    )

    st.stop()


st.markdown("**Target Class Distribution**")

dist_df = (
    class_counts
    .rename_axis("Class")
    .reset_index(name="Records")
)

dist_df["Percentage"] = (
    dist_df["Records"]
    / dist_df["Records"].sum()
    * 100
).round(2)


left, right = st.columns([1.2, 1])

with left:

    st.bar_chart(
        dist_df.set_index("Class")["Records"]
    )

with right:

    st.dataframe(
        dist_df,
        use_container_width=True,
        hide_index=True
    )


imbalance_ratio = float(
    class_counts.max() / class_counts.min()
)

if imbalance_ratio >= 3:

    st.warning(
        f"Class imbalance detected. The largest class is "
        f"{imbalance_ratio:.1f} times the smallest class."
    )

else:

    st.success(
        "No severe class imbalance detected by the 3:1 check."
    )


st.caption(
    "Dataset Analysis reports possible data issues. "
    "The preprocessing stage below handles the issues needed for model training."
)


#data preprocessing

st.header("4. Data Preprocessing")

work_df = analysis_df.drop_duplicates().copy()

work_df = work_df.dropna(
    subset=[target_column]
)


if work_df[target_column].dtype == "object":

    work_df[target_column] = (
        work_df[target_column]
        .astype(str)
        .str.strip()
    )

    work_df = work_df[
        work_df[target_column] != ""
    ]


feature_columns = [
    col for col in feature_columns
    if col in work_df.columns
]

X_all = prepare_feature_frame(
    work_df,
    feature_columns,
    text_column
)

y_all = work_df[target_column]


if y_all.nunique() < 2:

    st.error(
        "At least two target classes are required after removing empty target values."
    )

    st.stop()


class_min_count = int(
    y_all.value_counts().min()
)

if class_min_count < 7:

    st.error(
        "At least 7 records are needed in every target class "
        "to create training, validation and test sets. "
        "Please use a dataset with more examples per class."
    )

    st.stop()


try:

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_all,
        y_all,
        test_size=0.30,
        random_state=42,
        stratify=y_all
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

except ValueError as error:

    st.error(
        f"The dataset could not be split safely: {error}"
    )

    st.stop()


try:

    preprocessor = build_preprocessor(
        X_train,
        text_column
    )

    X_train_ready = preprocessor.fit_transform(
        X_train
    )

    X_val_ready = preprocessor.transform(
        X_val
    )

    X_test_ready = preprocessor.transform(
        X_test
    )

except Exception as error:

    st.error(
        f"Preprocessing could not be completed: {error}"
    )

    st.stop()


prep_items = [
    "Missing values handled where required",
    "Duplicate records removed before splitting",
    "Categorical columns converted into model-ready values",
    "Numerical columns prepared and scaled"
]

if text_column:

    prep_items.append(
        "Text converted into numerical features"
    )


for item in prep_items:

    st.write(f"✓ {item}")


st.success(
    f"Preprocessing completed. Data is ready for training. "
    f"Training: {len(y_train):,} | "
    f"Validation: {len(y_val):,} | "
    f"Test: {len(y_test):,}"
)

st.caption(
    "Preprocessing is fitted using training data only. "
    "Validation and test data are transformed using the same fitted steps."
)


# =========================================================
# 5. MODEL TRAINING
# =========================================================

st.header("5. Model Training")

st.write(
    "ModelCare trains three classification models using the same training data."
)

models = create_models()

baseline_models = {}
validation_results = {}
train_predictions = {}

progress = st.progress(
    0,
    text="Training models..."
)

training_error = None


for index, (name, model) in enumerate(
    models.items(),
    start=1
):

    try:

        model.fit(
            X_train_ready,
            y_train
        )

        val_pred = model.predict(
            X_val_ready
        )

        train_pred = model.predict(
            X_train_ready
        )

        baseline_models[name] = model

        validation_results[name] = get_metrics(
            y_val,
            val_pred
        )

        train_predictions[name] = train_pred

        progress.progress(
            index / len(models),
            text=f"Trained {name}"
        )

    except Exception as error:

        training_error = (
            f"{name} could not be trained: {error}"
        )

        break


if training_error:

    st.error(training_error)
    st.stop()


progress.empty()

st.success(
    "All three models trained successfully."
)


# =========================================================
# 6. MODEL SELECTION AND COMPARISON
# =========================================================

st.header("6. Model Selection and Comparison")

comparison_rows = []

for name, metrics in validation_results.items():

    comparison_rows.append(
        {
            "Model": name,
            **{
                key: round(value * 100, 2)
                for key, value in metrics.items()
            }
        }
    )


comparison_df = (
    pd.DataFrame(comparison_rows)
    .sort_values(
        "Macro F1",
        ascending=False
    )
    .reset_index(drop=True)
)


best_model_name = comparison_df.iloc[0]["Model"]

best_baseline_model = baseline_models[
    best_model_name
]

best_validation_pred = best_baseline_model.predict(
    X_val_ready
)


st.dataframe(
    comparison_df.style.format(
        {
            "Accuracy": "{:.2f}%",
            "Precision (Macro)": "{:.2f}%",
            "Recall (Macro)": "{:.2f}%",
            "Macro F1": "{:.2f}%"
        }
    ),
    use_container_width=True,
    hide_index=True
)


st.bar_chart(
    comparison_df.set_index("Model")[
        ["Accuracy", "Macro F1"]
    ]
)


st.success(
    f"Best baseline model: {best_model_name}"
)


st.write(
    f"**Why was it selected?** It achieved the highest "
    f"validation Macro F1 "
    f"({validation_results[best_model_name]['Macro F1']:.2%}) "
    "among the three models. Macro F1 gives equal importance "
    "to each class, so it is useful when class counts are uneven."
)


#  model evaluation


st.header("7. Model Evaluation")

st.write(
    f"Evaluation of the selected baseline model: **{best_model_name}**"
)


baseline_val_metrics = get_metrics(
    y_val,
    best_validation_pred
)


metric_cols = st.columns(4)

for col, (metric_name, metric_value) in zip(
    metric_cols,
    baseline_val_metrics.items()
):

    col.metric(
        metric_name,
        f"{metric_value:.2%}"
    )


labels = list(
    pd.unique(y_all)
)

cm = confusion_matrix(
    y_val,
    best_validation_pred,
    labels=labels
)


st.markdown(
    "**Confusion Matrix (Validation Data)**"
)


cm_df = pd.DataFrame(
    cm,
    index=[f"Actual: {x}" for x in labels],
    columns=[f"Predicted: {x}" for x in labels]
)


st.dataframe(
    cm_df,
    use_container_width=True
)


#weakness detection


st.header("8. Weakness Detection")

st.write(
    "ModelCare checks the selected baseline model before applying any improvement."
)


weaknesses, train_acc, val_acc = find_weaknesses(
    y_train,
    train_predictions[best_model_name],
    y_val,
    best_validation_pred
)


for title, evidence, suggestion in weaknesses:

    with st.container(border=True):

        st.markdown(
            f"**{title}**"
        )

        st.write(evidence)

        st.caption(
            f"Possible next step: {suggestion}"
        )


# =========================================================
# 9. MODEL IMPROVEMENT
# =========================================================

st.header("9. Model Improvement")

st.write(
    f"ModelCare now tests improvement settings on the same selected model: "
    f"**{best_model_name}**."
)


candidate_results = [
    (
        best_model_name + " (Original)",
        best_baseline_model,
        baseline_val_metrics
    )
]


for candidate_name, candidate_model in create_improvement_candidates(
    best_model_name
):

    try:

        candidate_model.fit(
            X_train_ready,
            y_train
        )

        candidate_pred = candidate_model.predict(
            X_val_ready
        )

        candidate_metrics = get_metrics(
            y_val,
            candidate_pred
        )

        candidate_results.append(
            (
                candidate_name,
                candidate_model,
                candidate_metrics
            )
        )

    except Exception:

        continue


best_candidate = max(
    candidate_results,
    key=lambda item: item[2]["Macro F1"]
)


if (
    best_candidate[0] == best_model_name + " (Original)"
    or best_candidate[2]["Macro F1"]
    <= baseline_val_metrics["Macro F1"]
):

    final_model_name = best_model_name

    final_model = best_baseline_model

    improvement_applied = False

    st.info(
        "The tested improvement settings did not increase "
        "validation Macro F1. ModelCare keeps the original model "
        "instead of claiming a false improvement."
    )

else:

    final_model_name = best_candidate[0]

    final_model = best_candidate[1]

    improvement_applied = True

    st.success(
        f"A better validation result was found: {final_model_name}"
    )


#  BEFORE VS AFTER comparision


st.header("10. Before vs After Comparison")

st.write(
    "The original and selected final model are compared "
    "on the same untouched test data."
)


baseline_test_pred = best_baseline_model.predict(
    X_test_ready
)

final_test_pred = final_model.predict(
    X_test_ready
)


baseline_test_metrics = get_metrics(
    y_test,
    baseline_test_pred
)

final_test_metrics = get_metrics(
    y_test,
    final_test_pred
)


comparison_test = pd.DataFrame(
    [
        {
            "Model": "Before Improvement",
            **{
                key: value * 100
                for key, value in baseline_test_metrics.items()
            }
        },

        {
            "Model": (
                "After Improvement"
                if improvement_applied
                else "Final Model (Original Kept)"
            ),
            **{
                key: value * 100
                for key, value in final_test_metrics.items()
            }
        }
    ]
)


st.dataframe(
    comparison_test.style.format(
        {
            "Accuracy": "{:.2f}%",
            "Precision (Macro)": "{:.2f}%",
            "Recall (Macro)": "{:.2f}%",
            "Macro F1": "{:.2f}%"
        }
    ),
    use_container_width=True,
    hide_index=True
)


st.bar_chart(
    comparison_test.set_index("Model")[
        ["Accuracy", "Macro F1"]
    ]
)


f1_change = (
    final_test_metrics["Macro F1"]
    - baseline_test_metrics["Macro F1"]
)


if improvement_applied and f1_change > 0:

    st.success(
        f"Test Macro F1 changed by "
        f"{f1_change:+.2%} after the improvement experiment."
    )

elif improvement_applied and f1_change < 0:

    st.warning(
        f"The selected validation improvement performed worse "
        f"on test data by {abs(f1_change):.2%} Macro F1. "
        "Review this result before using the model."
    )

else:

    st.info(
        "No improvement was selected, so the original model remains the final model."
    )


# =========================================================
# 11. FINAL CLASSIFICATION REPORT
# =========================================================

st.header("11. Final Classification Report")

st.write(
    f"Final model: **{final_model_name}**"
)


final_report = classification_report(
    y_test,
    final_test_pred,
    output_dict=True,
    zero_division=0
)


report_df = (
    pd.DataFrame(final_report)
    .transpose()
    .reset_index()
    .rename(columns={"index": "Class"})
)


for col in [
    "precision",
    "recall",
    "f1-score"
]:

    if col in report_df.columns:

        report_df[col] = report_df[col].map(
            lambda value: (
                round(value * 100, 2)
                if pd.notna(value)
                else value
            )
        )


st.dataframe(
    report_df,
    use_container_width=True,
    hide_index=True
)


# download results

st.header("12. Download Results")


summary = {

    "Project": "ModelCare",

    "Dataset": uploaded_file.name,

    "Target Column": str(target_column),

    "Selected Baseline Model": best_model_name,

    "Final Model": final_model_name,

    "Improvement Applied": improvement_applied,

    "Test Accuracy Before": baseline_test_metrics["Accuracy"],

    "Test Accuracy After": final_test_metrics["Accuracy"],

    "Test Macro F1 Before": baseline_test_metrics["Macro F1"],

    "Test Macro F1 After": final_test_metrics["Macro F1"],

    "Generated At": datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )
}


report_buffer = io.StringIO()

pd.DataFrame(
    [summary]
).to_csv(
    report_buffer,
    index=False
)


st.download_button(
    "Download Results Summary (CSV)",
    data=report_buffer.getvalue(),
    file_name="modelcare_results_summary.csv",
    mime="text/csv"
)


model_buffer = io.BytesIO()


joblib.dump(
    {
        "preprocessor": preprocessor,

        "model": final_model,

        "target_column": target_column,

        "feature_columns": feature_columns,

        "text_column": text_column,

        "model_name": final_model_name
    },
    model_buffer
)


st.download_button(
    "Download Final Model",
    data=model_buffer,
    file_name="modelcare_final_model.pkl",
    mime="application/octet-stream"
)


#final message display

st.divider()

st.caption(
    "ModelCare is an evaluation and experimentation tool. "
    "Results depend on the uploaded dataset and should be reviewed "
    "before real-world use."
)