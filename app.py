import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

st.set_page_config(page_title="AI Dashboard | Titanic", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [c.strip().title() for c in cleaned.columns]

    for col in ["Name", "Sex", "Ticket", "Cabin", "Embarked"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    if "Embarked" in cleaned.columns:
        cleaned["Embarked"] = cleaned["Embarked"].fillna(cleaned["Embarked"].mode(dropna=True)[0])
    if "Age" in cleaned.columns:
        cleaned["Age"] = cleaned["Age"].fillna(cleaned["Age"].median())
    if "Fare" in cleaned.columns:
        cleaned["Fare"] = cleaned["Fare"].fillna(cleaned["Fare"].median())
    if "Cabin" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Cabin"])

    if set(["Sibsp", "Parch"]).issubset(cleaned.columns):
        cleaned["FamilySize"] = cleaned["Sibsp"] + cleaned["Parch"] + 1
        cleaned["IsAlone"] = (cleaned["FamilySize"] == 1).astype(int)

    return cleaned

def main():
    st.title("AI Dashboard — Titanic Survival Analysis")
    st.caption("Interactive dashboard with dataset overview, cleaning, KPIs, filters, and visual analytics.")

    raw = load_data()
    cleaned = clean_data(raw)

    st.sidebar.header("Interactive Filters")
    sex_values = sorted(cleaned["Sex"].dropna().astype(str).unique().tolist())
    class_values = sorted(cleaned["Pclass"].dropna().unique().tolist())
    embarked_values = sorted(cleaned["Embarked"].dropna().astype(str).unique().tolist())
    survived_values = sorted(cleaned["Survived"].dropna().unique().tolist())

    sex_filter = st.sidebar.multiselect("Sex", sex_values, default=sex_values)
    class_filter = st.sidebar.multiselect("Passenger Class", class_values, default=class_values)
    embarked_filter = st.sidebar.multiselect("Embarked", embarked_values, default=embarked_values)
    survived_filter = st.sidebar.multiselect("Survived", survived_values, default=survived_values)

    age_min, age_max = float(cleaned["Age"].min()), float(cleaned["Age"].max())
    fare_min, fare_max = float(cleaned["Fare"].min()), float(cleaned["Fare"].max())
    age_range = st.sidebar.slider("Age Range", age_min, age_max, (max(0.0, age_min), age_max))
    fare_range = st.sidebar.slider("Fare Range", fare_min, fare_max, (fare_min, fare_max))

    filtered = cleaned[
        cleaned["Sex"].astype(str).isin(sex_filter)
        & cleaned["Pclass"].isin(class_filter)
        & cleaned["Embarked"].astype(str).isin(embarked_filter)
        & cleaned["Survived"].isin(survived_filter)
        & cleaned["Age"].between(age_range[0], age_range[1])
        & cleaned["Fare"].between(fare_range[0], fare_range[1])
    ].copy()

    total_passengers = len(filtered)
    survival_rate = filtered["Survived"].mean() * 100 if len(filtered) else 0
    avg_age = filtered["Age"].mean() if len(filtered) else 0
    avg_fare = filtered["Fare"].mean() if len(filtered) else 0
    family_avg = filtered["FamilySize"].mean() if "FamilySize" in filtered.columns and len(filtered) else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Passengers", f"{total_passengers:,}")
    k2.metric("Survival Rate", f"{survival_rate:.1f}%")
    k3.metric("Average Age", f"{avg_age:.1f}")
    k4.metric("Average Fare", f"{avg_fare:.2f}")
    k5.metric("Avg Family Size", f"{family_avg:.1f}")

    tab1, tab2, tab3 = st.tabs(["Dataset Overview", "Data Cleaning", "Analytics"])

    with tab1:
        c1, c2 = st.columns([1.1, 0.9])
        with c1:
            st.subheader("Dataset Overview")
            st.write("Source:", DATA_URL)
            st.dataframe(cleaned.head(12), use_container_width=True)
        with c2:
            st.subheader("Structure")
            overview = pd.DataFrame(
                {
                    "Metric": ["Rows", "Columns", "Missing Values", "Numeric Columns"],
                    "Value": [cleaned.shape[0], cleaned.shape[1], int(cleaned.isna().sum().sum()), int(cleaned.select_dtypes(include=np.number).shape[1])],
                }
            )
            st.dataframe(overview, use_container_width=True, hide_index=True)
            st.bar_chart(cleaned.isna().sum().sort_values(ascending=False))

    with tab2:
        st.subheader("Data Cleaning Summary")
        st.markdown(
            "- Standardized column names and trimmed text fields.\n"
            "- Filled **Age** and **Fare** with median values.\n"
            "- Filled **Embarked** with mode.\n"
            "- Dropped **Cabin** because of heavy sparsity.\n"
            "- Engineered **FamilySize** and **IsAlone** for richer analysis."
        )
        clean_before_after = pd.DataFrame(
            {"Stage": ["Raw", "Cleaned"], "Rows": [raw.shape[0], cleaned.shape[0]], "Missing Values": [int(raw.isna().sum().sum()), int(cleaned.isna().sum().sum())]}
        )
        st.dataframe(clean_before_after, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Analytics Dashboard")

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(filtered, x="Age", color="Survived", barmode="overlay", nbins=30, title="Age Distribution by Survival")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            sex_survival = filtered.groupby(["Sex", "Survived"]).size().reset_index(name="Count")
            fig = px.bar(sex_survival, x="Sex", y="Count", color="Survived", barmode="group", title="Survival by Sex")
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig = px.box(filtered, x="Pclass", y="Fare", color="Survived", title="Fare Distribution by Passenger Class")
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            embarked = filtered.groupby(["Embarked", "Survived"]).size().reset_index(name="Count")
            fig = px.bar(embarked, x="Embarked", y="Count", color="Survived", barmode="group", title="Survival by Embarkation Port")
            st.plotly_chart(fig, use_container_width=True)

        c5, c6 = st.columns(2)
        with c5:
            pclass_rate = filtered.groupby("Pclass", as_index=False)["Survived"].mean()
            pclass_rate["Survival Rate"] = pclass_rate["Survived"] * 100
            fig = px.line(pclass_rate, x="Pclass", y="Survival Rate", markers=True, title="Survival Rate by Passenger Class")
            st.plotly_chart(fig, use_container_width=True)
        with c6:
            corr_cols = filtered.select_dtypes(include=np.number).corr(numeric_only=True)
            fig = px.imshow(corr_cols, text_auto=True, aspect="auto", title="Correlation Heatmap")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Filtered Dataset")
        st.dataframe(filtered, use_container_width=True)

if __name__ == "__main__":
    main()
