
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Sales Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Prediction Dashboard")
st.write("Upload your sales dataset and analyze and predict sales.")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload Sales Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("1. Dataset Preview")
    st.dataframe(df, use_container_width=True)

    st.subheader("2. Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Total Columns", len(df.columns))

    if "Sales" in df.columns:
        col3.metric("Total Sales", f"{df['Sales'].sum():,.2f}")

    # Filters
    st.subheader("3. Data Filters")

    filtered_df = df.copy()

    filter_columns = st.columns(2)

    with filter_columns[0]:
        if "Product" in df.columns:
            products = st.multiselect(
                "Select Product",
                df["Product"].dropna().unique(),
                default=list(df["Product"].dropna().unique())
            )
            filtered_df = filtered_df[
                filtered_df["Product"].isin(products)
            ]

    with filter_columns[1]:
        if "Region" in df.columns:
            regions = st.multiselect(
                "Select Region",
                df["Region"].dropna().unique(),
                default=list(df["Region"].dropna().unique())
            )
            filtered_df = filtered_df[
                filtered_df["Region"].isin(regions)
            ]

    st.write("Filtered Dataset")
    st.dataframe(filtered_df, use_container_width=True)

    # Sales analysis
    if "Sales" in filtered_df.columns:

        st.subheader("4. Sales Analysis")

        c1, c2 = st.columns(2)

        c1.metric(
            "Filtered Total Sales",
            f"{filtered_df['Sales'].sum():,.2f}"
        )

        c2.metric(
            "Average Sales",
            f"{filtered_df['Sales'].mean():,.2f}"
        )

        # Sales chart
        fig, ax = plt.subplots()
        ax.plot(filtered_df["Sales"].values)
        ax.set_title("Sales Trend")
        ax.set_xlabel("Records")
        ax.set_ylabel("Sales")
        st.pyplot(fig)

        # Product chart
        if "Product" in filtered_df.columns:
            product_sales = filtered_df.groupby(
                "Product"
            )["Sales"].sum()

            fig, ax = plt.subplots()
            product_sales.plot(
                kind="bar",
                ax=ax
            )
            ax.set_title("Sales by Product")
            ax.set_ylabel("Total Sales")
            plt.xticks(rotation=45)
            st.pyplot(fig)

    # Machine Learning
    st.subheader("5. Sales Prediction")

    st.write("Select input and target columns for prediction.")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numeric_columns) >= 2:

        target = st.selectbox(
            "Select Target Column",
            numeric_columns,
            index=numeric_columns.index("Sales")
            if "Sales" in numeric_columns else len(numeric_columns)-1
        )

        features = st.multiselect(
            "Select Input Features",
            [col for col in numeric_columns if col != target],
            default=[col for col in numeric_columns if col != target]
        )

        if features:

            model_df = df[features + [target]].dropna()

            if len(model_df) >= 5:

                X = model_df[features]
                y = model_df[target]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

                model = LinearRegression()
                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                st.write("### Model Performance")

                m1, m2 = st.columns(2)

                m1.metric(
                    "Mean Absolute Error",
                    f"{mean_absolute_error(y_test, predictions):.2f}"
                )

                m2.metric(
                    "R2 Score",
                    f"{r2_score(y_test, predictions):.2f}"
                )

                st.write("### Enter Values to Predict Sales")

                input_values = {}

                for feature in features:
                    input_values[feature] = st.number_input(
                        f"Enter {feature}",
                        value=float(model_df[feature].mean())
                    )

                if st.button("Predict Sales"):

                    input_df = pd.DataFrame(
                        [input_values]
                    )

                    result = model.predict(input_df)[0]

                    st.success(
                        f"Predicted {target}: {result:,.2f}"
                    )

            else:
                st.warning("Not enough records to train the model.")

        else:
            st.warning("Please select at least one input feature.")

    else:
        st.warning("Dataset must contain at least two numeric columns.")

else:
    st.info("Please upload a CSV sales dataset to get started.")
