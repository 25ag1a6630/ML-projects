
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

st.title("😊 Sentiment Analysis Dashboard")
st.write("Analyze customer reviews using Machine Learning")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("sentiment_dataset.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

df = load_data()

# Sidebar filters
st.sidebar.header("🔍 Dataset Filters")

# Search filter
search_text = st.sidebar.text_input(
    "Search Reviews"
)

# Sentiment filter
sentiment_filter = st.sidebar.multiselect(
    "Select Sentiment",
    options=["positive", "negative", "neutral"],
    default=["positive", "negative", "neutral"]
)

# Date filter
min_date = df["date"].min().date()
max_date = df["date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Apply filters
filtered_df = df.copy()

if search_text:
    filtered_df = filtered_df[
        filtered_df["text"].str.contains(
            search_text, case=False, na=False
        )
    ]

filtered_df = filtered_df[
    filtered_df["sentiment"].isin(sentiment_filter)
]

if len(date_range) == 2:
    start_date, end_date = date_range

    filtered_df = filtered_df[
        (filtered_df["date"].dt.date >= start_date) &
        (filtered_df["date"].dt.date <= end_date)
    ]

# Dashboard metrics
st.subheader("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(filtered_df))

col2.metric(
    "Positive Reviews",
    len(filtered_df[filtered_df["sentiment"] == "positive"])
)

col3.metric(
    "Negative Reviews",
    len(filtered_df[filtered_df["sentiment"] == "negative"])
)

# Dataset display
st.subheader("📁 Filtered Dataset")

st.dataframe(
    filtered_df,
    use_container_width=True
)

# Sentiment chart
st.subheader("📈 Sentiment Distribution")

if not filtered_df.empty:
    sentiment_counts = filtered_df["sentiment"].value_counts()
    st.bar_chart(sentiment_counts)
else:
    st.warning("No records found for selected filters.")

# Machine Learning Model
st.subheader("🤖 Sentiment Prediction")

X = df["text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

# User input
user_input = st.text_area(
    "Enter a customer review:",
    placeholder="Example: This product is excellent!"
)

if st.button("Predict Sentiment"):

    if user_input.strip():

        result = model.predict([user_input])[0]

        if result == "positive":
            st.success("😊 Positive Sentiment")

        elif result == "negative":
            st.error("😞 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

    else:
        st.warning("Please enter a review.")

# Download filtered dataset
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Dataset",
    data=csv,
    file_name="filtered_sentiment.csv",
    mime="text/csv"
)
