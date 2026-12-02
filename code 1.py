
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# PAGE CONFIGURATION
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="wide"
)


# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #F3F6FC;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

.hero {
    background: linear-gradient(120deg, #102A43, #176B87);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #D9EAF2;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #DFE7F1;
    box-shadow: 0 3px 12px rgba(20, 50, 80, 0.05);
    text-align: center;
}

.metric-card h2 {
    color: #176B87;
    font-size: 30px;
    margin: 5px;
}

.metric-card p {
    color: #526477;
    margin: 0;
    font-size: 14px;
}

.section-title {
    color: #102A43;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.info-card {
    background: white;
    border: 1px solid #DFE7F1;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #176B87;
    margin-top: 0;
}

.info-card p {
    color: #526477;
}

div.stButton > button {
    background: #176B87;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 20px;
    font-weight: bold;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #102A43;
    color: white;
    border: none;
}

textarea {
    border-radius: 10px !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# HEADER
st.markdown("""
<div class="hero">
    <h1>🤖 HelpDesk AI</h1>
    <p>Your smart assistant for organizing and classifying support requests.</p>
    <p>Quickly identify Technology, Billing, and Account Access problems.</p>
</div>
""", unsafe_allow_html=True)


# LOAD DATA
@st.cache_data
def load_data(csv_contents):

    data = pd.read_csv(StringIO(csv_contents))

    required_columns = ["request", "category"]

    if not all(column in data.columns for column in required_columns):
        raise ValueError("CSV must contain request and category columns.")

    data = data[required_columns]

    if data.isnull().any().any():
        raise ValueError("The CSV contains missing information.")

    data["request"] = data["request"].astype(str).str.strip()
    data["category"] = data["category"].astype(str).str.strip()

    if (data == "").any().any():
        raise ValueError("The CSV contains blank information.")

    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    if len(data) != 90:
        raise ValueError("The dataset must contain exactly 90 requests.")

    if data["category"].value_counts().to_dict() != expected_counts:
        raise ValueError(
            "The dataset must contain exactly 30 requests per category."
        )

    return data


# TRAIN AI MODEL
@st.cache_data
def train_model(csv_contents):

    data = load_data(csv_contents)

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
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

    counts = data["category"].value_counts().to_dict()

    return model, accuracy, len(X_test), counts


# FIND CSV FILE
csv_path = Path(__file__).with_name("tickets.csv")

if not csv_path.exists():
    st.error("⚠️ tickets.csv is missing. Place it in the same folder as app.py.")
    st.stop()


# LOAD AND TRAIN
try:
    csv_contents = csv_path.read_text(encoding="utf-8")

    data = load_data(csv_contents)

    model, accuracy, test_total, counts = train_model(csv_contents)

except Exception as error:
    st.error(f"Unable to load the AI model: {error}")
    st.stop()


# DASHBOARD
st.markdown('<div class="section-title">📊 Dashboard Overview</div>',
            unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

metrics = [
    (col1, "90", "Total Requests"),
    (col2, str(counts["Technology"]), "Technology"),
    (col3, str(counts["Billing"]), "Billing"),
    (col4, str(counts["Account Access"]), "Account Access")
]

for column, value, label in metrics:
    with column:
        st.markdown(f"""
        <div class="metric-card">
            <h2>{value}</h2>
            <p>{label}</p>
        </div>
        """, unsafe_allow_html=True)


st.markdown('<div class="section-title">📈 AI Model Performance</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.metric("Test Accuracy", f"{accuracy:.1%}")

with col2:
    st.metric("Test Examples", test_total)

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)


st.divider()


# CLASSIFICATION SECTION
st.markdown('<div class="section-title">🔍 Classify a Support Request</div>',
            unsafe_allow_html=True)

st.write(
    "Describe the problem below. HelpDesk AI will analyze the request "
    "and predict its category."
)

request = st.text_area(
    "Enter your support request:",
    placeholder="Example: My computer keeps freezing when I open programs...",
    height=140
)

if st.button("🚀 Classify Request", use_container_width=True):

    if not request.strip():
        st.warning("Please enter a support request first.")

    else:
        prediction = model.predict([request.strip()])[0]

        st.success("Request successfully classified!")

        if prediction == "Technology":
            st.info("💻 TECHNOLOGY — This request involves a computer or technical problem.")

        elif prediction == "Billing":
            st.info("💳 BILLING — This request involves payments, invoices, or refunds.")

        else:
            st.info("🔐 ACCOUNT ACCESS — This request involves passwords or signing in.")


st.divider()


# EXAMPLES
st.markdown('<div class="section-title">💡 Example Support Requests</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>💻 Technology</h4>
        <p>My computer keeps freezing when I open programs.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>💳 Billing</h4>
        <p>I was charged twice for my monthly subscription.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h4>🔐 Account Access</h4>
        <p>I forgot my password and cannot sign in.</p>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# HOW IT WORKS
st.markdown('<div class="section-title">⚙️ How It Works</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>1. Enter a Request</h4>
        <p>A user describes their problem in the text box.</p>
    </div>
    <div class="info-card">
        <h4>2. Analyze the Text</h4>
        <p>TF-IDF processes the words in the request.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>3. Predict a Category</h4>
        <p>Logistic Regression identifies the most likely category.</p>
    </div>
    <div class="info-card">
        <h4>4. Display the Result</h4>
        <p>The application displays the predicted support category.</p>
    </div>
    """, unsafe_allow_html=True)


# FOOTER
st.markdown("""
<div style="
    background-color: #102A43;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-top: 25px;
">
    <p style="color: white; margin: 0;">
        HelpDesk AI | Classroom Machine Learning Project
    </p>
    <p style="color: #D9EAF2; font-size: 12px;">
        Built with Python, Streamlit, Pandas, and Scikit-learn
    </p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)
