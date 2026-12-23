
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("house_price_model.pkl")

st.set_page_config(
    page_title="EstateIQ | House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #111111;
    color: #F5F5F5;
}

/* Page spacing */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero section */
.hero {
    background: linear-gradient(135deg, #252019, #171512);
    padding: 38px;
    border-radius: 18px;
    border: 1px solid #80652F;
    margin-bottom: 30px;
}

.hero h1 {
    color: #D6B36A;
    font-size: 44px;
    margin-bottom: 8px;
}

.hero p {
    color: #D1C8B5;
    font-size: 17px;
}

/* Section headings */
.section-title {
    color: #D6B36A;
    font-size: 25px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
}

/* Input form */
div[data-testid="stForm"] {
    background: #1B1B1B;
    border: 1px solid #554526;
    padding: 25px;
    border-radius: 16px;
}

/* Subheadings */
h2, h3 {
    color: #E5C47E !important;
}

/* Input labels */
label {
    color: #E8E0D1 !important;
}

/* Input fields */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #292929;
    border-color: #655535;
}

/* Prediction metric */
div[data-testid="stMetric"] {
    background: #211E18;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #A88745;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #B89550;
    color: #111111;
    border: none;
    border-radius: 9px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #D6B36A;
    color: #111111;
    border: none;
}

/* Footer */
.footer {
    text-align: center;
    color: #A99D85;
    padding-top: 35px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🏠 EstateIQ</h1>
    <p>PREMIUM PROPERTY INTELLIGENCE</p>
    <p>Smart House Price Prediction powered by Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">01. Property Information</div>',
    unsafe_allow_html=True
)

with st.form("house_prediction_form"):

    st.subheader("Basic Details")

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input(
            "House Area (dataset units)",
            min_value=100,
            max_value=50000,
            value=3000
        )

        bedrooms = st.number_input(
            "Number of Bedrooms",
            min_value=1,
            max_value=10,
            value=3
        )

        bathrooms = st.number_input(
            "Number of Bathrooms",
            min_value=1,
            max_value=10,
            value=2
        )

    with col2:
        stories = st.number_input(
            "Number of Stories",
            min_value=1,
            max_value=10,
            value=2
        )

        parking = st.number_input(
            "Parking Spaces",
            min_value=0,
            max_value=5,
            value=1
        )

    st.divider()

    st.subheader("Property Features")

    col3, col4 = st.columns(2)

    with col3:
        mainroad = st.selectbox(
            "Main Road Access",
            ["Yes", "No"],
            key="mainroad"
        )

        guestroom = st.selectbox(
            "Guest Room",
            ["Yes", "No"],
            key="guestroom"
        )

        basement = st.selectbox(
            "Basement",
            ["Yes", "No"],
            key="basement"
        )

        hotwaterheating = st.selectbox(
            "Hot Water Heating",
            ["Yes", "No"],
            key="hotwaterheating"
        )

    with col4:
        airconditioning = st.selectbox(
            "Air Conditioning",
            ["Yes", "No"],
            key="airconditioning"
        )

        prefarea = st.selectbox(
            "Preferred Area",
            ["Yes", "No"],
            key="prefarea"
        )

        furnishingstatus = st.selectbox(
            "Furnishing Status",
            ["Furnished", "Semi-furnished", "Unfurnished"],
            key="furnishingstatus"
        )

    st.divider()

    submitted = st.form_submit_button(
        "✦  PREDICT HOUSE PRICE"
    )

if submitted:

    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": 1 if mainroad == "Yes" else 0,
        "guestroom": 1 if guestroom == "Yes" else 0,
        "basement": 1 if basement == "Yes" else 0,
        "hotwaterheating": 1 if hotwaterheating == "Yes" else 0,
        "airconditioning": 1 if airconditioning == "Yes" else 0,
        "parking": parking,
        "prefarea": 1 if prefarea == "Yes" else 0,
        "furnishingstatus_semi-furnished":
            1 if furnishingstatus == "Semi-furnished" else 0,
        "furnishingstatus_unfurnished":
            1 if furnishingstatus == "Unfurnished" else 0
    }])

    prediction = model.predict(input_data)[0]

    st.divider()

    st.markdown(
        '<div class="section-title">02. Valuation Result</div>',
        unsafe_allow_html=True
    )

    st.success("Your prediction has been generated successfully!")

    st.metric(
        label="ESTIMATED HOUSE PRICE (DATASET UNITS)",
        value=f"{prediction:,.0f}"
    )

    st.caption(
        "This is a machine learning estimate based on the training "
        "dataset, not a verified real-estate market valuation."
    )

st.markdown("""
<div class="footer">
    <hr>
    ESTATEIQ<br>
    Intelligent Property Price Prediction<br>
    Built with Python | Scikit-learn | Pandas | Streamlit
</div>
""", unsafe_allow_html=True)
