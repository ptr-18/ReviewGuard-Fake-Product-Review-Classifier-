
import streamlit as st
import joblib

st.set_page_config(
    page_title="ReviewGuard",
    page_icon="🔎",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("review_model.pkl")

model = load_model()

st.title("🔎 ReviewGuard")
st.subheader("Review Text Classification")
st.write(
    "Analyze whether a review resembles computer-generated "
    "or original review text."
)

st.info(
    "This model classifies review text patterns. "
    "It cannot prove that a review is fraudulent or genuine."
)

review = st.text_area(
    "Paste a product review",
    placeholder="Enter the full review here...",
    height=180
)

if st.button("Analyze Review", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        prediction = int(model.predict([review])[0])
        probabilities = model.predict_proba([review])[0]

        class_index = list(model.classes_).index(prediction)
        confidence = float(probabilities[class_index])

        if prediction == 1:
            st.warning("Prediction: Computer-generated style")
        else:
            st.success("Prediction: Original review style")

        st.metric(
            "Estimated probability of predicted class",
            f"{confidence:.1%}"
        )

        st.caption(
            "This is a model estimate, not proof of review authenticity."
        )

        with st.expander("View class probabilities"):
            for label, probability in zip(
                model.classes_, probabilities
            ):
                name = "Computer-generated (CG)" if label == 1 else "Original (OR)"
                st.write(f"{name}: {probability:.1%}")
