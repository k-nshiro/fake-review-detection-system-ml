import streamlit as st
import joblib
import matplotlib.pyplot as plt

# Make sure you have __init__.py in your src folder!
from src.preprocessing import clean_text, extract_suspicious_patterns

# ------------------ UI ------------------
# FIX 1: Updated CSS target for the animation to work in modern Streamlit
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    animation: fadeIn 1.2s ease-in;
}
@keyframes fadeIn {
    0% { opacity: 0; transform: translateY(15px);}
    100% { opacity: 1; transform: translateY(0);}
}

.stTextArea textarea {
    border-radius: 12px;
    border: 1px solid #444;
    padding: 10px;
}

/* Premium gradient button */
.stButton>button {
    border-radius: 25px;
    background: linear-gradient(90deg, #1e3c72, #2a5298); /* Classy Navy Gradient */
    color: white;
    width: 100%;
    height: 45px;
    font-weight: 600;
    border: none;
    transition: 0.3s;
}
.stButton>button:hover {
    transform: scale(1.02);
    box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    margin-top: 15px;
    text-align: center;
    font-size: 18px;
}

.fake {
    background-color: rgba(255, 75, 75, 0.15);
    border: 1px solid #ff4b4b;
    color: #ff4b4b;
}

.genuine {
    background-color: rgba(0, 204, 150, 0.15);
    border: 1px solid #00cc96;
    color: #00cc96;
}
</style>
""", unsafe_allow_html=True)

st.title("🕵️‍♂️ Fake Review Detection System")
st.write("Analyze e-commerce reviews for spam, fake sentiment, and bot patterns.")

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('models/best_model.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found. Please run 'python src/train.py' first.")
        return None, None

model, vectorizer = load_artifacts()

if model is None or vectorizer is None:
    st.stop()

# ------------------ TABS ------------------
tab1, tab2 = st.tabs(["🔍 Single Review Analysis", "📊 Bulk Trust Score"])

# ================= SINGLE REVIEW =================
with tab1:
    user_input = st.text_area("Paste a product review here:", height=150, placeholder="e.g., Best product ever!!! Changed my life totally buy this now!!")

    if st.button("Analyze Review") and user_input:

        # ---------- Prediction ----------
        cleaned_text = clean_text(user_input)
        vectorized_text = vectorizer.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]
        confidence = probabilities[prediction] * 100

        patterns = extract_suspicious_patterns(user_input)

        # ---------- Result ----------
        st.markdown("### Analysis Results")

        # FIX 2: Removed all indentation before the HTML tags so Streamlit renders it properly!
        if prediction == 1:
            st.markdown(f"""
<div class="result-box fake">
🚨 <b>FAKE / SPAM REVIEW DETECTED</b><br>
<span style="font-size: 14px;">Confidence: {confidence:.2f}%</span>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="result-box genuine">
✅ <b>GENUINE REVIEW DETECTED</b><br>
<span style="font-size: 14px;">Confidence: {confidence:.2f}%</span>
</div>
""", unsafe_allow_html=True)

        st.divider()

        # ---------- Breakdown Layout ----------
        col1, col2 = st.columns(2)

        with col1:
            fake_prob = probabilities[1] * 100
            genuine_prob = probabilities[0] * 100

            st.markdown("#### 📊 Prediction Breakdown")
            st.write(f"🔴 **Fake Probability:** {fake_prob:.1f}%")
            st.progress(int(fake_prob))
            
            st.write(f"🟢 **Genuine Probability:** {genuine_prob:.1f}%")
            st.progress(int(genuine_prob))

        with col2:
            st.markdown("#### 🥧 Confidence Ratio")
            # FIX 3: Styled the Matplotlib pie chart to be a "Classy Donut Chart" with a transparent background
            labels = ['Fake', 'Genuine']
            sizes = [fake_prob, genuine_prob]
            colors = ['#ff4b4b', '#00cc96']

            fig, ax = plt.subplots(figsize=(3, 3))
            fig.patch.set_alpha(0.0) # Makes the background transparent!
            
            # Create a donut chart
            wedges, texts, autotexts = ax.pie(
                sizes, labels=labels, autopct='%1.1f%%', 
                colors=colors, startangle=90, 
                textprops=dict(color="gray", weight="bold")
            )
            # Draw a circle in the center to make it a donut
            centre_circle = plt.Circle((0,0),0.70,fc='white')
            fig.gca().add_artist(centre_circle)
            
            ax.axis('equal') 
            st.pyplot(fig)

        st.divider()

        # ---------- Explainability & Reasons ----------
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown("#### 🔍 Influential Words")
            try:
                feature_names = vectorizer.get_feature_names_out()
                row = vectorized_text.toarray()[0]
                top_indices = row.argsort()[-5:] # Top 5 words
                
                important_words = [feature_names[i] for i in top_indices if row[i] > 0]
                
                if important_words:
                    for word in important_words:
                        st.markdown(f"- `{word}`")
                else:
                    st.write("No strong keywords detected.")
            except Exception as e:
                st.write("Explainability not available.")

        with col4:
            st.markdown("#### 🚨 Warning Flags")
            reasons = []
            if patterns["repeated_words"]:
                reasons.append(f"Keyword stuffing: {', '.join(patterns['repeated_words'])}")
            if patterns["is_extreme_sentiment"]:
                reasons.append("Unnaturally extreme sentiment")
            if prediction == 1:
                reasons.append("Promotional/bot-like language")
            elif not reasons:
                reasons.append("Language appears natural")

            for r in reasons:
                st.markdown(f"- {r}")

# ================= BULK =================
with tab2:
    st.write("Paste multiple reviews (one per line) to generate an aggregate trust score.")
    bulk_input = st.text_area("Paste reviews here:", height=200, placeholder="Review 1\nReview 2\nReview 3...")

    if st.button("Calculate Trust Score") and bulk_input:
        reviews = [r for r in bulk_input.split('\n') if r.strip()]
        
        if reviews:
            with st.spinner("Analyzing bulk reviews..."):
                fake_count = 0
                for review in reviews:
                    clean = clean_text(review)
                    vec = vectorizer.transform([clean])
                    if model.predict(vec)[0] == 1:
                        fake_count += 1

                genuine_count = len(reviews) - fake_count
                trust_score = (genuine_count / len(reviews)) * 100

                st.markdown("### Bulk Analysis Results")
                st.metric("Aggregate Trust Score", f"{trust_score:.1f}%", delta=f"{genuine_count} Genuine / {fake_count} Fake", delta_color="normal")