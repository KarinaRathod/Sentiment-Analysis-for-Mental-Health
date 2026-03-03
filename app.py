import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import re
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------- PAGE CONFIG & STYLING ----------------
st.set_page_config(
    page_title="Mental Health Insights Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main { background-color: #f4f6f9; }
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; border-radius: 4px 4px 0px 0px; padding: 10px 20px; font-weight: 600; }
    div[data-testid="stMetricValue"] { font-size: 2.5rem; color: #1f77b4; }
    .risk-high { background-color: #ffcccc; padding: 15px; border-radius: 8px; border-left: 5px solid #ff0000; margin-bottom: 15px;}
    .risk-low { background-color: #ccffcc; padding: 15px; border-radius: 8px; border-left: 5px solid #00cc00; margin-bottom: 15px;}
    .question-box { background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 15px;}
    </style>
    """, unsafe_allow_html=True)

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub('\[.*?\]|https?://\S+|www\.\S+|<.*?>+|[%s]|\n|\w*\d\w*' % re.escape(string.punctuation), '', text)
    return text

# ---------------- LOAD & TRAIN MODEL ----------------
@st.cache_data(show_spinner="Loading dataset...")
def load_and_preprocess():
    try:
        df = pd.read_csv('Combined Data.csv')
        if df.columns[0] == 'Unnamed: 0':
            df = df.drop(df.columns[0], axis=1)
        df.columns = ['statement', 'status']
        df.dropna(inplace=True)
        df['cleaned'] = df['statement'].apply(clean_text)
        return df
    except FileNotFoundError:
        st.error("⚠️ 'Combined Data.csv' not found. Please ensure the file is in the exact same directory as this script.")
        st.stop()

@st.cache_resource(show_spinner="Training Natural Language Engine...")
def train_engine(_df):
    X_train, X_test, y_train, y_test = train_test_split(
        _df['cleaned'], _df['status'], test_size=0.2, random_state=42, stratify=_df['status']
    )

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', n_jobs=-1))
    ])

    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test

# Initialize
df = load_and_preprocess()
model, X_test, y_test = train_engine(df)

# ---------------- MAIN APP UI ----------------
st.title("🧠 Mental Health Insights Engine")
st.markdown("### AI-powered text analysis for psychological risk assessment and classification.")
st.divider()

tab1, tab2, tab3 = st.tabs(["📋 Screening Assessment", "📂 Batch Processing", "📊 Engine Telemetry & XAI"])

# ======================================================
# TAB 1: QUESTION-BASED SCREENING
# ======================================================
with tab1:
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("Patient Screening Questionnaire")
        st.markdown("Please answer the following questions to generate a risk profile.")
        
        st.markdown('<div class="question-box">', unsafe_allow_html=True)
        q1 = st.radio(
            "1️⃣ Over the last 2 weeks, how often have you felt down, depressed, or hopeless?",
            [
                "I feel positive and generally happy",
                "I feel highly stressed and anxious lately",
                "I feel sad and depressed most days",
                "I feel completely hopeless and emotionally numb"
            ]
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="question-box">', unsafe_allow_html=True)
        q2 = st.radio(
            "2️⃣ How would you describe your current sleep patterns?",
            [
                "I sleep reasonably well most nights",
                "My sleep is restless and easily disturbed",
                "I suffer from severe insomnia and can rarely sleep",
                "I sleep too much but still feel exhausted"
            ]
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="question-box">', unsafe_allow_html=True)
        q3 = st.radio(
            "3️⃣ How do you feel regarding your day-to-day energy and motivation?",
            [
                "I have normal energy and motivation",
                "I feel constantly on edge and restless",
                "I have extremely low energy and struggle to do tasks",
                "I have rapid mood swings with bursts of high and low energy"
            ]
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="question-box">', unsafe_allow_html=True)
        q4 = st.radio(
            "4️⃣ Have you experienced any distressing or intrusive thoughts recently?",
            [
                "No, my mind feels clear",
                "I frequently overthink and worry about the future",
                "I feel disconnected from reality or others",
                "I have had thoughts that I would be better off dead or hurting myself"
            ]
        )
        st.markdown('</div>', unsafe_allow_html=True)

        analyze_btn = st.button("🔍 Generate Clinical Assessment", use_container_width=True, type="primary")

    with col2:
        st.subheader("Clinical Assessment & Risk Profile")
        
        if analyze_btn:
            # Stitch the answers together to form a "document" for the NLP model
            combined_input = f"{q1}. {q2}. {q3}. {q4}."
            proc_input = clean_text(combined_input)
            
            probs = model.predict_proba([proc_input])[0]
            classes = model.classes_
            
            # Get top prediction
            top_idx = np.argmax(probs)
            prediction = classes[top_idx]
            confidence = probs[top_idx]

            # Risk Alert Formatting
            if prediction in ['Suicidal', 'Depression', 'Bipolar']:
                st.markdown(f'<div class="risk-high">🚨 <b>High Risk Flag:</b> {prediction} ({confidence:.1%})<br>Immediate clinical review recommended.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="risk-low">✅ <b>Primary Classification:</b> {prediction} ({confidence:.1%})<br>Standard monitoring advised.</div>', unsafe_allow_html=True)
            
            st.markdown("**Probability Distribution Profile:**")
            
            # Create a dataframe for the probabilities
            prob_df = pd.DataFrame({'Condition': classes, 'Probability': probs}).sort_values('Probability', ascending=True)
            
            # Horizontal Bar Chart for all probabilities
            fig_probs = px.bar(
                prob_df, x='Probability', y='Condition', orientation='h',
                color='Probability', color_continuous_scale='Blues',
                text=prob_df['Probability'].apply(lambda x: f'{x:.1%}')
            )
            fig_probs.update_layout(
                height=350, 
                margin=dict(l=0, r=0, t=10, b=0), 
                xaxis=dict(tickformat=".0%", title="Confidence Score")
            )
            fig_probs.update_coloraxes(showscale=False)
            fig_probs.update_traces(textposition='outside')
            st.plotly_chart(fig_probs, use_container_width=True)
            
            with st.expander("View Model Input Data"):
                st.write("The model evaluated the following synthesized text based on the questionnaire:")
                st.info(combined_input)
                
        else:
            st.info("👈 Please complete the questionnaire and click 'Generate Clinical Assessment' to view the risk profile.")

# ======================================================
# TAB 2: BATCH PROCESSING
# ======================================================
with tab2:
    st.subheader("Bulk Sentiment Classification")
    st.markdown("Upload a CSV file containing a column named **`statement`** to score hundreds of records instantly.")
    
    # Provide a sample CSV template download
    sample_df = pd.DataFrame({"statement": ["I feel great today!", "I am so anxious about my exam.", "Everything feels hopeless."]})
    st.download_button(
        label="📥 Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode('utf-8'),
        file_name="sample_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Upload your data (.csv)", type="csv", key="batch_upload")

    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)

        if 'statement' in batch_df.columns:
            with st.spinner("Analyzing records..."):
                batch_df['cleaned'] = batch_df['statement'].apply(clean_text)
                
                # Get predictions and max probabilities
                preds = model.predict(batch_df['cleaned'])
                probs = np.max(model.predict_proba(batch_df['cleaned']), axis=1)
                
                batch_df['Predicted_Status'] = preds
                batch_df['Confidence'] = np.round(probs * 100, 2)

            col_a, col_b = st.columns([1, 2])
            
            with col_a:
                dist = batch_df['Predicted_Status'].value_counts().reset_index()
                dist.columns = ['Status', 'Count']
                fig_batch = px.pie(dist, values='Count', names='Status', title="Result Distribution", hole=0.4)
                st.plotly_chart(fig_batch, use_container_width=True)

            with col_b:
                st.dataframe(batch_df[['statement', 'Predicted_Status', 'Confidence']].head(100), use_container_width=True)

            st.download_button(
                "📥 Download Scored Results",
                batch_df.drop(columns=['cleaned']).to_csv(index=False).encode('utf-8'),
                "scored_batch_results.csv",
                "text/csv",
                type="primary"
            )
        else:
            st.error("❌ The uploaded CSV must contain a column named exactly 'statement'.")

# ======================================================
# TAB 3: ENGINE TELEMETRY & XAI
# ======================================================
with tab3:
    st.subheader("Engine Telemetry & Explainability")
    
    # 1. Top Level Metrics
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    met1, met2, met3 = st.columns(3)
    met1.metric("Overall Accuracy", f"{acc:.2%}")
    met2.metric("Total Training Samples", f"{len(df):,}")
    met3.metric("Monitored Conditions", len(model.classes_))
    
    st.divider()

    # 2. Confusion Matrix & Report
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm, text_auto=True, aspect="auto",
            x=model.classes_, y=model.classes_,
            labels=dict(x="Model Predicted", y="Actual True Status"),
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.markdown("**Classification Report**")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(2)
        # Drop support column for cleaner look, style with background gradient
        styled_df = report_df.drop('support', axis=1, errors='ignore').style.background_gradient(cmap='Blues')
        st.dataframe(styled_df, use_container_width=True, height=350)

    st.divider()

    # 3. Explainable AI: Top Words per Class
    st.markdown("### 🧠 Explainable AI: Top Predictive Words")
    st.markdown("The words below have the strongest mathematical influence in triggering each specific diagnosis within the NLP model.")
    
    # Extract coefficients and feature names from the pipeline
    classifier = model.named_steps['clf']
    vectorizer = model.named_steps['tfidf']
    feature_names = np.array(vectorizer.get_feature_names_out())
    
    # Create columns for the classes
    cols = st.columns(len(classifier.classes_))
    
    for i, class_label in enumerate(classifier.classes_):
        with cols[i]:
            # Get top 10 coefficients for this class
            top10_indices = np.argsort(classifier.coef_[i])[-10:][::-1]
            top10_words = feature_names[top10_indices]
            
            st.markdown(f"**{class_label}**")
            for word in top10_words:
                st.markdown(f"- `{word}`")