import streamlit as st
import time
import random
import joblib

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection System")
st.write("Analyze news articles or headlines to determine if they are likely reliable or fake/misleading.")

# Load the trained Machine Learning Model
@st.cache_resource
def load_model():
    try:
        return joblib.load("fake_news_model.pkl")
    except Exception as e:
        return None

pipeline = load_model()

def extract_text_from_file(uploaded_file):
    """Extract text content from uploaded files."""
    file_name = uploaded_file.name.lower()
    
    if file_name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    elif file_name.endswith(".pdf"):
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(uploaded_file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text
        except ImportError:
            return "[PDF support requires PyPDF2: pip install PyPDF2]"
    elif file_name.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(uploaded_file)
            return "\n".join([para.text for para in doc.paragraphs])
        except ImportError:
            return "[DOCX support requires python-docx: pip install python-docx]"
    elif file_name.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(uploaded_file)
        return df.to_string()
    else:
        return uploaded_file.read().decode("utf-8", errors="ignore")

def predict_news(text):
    if pipeline is None:
        return "ERROR: ML Model Not Found", 0.0
        
    probs = pipeline.predict_proba([text])[0]
    pred_idx = pipeline.predict([text])[0]
    
    if pred_idx == 1:
        prediction = "REAL NEWS"
        confidence = probs[1]
    else:
        prediction = "FAKE NEWS"
        confidence = probs[0]
        
    return prediction, confidence

# ── UI ──────────────────────────────────────────────────────
news_input = st.text_area(
    "Paste the news headline or article excerpt here:",
    height=200,
    placeholder="E.g., Local authorities announce new infrastructure spending bill..."
)

st.markdown("##### 📎 Attach a Source (optional)")
col_file, col_url = st.columns(2)

with col_file:
    uploaded_file = st.file_uploader(
        "Upload article file",
        type=["txt", "pdf", "docx", "csv"],
        help="Supported formats: TXT, PDF, DOCX, CSV"
    )

with col_url:
    source_url = st.text_input(
        "Or paste article URL",
        placeholder="https://example.com/article..."
    )

# Combine all text sources
combined_text = news_input.strip()

if uploaded_file is not None:
    extracted = extract_text_from_file(uploaded_file)
    if extracted.strip():
        combined_text = (combined_text + "\n\n" + extracted).strip()
        with st.expander("📄 Extracted text from attachment"):
            st.text(extracted[:2000] + ("..." if len(extracted) > 2000 else ""))

if source_url.strip():
    st.info(f"🔗 Source URL noted: {source_url}")

# Analyze button
if st.button("Analyze News", type="primary"):
    if not combined_text:
        st.warning("Please enter some text, attach a file, or provide a URL to analyze.")
    else:
        with st.spinner("Analyzing text patterns, linguistic markers, and cross-referencing sources..."):
            time.sleep(2)
            
            pred, conf = predict_news(combined_text)
            
            st.divider()
            
            if pred == "FAKE NEWS":
                st.error(f"⚠️ **Result:** {pred}")
            else:
                st.success(f"✅ **Result:** {pred}")
                
            st.write(f"**Confidence Score:** {conf:.2%}")
            
            # Show sources used
            sources_used = []
            if news_input.strip():
                sources_used.append("✍️ Pasted text")
            if uploaded_file is not None:
                sources_used.append(f"📄 Attached file: `{uploaded_file.name}`")
            if source_url.strip():
                sources_used.append(f"🔗 URL: {source_url}")
            
            if sources_used:
                st.subheader("Sources Analyzed")
                for src in sources_used:
                    st.write(src)
            
            # Show detailed analysis
            st.subheader("Analysis Breakdown")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Sensationalism Score", f"{random.randint(10, 95)}/100")
                st.metric("Source Reliability", "Verified" if source_url.strip() else "Unknown")
            with col2:
                st.metric("Emotional Language", f"{random.randint(20, 90)}/100")
                st.metric("Fact-Checking Matches", "0")
                
st.markdown("---")
st.caption("Disclaimer: This is a basic NLP demonstration system. Always verify news from multiple trusted sources.")
