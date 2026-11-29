"""
app.py: the Streamlit front end.

Paste or upload a resume (PDF), paste a job description, and see the score,
matched and missing skills, and the explanation from src.predict.predict().

Run with: streamlit run app.py
"""

import streamlit as st
import json
import sys
import os

# Make `src` importable however Streamlit was launched.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.predict import predict, _load_model

# Must be the first Streamlit call on the page.
st.set_page_config(
    page_title="CampusPe Resume Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource(show_spinner="Loading the ML model (the first visit after a deploy trains it, about a minute)...")
def _warm_up_model():
    """Load the model at startup (training it if there's no saved file).

    Without this the first click on "Analyze" would sit through the training.
    NOTE: the return value is cached too, so if training failed the app stays on
    the rule-based fallback until it restarts, with no message on screen.
    """
    return _load_model() is not None


_warm_up_model()

# Page styles. Note that .main / .sidebar selectors depend on Streamlit's internal
# class names, which change between releases, so some of these may stop applying.
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }
    .main-header h1 {
        color: #1E3A5F;
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: #666;
        font-size: 1.1rem;
    }
    
    /* Score display */
    .score-container {
        text-align: center;
        padding: 2rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .score-value {
        font-size: 4rem;
        font-weight: bold;
        line-height: 1;
    }
    .score-label {
        font-size: 1.5rem;
        margin-top: 0.5rem;
        font-weight: 600;
    }
    
    /* Suitable */
    .suitable { background: linear-gradient(135deg, #d4edda, #c3e6cb); }
    .suitable .score-value { color: #155724; }
    .suitable .score-label { color: #155724; }
    
    /* Partially Suitable */
    .partial { background: linear-gradient(135deg, #fff3cd, #ffeaa7); }
    .partial .score-value { color: #856404; }
    .partial .score-label { color: #856404; }
    
    /* Unsuitable */
    .unsuitable { background: linear-gradient(135deg, #f8d7da, #f5c6cb); }
    .unsuitable .score-value { color: #721c24; }
    .unsuitable .score-label { color: #721c24; }
    
    /* Skills badges */
    .skill-badge {
        display: inline-block;
        padding: 4px 12px;
        margin: 3px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .skill-matched {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .skill-missing {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    
    /* Info boxes */
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid;
    }
    .info-box-green { 
        background: #f0fff4; 
        border-left-color: #38a169; 
    }
    .info-box-yellow { 
        background: #fffff0; 
        border-left-color: #d69e2e; 
    }
    .info-box-red { 
        background: #fff5f5; 
        border-left-color: #e53e3e; 
    }
    .info-box-blue { 
        background: #ebf8ff; 
        border-left-color: #3182ce; 
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1E3A5F;
        margin: 1.5rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #e2e8f0;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: #f7fafc;
    }
</style>
""", unsafe_allow_html=True)


def extract_text_from_pdf(uploaded_file):
    """Pull the text out of an uploaded PDF, page by page.

    Scanned (image-only) PDFs come back empty, because there's no OCR.
    NOTE: Streamlit reruns the whole script on every widget change, so the PDF
    is parsed again on each rerun. Wrap this in st.cache_data if that gets slow.
    """
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except ImportError:
        st.error("PyPDF2 is not installed. Please install it with: `pip install PyPDF2`")
        return ""
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""


def get_score_class(suitability):
    """CSS class for the coloured score box."""
    if suitability == "Suitable":
        return "suitable"
    elif suitability == "Partially Suitable":
        return "partial"
    else:
        return "unsuitable"


def render_skills_badges(skills, badge_class):
    """Turn a list of strings into HTML badge spans.

    The strings go into HTML unescaped. Today they come from our own skill list
    and messages, but wrap them in html.escape() before ever showing user text here.
    """
    if not skills:
        return "<em>None</em>"
    badges = "".join(
        f'<span class="skill-badge {badge_class}">{skill}</span>'
        for skill in skills
    )
    return badges


# Sidebar: what the tool does and how to read the score.
with st.sidebar:
    st.markdown("## 📋 About")
    st.markdown(
        "This tool uses Machine Learning to evaluate how well a candidate's "
        "resume matches a job description. It analyzes skills, experience, "
        "education, and contextual relevance."
    )
    
    st.markdown("---")
    
    # NOTE: these bands don't match the labels. A 35 shows as "Partially Suitable"
    # in the results but "Weak Match" here (labels flip at 30 and 60).
    st.markdown("## 📊 Score Guide")
    st.markdown("""
    | Range | Label |
    |-------|-------|
    | 80-100 | 🟢 Strong Match |
    | 60-79 | 🟢 Good Match |
    | 40-59 | 🟡 Partial Match |
    | 20-39 | 🟠 Weak Match |
    | 0-19 | 🔴 Poor Match |
    """)
    
    st.markdown("---")
    
    st.markdown("## ⚙️ How It Works")
    st.markdown("""
    1. **Text Processing** — Extracts skills, experience, and education
    2. **Feature Engineering** — Computes 15+ matching features  
    3. **ML Prediction** — Trained model predicts suitability score
    4. **Explanation** — Detailed breakdown of the prediction
    """)
    
    st.markdown("---")
    st.markdown(
        "<small>Built for CampusPe AI/ML Technical Assignment</small>",
        unsafe_allow_html=True
    )


# Page header.
st.markdown("""
<div class="main-header">
    <h1>🎯 Resume-Job Suitability Matcher</h1>
    <p>Upload a resume and enter a job description to get an intelligent suitability assessment</p>
</div>
""", unsafe_allow_html=True)


# --- Inputs: resume on the left, JD on the right ---
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📄 Resume")
    
    input_method = st.radio(
        "Input Method",
        ["📝 Text Entry", "📁 PDF Upload"],
        horizontal=True,
        label_visibility="collapsed"
    )
    
    resume_text = ""
    
    if input_method == "📁 PDF Upload":
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF)",
            type=["pdf"],
            help="Upload a PDF resume file"
        )
        if uploaded_file is not None:
            resume_text = extract_text_from_pdf(uploaded_file)
            if resume_text:
                with st.expander("📖 Extracted Text Preview", expanded=False):
                    st.text(resume_text[:2000] + ("..." if len(resume_text) > 2000 else ""))
    else:
        resume_text = st.text_area(
            "Paste Resume Text",
            height=350,
            placeholder="Paste the candidate's resume text here...\n\n"
                       "Example:\nJohn Doe\nSenior Software Engineer\n"
                       "Skills: Python, Java, Machine Learning...\n"
                       "Experience: 5 years at TechCorp...",
            help="Paste the full resume text"
        )

with col2:
    st.markdown("### 💼 Job Description")
    
    job_description = st.text_area(
        "Paste Job Description",
        height=350,
        placeholder="Paste the job description here...\n\n"
                   "Example:\nSenior Software Engineer\n"
                   "Requirements:\n- 5+ years experience in Python\n"
                   "- Experience with ML/AI\n"
                   "- Bachelor's in CS...",
        help="Paste the full job description/posting"
    )


# --- Analyze button, centred with empty side columns ---
st.markdown("---")

col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_btn = st.button(
        "🔍  Analyze Suitability",
        use_container_width=True,
        type="primary"
    )


# --- Results (only after the button is pressed) ---
if predict_btn:
    if not resume_text.strip():
        st.error("⚠️ Please provide a resume (upload PDF or enter text).")
    elif not job_description.strip():
        st.error("⚠️ Please enter a job description.")
    else:
        with st.spinner("🔄 Analyzing resume against job description..."):
            result = predict(resume_text, job_description)
        
        st.markdown("---")
        st.markdown("## 📊 Results")
        
        # Big score box, coloured by label.
        score = result["matching_score"]
        suitability = result["suitability"]
        score_class = get_score_class(suitability)
        
        col_score, col_details = st.columns([1, 2])
        
        with col_score:
            st.markdown(f"""
            <div class="score-container {score_class}">
                <div class="score-value">{score:.0f}</div>
                <div>out of 100</div>
                <div class="score-label">{suitability}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_details:
            st.markdown('<div class="section-header">🏢 Experience Assessment</div>',
                       unsafe_allow_html=True)
            st.markdown(result["experience_assessment"])
            
            st.markdown('<div class="section-header">🎓 Qualification Assessment</div>',
                       unsafe_allow_html=True)
            st.markdown(result["qualification_assessment"])
        
        # Matched vs missing. "Missing" also holds the experience/degree shortfalls.
        st.markdown("---")
        
        col_matched, col_missing = st.columns(2)
        
        with col_matched:
            st.markdown('<div class="section-header">✅ Matched Skills</div>', 
                       unsafe_allow_html=True)
            matched = result["matched_skills"]
            if matched:
                badges_html = render_skills_badges(matched, "skill-matched")
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.info("No matching skills identified. The candidate may have relevant skills not in our taxonomy.")
        
        with col_missing:
            st.markdown('<div class="section-header">❌ Missing Mandatory Requirements</div>', 
                       unsafe_allow_html=True)
            missing = result["missing_mandatory_requirements"]
            if missing:
                badges_html = render_skills_badges(missing, "skill-missing")
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.success("All identified mandatory requirements are met!")
        
        # st.code keeps the line breaks and alignment of the explanation text.
        st.markdown("---")
        st.markdown('<div class="section-header">📝 Prediction Explanation</div>', 
                   unsafe_allow_html=True)
        st.code(result["prediction_explanation"], language=None)
        
        # Colour each note by matching words in its text, a little fragile but simple.
        if result["confidence_notes"]:
            st.markdown('<div class="section-header">ℹ️ Confidence Notes</div>', 
                       unsafe_allow_html=True)
            for note in result["confidence_notes"]:
                if "ERROR" in note:
                    st.error(note)
                elif "WARNING" in note or "could not" in note.lower():
                    st.warning(note)
                else:
                    st.info(note)
        
        with st.expander("📖 Score Interpretation Guide"):
            for range_str, description in result["score_interpretation"].items():
                st.markdown(f"**{range_str}**: {description}")
        
        # Handy for checking the exact API output.
        with st.expander("🔧 Raw JSON Output (for developers)"):
            st.json(result)


# Footer.
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #999; font-size: 0.85rem;'>"
    "CampusPe AI/ML Technical Assignment — Resume-Job Suitability Matcher<br>"
    "Built with Streamlit • scikit-learn • Python"
    "</div>",
    unsafe_allow_html=True
)
