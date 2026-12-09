import os
import streamlit as st
from groq import Groq
from pypdf import PdfReader

# ---------------- Page config ----------------
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
)

# ---------------- Custom CSS ----------------
st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
        padding: 2.2rem 1.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 1.8rem;
        box-shadow: 0 12px 30px rgba(37, 117, 252, 0.35);
    }
    .hero h1 { margin: 0; font-size: 2.8rem; font-weight: 800; }
    .hero p  { margin: 0.6rem 0 0; font-size: 1.1rem; opacity: 0.92; }
    .badge {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        font-size: 0.85rem;
        margin: 0.4rem 0.2rem 0;
    }
    .result-card {
        background: rgba(127, 90, 240, 0.07);
        border: 1px solid rgba(127, 90, 240, 0.25);
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .stButton > button {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.2rem;
        font-weight: 700;
        width: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(106, 17, 203, 0.4);
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- Helpers ----------------
def get_default_api_key() -> str:
    """Read the key from Streamlit secrets first, then environment variables."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def extract_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or TXT file."""
    if uploaded_file is None:
        return ""
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def run_llm(client: Groq, model: str, system_prompt: str, user_prompt: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=2048,
    )
    return response.choices[0].message.content


TASKS = {
    "🎯 Match Analysis": (
        "You are an expert technical recruiter. Compare the resume with the job "
        "description. Give a match score out of 100, list matching skills, missing "
        "skills, and a short verdict. Use clear markdown headings."
    ),
    "✨ Resume Improvement": (
        "You are a professional resume writer. Rewrite and improve the resume so it "
        "aligns with the job description. Use strong action verbs, quantify achievements "
        "where possible, and keep it ATS-friendly. Return the improved resume in markdown."
    ),
    "✉️ Cover Letter": (
        "You are an expert career coach. Write a concise, personalized, professional "
        "cover letter based on the resume and job description. Keep it under 350 words."
    ),
    "🧠 Interview Questions": (
        "You are a senior hiring manager. Based on the resume and job description, generate "
        "10 likely interview questions (technical and behavioral) with a brief tip for each answer."
    ),
}

MODELS = {
    "Llama 3.3 70B (Best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (Fastest)": "llama-3.1-8b-instant",
}

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    api_key = st.text_input(
        "Groq API Key",
        value=get_default_api_key(),
        type="password",
        help="Get a free key at https://console.groq.com",
    )
    model_label = st.selectbox("Model", list(MODELS.keys()))
    task_label = st.radio("What do you want to do?", list(TASKS.keys()))
    st.markdown("---")
    st.caption("Built with Streamlit + Groq ⚡")

# ---------------- Hero ----------------
st.markdown(
    """
    <div class="hero">
        <h1>📄 AI Resume Assistant</h1>
        <p>Analyze your resume, match it to jobs, and generate cover letters & interview prep in seconds.</p>
        <span class="badge">⚡ Powered by Groq</span>
        <span class="badge">🎯 ATS Friendly</span>
        <span class="badge">🚀 Instant Feedback</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Inputs ----------------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 📑 Your Resume")
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    resume_text = st.text_area(
        "Or paste your resume here",
        height=280,
        placeholder="Paste your resume text...",
    )
    if uploaded and not resume_text.strip():
        try:
            resume_text = extract_text(uploaded)
            st.success("Resume loaded from file ✅")
        except Exception as e:
            st.error(f"Could not read file: {e}")

with col2:
    st.markdown("### 💼 Job Description")
    job_description = st.text_area(
        "Paste the job description",
        height=340,
        placeholder="Paste the job description here...",
    )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------- Action ----------------
if st.button(f"🚀 Run: {task_label}"):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not resume_text.strip():
        st.warning("Please upload or paste your resume.")
    elif not job_description.strip() and task_label != "✨ Resume Improvement":
        st.warning("Please paste the job description.")
    else:
        try:
            client = Groq(api_key=api_key)
            with st.spinner("🤖 Thinking at lightning speed..."):
                user_prompt = (
                    f"RESUME:\n{resume_text}\n\n"
                    f"JOB DESCRIPTION:\n{job_description or 'Not provided'}"
                )
                result = run_llm(
                    client,
                    MODELS[model_label],
                    TASKS[task_label],
                    user_prompt,
                )

            st.balloons()
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f"### {task_label} Result")
            st.markdown(result)
            st.markdown("</div>", unsafe_allow_html=True)

            st.download_button(
                "💾 Download result",
                data=result,
                file_name="ai_resume_result.md",
                mime="text/markdown",
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
