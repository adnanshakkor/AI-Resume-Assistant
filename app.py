"""Resume Assistant AI - a Streamlit app powered by Groq.

Run locally:
    pip install -r requirements.txt
    export GROQ_API_KEY="your-key"   # or enter it in the sidebar
    streamlit run app.py

On Streamlit Cloud, add this in Settings -> Secrets:
    GROQ_API_KEY = "gsk_..."
"""

import io
import os

import streamlit as st
from docx import Document
from dotenv import load_dotenv
from groq import APIError, Groq
from pypdf import PdfReader

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
NON_CHAT_KEYWORDS = ("whisper", "tts", "guard", "orpheus", "embed", "transcribe")


@st.cache_data(ttl=600, show_spinner=False)
def list_chat_models(api_key: str) -> list:
    """Ask Groq which chat models this key can actually use."""
    client = Groq(api_key=api_key)
    ids = []
    for m in client.models.list().data:
        if getattr(m, "active", True) and not any(k in m.id.lower() for k in NON_CHAT_KEYWORDS):
            ids.append(m.id)
    return sorted(ids)
MAX_TOKENS = 4096


def get_default_api_key() -> str:
    """Read the API key from Streamlit secrets, falling back to the environment."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:  # noqa: BLE001 - no secrets file when running locally
        key = ""
    return (key or os.getenv("GROQ_API_KEY", "")).strip()


SYSTEM_PROMPT = """You are an expert resume coach and career advisor with years of \
experience in recruiting and hiring across industries.

Your principles:
- Be specific and actionable. Point to exact lines or bullets and show a better version.
- Never invent facts, employers, dates, metrics, or skills. If a number would strengthen \
a bullet but is not in the resume, use a placeholder like [X%] and tell the user to \
fill in the real figure.
- Prefer strong action verbs, quantified impact, and concise, ATS-friendly wording.
- Keep formatting simple (plain headings, standard section names) so it parses in ATS.
- Be honest but encouraging. Call out real weaknesses clearly.

{context}"""

QUICK_ACTIONS = {
    "📊 Review & score": (
        "Review my resume. Give an overall score out of 100, then list the top strengths, "
        "the most important weaknesses, and the 5 highest-impact fixes in priority order."
    ),
    "🎯 Tailor to job": (
        "Tailor my resume to the job description. Show: (1) a match score out of 100, "
        "(2) keywords/skills from the job description that are missing from my resume, "
        "(3) rewritten bullets and summary that honestly reflect my experience while "
        "aligning to the role."
    ),
    "✍️ Rewrite bullets": (
        "Rewrite my experience bullets to be stronger: start with action verbs, show "
        "measurable impact, and remove filler. Show each original bullet next to the "
        "improved version."
    ),
    "🧾 ATS check": (
        "Check my resume for ATS (applicant tracking system) compatibility. Flag "
        "formatting, section naming, keyword, and structure issues, and tell me how to "
        "fix each one."
    ),
    "💌 Cover letter": (
        "Write a concise, personalized cover letter (under 350 words) based on my resume "
        "and the job description. Use only facts from my resume."
    ),
    "🎤 Interview prep": (
        "Based on my resume and the job description, give me 8 likely interview questions "
        "(mix of behavioral and technical) and outline strong answer points for each "
        "using my actual experience."
    ),
}

NEEDS_JOB_DESCRIPTION = {
    QUICK_ACTIONS["🎯 Tailor to job"],
    QUICK_ACTIONS["💌 Cover letter"],
    QUICK_ACTIONS["🎤 Interview prep"],
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def extract_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF, DOCX, or TXT file."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()

    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts).strip()

    # Fallback: treat as text
    return data.decode("utf-8", errors="ignore").strip()


def build_system_prompt(resume: str, job_description: str) -> str:
    sections = []
    if resume:
        sections.append(f"<resume>\n{resume}\n</resume>")
    else:
        sections.append("The user has not provided a resume yet. Ask them to upload or paste one if needed.")
    if job_description:
        sections.append(f"<job_description>\n{job_description}\n</job_description>")
    else:
        sections.append("No target job description has been provided.")
    return SYSTEM_PROMPT.format(context="\n\n".join(sections))


def stream_reply(client: Groq, model: str, system: str, messages: list):
    """Yield text chunks from the model as they arrive."""
    stream = client.chat.completions.create(
        model=model,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "system", "content": system}] + messages,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Resume Assistant AI", page_icon="📄", layout="wide")
st.title("📄 Resume Assistant AI")
st.caption("Upload your resume, optionally add a job description, and get expert feedback.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

# ---- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Setup")

    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=get_default_api_key(),
        help="Get a key at console.groq.com. Stored only in this session.",
    )
    available_models = []
    if api_key.strip():
        try:
            available_models = list_chat_models(api_key.strip())
        except Exception as e:  # noqa: BLE001
            st.warning(f"Couldn't load model list: {e}")

    if available_models:
        if DEFAULT_MODEL in available_models:
            default_index = available_models.index(DEFAULT_MODEL)
        else:
            default_index = 0
        model = st.selectbox("Model", available_models, index=default_index)
    else:
        model = st.text_input("Model", value=DEFAULT_MODEL)

    st.divider()
    st.subheader("Your resume")
    uploaded = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    if uploaded is not None:
        try:
            extracted = extract_text(uploaded)
            if extracted:
                st.session_state.resume_text = extracted
            else:
                st.warning("Couldn't read any text from that file (is it a scanned image?). Paste it below instead.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read file: {e}")

    resume_text = st.text_area(
        "…or paste resume text",
        value=st.session_state.resume_text,
        height=220,
    )
    st.session_state.resume_text = resume_text

    st.divider()
    st.subheader("Target job (optional)")
    job_description = st.text_area("Paste the job description", height=200)

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---- Quick actions ----------------------------------------------------------
pending_prompt = None

st.subheader("Quick actions")
cols = st.columns(3)
for i, (label, prompt_text) in enumerate(QUICK_ACTIONS.items()):
    if cols[i % 3].button(label, use_container_width=True):
        pending_prompt = prompt_text

# ---- Chat history -----------------------------------------------------------
st.divider()
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

typed_prompt = st.chat_input("Ask anything about your resume, career, or job search…")
prompt = pending_prompt or typed_prompt

# ---- Handle a new prompt ----------------------------------------------------
if prompt:
    if not api_key.strip():
        st.error("Please enter your Groq API key in the sidebar (or add GROQ_API_KEY to Secrets).")
        st.stop()
    if not st.session_state.resume_text.strip() and not typed_prompt:
        st.warning("Upload or paste your resume first, then try again.")
        st.stop()
    if prompt in NEEDS_JOB_DESCRIPTION and not job_description.strip():
        st.warning("This action works best with a job description. Paste one in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    client = Groq(api_key=api_key.strip())
    system = build_system_prompt(st.session_state.resume_text.strip(), job_description.strip())

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(
                stream_reply(client, model.strip(), system, st.session_state.messages)
            )
            st.session_state.messages.append({"role": "assistant", "content": reply})

            st.download_button(
                "⬇️ Download this response",
                data=reply,
                file_name="resume_assistant_response.md",
                mime="text/markdown",
            )
        except APIError as e:
            st.session_state.messages.pop()  # drop the unanswered user turn
            st.error(f"Groq API error: {e}")
        except Exception as e:  # noqa: BLE001
            st.session_state.messages.pop()
            st.error(f"Something went wrong: {e}")
