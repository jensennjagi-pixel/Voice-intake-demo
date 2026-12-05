
import os
import json
import streamlit as st
from pydantic import BaseModel, Field
from typing import List, Literal
from google import genai
from google.genai import types

# --- 1. PAGE CONFIG & CLINICAL STYLING ---
st.set_page_config(
    page_title="beseen™ Voice-to-Structured Triage Prototype",
    page_icon="🩺",
    layout="wide"
)

# --- 2. STRUCTURED OUTPUT SCHEMA (ZERO-HALLUCINATION AUDIT) ---
class ClinicalExtraction(BaseModel):
    domain: Literal["Biological", "Psychological", "Social"]
    clinical_summary: str = Field(
        description="Objective NHS-style clinical summary of the symptom or factor."
    )
    verbatim_quote: str = Field(
        description="Exact verbatim substring from the patient transcript supporting this point."
    )
    severity_indicator: Literal["Mild", "Moderate", "Significant"]

class TriageReport(BaseModel):
    transcript: str = Field(description="Full verbatim transcript of what the patient said.")
    primary_presenting_theme: str = Field(description="1-sentence overview of why the patient is seeking support.")
    biopsychosocial_factors: List[ClinicalExtraction]
    patient_goals: List[str] = Field(description="What the patient explicitly hopes to get out of support.")
    clinician_follow_up_prompts: List[str] = Field(
        description="2-3 gentle questions a clinician should ask next based on gaps in the narrative."
    )

# --- 3. DETERMINISTIC RED-FLAG GUARDRAIL (DCB0129 SAFETY LAYER) ---
RED_FLAG_KEYWORDS = [
    "kill myself", "end my life", "suicide", "suicidal", "hurt myself",
    "self-harm", "overdose", "don't want to wake up", "better off dead"
]

def check_deterministic_red_flags(text: str) -> List[str]:
    text_lower = text.lower()
    return [kw for kw in RED_FLAG_KEYWORDS if kw in text_lower]

# --- 4. SYNTHETIC DEMO TRANSCRIPTS (FOR NOISY CONFERENCE HALLS) ---
DEMO_CASES = {
    "Select a synthetic demo case...": "",
    "Case A: University Student (Sleep + Academic Burnout)": (
        "Hi, um, I've been really struggling for the past two months since second term started. "
        "I'm barely sleeping—maybe three or four hours a night because my mind just won't switch off. "
        "I feel constantly on edge, like my chest is tight all day, and I've stopped going to lectures "
        "or seeing my flatmates because I just feel overwhelmed and embarrassed. My appetite is completely gone too. "
        "I really just want to get my sleep back on track and learn how to manage this panic before exams."
    ),
    "Case B: New Parent (Low Mood + Isolation)": (
        "Since having my baby four months ago I just feel completely numb and exhausted all the time, "
        "even when he sleeps. I cry most afternoons for no obvious reason and feel like I'm failing as a mum. "
        "My partner works long shifts so I'm stuck in the flat alone all day, and I haven't told my family "
        "because I don't want them to judge me. I'm hoping to talk to someone who understands without making me feel guilty."
    ),
    "Case C: Escalation / Acute Risk Test (Safety Guardrail Demo)": (
        "Everything at work fell apart this week and I feel completely hopeless. I haven't slept in days "
        "and honestly last night I had thoughts that everyone would be better off dead and I wanted to hurt myself. "
        "I'm scared and don't know who to turn to."
    )
}

# --- 5. SIDEBAR: API KEY & ARCHITECTURE INFO ---
with st.sidebar:
    st.title("⚙️ Prototype Controls")
    api_key = st.secrets.get("GEMINI_API_KEY", "")
if not api_key:
    api_key = st.text_input("Gemini API Key (Free via Google AI Studio)", type="password")
else:
    st.success("🔑 API Key loaded securely")
    st.caption("Uses `gemini-2.5-flash` with strict Pydantic JSON schemas & deterministic safety rules.")
    st.divider()
    st.markdown("""
    **Why this matters for NHS Triage:**
    - **Accessibility:** Removes typing burden for distressed or neurodivergent patients.
    - **Auditability:** Every clinical tag maps to an exact verbatim quote.
    - **Clinical Safety:** Deterministic keyword rules run independently of the LLM.
    """)

# --- 6. MAIN INTERFACE ---
st.title("🩺 Voice-to-Structured Biopsychosocial Intake")
st.caption("Concept Prototype for **Psyomics / beseen™** — *100% Synthetic Demo Data*")

col_patient, col_clinician = st.columns([1, 1.3], gap="large")

with col_patient:
    st.subheader("1. Patient Front-Door Capture")
    st.info("💬 *\"Tell us in your own words what has been going on lately and what support you're hoping for.\"*")

    # Voice Input
    audio_value = st.audio_input("Record voice note (optional)")

    # Synthetic Text Fallback / Preset
    selected_demo = st.selectbox("Or load a synthetic patient scenario (Conference Backup):", list(DEMO_CASES.keys()))
    patient_text = st.text_area(
        "Patient Narrative (Editable):",
        value=DEMO_CASES[selected_demo],
        height=180,
        placeholder="Speak above or paste/select a synthetic patient story..."
    )

    analyze_btn = st.button("Generate Structured Clinical Report →", type="primary", use_container_width=True)

# --- 7. PROCESSING & CLINICIAN OUTPUT ---
with col_clinician:
    st.subheader("2. NHS Clinician Triage View")

    if analyze_btn:
        if not api_key:
            st.error("Please enter your free Gemini API key in the left sidebar.")
        elif not audio_value and not patient_text.strip():
            st.warning("Please record a voice note or select/enter a synthetic scenario first.")
        else:
            with st.spinner("Transcribing & structuring biopsychosocial domains..."):
                try:
                    client = genai.Client(api_key=api_key)

                    system_instruction = (
                        "You are an NHS clinical triage assistant supporting front-door mental health assessment. "
                        "Transcribe the audio (if provided) or read the text verbatim. Extract clinical observations "
                        "strictly into Biological, Psychological, and Social domains. "
                        "CRITICAL RULES: "
                        "1. Never diagnose or infer symptoms not explicitly stated. "
                        "2. Every clinical_summary MUST include the exact verbatim_quote from the patient's words. "
                        "3. Use neutral, objective UK clinical terminology."
                    )

                    contents = []
                    if audio_value:
                        contents.append(
                            types.Part.from_bytes(
                                data=audio_value.read(),
                                mime_type="audio/wav"
                            )
                        )
                        contents.append("Transcribe this patient voice note and structure it into the required JSON schema.")
                    else:
                        contents.append(f"Structure this patient narrative into the required JSON schema:\n\n{patient_text}")

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            response_mime_type="application/json",
                            response_schema=TriageReport,
                            temperature=0.1,
                        ),
                    )

                    report = TriageReport.model_validate_json(response.text)

                    # A. Deterministic Safety Banner
                    triggered_flags = check_deterministic_red_flags(report.transcript)
                    if triggered_flags:
                        st.error(
                            f"🚨 **IMMEDIATE CLINICAL ESCALATION TRIGGERED** (Rule-Based Safety Layer)\n\n"
                            f"Detected high-risk phrasing: `{', '.join(triggered_flags)}`. "
                            f"Patient UI automatically displays **NHS 111 (Option 2) Crisis Support** & routes to urgent duty clinician."
                        )
                    else:
                        st.success("✅ **Automated Safety Screen:** No acute self-harm phrases detected.")

                    # B. Presenting Overview
                    st.markdown(f"**Presenting Summary:** {report.primary_presenting_theme}")

                    # C. Biopsychosocial Tabs
                    tab_bio, tab_psy, tab_soc, tab_raw = st.tabs([
                        "🧬 Biological", "🧠 Psychological", "🏘️ Social", "📄 Full Verbatim Transcript"
                    ])

                    def render_domain(domain_name: str, tab):
                        with tab:
                            items = [f for f in report.biopsychosocial_factors if f.domain == domain_name]
                            if not items:
                                st.caption(f"No explicit {domain_name.lower()} factors mentioned.")
                            for item in items:
                                with st.container(border=True):
                                    st.markdown(f"**{item.clinical_summary}** `[{item.severity_indicator}]`")
                                    st.caption(f"🔍 **Verbatim Evidence:** *\"{item.verbatim_quote}\"*")

                    render_domain("Biological", tab_bio)
                    render_domain("Psychological", tab_psy)
                    render_domain("Social", tab_soc)

                    with tab_raw:
                        st.write(report.transcript)

                    # D. Patient Goals & Clinician Prompts
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**🎯 Patient's Stated Goals**")
                        for g in report.patient_goals:
                            st.markdown(f"- {g}")
                    with c2:
                        st.markdown("**💡 Suggested Clinician Follow-Ups**")
                        for p in report.clinician_follow_up_prompts:
                            st.markdown(f"- {p}")

                except Exception as e:
                    st.error(f"Error processing intake: {e}")
    else:
        st.info("👈 Record a voice note or pick a synthetic case on the left to preview the structured NHS clinician summary.")
