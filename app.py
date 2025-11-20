# diet_planner_custom_layout.py
"""
Multi-Agent Diet Planner (single-file) - UI ENHANCED FOR FITNESS
- Uses CrewAI agents if crewai is installed (Agent/Task/Crew).
- Otherwise falls back to direct Groq chat completions (same LLM).
- Streamlit UI with requested layout (name+age top row, weight row, etc).
- Produces a downloadable PDF (in-memory).
Notes:
- Set environment variables GROQ_API_KEY (required) and optionally CREW_API_KEY if using crewai.
"""

import os
import io
import traceback
import streamlit as st
from fpdf import FPDF

# ---------------------------
# Configuration / Secrets
# ---------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # <-- REQUIRED: set this in your environment
if not GROQ_API_KEY:
    st.warning("GROQ_API_KEY not found in environment. Set it before running the app.")
# Optional: CREW_API_KEY if crewai uses it
CREW_API_KEY = os.getenv("CREW_API_KEY", None)

# Import Groq client
try:
    # NOTE: The provided key is a placeholder and should be removed or made dynamic in a real app.
    # groq_client = Groq(api_key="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") if GROQ_API_KEY else None
    from groq import Groq
    groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
except Exception:
    groq_client = None

# Try importing CrewAI (optional). If not available we'll fallback.
USE_CREWAI = False
try:
    from crewai import Agent, Task, Crew
    USE_CREWAI = True
except Exception:
    USE_CREWAI = False

# ---------------------------
# Helper: call Groq with chat completion
# (wrapped for safety & retries)
# ---------------------------
def call_groq_chat(prompt: str, system: str = "You are an expert assistant.", max_tokens: int = 1200) -> str:
    """
    Calls Groq chat completion and returns the assistant text.
    Falls back to a helpful error message if API fails.
    """
    if not groq_client:
        return "Groq client not configured."
    try:
        resp = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
        )
        # Defensive checks for response structure
        if not getattr(resp, "choices", None):
            return "AI returned no choices."
        choice = resp.choices[0]
        # Support both .message.content and older variants
        content = ""
        if hasattr(choice, "message") and getattr(choice.message, "content", None):
            content = choice.message.content
        elif getattr(choice, "text", None):
            content = choice.text
        else:
            content = str(choice)
        return content
    except Exception as e:
        # Log traceback to Streamlit only in dev mode; otherwise show short error
        tb = traceback.format_exc()
        st.error("Error while calling Groq LLM. See below for details (dev):")
        st.code(tb)
        return f"Error calling LLM: {e}"

# ---------------------------
# Agent functions (either use CrewAI or simple wrappers that call Groq)
# ---------------------------
def nutritionist_agent_run(user_info: dict) -> str:
    """Create a diet plan using the nutritionist agent (CrewAI if available)."""
    prompt = f"""
You are an expert nutritionist. Create a personalized daily diet plan for:
Name: {user_info['name']}
Age: {user_info['age']} years
Height: {user_info['height_cm']} cm
Current Weight: {user_info['current_weight']} kg
Target Weight: {user_info['target_weight']} kg
Diet Type: {user_info['diet_type']}
Goal: {user_info['goal']}

Provide:
1) A full-day meal plan (breakfast, mid-morning snack, lunch, evening snack, dinner).
2) Estimated calories per meal and a daily total.
3) Simple substitution options (veg/non-veg) and portion guidance.
4) Short notes for hydration and supplements (if any).
Format the output with headings and bullet points, and keep it concise for PDF.
"""
    system = "You are Nutrition Expert: produce clear meal plans with calories and simple notes."
    if USE_CREWAI:
        # Attempt to use CrewAI Task/Agent API if available
        try:
            nutrition_agent = Agent(
                name="Nutrition Expert",
                role="Creates meal plans",
                goal="Deliver a single-day diet plan with calories",
                llm={"provider": "groq", "model": "llama-3.3-70b-versatile"}
            )
            nutrition_task = Task(agent=nutrition_agent, description="Create diet plan", expected_output="Diet plan text")
            nutrition_task.input = prompt
            crew = Crew(agents=[nutrition_agent], tasks=[nutrition_task], verbose=False)
            return crew.kickoff()
        except Exception:
            # fallback to direct Groq call
            return call_groq_chat(prompt, system=system, max_tokens=1200)
    else:
        return call_groq_chat(prompt, system=system, max_tokens=1200)

def fitness_coach_agent_run(user_info: dict) -> str:
    """Create a workout plan using the fitness coach agent."""
    prompt = f"""
You are a certified fitness coach. Design a daily workout routine suitable for:
Name: {user_info['name']}
Age: {user_info['age']}
Height: {user_info['height_cm']} cm
Current Weight: {user_info['current_weight']} kg
Target Weight: {user_info['target_weight']} kg
Diet Type: {user_info['diet_type']}
Goal: {user_info['goal']}

Provide:
1) Warm-up (duration + exercises)
2) Main workout (sets / reps / time) tailored for the goal
3) Cool-down and recovery tips
4) Suggested daily activity level and weekly schedule (3-6 days)
Format with headings and numbered steps suitable for beginners to intermediate.
"""
    system = "You are Fitness Coach: create practical, safe workout routines."
    if USE_CREWAI:
        try:
            fitness_agent = Agent(
                name="Fitness Coach",
                role="Creates workout plans",
                goal="Deliver workout routine",
                llm={"provider": "groq", "model": "llama-3.3-70b-versatile"}
            )
            fitness_task = Task(agent=fitness_agent, description="Create workout routine", expected_output="Workout text")
            fitness_task.input = prompt
            crew = Crew(agents=[fitness_agent], tasks=[fitness_task], verbose=False)
            return crew.kickoff()
        except Exception:
            return call_groq_chat(prompt, system=system, max_tokens=1000)
    else:
        return call_groq_chat(prompt, system=system, max_tokens=1000)

def formatter_agent_run(diet_text: str, workout_text: str, user_info: dict) -> str:
    """Combine diet and workout into a well-structured final report."""
    prompt = f"""
You are a report formatter. Combine the DIET PLAN and WORKOUT PLAN below into a clean, printable final report.
Include:
- Title with client name and goal
- Short client summary (age/height/weight/diet type)
- A DIET SUMMARY (bulleted)
- WORKOUT SUMMARY (bulleted)
- Final recommendations and disclaimer (consult a doctor if needed)
DIET_PLAN:
{diet_text}

WORKOUT_PLAN:
{workout_text}

Keep the report suitable for PDF export and readable on mobile (use headings and short paragraphs).
"""
    system = "You are a Report Formatter: produce a tidy health plan ready for PDF."
    if USE_CREWAI:
        try:
            formatter_agent = Agent(
                name="Report Formatter",
                role="Combines plans",
                goal="Produce final report text",
                llm={"provider": "groq", "model": "llama-3.3-70b-versatile"}
            )
            format_task = Task(agent=formatter_agent, description="Format final report", expected_output="Final report text")
            format_task.input = prompt
            crew = Crew(agents=[formatter_agent], tasks=[format_task], verbose=False)
            return crew.kickoff()
        except Exception:
            return call_groq_chat(prompt, system=system, max_tokens=1400)
    else:
        return call_groq_chat(prompt, system=system, max_tokens=1400)

# ---------------------------
# Utility: create PDF in-memory
# ---------------------------
def create_pdf_bytes(title: str, client_info: dict, body_text: str) -> bytes:
    """
    Create a PDF (FPDF) in memory and return bytes.
    Uses latin-1 encoding via FPDF.output(dest='S').
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", 'B', 18)
    pdf.cell(0, 10, title, ln=True, align="C")
    pdf.ln(4)

    pdf.set_font("Arial", '', 12)
    summary_lines = [
        f"Client Name: {client_info['name']}",
        f"Age: {client_info['age']} years",
        f"Height: {client_info['height_cm']} cm",
        f"Current Weight: {client_info['current_weight']} kg",
        f"Target Weight: {client_info['target_weight']} kg",
        f"Diet Type: {client_info['diet_type']}",
        f"Goal: {client_info['goal']}"
    ]
    for line in summary_lines:
        pdf.cell(0, 7, line, ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", '', 11)
    # Use multi_cell for body
    pdf.multi_cell(0, 6, body_text)
    pdf.ln(6)
    pdf.set_font("Arial", 'I', 10)
    pdf.cell(0, 7, "Produced by Prathamesh Jondhale", ln=True, align="R")

    out = pdf.output(dest='S')  # returns a str (latin-1)
    if isinstance(out, str):
        return out.encode('latin-1')
    elif isinstance(out, bytes):
        return out
    else:
        return str(out).encode('latin-1')

# ---------------------------
# Streamlit UI - ENHANCED SECTION
# ---------------------------
st.set_page_config(page_title="Multi-Agent Diet Planner", page_icon="🏋️‍♂️", layout="wide")

# Inject Custom CSS for Fitness Theme
st.markdown("""
<style>
/* Global Font & Background */
body {
    font-family: 'Poppins', sans-serif;
}

/* Primary Color (Energizing Green) */
:root {
    --primary-color: #00A36C; /* Darker, professional green */
    --secondary-color: #FF6B6B; /* Red/Orange for alerts/accents */
    --background-color: #f0f4f8; /* Light, subtle blue/grey background */
    --card-background: #ffffff;
}

/* Page Title Enhancement */
.st-emotion-cache-18ni2z5 { /* Targets the main Streamlit element */
    background-color: var(--background-color);
}

div[data-testid="stHeader"] {
    background-color: rgba(0,0,0,0);
}

.title-container {
    text-align: center;
    padding: 10px 0 20px 0;
    border-bottom: 3px solid var(--primary-color);
    margin-bottom: 30px;
}

.main-title {
    color: #333333; /* Darker text for professionalism */
    font-size: 3.5em; /* Larger title */
    font-weight: 800;
}

.subtitle {
    color: #666666;
    font-size: 1.1em;
    margin-top: -10px;
}

/* Input Fields Styling (Adding borders/shadows) */
.stTextInput, .stNumberInput, .stSelectbox {
    border-radius: 8px;
}

/* Submit Button Styling */
div.stButton > button:first-child {
    background-color: var(--primary-color);
    color: white;
    font-weight: bold;
    font-size: 1.1em;
    padding: 10px 20px;
    border-radius: 12px;
    border: none;
    transition: all 0.2s;
    box-shadow: 0 4px 8px rgba(0, 163, 108, 0.3);
}

div.stButton > button:first-child:hover {
    background-color: #007D53; /* Darker on hover */
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(0, 163, 108, 0.4);
}

/* Metric Cards Customization */
[data-testid="stMetric"] {
    background-color: var(--card-background);
    padding: 10px 15px;
    border-radius: 12px;
    border-left: 5px solid var(--primary-color);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

[data-testid="stMetricValue"] {
    font-size: 2em;
    font-weight: 700;
    color: #333;
}

[data-testid="stMetricLabel"] {
    font-weight: 500;
    color: #666;
}

/* Report Section Styling */
.report-header {
    margin-top: 30px;
    font-size: 2em;
    font-weight: 700;
    color: var(--primary-color);
    border-bottom: 2px solid #eee;
    padding-bottom: 5px;
    margin-bottom: 15px;
}

.final-report-box {
    background-color: #f9f9fa;
    border: 1px solid #ddd;
    border-radius: 10px;
    padding: 20px;
    line-height: 1.8;
    box-shadow: inset 0 0 10px rgba(0, 0, 0, 0.02);
}

</style>
""", unsafe_allow_html=True)


st.markdown(
    """
    <div class="title-container">
        <h1 class="main-title">🏋️‍♂️ Ultimate Fit Plan Generator 🍎</h1>
        <p class="subtitle">Personalized Diet & Workout Plans Powered  BY:Prathmesh Jondhale</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.info(f"**Backend Status:** {'✅ CrewAI Agents Ready' if USE_CREWAI else '⚙️ Direct Groq Fallback Active'}")
st.write("---") 

# Form with requested layout:
with st.container():
    st.markdown("### 📝 Enter Your Fitness Profile")
    
    with st.form(key="multi_agent_form"):
        # Top row: Name (left) and Age (right)
        col_name, col_age = st.columns([3,1])
        with col_name:
            client_name = st.text_input("Client Name", placeholder="Full name (e.g., Prathamesh Jondhale)", key="client_name_input")
        with col_age:
            client_age = st.number_input("Age", min_value=1, max_value=120, value=25, key="client_age_input")

        # Second row: Current weight and Target weight
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            current_weight = st.number_input("Current Weight (kg)", min_value=20.0, max_value=300.0, value=70.0, step=0.5, key="current_weight_input")
        with col_w2:
            target_weight = st.number_input("Target Weight (kg)", min_value=20.0, max_value=300.0, value=65.0, step=0.5, key="target_weight_input")

        # Third row: Height and Diet Type
        col_h, col_diet = st.columns([1,1])
        with col_h:
            height_cm = st.number_input("Height (cm)", min_value=100, max_value=250, value=170, key="height_cm_input")
        with col_diet:
            diet_type = st.selectbox("Diet Type", ["Veg", "Non-Veg", "Egg (Vegetarian with eggs)"], key="diet_type_input")

        # Centered Generate button
        st.write("")  # spacer
        generate_col = st.columns([1,2,1])[1]
        with generate_col:
            submit_button = st.form_submit_button("🔥 Generate Personalized Plan", help="Click to run the multi-agent pipeline")

st.write("---")

# When user submits:
if submit_button:
    # Basic validation
    if not client_name:
        st.warning("Please enter the client name.")
        st.stop()

    # Determine goal
    goal = "Maintain Weight"
    goal_emoji = "⚖️"
    if target_weight < current_weight:
        goal = "Weight Loss"
        goal_emoji = "⬇️"
    elif target_weight > current_weight:
        goal = "Weight Gain"
        goal_emoji = "⬆️"

    # Build user_info dict
    user_info = {
        "name": client_name.strip(),
        "age": int(client_age),
        "height_cm": int(height_cm),
        "current_weight": float(current_weight),
        "target_weight": float(target_weight),
        "diet_type": diet_type,
        "goal": goal
    }

    # Show a progress indicator
    status = st.empty()
    status.info("Running **Nutrition Agent** to craft your meal plan... 🍎")
    try:
        diet_plan = nutritionist_agent_run(user_info) or "No diet plan returned."
    except Exception as e:
        diet_plan = f"Error generating diet plan: {e}"
        
    status.info("Running **Fitness Coach Agent** to design your workout routine... 🏋️")
    try:
        workout_plan = fitness_coach_agent_run(user_info) or "No workout plan returned."
    except Exception as e:
        workout_plan = f"Error generating workout plan: {e}"
        
    status.info("Running **Report Formatter Agent** to compile your final plan... 📋")
    try:
        final_report = formatter_agent_run(diet_plan, workout_plan, user_info) or "No final report returned."
    except Exception as e:
        final_report = f"Error formatting report: {e}"

    status.success(f"Plan Ready! {user_info['name']}'s personalized plan is compiled! 🎉")

    # Display key info + final report
    st.markdown(f"## {goal_emoji} Plan Overview for {user_info['name']} ({user_info['goal']})", unsafe_allow_html=True)
    
    # Enhanced Metrics Section (KPI Cards look)
    meta_cols = st.columns(4)
    meta_cols[0].metric("Age (Years)", user_info["age"])
    meta_cols[1].metric("Height (cm)", user_info["height_cm"])
    meta_cols[2].metric("Current Weight (kg)", user_info["current_weight"])
    meta_cols[3].metric("Target Weight (kg)", user_info["target_weight"])

    st.markdown("""
        <div style="margin-top: 30px;">
            <p class="report-header">📋 Your Personalized Health Plan</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Generate PDF bytes and provide download
    pdf_title = f"Diet & Workout Plan - {user_info['name']}"
    pdf_bytes = create_pdf_bytes(pdf_title, user_info, final_report)
    
    download_col = st.columns([1,2,1])[1]
    with download_col:
        st.download_button(
            label="💾 Download Plan as PDF",
            data=pdf_bytes,
            file_name=f"{user_info['name'].replace(' ', '_')}_Diet_Workout_Plan.pdf",
            mime="application/pdf",
            help="Get your complete plan in a printable format."
        )