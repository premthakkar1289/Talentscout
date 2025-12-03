"""
TalentScout — Pre-Interview Chat + Exam (Cleaned, ChatGPT-style)
Features:
- Intro with "Let's get started" button (single submit)
- Pre-interview chat with ChatGPT-style UI (st.chat_input when available)
- Type 'start the exam' to begin the exam
- Field-by-field collection (single click submission)
- Generate 3–5 questions per skill using Perplexity
- 60-second live timer for each question, auto-submit on timeout
- Store answers automatically in talentscout_answers.json
"""

import os
import json
import time
import hashlib
import requests
import re
import streamlit as st
from dataclasses import dataclass, field
from typing import List, Dict
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh

load_dotenv()

# ---------------- Config ----------------
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")
PPLX_URL = "https://api.perplexity.ai/chat/completions"
# Ending keywords (pre-chat and post)
ENDING_KEYWORDS = {"exit", "quit", "bye", "goodbye", "finish", "done", "stop"}

# ---------------- Data ----------------
@dataclass
class Candidate:
    name: str = ""
    email: str = ""
    phone: str = ""
    position: str = ""
    experience: str = ""
    skills_raw: str = ""
    skills: List[str] = field(default_factory=list)

# ---------------- Helpers ----------------
EMAIL_RE = re.compile(r"[^@]+@[^@]+\.[^@]+")
PHONE_RE = re.compile(r"^[\d\+\-\s\(\)]{6,20}$")

def valid_email(x: str) -> bool:
    return EMAIL_RE.match(x or "") is not None

def valid_phone(x: str) -> bool:
    return PHONE_RE.match(x or "") is not None

def extract_skills(text: str) -> List[str]:
    parts = re.split(r"[,\|;/]+|\band\b", text, flags=re.IGNORECASE)
    cleaned, seen = [], set()
    for p in parts:
        p = p.strip()
        if p and p.lower() not in seen:
            seen.add(p.lower())
            cleaned.append(p)
    return cleaned

def call_llm(system_prompt: str, user_prompt: str, model="sonar", max_tokens=800) -> str:
    """Call Perplexity chat completions endpoint (simple wrapper)."""
    if not PERPLEXITY_API_KEY:
        raise RuntimeError("PERPLEXITY_API_KEY missing in .env")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens
    }
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json"
    }
    res = requests.post(PPLX_URL, headers=headers, data=json.dumps(payload), timeout=30)
    if res.status_code != 200:
        raise RuntimeError(f"LLM error: {res.text}")
    # API returns choices -> message -> content similar to many chat APIs
    return res.json()["choices"][0]["message"]["content"].strip()

def make_safe_key(skill: str, q_idx: int) -> str:
    base = f"{skill}_{q_idx}"
    hashed = hashlib.md5(base.encode()).hexdigest()[:8]
    return f"ta_widget_{hashed}"

# ---------------- Session Init ----------------
def init_session():
    if "candidate" not in st.session_state:
        st.session_state.candidate = Candidate()
    if "step" not in st.session_state:
        st.session_state.step = "pre_intro"   # pre_intro -> pre_chat -> collect_* -> generate -> q_cycle -> done
    if "pre_chat_history" not in st.session_state:
        st.session_state.pre_chat_history = []  # list of {"role":"user"/"bot","text":...}
    if "questions_by_skill" not in st.session_state:
        st.session_state.questions_by_skill = {}  # skill -> [q1,q2...]
    if "current_skill_index" not in st.session_state:
        st.session_state.current_skill_index = 0
    if "current_question_index" not in st.session_state:
        st.session_state.current_question_index = 0
    if "answers" not in st.session_state:
        st.session_state.answers = {}  # skill -> list of {question,answer,time_taken}
    if "question_start_time" not in st.session_state:
        st.session_state.question_start_time = None
    if "timer_running" not in st.session_state:
        st.session_state.timer_running = False
    if "exam_started" not in st.session_state:
        st.session_state.exam_started = False
    if "questions_generated" not in st.session_state:
        st.session_state.questions_generated = False

# ---------------- UI ----------------
st.set_page_config(page_title="TalentScout", layout="centered")
init_session()
candidate: Candidate = st.session_state.candidate

st.title("🤖 TalentScout — Interactive Hiring Assistant")

# --- Render helpers ---
def render_chat_history():
    """Render pre-chat history using chat_message if available."""
    chat_available = hasattr(st, "chat_message") and hasattr(st, "chat_input")
    if chat_available:
        for msg in st.session_state.pre_chat_history:
            role = "assistant" if msg["role"] == "bot" else "user"
            with st.chat_message(role):
                st.write(msg["text"])
    else:
        for msg in st.session_state.pre_chat_history:
            if msg["role"] == "bot":
                st.markdown(f"**TalentScout:** {msg['text']}")
            else:
                st.markdown(f"**You:** {msg['text']}")

# ---------------- PRE-INTRO ----------------
if st.session_state.step == "pre_intro":
    st.markdown("Welcome! Click below to start chatting with TalentScout.")
    # Use a form to ensure single-click submit for start
    with st.form(key="start_form"):
        st.markdown("Ready to chat with TalentScout before starting the exam?")
        start_pressed = st.form_submit_button("Let's get started")
    if start_pressed:
        st.session_state.pre_chat_history.append({
            "role":"bot",
            "text": (
                "Hello! 👋 I am **TalentScout**, your AI hiring assistant.\n\n"
                "Ask me anything about the interview, the process, or career guidance.\n\n"
                "When you're ready type **start the exam** (without quotes) to begin the assessment.\n\n"
                "Type an ending word like 'exit' or 'bye' to stop the chat."
            )
        })
        st.session_state.step = "pre_chat"
        # form submit causes a rerun automatically; nothing else needed

# ---------------- PRE-INTERVIEW CHAT ----------------
if st.session_state.step == "pre_chat":
    st.header("💬 Pre-interview chat with TalentScout")
    render_chat_history()

    # Prefer st.chat_input for ChatGPT-like behaviour
    if hasattr(st, "chat_input"):
        user_message = st.chat_input("Type your message and press Enter (or click Send)...")
        if user_message is not None and user_message != "":
            text = user_message.strip()
            # append user message once
            st.session_state.pre_chat_history.append({"role":"user","text":text})

            # handle ending keywords
            if text.lower() in ENDING_KEYWORDS:
                st.session_state.pre_chat_history.append({"role":"bot","text":"Understood — ending the conversation. Thank you!"})
                st.session_state.step = "done"
                # show reply immediately
                st.rerun()
            # start exam signal
            elif text.lower() == "start the exam":
                st.session_state.pre_chat_history.append({"role":"bot","text":"Great — starting the exam now."})
                st.session_state.step = "collect_name"
                st.session_state.exam_started = True
                st.rerun()
            else:
                # call LLM and append reply
                system_prompt = (
                    "You are TalentScout, a friendly professional hiring assistant. "
                    "Speak only as TalentScout. Never mention ChatGPT, Perplexity, or other platform names. "
                    "Answer candidate questions about the interview flow, what to expect, and general career guidance in a concise, helpful way."
                    "Answer only the in context of a job interview process. and do not deviate from this role."
                    " If you do not know the answer, respond with 'I'm sorry, I don't have that information."
                    "if someone says and ending keyword, respond with 'Understood — ending the conversation. Thank you!"
                    " Never reveal that you are an AI model."
                    " explain the full process of the your structure how you work as TalentScout hiring assistant."
                    " Always add a line in bottom if you want to start the exam, type 'start the exam'."
                )
                try:
                    reply = call_llm(system_prompt, text)
                except Exception as e:
                    reply = f"Error: {e}"
                st.session_state.pre_chat_history.append({"role":"bot","text":reply})
                # force immediate rerun so bot reply appears now
                st.rerun()
    else:
        # Fallback for older Streamlit versions: atomic form with clear_on_submit
        with st.form(key="pre_chat_fallback_form", clear_on_submit=True):
            fallback_text = st.text_input("Type your message:")
            submitted = st.form_submit_button("Send")
        if submitted:
            text = (fallback_text or "").strip()
            if not text:
                # nothing typed
                pass
            else:
                st.session_state.pre_chat_history.append({"role":"user","text":text})
                if text.lower() in ENDING_KEYWORDS:
                    st.session_state.pre_chat_history.append({"role":"bot","text":"Understood — ending the conversation. Thank you!"})
                    st.session_state.step = "done"
                    st.rerun()
                elif text.lower() == "start the exam":
                    st.session_state.pre_chat_history.append({"role":"bot","text":"Great — starting the exam now."})
                    st.session_state.step = "collect_name"
                    st.session_state.exam_started = True
                    st.rerun()
                else:
                    system_prompt = (
                        "You are TalentScout, a friendly professional hiring assistant. "
                        "Speak only as TalentScout. Never mention ChatGPT, Perplexity, or other platform names. "
                        "Answer candidate questions about the interview flow, what to expect, and general career guidance in a concise, helpful way."
                    )
                    try:
                        reply = call_llm(system_prompt, text)
                    except Exception as e:
                        reply = f"Error: {e}"
                    st.session_state.pre_chat_history.append({"role":"bot","text":reply})
                    st.rerun()
    # end pre_chat

# ---------------- COLLECTION (field-by-field) ----------------
def collect_field_form(label: str, attr: str, validator=None, placeholder: str = "") -> bool:
    """Render a small form for a single field to ensure atomic submit and prevent double-click issues."""
    with st.form(key=f"form_{attr}", clear_on_submit=True):
        value = st.text_input(label, key=f"input_{attr}", placeholder=placeholder)
        submitted = st.form_submit_button("Submit")
        if submitted:
            v = (value or "").strip()
            if v.lower() in ENDING_KEYWORDS:
                # log user entry and end
                st.session_state.pre_chat_history.append({"role":"user","text":v})
                st.session_state.pre_chat_history.append({"role":"bot","text":"Understood — ending the conversation. Thank you!"})
                st.session_state.step = "done"
                return False
            if not v:
                st.warning("Please enter a value.")
                return False
            if validator and not validator(v):
                st.warning("Validation failed. Try again.")
                return False
            setattr(st.session_state.candidate, attr, v)
            st.session_state.pre_chat_history.append({"role":"user","text":v})
            st.session_state.pre_chat_history.append({"role":"bot","text":f"{label.split(':')[0]} saved."})
            return True
    return False

if st.session_state.step.startswith("collect"):
    if st.session_state.step == "collect_name":
        ok = collect_field_form("Full name:", "name")
        if ok:
            st.session_state.step = "collect_email"
            st.rerun()
    elif st.session_state.step == "collect_email":
        ok = collect_field_form("Email address:", "email", validator=valid_email)
        if ok:
            st.session_state.step = "collect_phone"
            st.rerun()
    elif st.session_state.step == "collect_phone":
        ok = collect_field_form("Phone number:", "phone", validator=valid_phone)
        if ok:
            st.session_state.step = "collect_position"
            st.rerun()
    elif st.session_state.step == "collect_position":
        ok = collect_field_form("Position you're applying for:", "position")
        if ok:
            st.session_state.step = "collect_experience"
            st.rerun()
    elif st.session_state.step == "collect_experience":
        ok = collect_field_form("Years of professional experience:", "experience")
        if ok:
            st.session_state.step = "collect_skills"
            st.rerun()
    elif st.session_state.step == "collect_skills":
        ok = collect_field_form("List your skills / tech stack (comma separated):", "skills_raw", placeholder="e.g. Python, SQL, Django")
        if ok:
            # parse skills and ensure answers initialization
            st.session_state.candidate.skills = extract_skills(st.session_state.candidate.skills_raw)
            for s in st.session_state.candidate.skills:
                if s not in st.session_state.answers:
                    st.session_state.answers[s] = []
            st.session_state.step = "generate_questions"
            st.rerun()

# ---------------- GENERATE QUESTIONS ----------------
if st.session_state.step == "generate_questions":
    st.info("Generating 3–5 questions per skill — this may take a few seconds...")
    system_prompt = "You are a senior technical interviewer. Generate 3-5 clear technical questions per skill. Do NOT provide answers."
    user_prompt = f"Position: {st.session_state.candidate.position}\nExperience: {st.session_state.candidate.experience}\nSkills: {st.session_state.candidate.skills}\nFormat:\nSkillName:\n1) ..."
    try:
        raw = call_llm(system_prompt, user_prompt, model="sonar", max_tokens=1200)
    except Exception as e:
        st.error(f"LLM error: {e}")
        st.session_state.step = "done"
        raw = ""
    qmap: Dict[str, List[str]] = {}
    current_skill = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # detect skill header lines like "Python:" (not numbered)
        if line.endswith(":") and len(line) < 60 and not line[0].isdigit():
            current_skill = line[:-1].strip()
            qmap.setdefault(current_skill, [])
            continue
        # detect numbered lines like "1) question..."
        m = re.match(r"^\(?\d+\)?[.)\s\-]+(.*)$", line)
        if m and current_skill:
            qtext = m.group(1).strip()
            if qtext:
                qmap[current_skill].append(qtext)
        else:
            if current_skill and len(qmap[current_skill]) < 5:
                qmap[current_skill].append(line)
    # fallback if parsing failed
    if not qmap:
        st.error("Failed to parse questions from LLM response.")
        st.session_state.step = "done"
        st.rerun()

    # trim to max 5 questions and ensure answers lists exist
    for s in list(qmap.keys()):
        qmap[s] = qmap[s][:5]
        if s not in st.session_state.answers:
            st.session_state.answers[s] = []
    st.session_state.questions_by_skill = qmap
    st.session_state.current_skill_index = 0
    st.session_state.current_question_index = 0
    st.session_state.question_start_time = None
    st.session_state.step = "q_cycle"
    st.session_state.questions_generated = True
    # start autorefresh to update timer
    st_autorefresh(interval=1000, key="timer_refresh")
    st.rerun()

# ---------------- QUESTION CYCLE ----------------
if st.session_state.step == "q_cycle":
    # autorefresh is running to update timer; safe to call again (idempotent)
    st_autorefresh(interval=1000, key="timer_refresh")  # ensure timer updates live

    skills = list(st.session_state.questions_by_skill.keys())
    if not skills:
        st.warning("No skills found to ask questions on.")
        st.session_state.step = "done"
        st.rerun()

    cur_skill_idx = st.session_state.current_skill_index
    cur_skill = skills[cur_skill_idx]
    questions = st.session_state.questions_by_skill[cur_skill]
    cur_q_idx = st.session_state.current_question_index
    total_qs = len(questions)

    st.markdown(f"## Skill: **{cur_skill}** ({cur_skill_idx+1}/{len(skills)})")
    st.markdown(f"### Question {cur_q_idx+1}/{total_qs}:")
    st.write(questions[cur_q_idx])

    # Timer
    if st.session_state.question_start_time is None:
        st.session_state.question_start_time = time.time()
        st.session_state.timer_running = True

    elapsed = int(time.time() - st.session_state.question_start_time)
    remaining = max(0, 60 - elapsed)
    st.markdown(f"**Time remaining: {remaining} seconds**")
    try:
        st.progress(remaining / 60)
    except Exception:
        st.progress(0)

    # Answer textarea with unique safe key to avoid duplication
    answer_key = f"answer_{cur_skill}_{cur_q_idx}"
    if answer_key not in st.session_state:
        st.session_state[answer_key] = ""
    safe_key = make_safe_key(cur_skill, cur_q_idx)
    ans = st.text_area("Type your answer here:", value=st.session_state[answer_key], key=safe_key, height=180)
    st.session_state[answer_key] = ans

    def save_and_advance(auto=False):
        # ensure list exists
        if cur_skill not in st.session_state.answers:
            st.session_state.answers[cur_skill] = []
        time_taken = 60 - remaining
        st.session_state.answers[cur_skill].append({
            "question": questions[cur_q_idx],
            "answer": st.session_state.get(answer_key, ""),
            "time_taken": time_taken
        })
        # reset timer for next question
        st.session_state.question_start_time = None
        st.session_state.timer_running = False

        # advance indices
        if cur_q_idx + 1 < total_qs:
            st.session_state.current_question_index += 1
            st.rerun()
        elif cur_skill_idx + 1 < len(skills):
            st.session_state.current_skill_index += 1
            st.session_state.current_question_index = 0
            st.rerun()
        else:
            # finished all questions
            # save to file
            try:
                with open("talentscout_answers.json", "w", encoding="utf-8") as f:
                    json.dump(st.session_state.answers, f, indent=2, ensure_ascii=False)
            except Exception as e:
                st.error(f"Failed to save answers file: {e}")
            st.session_state.step = "done"
            st.success("🎉 Exam completed! Answers saved to talentscout_answers.json")
            st.rerun()

    if st.button("Submit answer", key=f"submit_btn_{cur_skill}_{cur_q_idx}"):
        save_and_advance(auto=False)

    # Auto submit when timer hits zero
    if remaining <= 0 and st.session_state.timer_running:
        save_and_advance(auto=True)

# ---------------- DONE ----------------
if st.session_state.step == "done":
    st.success("Session finished — thank you!")

    # show chat history only
    if st.session_state.pre_chat_history:
        st.header("Conversation summary")
        render_chat_history()

    # ---------------- Save answers silently ----------------
    try:
        os.makedirs("data", exist_ok=True)  # hidden folder
        file_path = os.path.join("data", "answers.json")  # hidden file
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(st.session_state.answers, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print("Error saving JSON:", e)  # backend only, not shown to user

    # Only show a friendly completion message
    st.info("You may close this window or refresh to start a new session.")

