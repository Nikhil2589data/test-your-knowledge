# app.py - Clean Streamlit AI Quiz (Groq backend)
import streamlit as st
import os
import json
import re
import time
import requests
from typing import List, Dict, Any, Tuple, Optional

st.set_page_config(page_title="AI Knowledge Quiz (Groq)", page_icon=":brain:", layout="centered")

# === Configure GROQ API key ===
if "GROQ_API_KEY" in st.secrets:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
else:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", None)

# === Groq base URL (OpenAI-compatible) ===
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# === Fetch available models ===
def get_available_models(api_key: Optional[str]) -> List[str]:
    if not api_key:
        return []
    try:
        resp = requests.get(f"{GROQ_BASE_URL}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
        if resp.status_code == 200:
            return [m.get("id") for m in resp.json().get("data", []) if "id" in m]
        else:
            return []
    except Exception:
        return []

AVAILABLE_MODELS = get_available_models(GROQ_API_KEY)
DEFAULT_MODEL = AVAILABLE_MODELS[0] if AVAILABLE_MODELS else os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_MODEL)

# === Helpers ===
def _mask_key(k: Optional[str]) -> str:
    if not k:
        return "(not set)"
    return (k[:8] + "..." + k[-4:]) if len(k) > 12 else k

def _clean_model_json(text: str) -> str:
    cleaned = re.sub(r'```(?:json)?', '', text)
    return cleaned.strip('`\n ')

# === HTTP call wrapper ===
def call_groq_chat(messages: List[Dict[str, str]], model: str = GROQ_MODEL, temperature: float = 0.3, max_tokens: int = 800, retries: int = 2) -> Dict[str, Any]:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not configured")
    url = f"{GROQ_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            last_err = e
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed to call Groq after {retries+1} attempts: {last_err}")

# === Fallback sample quiz ===
def fallback_generate_quiz(topic: str, n: int = 5) -> List[Dict[str, Any]]:
    return [{
        "question": f"Sample Q{i+1} about {topic}: which is correct?",
        "options": [f"A{i+1}", f"B{i+1}", f"C{i+1}", f"D{i+1}"],
        "answer_index": i % 4,
        "explanation": f"Explanation for sample question {i+1}."
    } for i in range(n)]

# === Quiz generation ===
def generate_quiz(topic: str, num_questions: int = 5) -> List[Dict[str, Any]]:
    if not GROQ_API_KEY:
        return fallback_generate_quiz(topic, num_questions)
    messages = [
        {"role": "system", "content": "You are a JSON quiz generator. Output only valid JSON."},
        {"role": "user", "content": f"Generate exactly {num_questions} MCQs on '{topic}'. Each question must have keys: question, options(4), answer_index(0-3), explanation."}
    ]
    try:
        resp = call_groq_chat(messages=messages, model=GROQ_MODEL, temperature=0.25, max_tokens=800)
    except Exception:
        return fallback_generate_quiz(topic, num_questions)

    try:
        content = resp.get("choices", [])[0].get("message", {}).get("content", "")
        data = json.loads(content) if content else []
    except Exception:
        try:
            data = json.loads(_clean_model_json(content))
        except Exception:
            return fallback_generate_quiz(topic, num_questions)

    validated = []
    for item in data if isinstance(data, list) else []:
        if all(k in item for k in ("question", "options", "answer_index", "explanation")):
            if isinstance(item["options"], list) and len(item["options"]) == 4:
                validated.append(item)
    return validated if validated else fallback_generate_quiz(topic, num_questions)

# === Feedback generation ===
def generate_feedback(topic: str, score: int, total: int, results: List[Tuple[Dict[str, Any], Optional[int], bool]]) -> str:
    if not GROQ_API_KEY:
        return "Great job! Keep practicing."
    prompt = f"Topic: {topic}\nScore: {score}/{total}\n"
    for q, uidx, ok in results:
        if not ok:
            prompt += f"- {q['question']} | Correct: {q['options'][q['answer_index']]}\n"
    prompt += "Provide short encouraging feedback and one tip to improve."
    messages = [
        {"role": "system", "content": "You are a supportive tutor."},
        {"role": "user", "content": prompt}
    ]
    try:
        resp = call_groq_chat(messages=messages, model=GROQ_MODEL, temperature=0.7, max_tokens=200)
        return resp.get("choices", [])[0].get("message", {}).get("content", "").strip()
    except Exception:
        return "Good effort! Review the explanations and try again."

# === Session state init ===
if "current_q" not in st.session_state:
    st.session_state.current_q = 0
if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False
if "questions" not in st.session_state:
    st.session_state.questions = []
if "answers" not in st.session_state:
    st.session_state.answers = {}
if "topic" not in st.session_state:
    st.session_state.topic = ""

# === UI ===
st.title("🤖 AI-Assisted Knowledge Quiz (Groq)")
st.caption(f"GROQ key: {_mask_key(GROQ_API_KEY)} • model: {GROQ_MODEL}")

if not st.session_state.questions:
    topic_input = st.text_input("Quiz topic", value="")
    if st.button("Generate Quiz") and topic_input.strip():
        st.session_state.topic = topic_input.strip()
        st.session_state.questions = generate_quiz(st.session_state.topic, num_questions=5)
        st.session_state.current_q = 0
        st.session_state.quiz_finished = False
        st.session_state.answers = {i: None for i in range(len(st.session_state.questions))}
    if st.session_state.questions == [] and st.session_state.topic:
        st.info("No valid questions were generated. Try again.")

if st.session_state.questions and not st.session_state.quiz_finished:
    q_idx = st.session_state.current_q
    q_data = st.session_state.questions[q_idx]
    st.subheader(f"Question {q_idx + 1} of {len(st.session_state.questions)}")
    st.write(q_data["question"])
    options = q_data["options"]
    default_idx = st.session_state.answers.get(q_idx) or 0
    choice = st.radio("Select one:", options, index=default_idx, key=f"ui_q{q_idx}")
    st.session_state.answers[q_idx] = options.index(choice) if choice in options else None

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Previous") and q_idx > 0:
            st.session_state.current_q -= 1
    with col2:
        if st.button("Next") and q_idx < len(st.session_state.questions) - 1:
            st.session_state.current_q += 1
    with col3:
        if st.button("Submit Quiz") and q_idx == len(st.session_state.questions) - 1:
            st.session_state.quiz_finished = True

if st.session_state.quiz_finished and st.session_state.questions:
    questions = st.session_state.questions
    total = len(questions)
    score = 0
    results = []
    for i, q in enumerate(questions):
        correct_idx = q["answer_index"]
        user_idx = st.session_state.answers.get(i)
        is_corr = (isinstance(user_idx, int) and user_idx == correct_idx)
        if is_corr:
            score += 1
        results.append((q, user_idx, is_corr))

    st.markdown("### Results")
    st.write(f"Score: {score}/{total}")

    for i, (q, user_idx, is_corr) in enumerate(results, start=1):
        st.write(f"**Q{i}:** {q['question']} ({'✔️' if is_corr else '❌'})")
        if isinstance(user_idx, int):
            st.write(f"- Your answer: {q['options'][user_idx]}")
        else:
            st.write("- Your answer: None")
        st.write(f"- Correct: {q['options'][q['answer_index']]}")
        st.write(f"- Explanation: {q['explanation']}")

    st.markdown("### Personalized Feedback")
    st.write(generate_feedback(st.session_state.topic, score, total, results))

    if st.button("Restart Quiz"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

