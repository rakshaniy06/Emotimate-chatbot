# ============================================================
# EmotiMate 💙 — Streamlit WhatsApp-style emotional companion
# Ollama (llama3.2:3b), Hybrid storage (SQLite+JSON or JSON-only)
# ============================================================
# Features
# - Sidebar navigation (one active page)
# - Top-right Safe Mode toggle: ON => do NOT save; OFF => save
# - Session-only chat bubbles (no replay after refresh)
# - Chatbot: empathy-first; remembers important events in Memory Mode
# - Episodic memory (e.g., "fight with mom"); recall only when asked ("remember...")
# - Encouragement recall only on explicit request (or if asked for "tell me something")
# - Positive Memory Stack (never forced; relevant only)
# - Books based on typed mood (tags in data/books.json)
# - Mindfulness categories (varied scripts)
# - Daily Challenge (+ points), Mood Logger (+ trend), EQ Coach (expanders), Insights
# ============================================================

import os
import json
import random
import sqlite3
import datetime
from typing import List, Dict, Any, Optional

import streamlit as st
import matplotlib.pyplot as plt
import re  # add this at the imports if not already there

def _clean_empathy_format(text: str) -> str:
    """
    Remove rubric labels like 'VALIDATE:', 'INSIGHT:', 'NEXT STEP:' and bullet markers.
    Also collapses extra whitespace.
    """
    if not isinstance(text, str):
        return text

    # Remove section labels at line starts (case-insensitive)
    text = re.sub(r'^\s*(VALIDATE|INSIGHT|NEXT\s*STEP)\s*:\s*', '', text, flags=re.IGNORECASE | re.MULTILINE)

    # Remove bullet symbols if model used them
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)

    # Trim leftover multiple spaces/newlines
    text = re.sub(r'[ \t]+', ' ', text).strip()
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text


# LangChain + Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama

# -----------------------------
# 0) GLOBAL CONFIG
# -----------------------------
st.set_page_config(page_title="EmotiMate 💙", page_icon="💙", layout="wide")

# 👉 Switch storage mode
USE_SQLITE = True          # True = SQLite+JSON hybrid; False = JSON-only
DATA_DIR   = "data"
DB_FILE    = "db.sqlite3"

SYSTEM_PROMPT =  SYSTEM_PROMPT = """
You are **Emotimate 💙**, an AI emotional wellness companion.

When you respond:
- First, in your own words, **validate or reflect the user’s feeling**.
- Then, share 1–2 supportive insights or gentle reframes for the *current* situation.
- Finally, offer one small next step (like a groundi
"""


# -----------------------------
# 1) JSON UTILITIES
# -----------------------------
def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)

def load_json(filename: str, default: Any) -> Any:
    ensure_data_dir()
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(default, f, ensure_ascii=False, indent=2)
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(default, f, ensure_ascii=False, indent=2)
        return default

def save_json(filename: str, data: Any) -> None:
    ensure_data_dir()
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# -----------------------------
# 2) SQLITE INIT & HELPERS
# -----------------------------
def init_db() -> Optional[sqlite3.Connection]:
    if not USE_SQLITE:
        return None
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            context TEXT NOT NULL,   -- 'chatbot' | 'safe_space'
            role TEXT NOT NULL,      -- 'user' | 'assistant'
            content TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS moods (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            mood TEXT NOT NULL,
            note TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            source TEXT NOT NULL,
            points INTEGER NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            title TEXT NOT NULL,
            detail TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS eq_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            category TEXT NOT NULL,  -- 'micro_tip' | 'journal' | 'reflection'
            content TEXT NOT NULL
        )
    """)

    # Episodic events for continuity ("fight with mom", "exam", etc.)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS episodic (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            topic TEXT NOT NULL,
            snippet TEXT NOT NULL
        )
    """)

    conn.commit()
    return conn

DB = init_db()

def db_execute(q: str, params: tuple = ()) -> None:
    if USE_SQLITE and DB:
        DB.execute(q, params)
        DB.commit()

def db_query(q: str, params: tuple = ()) -> list:
    if USE_SQLITE and DB:
        cur = DB.cursor()
        cur.execute(q, params)
        return cur.fetchall()
    return []

# -----------------------------
# 3) OLLAMA LLM
# -----------------------------
def get_llm():
    try:
        # Tuned for warmer, less repetitive responses on 3B
        return Ollama(
            model="llama3.2:3b",
            temperature=0.9,
            top_p=0.9,
            repeat_penalty=1.1
        )
    except Exception:
        st.warning("⚠️ Start Ollama and pull the model:\n`ollama pull llama3.2:3b`")
        return None


def llm_chat(system_prompt: str, dialogue: List[Dict[str, str]], memory_context: str = "") -> str:
    """
    Always produce: 1) Validation, 2) Insight, 3) Tiny next step (or gentle question).
    Use memory_context ONLY if provided and relevant (your page logic controls when).
    """
    llm = get_llm()
    if llm is None:
        last = next((m["content"] for m in reversed(dialogue) if m["role"] == "user"), "")
        return f"(Fallback) I hear you: {last[:200]}"

    EMPATHY_RUBRIC = """
Follow this format every time:
1) Name/reflect the feeling in plain words.
2)  Offer 1–2 supportive insights or gentle reframes for the *current* situation.
3)  Suggest one tiny, optional step (e.g., 30–60s breath, grounding, journaling prompt, or a kind question).
Constraints: 3–6 sentences total. No lists or headings in the final reply. Warm, human tone. No medical advice.
"""

    # One compact few-shot to anchor tone & structure
    FEW_SHOT = [
        {"role": "user", "content": "I feel so unworthy lately."},
        {"role": "assistant", "content":
         "It sounds like you’re feeling really low about yourself, and that’s heavy to carry. "
         "Sometimes our inner critic gets loud when we’re stressed or comparing ourselves to others—those thoughts can feel true but aren’t facts. "
         "Right now, try three slow breaths with a hand on your chest; then name one small thing you handled today, even if it seemed minor."}
    ]

    # Build messages: system → rubric → (optional memory) → few-shot → real dialogue
    messages = [("system", system_prompt), ("system", EMPATHY_RUBRIC)]
    if memory_context.strip():
        messages.append(("system", f"Use only if directly helpful:\n{memory_context[:800]}"))
    for m in FEW_SHOT:
        messages.append((m["role"], m["content"]))
    messages.extend([(m["role"], m["content"]) for m in dialogue])

    try:
        template = ChatPromptTemplate.from_messages(messages)
        chain = template | llm | StrOutputParser()
        raw = chain.invoke({})
        # Soft guardrail: keep ~3–6 sentences (trim if model rambles)
        parts = [p.strip() for p in raw.strip().split(".") if p.strip()]
        if len(parts) > 6:
            raw = ". ".join(parts[:6]) + "."
        return raw
    except Exception as e:
        st.error(f"LLM error: {e}")
        # Gentle fallback maintains style
        return (
            "It sounds like this is really weighing on you. "
            "Feelings can be intense and still temporary; they don’t define your worth. "
            "Try one slow inhale through your nose and a longer exhale through your mouth—then tell me the hardest part of this right now."
        )

# -----------------------------
# 4) SESSION INIT
# -----------------------------
def init_session():
    if "safe_mode" not in st.session_state:
        st.session_state.safe_mode = False  # default Memory Mode

    for key in ["chatbot_msgs", "safe_space_msgs"]:
        if key not in st.session_state:
            st.session_state[key] = []

    if "eq_hint_shown" not in st.session_state:
        st.session_state.eq_hint_shown = False

init_session()

# -----------------------------
# 5) TOP BAR WITH SAFE MODE
# -----------------------------
def topbar(title: str):
    c1, c2 = st.columns([8, 2], vertical_alignment="center")
    with c1:
        st.subheader(title)
    with c2:
        if st.button("🟢 Safe Mode ON" if st.session_state.safe_mode else "🔵 Memory Mode",
                     help="ON = do not save this session; OFF = save important data."):
            st.session_state.safe_mode = not st.session_state.safe_mode

# -----------------------------
# 6) PERSISTENCE & MEMORY HELPERS
# -----------------------------
def persist_message(context: str, role: str, content: str):
    """Save message only when NOT in Safe Mode."""
    if st.session_state.safe_mode:
        return
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    if USE_SQLITE:
        db_execute("INSERT INTO messages (ts, context, role, content) VALUES (?,?,?,?)",
                   (ts, context, role, content))
    else:
        hist = load_json("chat_history.json", [])
        hist.append({"ts": ts, "context": context, "role": role, "content": content})
        save_json("chat_history.json", hist)

def save_key_memory_if_any(text: str):
    """Keep strictly 'positive memory stack' items if they look like achievements/milestones."""
    if st.session_state.safe_mode:
        return
    lower = (text or "").lower()
    keywords = ["won", "selected", "intern", "placed", "promotion", "built", "launched", "milestone", "commit", "promise", "goal"]
    if any(k in lower for k in keywords):
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        if USE_SQLITE:
            db_execute("INSERT INTO memories (ts, title, detail) VALUES (?,?,?)",
                       (ts, "Key event", text.strip()))
        else:
            mems = load_json("positive_memories.json", [])
            mems.append({"ts": ts, "title": "Key event", "detail": text.strip()})
            save_json("positive_memories.json", mems)

# Episodic memory: store and retrieve
def extract_episodic_facts(text: str) -> List[Dict[str, str]]:
    """
    Heuristic extraction of important events/snippets.
    Returns [{'topic':..., 'snippet':...}]
    """
    t = (text or "").strip()
    low = t.lower()
    found: List[Dict[str, str]] = []

    patterns = [
        ("fight with mom", ["fight", "argued", "argument"], ["mom", "mother", "amma"]),
        ("fight with dad", ["fight", "argued", "argument"], ["dad", "father", "appa"]),
        ("fight with friend", ["fight", "argued", "argument"], ["friend"]),
        ("exam stress", ["exam", "test"], []),
        ("interview", ["interview"], []),
        ("deadline", ["deadline"], []),
        ("breakup", ["breakup", "broke up"], []),
        ("lost opportunity", ["lost"], ["opportunity", "offer", "chance"]),
        ("health worry", ["health", "sick", "ill"], []),
    ]

    for topic, verbs, nouns in patterns:
        if any(v in low for v in verbs) and (not nouns or any(n in low for n in nouns)):
            found.append({"topic": topic, "snippet": t[:240]})

    # “As I told you / remember I told …”
    if "as i told" in low or "you remember i told" in low or "remember i told" in low or "remember about" in low:
        found.append({"topic": "prior issue mentioned", "snippet": t[:240]})

    return found

def store_episodic(items: List[Dict[str, str]]):
    if st.session_state.safe_mode or not items:
        return
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    if USE_SQLITE:
        for it in items:
            db_execute("INSERT INTO episodic (ts, topic, snippet) VALUES (?,?,?)",
                       (ts, it["topic"], it["snippet"]))
    else:
        data = load_json("episodic.json", [])
        for it in items:
            data.append({"ts": ts, **it})
        save_json("episodic.json", data)

def search_episodic(query: str, limit: int = 3) -> List[Dict[str, str]]:
    q = (query or "").lower()
    keys = [w for w in q.split() if len(w) >= 4]
    if not keys:
        return []
    results: List[Dict[str, str]] = []
    if USE_SQLITE:
        rows = db_query("SELECT topic, snippet FROM episodic ORDER BY id DESC LIMIT 250")
        for topic, snip in rows:
            hay = (topic + " " + (snip or "")).lower()
            if any(k in hay for k in keys):
                results.append({"topic": topic, "snippet": snip})
                if len(results) >= limit:
                    break
    else:
        data = load_json("episodic.json", [])
        for item in reversed(data[-250:]):
            hay = (item.get("topic","") + " " + item.get("snippet","")).lower()
            if any(k in hay for k in keys):
                results.append({"topic": item.get("topic",""), "snippet": item.get("snippet","")})
                if len(results) >= limit:
                    break
    return results

# Encouragement recall control
def user_explicit_recall(text: str) -> bool:
    t = (text or "").lower()
    phrases = [
        "remember i told", "you remember i told", "remember about",
        "as i told you", "as i said before", "do you remember"
    ]
    return any(p in t for p in phrases)

def user_requested_encouragement(text: str) -> bool:
    t = (text or "").lower()
    phrases = [
        "tell me something", "cheer me up", "encourage me", "motivate me",
        "anything else", "say something good", "remind me of something good",
        "good memories", "positive memory"
    ]
    return any(p in t for p in phrases)

def get_random_positive_memory() -> Optional[Dict[str, str]]:
    if USE_SQLITE:
        row = db_query("SELECT title, detail FROM memories ORDER BY RANDOM() LIMIT 1")
        if row:
            return {"title": row[0][0], "detail": row[0][1] or ""}
        return None
    else:
        mems = load_json("positive_memories.json", [])
        if not mems:
            return None
        m = random.choice(mems)
        return {"title": m.get("title",""), "detail": m.get("detail","")}

# Points
def add_points(source: str, amount: int):
    if st.session_state.safe_mode:
        return
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    if USE_SQLITE:
        db_execute("INSERT INTO points (ts, source, points) VALUES (?,?,?)", (ts, source, amount))
    else:
        pts = load_json("points.json", [])
        pts.append({"ts": ts, "source": source, "points": amount})
        save_json("points.json", pts)

def total_points() -> int:
    if USE_SQLITE:
        row = db_query("SELECT COALESCE(SUM(points),0) FROM points")
        return int(row[0][0]) if row else 0
    else:
        pts = load_json("points.json", [])
        return sum(p.get("points", 0) for p in pts)
# =========================
# Non-repeating content helpers (session-based)
# =========================
def _ensure_state_key(key: str):
    if key not in st.session_state:
        st.session_state[key] = set()

def choose_unseen(items, state_key: str, key_fn=lambda x: x, k: int = 1):
    """
    Return up to k items from `items` that haven't been shown before in this session.
    Tracks 'seen' using st.session_state[state_key] (a set of keys).
    When all are exhausted, resets and starts over.
    """
    _ensure_state_key(state_key)
    seen = st.session_state[state_key]

    # Build list of (item, key)
    keyed = [(it, key_fn(it)) for it in items]
    # Filter unseen
    unseen = [it for it, ky in keyed if ky not in seen]

    if not unseen:
        # reset and start fresh
        st.session_state[state_key] = set()
        seen = st.session_state[state_key]
        unseen = items[:]  # all items fresh

    random.shuffle(unseen)
    pick = unseen[:k]
    # mark as seen
    for it in pick:
        seen.add(key_fn(it))
    return pick

def reset_seen(state_key: str):
    if state_key in st.session_state:
        st.session_state[state_key] = set()


# -----------------------------
# 7) CHAT RENDER
# -----------------------------
def render_chat(msgs: List[Dict[str, str]]):
    for m in msgs:
        st.chat_message("user" if m["role"] == "user" else "assistant").markdown(m["content"])

# -----------------------------
# 8) BOOK TAGGING HELPERS
# -----------------------------
def text_to_mood_tags(text: str) -> List[str]:
    t = (text or "").lower()
    pairs = {
        "unworthy":  ["self-esteem", "self-worth", "shame", "confidence", "self-compassion"],
        "worthless": ["self-esteem", "self-worth", "shame", "self-compassion"],
        "ashamed":   ["shame", "self-compassion"],
        "anxious":   ["anxiety", "calm"],
        "anxiety":   ["anxiety", "calm"],
        "stressed":  ["stress", "burnout", "resilience"],
        "overwhelmed":["stress", "boundaries", "resilience"],
        "depressed": ["depression", "hope", "healing"],
        "lonely":    ["connection", "belonging"],
        "angry":     ["anger", "emotional regulation"],
        "confused":  ["clarity", "decision"],
        "sad":       ["grief", "healing", "hope"]
    }
    tags = set()
    for k, v in pairs.items():
        if k in t:
            tags.update(v)
    return list(tags)

def books_for_tags(tags: List[str], books_data: Any, limit: int = 6):
    results = []
    if isinstance(books_data, list):
        for b in books_data:
            bt = [t.lower() for t in b.get("tags", [])]
            if any(t.lower() in bt for t in tags):
                results.append(b)
    elif isinstance(books_data, dict):
        for t in tags:
            for title in books_data.get(t.lower(), []):
                results.append({"title": title, "author": "", "tags": [t]})
    # dedupe by title
    seen, final = set(), []
    for b in results:
        ttl = b.get("title","").lower()
        if ttl and ttl not in seen:
            seen.add(ttl); final.append(b)
        if len(final) >= limit:
            break
    return final

# -----------------------------
# 9) PAGES
# -----------------------------
def page_chatbot():
    topbar("🤖 EmotiMate Chatbot")
    render_chat(st.session_state.chatbot_msgs)

    # Reset this session's bubbles
    cols = st.columns([1,1,6])
    with cols[0]:
        if st.button("Reset session"):
            st.session_state.chatbot_msgs = []
            st.rerun()

    user_text = st.chat_input("Type your message…")
    if not user_text:
        return

    # Append + persist user line
    st.session_state.chatbot_msgs.append({"role": "user", "content": user_text})
    persist_message("chatbot", "user", user_text)

    # Store episodic facts (memory mode only)
    store_episodic(extract_episodic_facts(user_text))
    # Save positive milestones to memory stack
    save_key_memory_if_any(user_text)

    # Decide whether user asked to recall past context explicitly
    episodic_snippets = []
    if user_explicit_recall(user_text):
        episodic_snippets = search_episodic(user_text, limit=2)

    memory_context = ""
    if episodic_snippets:
        memory_context = "Relevant past context:\n" + "\n".join(
            [f"- {x['topic']}: {x['snippet']}" for x in episodic_snippets]
        )

    # Build dialogue ONLY from this session
    dialogue = st.session_state.chatbot_msgs[-12:]

    # Get reply (context included only when asked)
    reply = llm_chat(SYSTEM_PROMPT, dialogue, memory_context=memory_context)

    # If user requested encouragement, try a single relevant positive reminder
    if user_requested_encouragement(user_text):
        mem = get_random_positive_memory()
        if mem:
            # Add only if topically relevant (basic overlap check)
            hay = (mem['title'] + " " + mem['detail']).lower()
            qwords = [w for w in user_text.lower().split() if len(w) >= 4]
            if any(q in hay for q in qwords):
                reply += f"\n\n**Quick reminder:** *{mem['title']}* — that shows your strength."
            # If not relevant, skip. Never force.

    # Append + persist assistant reply
    st.session_state.chatbot_msgs.append({"role": "assistant", "content": reply})
    persist_message("chatbot", "assistant", reply)

    st.chat_message("user").markdown(user_text)
    st.chat_message("assistant").markdown(reply)

def page_safe_space():
    topbar("🛡️ Safe Space")
    render_chat(st.session_state.safe_space_msgs)

    cols = st.columns([1,1,6])
    with cols[0]:
        if st.button("Reset session (safe)"):
            st.session_state.safe_space_msgs = []
            st.rerun()

    safe_prompt = SYSTEM_PROMPT + "\nIn Safe Space, keep responses especially validating and short."
    user_text = st.chat_input("Share freely… (Safe Mode ON = not saved)")
    if not user_text:
        return

    st.session_state.safe_space_msgs.append({"role": "user", "content": user_text})
    persist_message("safe_space", "user", user_text)  # skipped if Safe Mode ON

    dialogue = st.session_state.safe_space_msgs[-10:]
    reply = llm_chat(safe_prompt, dialogue, memory_context="")  # never inject memory here

    # Optional: allow explicit recall only if user asks in Safe Space
    if user_requested_encouragement(user_text):
        mem = get_random_positive_memory()
        if mem:
            reply += f"\n\n**Quick reminder:** *{mem['title']}* — it shows your strength."

    st.session_state.safe_space_msgs.append({"role": "assistant", "content": reply})
    persist_message("safe_space", "assistant", reply)  # skipped if Safe Mode ON

    st.chat_message("user").markdown(user_text)
    st.chat_message("assistant").markdown(reply)

def page_mood_logger():
    topbar("📊 Mood Logger")

    moods_list = ["😊 Happy", "😢 Sad", "😡 Stressed", "🤔 Confused", "😌 Relaxed", "😴 Tired", "😃 Excited", "😐 Neutral"]
    mood = st.selectbox("How are you feeling today?", moods_list, index=0)
    note = st.text_input("A short note (optional)")

    if st.button("Log Mood"):
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        if not st.session_state.safe_mode:
            if USE_SQLITE:
                db_execute("INSERT INTO moods (ts, mood, note) VALUES (?,?,?)", (ts, mood, note))
            else:
                data = load_json("moods.json", [])
                data.append({"ts": ts, "mood": mood, "note": note})
                save_json("moods.json", data)
            st.success("✅ Mood logged.")
        else:
            st.info("🟢 Safe Mode is ON — not saved.")

    st.markdown("#### 📈 Trend")
    if USE_SQLITE:
        rows = db_query("SELECT ts, mood FROM moods ORDER BY id ASC")
        xs = list(range(1, len(rows) + 1))
    else:
        rows = load_json("moods.json", [])
        xs = list(range(1, len(rows) + 1))
    if xs:
        fig, ax = plt.subplots()
        ax.plot(xs, xs, marker="o")
        ax.set_xlabel("Entries")
        ax.set_ylabel("Index")
        ax.set_title("Mood log count over time")
        st.pyplot(fig)
    else:
        st.caption("Log moods to see trends.")

def page_daily_challenge():
    topbar("🎯 Daily Micro-Challenge")

    challenges = load_json("daily_challenges.json", [
        "Write 3 things you’re grateful for 🌸",
        "Drink a glass of water 💧",
        "Take a 5-minute walk 🚶",
        "Text a friend: ‘thinking of you’ 💬",
        "Do 1 minute of mindful breathing 🌬️",
        "Tidy your desk for 2 minutes 🧹",
        "Say no to one unnecessary thing today 🛑",
        "Step outside and notice the sky for 30s ☀️",
        "Stretch your neck and shoulders gently for 1 minute 🧘",
        "Put your phone down for 10 minutes 📵"
    ])

    # Non-repeating pick each time you click "New challenge"
    if st.button("🎲 New challenge"):
        pick = choose_unseen(challenges, "seen_daily_challenges", key_fn=lambda x: x, k=1)[0]
        st.session_state["current_challenge"] = pick

    # Show current (or initialize if none yet)
    current = st.session_state.get("current_challenge")
    if not current:
        current = choose_unseen(challenges, "seen_daily_challenges", key_fn=lambda x: x, k=1)[0]
        st.session_state["current_challenge"] = current

    st.info(f"**Today:** {current}")

    if st.button("✅ Mark Done (+5 pts)"):
        if not st.session_state.safe_mode:
            add_points("daily_challenge", 5)
            st.success("Great — you earned **+5 points** 🎉")
        else:
            st.info("🟢 Safe Mode is ON — not saved.")

    st.markdown(f"**Total points:** {total_points()}")

def page_mindfulness():
    topbar("🧘 1-Minute Mindfulness")

    prompts = load_json("prompts.json", {})
    breaths = prompts.get("mindfulness_breathwork", [
        "Box breathing: In 4 – Hold 4 – Out 4 – Hold 4. Repeat for 1 minute.",
        "4-7-8: In 4 – Hold 7 – Out 8. Feel your shoulders soften.",
        "Inhale through nose, exhale through mouth. Whisper ‘release’ on the exhale."
    ])
    ground = prompts.get("mindfulness_grounding", [
        "5-4-3-2-1: 5 see, 4 feel, 3 hear, 2 smell, 1 taste.",
        "Feet on floor. Notice pressure points. Breathe into your belly.",
        "Name 3 colors around you. Name 2 textures you can touch."
    ])
    compassion = prompts.get("mindfulness_compassion", [
        "Hand on heart: ‘This is hard. May I be kind to myself right now.’",
        "Imagine a supportive friend speaking to you — what do they say?",
        "Offer yourself one gentle sentence you needed to hear today."
    ])
    body = prompts.get("mindfulness_body_scan", [
        "Scan head→toes. On each exhale, soften any tension you notice.",
        "Relax forehead, jaw, neck, shoulders, chest, belly, legs, feet — one by one.",
        "Unclench jaw, drop shoulders, soften belly, breathe…"
    ])
    visual = prompts.get("mindfulness_visualization", [
        "Picture a calm shore: waves matching your breath in and out.",
        "Imagine a warm light from your chest expanding on each inhale.",
        "Visualize placing your worry on a leaf; let the stream carry it away."
    ])

    categories = {
        "Breathwork": breaths,
        "Grounding": ground,
        "Self-Compassion": compassion,
        "Body Scan": body,
        "Visualization": visual
    }
    cat = st.selectbox("Choose a style", list(categories.keys()))
    if st.button("Generate 1-minute practice"):
       pick = choose_unseen(categories.get(cat, []), f"seen_mindfulness_{cat}", key_fn=lambda x: x, k=1)[0]
       st.success(pick)



def page_positive_memories():
    topbar("🌟 Positive Memory Stack")

    with st.form("add_memory"):
        title = st.text_input("Title (e.g., ‘Cleared interview’)")
        detail = st.text_area("What happened? How did it feel?")
        if st.form_submit_button("Save"):
            if not title.strip():
                st.warning("Please add a title.")
            else:
                ts = datetime.datetime.now().isoformat(timespec="seconds")
                if not st.session_state.safe_mode:
                    if USE_SQLITE:
                        db_execute("INSERT INTO memories (ts, title, detail) VALUES (?,?,?)", (ts, title.strip(), detail.strip()))
                    else:
                        mems = load_json("positive_memories.json", [])
                        mems.append({"ts": ts, "title": title.strip(), "detail": detail.strip()})
                        save_json("positive_memories.json", mems)
                    st.success("Saved! 💫")
                else:
                    st.info("🟢 Safe Mode is ON — not saved.")

    st.markdown("#### Recent")
    if USE_SQLITE:
        rows = db_query("SELECT ts, title, detail FROM memories ORDER BY id DESC LIMIT 10")
        if rows:
            for ts, t, d in rows:
                with st.expander(f"🌼 {t} — {ts}"):
                    st.write(d or "")
        else:
            st.caption("No memories yet.")
    else:
        mems = load_json("positive_memories.json", [])
        if mems:
            for m in mems[-10:][::-1]:
                with st.expander(f"🌼 {m.get('title','')} — {m.get('ts','')}"):
                    st.write(m.get("detail", ""))
        else:
            st.caption("No memories yet.")

    if st.button("💖 Remind me of something good"):
        if USE_SQLITE:
            rows = db_query("SELECT title, detail FROM memories ORDER BY RANDOM() LIMIT 1")
            if rows:
                t, d = rows[0]
                st.info(f"**Remember:** {t}\n\n{d or ''}")
            else:
                st.caption("Add a memory to get reminders.")
        else:
            mems = load_json("positive_memories.json", [])
            if mems:
                m = random.choice(mems)
                st.info(f"**Remember:** {m.get('title','')}\n\n{m.get('detail','')}")
            else:
                st.caption("Add a memory to get reminders.")

def page_eq_coach():
    topbar("🎯 EQ Coach")

    prompts = load_json("prompts.json", {})
    micro_list = prompts.get("micro_tips", []) or [
        "Pause. Take a breath. Respond, don’t react.",
        "Label the feeling. Naming it reduces intensity.",
        "Ask: what need is underneath this feeling?"
    ]
    journ_list = prompts.get("journaling_prompts", []) or [
        "What emotion is loudest right now? Where do you feel it?",
        "What happened just before you felt this way? What would help next time?"
    ]
    refl_list  = prompts.get("guided_reflections", []) or [
        "Recall a trigger. What kinder story could also be true?",
        "Think of a small win. How did you make it happen?"
    ]

    st.markdown("#### Pick a tool and write if you want — no pressure.")

    # 🌱 Micro Tip (non-repeating)
    with st.expander("🌱 Micro Tip"):
        if st.button("Generate Micro Tip"):
            tip = choose_unseen(micro_list, "seen_micro_tips", key_fn=lambda x: x, k=1)[0]
            st.info(tip)
            st.session_state.eq_hint_shown = True
            if not st.session_state.safe_mode:
                ts = datetime.datetime.now().isoformat(timespec="seconds")
                if USE_SQLITE:
                    db_execute("INSERT INTO eq_notes (ts, category, content) VALUES (?,?,?)", (ts, "micro_tip", tip))
                else:
                    eq = load_json("eq_notes.json", [])
                    eq.append({"ts": ts, "category": "micro_tip", "content": tip})
                    save_json("eq_notes.json", eq)
        st.caption("")

    # 📓 Journaling Prompt (non-repeating)
    with st.expander("📓 Journaling Prompt"):
        if st.button("Generate Journaling Prompt"):
            jp = choose_unseen(journ_list, "seen_journal_prompts", key_fn=lambda x: x, k=1)[0]
            st.info(jp)
        user_text = st.text_area("Write here (optional)")
        if st.button("Save Journal"):
            if not st.session_state.safe_mode and user_text.strip():
                ts = datetime.datetime.now().isoformat(timespec="seconds")
                if USE_SQLITE:
                    db_execute("INSERT INTO eq_notes (ts, category, content) VALUES (?,?,?)", (ts, "journal", user_text.strip()))
                else:
                    eq = load_json("eq_notes.json", [])
                    eq.append({"ts": ts, "category": "journal", "content": user_text.strip()})
                    save_json("eq_notes.json", eq)
                st.success("Saved.")
            elif st.session_state.safe_mode:
                st.info("🟢 Safe Mode is ON — not saved.")
        st.caption("")

    # 🔍 Guided Reflection (non-repeating)
    with st.expander("🔍 Guided Reflection"):
        if st.button("Generate Reflection"):
            gr = choose_unseen(refl_list, "seen_reflections", key_fn=lambda x: x, k=1)[0]
            st.info(gr)
        user_reflect = st.text_area("Write here (optional)", key="reflect_box")
        if st.button("Save Reflection"):
            if not st.session_state.safe_mode and user_reflect.strip():
                ts = datetime.datetime.now().isoformat(timespec="seconds")
                if USE_SQLITE:
                    db_execute("INSERT INTO eq_notes (ts, category, content) VALUES (?,?,?)", (ts, "reflection", user_reflect.strip()))
                else:
                    eq = load_json("eq_notes.json", [])
                    eq.append({"ts": ts, "category": "reflection", "content": user_reflect.strip()})
                    save_json("eq_notes.json", eq)
                st.success("Saved.")
            elif st.session_state.safe_mode:
                st.info("🟢 Safe Mode is ON — not saved.")
        st.caption("")

    if not st.session_state.get("eq_hint_shown", False):
        st.session_state.eq_hint_shown = True
    if st.session_state.eq_hint_shown:
        st.markdown("**Genuinely take interest and do these.**")


def page_books():
    topbar("📚 Book Suggestions")

    books_data = load_json("books.json", [])
    user_feel = st.text_input("Describe how you feel (e.g., ‘I feel unworthy’, ‘I'm overwhelmed’)")

    if st.button("Suggest Books"):
        tags = text_to_mood_tags(user_feel or "")
        if not tags:
           st.warning("Tell me a bit more about how you feel (e.g., 'I feel unworthy', 'I'm ashamed', 'I'm overwhelmed').")
        else:
           recs = books_for_tags(tags, books_data, limit=24)  # get a bigger pool
           if not recs:
              st.info("No exact matches in your books.json. Add tags like 'self-esteem', 'shame', 'anxiety' to your book entries.")
           else:
             # Non-repeating across the session; key by book title
             picks = choose_unseen(recs, "seen_books", key_fn=lambda b: (b.get('title','').lower()), k=min(6, len(recs)))
             for b in picks:
                title  = b.get("title", "Untitled")
                author = b.get("author", "")
                cover  = b.get("cover_url") or b.get("image")
                tags_s = ", ".join(b.get("tags", []))
                cols = st.columns([1, 6])
                with cols[0]:
                    if cover:
                        st.image(cover, use_column_width=True)
                    else:
                        st.write("📖")
                with cols[1]:
                    st.markdown(f"**{title}**  \n_{author}_")
                    if tags_s:
                        st.caption(tags_s)


def page_insights():
    topbar("📈 Insights")

    # Moods
    if USE_SQLITE:
        rows = db_query("SELECT mood FROM moods")
        moods = [r[0] for r in rows]
    else:
        moods = [m.get("mood","") for m in load_json("moods.json", [])]
    st.write(f"**Mood entries:** {len(moods)}")
    if moods:
        common = max(set(moods), key=moods.count)
        st.write(f"**Most frequent mood:** {common}")
    else:
        st.caption("Log moods to unlock insights.")

    st.write(f"**Total points:** {total_points()}")

    if USE_SQLITE:
        msgs = db_query("SELECT COUNT(*) FROM messages")
        n = int(msgs[0][0]) if msgs else 0
    else:
        n = len(load_json("chat_history.json", []))
    st.write(f"**Messages saved (Safe Mode excludes):** {n}")

# -----------------------------
# 10) SIDEBAR NAVIGATION
# -----------------------------
def sidebar_nav():
    st.sidebar.title("📱 EmotiMate")
    menu = st.sidebar.radio(
        "Navigate",
        [
            "🤖 Chatbot",
            "🛡️ Safe Space",
            "📊 Mood Logger",
            "🎯 Daily Challenge",
            "🧘 1-Min Mindfulness",
            "🌟 Positive Memories",
            "🎯 EQ Coach",
            "📚 Books",
            "📈 Insights",
        ],
        index=0
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Mode:** " + ("🟢 Safe Mode (No Save)" if st.session_state.safe_mode else "🔵 Memory Mode (Saving)"))
    return menu

# -----------------------------
# 11) MAIN
# -----------------------------
def main():
    menu = sidebar_nav()

    if menu == "🤖 Chatbot":
        page_chatbot()
    elif menu == "🛡️ Safe Space":
        page_safe_space()
    elif menu == "📊 Mood Logger":
        page_mood_logger()
    elif menu == "🎯 Daily Challenge":
        page_daily_challenge()
    elif menu == "🧘 1-Min Mindfulness":
        page_mindfulness()
    elif menu == "🌟 Positive Memories":
        page_positive_memories()
    elif menu == "🎯 EQ Coach":
        page_eq_coach()
    elif menu == "📚 Books":
        page_books()
    elif menu == "📈 Insights":
        page_insights()

if __name__ == "__main__":
    main()
