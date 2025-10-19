import os
from datetime import datetime, date, timedelta
from typing import Optional

import streamlit as st
import pandas as pd

from ai_therapy_assistant.utils.storage import JournalStore, ensure_data_dir
from ai_therapy_assistant.nlp.sentiment import analyze_sentiment
from ai_therapy_assistant.nlp.crisis import detect_crisis, get_helplines
from ai_therapy_assistant.core.respond import generate_response
from ai_therapy_assistant.visualization.moods import mood_trend_chart

APP_TITLE = "AI Therapy Chat Assistant"


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []


def sidebar_controls(store: JournalStore):
    st.sidebar.header("Settings")
    st.sidebar.toggle("Enable voice output (gTTS)", key="voice_enabled", value=False)
    st.sidebar.selectbox("Mood window", [7, 14, 30], key="mood_window")

    st.sidebar.divider()
    st.sidebar.subheader("Export Journal")
    if st.sidebar.button("Export CSV"):
        df = store.get_entries_df()
        st.sidebar.download_button("Download", df.to_csv(index=False), file_name="journal.csv")


def chat_ui(store: JournalStore):
    st.header("Therapy Chat")
    user_text = st.chat_input("Share what's on your mind...")
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})

        sentiment = analyze_sentiment(user_text)
        crisis = detect_crisis(user_text)
        reply = generate_response(user_text, sentiment=sentiment, crisis=crisis)

        # Persist journal entry
        store.add_entry(
            content=user_text,
            sentiment_score=sentiment["compound"],
            emotion_label=str(sentiment.get("emotion") or sentiment["label"]),
            crisis_flag=bool(crisis),
        )

        st.session_state.messages.append({"role": "assistant", "content": reply})

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if st.session_state.messages:
        last = st.session_state.messages[-1]
        if last["role"] == "assistant" and st.session_state.get("voice_enabled"):
            try:
                from gtts import gTTS
                import tempfile

                tts = gTTS(text=last["content"], lang="en")
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
                    tts.save(fp.name)
                    st.audio(fp.name)
            except Exception as e:
                st.info(f"Voice output unavailable: {e}")


def journaling_ui(store: JournalStore):
    st.header("Personal Journal")
    with st.form("journal_form"):
        text = st.text_area("Write your reflection")
        submitted = st.form_submit_button("Save")
    if submitted and text.strip():
        sentiment = analyze_sentiment(text)
        store.add_entry(
            content=text,
            sentiment_score=sentiment["compound"],
            emotion_label=str(sentiment.get("emotion") or sentiment["label"]),
            crisis_flag=False,
        )
        st.success("Saved.")

    df = store.get_entries_df()
    st.dataframe(df.tail(50), use_container_width=True)


def trends_ui(store: JournalStore):
    st.header("Mood Trends")
    days = st.session_state.get("mood_window", 7)
    since = date.today() - timedelta(days=days)
    df = store.get_entries_df(since=since)
    fig = mood_trend_chart(df)
    st.plotly_chart(fig, use_container_width=True)


def crisis_ui():
    st.header("Crisis Support")
    st.markdown("If you are in immediate danger, please contact local emergency services.")
    country = st.selectbox("Select country", ["International", "Pakistan", "USA", "UK", "Canada"]) 
    helplines = get_helplines(country)
    for item in helplines:
        st.markdown(f"- {item}")


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide")
    st.title(APP_TITLE)

    ensure_data_dir()
    init_state()

    store = JournalStore()

    with st.sidebar:
        sidebar_controls(store)

    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "📓 Journal", "📈 Trends", "🆘 Crisis"])
    with tab1:
        chat_ui(store)
    with tab2:
        journaling_ui(store)
    with tab3:
        trends_ui(store)
    with tab4:
        crisis_ui()


if __name__ == "__main__":
    main()
