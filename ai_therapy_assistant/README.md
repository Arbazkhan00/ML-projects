# AI Therapy Chat Assistant

An intelligent mental wellness companion with empathetic chat, mood detection, journaling, crisis detection, and trends visualization. Built with Streamlit and Python.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Optionally, set `OPENAI_API_KEY` in environment for LLM replies.

To use Google Gemini instead (preferred), set one of:

```bash
export GEMINI_API_KEY="<your_key>"  # or GOOGLE_API_KEY
export GEMINI_MODEL="gemini-1.5-flash"  # optional
```

Local encryption (optional):

```bash
# Generate a Fernet key
python - <<'PY'
from cryptography.fernet import Fernet
print(Fernet.generate_key().decode())
PY
export JOURNAL_ENC_KEY="<paste_fernet_key_here>"
```
