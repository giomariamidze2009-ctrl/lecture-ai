# Local Lecture AI

A local web app to transcribe and summarize long lectures using screenshots + audio transcript, with a browser UI to pick videos, track progress, and manage saved summaries.

## Prerequisites
1. **Python 3.10+**
2. **FFmpeg** installed and available in your system `PATH`
3. **Ollama** installed and running (`ollama pull qwen3-vl:8b` and `ollama pull qwen2.5-coder:14b`)
4. **`whisper-cli`** and a Whisper model file (configured in `app.py` / `config.json`)

## Setup & Run
```bash
pip install -r requirements.txt
python app.py