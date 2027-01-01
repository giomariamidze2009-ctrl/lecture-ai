# Lecture AI - Local Desktop Video Summarizer

A local desktop app (tkinter) that extracts audio and screenshots from videos, transcribes speech with whisper.cpp, and builds summaries using local Ollama models.

## 1. Install Tools
- Python 3.10+ with tkinter (python.org)
- FFmpeg added to PATH (gyan.dev or winget install -e --id Gyan.FFmpeg)
- Ollama running in the background (ollama.com)
- whisper-cli.exe and its DLLs in the project folder (github.com/ggml-org/whisper.cpp/releases)
- Whisper model in models/ggml-model.bin (such as LukeJacob2023/whisper-large-v3-turbo-ka-ct2-gguf on Hugging Face)

## 2. Install & Run
- pip install -r requirements.txt
- ollama pull qwen3-vl:8b
- ollama pull qwen2.5-coder:14b
- python desktop_app.py
