# Lecture AI - Local Desktop Video Summarizer

A local desktop app (tkinter) that extracts audio and screenshots from videos, transcribes speech in 10-second windows using whisper.cpp, and builds summaries with local Ollama models.

## 1. Install Tools
- Python 3.10+ with tkinter (python.org)
- FFmpeg added to PATH (gyan.dev or winget install -e --id Gyan.FFmpeg)
- Ollama running in the background (ollama.com)
- whisper-cli.exe and its DLLs in the project folder ([github.com/ggml-org/whisper.cpp/releases](https://github.com/ggml-org/whisper.cpp/releases))
- Whisper model in models/ggml-model.bin (Georgian model: [https://huggingface.co/LukeJacob2023/whisper-large-v3-turbo-ka-ct2-gguf/tree/main](https://huggingface.co/LukeJacob2023/whisper-large-v3-turbo-ka-ct2-gguf/tree/main) )

## 2. Clone & Install
- git clone [https://github.com/giomariamidze2009-ctrl/lecture-ai.git](https://github.com/giomariamidze2009-ctrl/lecture-ai.git)
- cd lecture-ai
- pip install -r requirements.txt

## 3. Pull Ollama Models
- 16 GB+ VRAM: ollama pull qwen3-vl:8b && ollama pull qwen2.5-coder:14b
- 8-12 GB VRAM: smaller vision/summary models (such as 4b/7b/8b variants) in config.json
- Under 8 GB VRAM / CPU: lightweight models (such as 2b/3b/4b variants) in config.json

## 4. Run
- Run python desktop_app.py once to generate config.json, adjust settings if needed, then run python desktop_app.py again.
