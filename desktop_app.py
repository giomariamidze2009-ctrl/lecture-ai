import json
import re
import shutil
import subprocess
import threading
import tkinter as tk
import wave
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import ollama

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"
RUNS_DIR = BASE_DIR / "runs"

STYLES = {
    "General / Any Video": {
        "frame_context": "a video",
        "frame_focus": "Summarize visible text, slides, speakers, or scenes on screen without guessing unreadable text.",
        "chunk_instruction": "Extract clear, accurate notes from this segment of a video log. Include timestamps, spoken points from the transcript, and relevant visual details without inventing facts.",
        "final_headings": "# Video Summary\n## Overview & Main Topics\n## Timeline & Key Points\n## Notable On-Screen Details & Takeaways",
    },
    "Programming Lecture": {
        "frame_context": "a programming lecture",
        "frame_focus": "If code, terminal commands, SQL/schemas, or slides are readable on screen, transcribe them in a code block; mark blurry text as [unreadable].",
        "chunk_instruction": "Extract clean study notes from this programming lecture log segment. Keep timestamps, spoken explanations, code/commands/schemas shown on screen, and key concepts without inventing code.",
        "final_headings": "# Full Lesson Summary\n## Timeline & Main Topics\n## All Code, Commands & Schemas\n## Key Concepts & Takeaways",
    },
    "Legal / Briefing / Talk": {
        "frame_context": "a presentation, briefing, or talk",
        "frame_focus": "Note speakers, organizations/titles shown, slides or documents on screen, and main subjects discussed.",
        "chunk_instruction": "Extract accurate, structured notes from this segment based on the spoken transcript and visual log. Keep timestamps, claims/announcements made, and key points without inventing details.",
        "final_headings": "# Summary\n## Main Subject & Context\n## Timeline & Key Points\n## Key Takeaways",
    },
}

DEFAULT_CONFIG = {
    "whisper_exe": "whisper-cli.exe",
    "whisper_model": r"models\ggml-model.bin",
    "vision_model": "qwen3-vl:8b",
    "summary_model": "qwen2.5-coder:14b",
    "interval_sec": 10,
    "trim_minutes": 0,
    "lang": "ka",
    "style": "General / Any Video",
}


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_CONFIG)
            merged.update(data)
            if merged.get("style") not in STYLES:
                merged["style"] = DEFAULT_CONFIG["style"]
            return merged
        except Exception:
            pass
    CONFIG_FILE.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
    return dict(DEFAULT_CONFIG)


def resolve_tool_path(cfg_value: str) -> str:
    p = Path(cfg_value)
    if p.is_absolute():
        return str(p)
    local_p = BASE_DIR / p
    if local_p.exists():
        return str(local_p)
    found = shutil.which(cfg_value)
    return found or str(local_p)


def sanitize_name(name: str) -> str:
    clean = re.sub(r"[^\w\-. ]+", "_", name).strip()
    return clean or f"lecture_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def format_ts(seconds: int) -> str:
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_wav_duration_ms(wav_path: Path) -> int:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0
        return int((frames / rate) * 1000)


def transcribe_every_interval(
    whisper_exe: str,
    whisper_model: str,
    audio_file: Path,
    txt_path: Path,
    srt_path: Path,
    lang: str,
    interval_sec: int = 10,
    log_fn=None,
):
    total_ms = get_wav_duration_ms(audio_file)
    step_ms = max(interval_sec, 1) * 1000
    if total_ms <= 0:
        return

    slices_dir = audio_file.parent / "_stt_slices_out"
    if slices_dir.exists():
        shutil.rmtree(slices_dir, ignore_errors=True)
    slices_dir.mkdir(parents=True, exist_ok=True)

    offsets = list(range(0, total_ms, step_ms))
    txt_lines = []
    srt_blocks = []
    interval_lines = []
    srt_idx = 1

    for i, offset_ms in enumerate(offsets):
        dur_ms = min(step_ms, total_ms - offset_ms)
        if dur_ms <= 250:
            continue

        start_sec = offset_ms // 1000
        end_sec = (offset_ms + dur_ms + 999) // 1000
        ts_label = f"{format_ts(start_sec)} --> {format_ts(end_sec)}"
        if log_fn:
            log_fn(f"Transcribing {ts_label} ({i + 1}/{len(offsets)})...")

        out_prefix = slices_dir / f"seg_{i:05d}"
        res = subprocess.run(
            [
                whisper_exe,
                "-m",
                whisper_model,
                "-f",
                str(audio_file),
                "-ot",
                str(offset_ms),
                "-d",
                str(dur_ms),
                "-mc",
                "0",
                "-l",
                lang,
                "-t",
                "8",
                "-otxt",
                "-osrt",
                "-of",
                str(out_prefix),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"whisper-cli failed on {ts_label} (code {res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )

        seg_txt = Path(f"{out_prefix}.txt")
        spoken = ""
        if seg_txt.exists():
            spoken = " ".join(seg_txt.read_text(encoding="utf-8", errors="replace").split())

        if spoken:
            txt_lines.append(f"[{format_ts(start_sec)}] {spoken}")
            interval_lines.append(f"[{format_ts(start_sec)}-{format_ts(end_sec)}] {spoken}")
            srt_blocks.append(
                f"{srt_idx}\n{format_ts(start_sec)},000 --> {format_ts(end_sec)},000\n{spoken}\n"
            )
            srt_idx += 1
        else:
            interval_lines.append(f"[{format_ts(start_sec)}-{format_ts(end_sec)}] (no speech detected)")

    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")
    (audio_file.parent / "lecture_10s.txt").write_text("\n".join(interval_lines), encoding="utf-8")
    shutil.rmtree(slices_dir, ignore_errors=True)


def parse_srt_to_buckets(transcript_text: str, interval_sec: int = 10) -> dict[int, list[str]]:
    buckets: dict[int, list[str]] = {}
    srt_blocks = re.findall(
        r"(\d{2}:\d{2}:\d{2}),\d+\s*-->\s*(\d{2}:\d{2}:\d{2}),\d+\s*\n(.*?)(?=\n\s*\n|\Z)",
        transcript_text,
        flags=re.DOTALL,
    )
    for start_str, end_str, body in srt_blocks:
        sh, sm, ss = map(int, start_str.split(":"))
        eh, em, es = map(int, end_str.split(":"))
        s_sec = sh * 3600 + sm * 60 + ss
        e_sec = eh * 3600 + em * 60 + es
        clean_body = " ".join(line.strip() for line in body.splitlines() if line.strip())
        if not clean_body:
            continue

        first_bucket = (s_sec // interval_sec) * interval_sec
        last_bucket = (max(e_sec - 1, s_sec) // interval_sec) * interval_sec
        for b_sec in range(first_bucket, last_bucket + interval_sec, interval_sec):
            buckets.setdefault(b_sec, []).append(
                f"[{format_ts(b_sec)}-{format_ts(b_sec + interval_sec)}] {clean_body}"
            )
    return buckets


def get_transcript_window(transcript_text: str, target_sec: int, interval_sec: int = 10) -> str:
    if not transcript_text:
        return "(no transcript available)"

    buckets = parse_srt_to_buckets(transcript_text, interval_sec=interval_sec)
    if buckets:
        # Match the interval ending at or covering target_sec
        bucket_start = max(((target_sec - 1) // interval_sec) * interval_sec, 0)
        lines = buckets.get(bucket_start) or buckets.get((target_sec // interval_sec) * interval_sec, [])
        if lines:
            return " | ".join(dict.fromkeys(lines))
        return f"[{format_ts(bucket_start)}-{format_ts(bucket_start + interval_sec)}] (no speech in this interval)"

    lines = [ln.strip() for ln in transcript_text.splitlines() if ln.strip()]
    approx_idx = min(max(int((target_sec / 7200) * len(lines)), 0), max(len(lines) - 1, 0))
    return " | ".join(lines[max(0, approx_idx - 2) : min(len(lines), approx_idx + 3)])


def analyze_single_frame(
    vision_model: str, frame_path: Path, ts_label: str, transcript_hint: str, style_name: str
) -> str:
    style = STYLES.get(style_name, STYLES["General / Any Video"])
    base_prompt = (
        f"You are analyzing a screenshot from {style['frame_context']} at timestamp {ts_label}.\n"
        f"Nearby transcript (may contain speech recognition errors or silence repetitions): {transcript_hint}\n\n"
        "Rules:\n"
        "- Ignore repeated nonsense syllables or silence hallucinations in the transcript.\n"
        "- Do not invent text or facts not shown or spoken.\n"
        f"- {style['frame_focus']}\n\n"
        "Respond concisely:\n"
        "1. **On Screen**: What is visible (text, slides, graphics, people, setting).\n"
        "2. **Spoken / Topic**: What is being said or covered around this moment.\n"
        "3. **New Info?**: Whether a new topic, slide, point, or material appears."
    )
    for attempt in range(2):
        prompt = (
            base_prompt
            if attempt == 0
            else f"Briefly describe what is shown and said at {ts_label}. Transcript: {transcript_hint}"
        )
        try:
            res = ollama.chat(
                model=vision_model,
                options={"repeat_penalty": 1.1, "temperature": 0.2, "num_predict": 700},
                messages=[{"role": "user", "content": prompt, "images": [str(frame_path)]}],
            )
            content = (res.get("message", {}).get("content") or "").strip()
            if content:
                return content
        except Exception as exc:
            if attempt == 1:
                return (
                    f"1. **On Screen**: [Skipped at {ts_label}: {exc}]\n"
                    f"2. **Spoken / Topic**: {transcript_hint}\n"
                    "3. **New Info?**: Unknown"
                )
    return (
        "1. **On Screen**: [No visual text/change noted]\n"
        f"2. **Spoken / Topic**: {transcript_hint}\n"
        "3. **New Info?**: Check transcript"
    )


def chat_summary_with_retry(summary_model: str, prompt_text: str, num_ctx: int = 16384) -> str:
    for penalty in (1.05, 1.1):
        try:
            res = ollama.chat(
                model=summary_model,
                options={
                    "num_ctx": num_ctx,
                    "temperature": 0.2,
                    "repeat_penalty": penalty,
                    "num_predict": 2500,
                },
                messages=[{"role": "user", "content": prompt_text}],
            )
            content = (res.get("message", {}).get("content") or "").strip()
            if content:
                return content
        except Exception:
            pass
    return "[No content returned for this section]"


class LectureDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Lecture AI — Local Desktop Summarizer")
        self.root.geometry("1020x700")
        self.cfg = load_config()
        RUNS_DIR.mkdir(exist_ok=True)
        self.running = False
        self.summary_map: dict[str, Path] = {}

        self._build_ui()
        self.refresh_summaries()

    def _build_ui(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=12, pady=12)

        # Tab 1: Summarize Video
        tab_run = ttk.Frame(notebook, padding=14)
        notebook.add(tab_run, text="Summarize Video")

        ttk.Label(tab_run, text="Video File:").grid(row=0, column=0, sticky="w", pady=4)
        self.video_var = tk.StringVar()
        ttk.Entry(tab_run, textvariable=self.video_var, width=72).grid(row=0, column=1, padx=6, pady=4, sticky="ew")
        ttk.Button(tab_run, text="Browse...", command=self.browse_video).grid(row=0, column=2, pady=4)

        opts_frame = ttk.Frame(tab_run)
        opts_frame.grid(row=1, column=0, columnspan=3, sticky="w", pady=8)

        ttk.Label(opts_frame, text="Style:").pack(side="left")
        self.style_var = tk.StringVar(value=str(self.cfg["style"]))
        ttk.Combobox(
            opts_frame,
            textvariable=self.style_var,
            values=list(STYLES.keys()),
            state="readonly",
            width=22,
        ).pack(side="left", padx=(4, 12))

        ttk.Label(opts_frame, text="Interval (sec):").pack(side="left")
        self.interval_var = tk.IntVar(value=int(self.cfg["interval_sec"]))
        ttk.Spinbox(opts_frame, from_=5, to=120, textvariable=self.interval_var, width=5).pack(side="left", padx=(4, 12))

        ttk.Label(opts_frame, text="Skip start (min):").pack(side="left")
        self.trim_var = tk.IntVar(value=int(self.cfg["trim_minutes"]))
        ttk.Spinbox(opts_frame, from_=0, to=120, textvariable=self.trim_var, width=5).pack(side="left", padx=(4, 12))

        ttk.Label(opts_frame, text="Lang:").pack(side="left")
        self.lang_var = tk.StringVar(value=str(self.cfg["lang"]))
        ttk.Entry(opts_frame, textvariable=self.lang_var, width=6).pack(side="left", padx=(4, 12))

        self.run_btn = ttk.Button(opts_frame, text="Start Summarizing", command=self.start_job)
        self.run_btn.pack(side="left")

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(tab_run, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(10, 4))

        self.status_var = tk.StringVar(value="Idle — choose a video file to start.")
        ttk.Label(tab_run, textvariable=self.status_var).grid(row=3, column=0, columnspan=3, sticky="w", pady=(0, 8))

        self.log_box = scrolledtext.ScrolledText(tab_run, height=22, state="disabled", wrap="word")
        self.log_box.grid(row=4, column=0, columnspan=3, sticky="nsew")
        tab_run.columnconfigure(1, weight=1)
        tab_run.rowconfigure(4, weight=1)

        # Tab 2: Saved Summaries
        tab_saved = ttk.Frame(notebook, padding=14)
        notebook.add(tab_saved, text="Saved Summaries")

        left_pane = ttk.Frame(tab_saved, width=260)
        left_pane.pack(side="left", fill="y", padx=(0, 12))

        ttk.Label(left_pane, text="Saved Summaries").pack(anchor="w")
        self.listbox = tk.Listbox(left_pane, width=34, height=26)
        self.listbox.pack(fill="y", expand=True, pady=6)
        self.listbox.bind("<<ListboxSelect>>", self.on_select_summary)

        btn_row = ttk.Frame(left_pane)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="Refresh", command=self.refresh_summaries).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Export .md", command=self.export_summary).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Delete", command=self.delete_summary).pack(side="left")

        self.viewer_box = scrolledtext.ScrolledText(tab_saved, state="disabled", wrap="word")
        self.viewer_box.pack(side="left", fill="both", expand=True)

    def log(self, msg: str):
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.root.after(0, _append)

    def set_progress(self, pct: float, status: str):
        def _upd():
            self.progress_var.set(pct)
            self.status_var.set(status)
        self.root.after(0, _upd)

    def browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All Files", "*.*")],
        )
        if path:
            self.video_var.set(path)

    def start_job(self):
        if self.running:
            messagebox.showinfo("Busy", "A summarization job is already running.")
            return
        video_path = Path(self.video_var.get().strip().strip('"'))
        if not video_path.exists() or not video_path.is_file():
            messagebox.showerror("File Not Found", "Please select a valid video file.")
            return

        ffmpeg_exe = resolve_tool_path("ffmpeg")
        whisper_exe = resolve_tool_path(self.cfg["whisper_exe"])
        whisper_model = resolve_tool_path(self.cfg["whisper_model"])
        if not Path(ffmpeg_exe).exists():
            messagebox.showerror("Missing FFmpeg", "FFmpeg was not found. Install FFmpeg and add it to PATH.")
            return
        if not Path(whisper_exe).exists() or not Path(whisper_model).exists():
            messagebox.showerror("Missing Whisper", "whisper-cli or model file was not found. Check config.json.")
            return

        self.running = True
        self.run_btn.configure(state="disabled")
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        threading.Thread(
            target=self._worker,
            args=(
                video_path,
                ffmpeg_exe,
                whisper_exe,
                whisper_model,
                max(5, int(self.interval_var.get())),
                max(0, int(self.trim_var.get())),
                self.lang_var.get().strip() or "ka",
                self.style_var.get(),
            ),
            daemon=True,
        ).start()

    def _worker(
        self,
        video_path: Path,
        ffmpeg_exe: str,
        whisper_exe: str,
        whisper_model: str,
        interval_sec: int,
        trim_minutes: int,
        lang: str,
        style_name: str,
    ):
        try:
            style = STYLES.get(style_name, STYLES["General / Any Video"])
            run_id = sanitize_name(video_path.stem)
            run_dir = RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "title": video_path.name,
                        "style": style_name,
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            audio_file = run_dir / "lecture.wav"
            txt_path = Path(f"{audio_file}.txt")
            srt_path = Path(f"{audio_file}.srt")
            frames_dir = run_dir / "frames"
            progress_file = run_dir / "frame_notes.jsonl"
            chunks_backup = run_dir / "chunk_summaries.md"
            final_report = run_dir / "final_lesson_guide.md"

            self.set_progress(4, "Extracting audio...")
            self.log(f"Extracting audio from {video_path.name} ({style_name})...")
            if not audio_file.exists():
                cmd = [ffmpeg_exe, "-y"]
                if trim_minutes > 0:
                    cmd += ["-ss", f"00:{trim_minutes:02d}:00"]
                cmd += ["-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_file)]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            self.set_progress(10, f"Transcribing audio in {interval_sec}s intervals...")
            self.log(f"Running Whisper transcription in {interval_sec}-second intervals...")
            if not txt_path.exists() and not srt_path.exists():
                transcribe_every_interval(
                    whisper_exe,
                    whisper_model,
                    audio_file,
                    txt_path,
                    srt_path,
                    lang,
                    interval_sec=interval_sec,
                    log_fn=self.log,
                )

            transcript_text = ""
            if srt_path.exists():
                transcript_text = srt_path.read_text(encoding="utf-8", errors="replace")
            elif txt_path.exists():
                transcript_text = txt_path.read_text(encoding="utf-8", errors="replace")

            self.set_progress(25, "Extracting frames...")
            frames_dir.mkdir(exist_ok=True)
            frames = sorted(frames_dir.glob("frame_*.jpg"))
            if not frames:
                cmd = [ffmpeg_exe, "-y"]
                if trim_minutes > 0:
                    cmd += ["-ss", f"00:{trim_minutes:02d}:00"]
                cmd += ["-i", str(video_path), "-vf", f"fps=1/{interval_sec}", "-q:v", "2", str(frames_dir / "frame_%05d.jpg")]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                frames = sorted(frames_dir.glob("frame_*.jpg"))

            completed = {}
            if progress_file.exists():
                for line in progress_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        completed[rec["frame"]] = rec

            total = max(len(frames), 1)
            with progress_file.open("a", encoding="utf-8") as out_f:
                for idx, frame_path in enumerate(frames, start=1):
                    pct = 25 + (idx / total) * 60
                    sec = idx * interval_sec
                    ts = format_ts(sec)
                    self.set_progress(pct, f"Analyzing frame {idx}/{total} @ {ts}...")
                    if frame_path.name in completed:
                        continue
                    self.log(f"[{idx}/{total}] {frame_path.name} @ {ts}")
                    hint = get_transcript_window(transcript_text, sec, interval_sec=interval_sec)
                    analysis = analyze_single_frame(self.cfg["vision_model"], frame_path, ts, hint, style_name)
                    rec = {
                        "index": idx,
                        "seconds": sec,
                        "timestamp": ts,
                        "frame": frame_path.name,
                        "transcript_hint": hint,
                        "analysis": analysis,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    completed[frame_path.name] = rec

            self.set_progress(88, "Compiling final summary...")
            self.log("Building final summary...")
            ordered = [completed[f.name] for f in frames if f.name in completed]
            compact_log = [
                f"### {r['timestamp']} ({r['frame']})\nTranscript: {r['transcript_hint']}\nVisual:\n{r['analysis']}\n"
                for r in ordered
            ]

            chunk_size = 20
            partials = []
            for i in range(0, len(compact_log), chunk_size):
                part = "\n".join(compact_log[i : i + chunk_size])
                partials.append(
                    chat_summary_with_retry(
                        self.cfg["summary_model"],
                        f"{style['chunk_instruction']}\n\n{part}",
                        num_ctx=16384,
                    )
                )

            chunks_backup.write_text("\n\n---\n\n".join(partials), encoding="utf-8")

            final_text = chat_summary_with_retry(
                self.cfg["summary_model"],
                f"Create a clear, structured Markdown summary using these headings:\n{style['final_headings']}\n\n"
                + "\n\n---\n\n".join(partials),
                num_ctx=24576,
            )
            if final_text == "[No content returned for this section]":
                final_text = "# Summary\n\n" + "\n\n---\n\n".join(partials)

            final_report.write_text(final_text, encoding="utf-8")
            self.set_progress(100, "Completed! Check the Saved Summaries tab.")
            self.log(f"Saved summary to {final_report}")
            self.root.after(0, self.refresh_summaries)
        except Exception as exc:
            self.log(f"Error: {exc}")
            self.set_progress(0, f"Error: {exc}")
            self.root.after(0, lambda: messagebox.showerror("Error", str(exc)))
        finally:
            self.running = False
            self.root.after(0, lambda: self.run_btn.configure(state="normal"))

    def refresh_summaries(self):
        self.listbox.delete(0, "end")
        self.summary_map.clear()

        legacy = BASE_DIR / "final_lesson_guide.md"
        if legacy.exists() and legacy.stat().st_size > 0:
            label = "lesson.mp4.mp4 (Earlier Run)"
            self.listbox.insert("end", label)
            self.summary_map[label] = legacy

        for folder in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not folder.is_dir():
                continue
            guide = folder / "final_lesson_guide.md"
            if not guide.exists():
                continue
            title = folder.name
            meta_p = folder / "meta.json"
            if meta_p.exists():
                try:
                    title = json.loads(meta_p.read_text(encoding="utf-8")).get("title", title)
                except Exception:
                    pass
            label = f"{title} [{folder.name}]"
            self.listbox.insert("end", label)
            self.summary_map[label] = guide

    def _current_guide_path(self) -> Path | None:
        sel = self.listbox.curselection()
        if not sel:
            return None
        label = self.listbox.get(sel[0])
        return self.summary_map.get(label)

    def on_select_summary(self, _event=None):
        guide = self._current_guide_path()
        if not guide or not guide.exists():
            return
        text = guide.read_text(encoding="utf-8", errors="replace")
        self.viewer_box.configure(state="normal")
        self.viewer_box.delete("1.0", "end")
        self.viewer_box.insert("1.0", text)
        self.viewer_box.configure(state="disabled")

    def export_summary(self):
        guide = self._current_guide_path()
        if not guide or not guide.exists():
            messagebox.showinfo("Select Summary", "Select a saved summary first.")
            return
        dest = filedialog.asksaveasfilename(
            defaultextension=".md",
            initialfile=f"{guide.parent.name}_summary.md",
            filetypes=[("Markdown Files", "*.md"), ("Text Files", "*.txt")],
        )
        if dest:
            shutil.copyfile(guide, dest)
            messagebox.showinfo("Exported", f"Saved copy to {dest}")

    def delete_summary(self):
        guide = self._current_guide_path()
        if not guide or not guide.exists():
            messagebox.showinfo("Select Summary", "Select a saved summary first.")
            return
        if not messagebox.askyesno("Confirm Delete", "Delete this saved summary?"):
            return
        if guide.parent == BASE_DIR:
            guide.unlink(missing_ok=True)
        else:
            shutil.rmtree(guide.parent, ignore_errors=True)
        self.viewer_box.configure(state="normal")
        self.viewer_box.delete("1.0", "end")
        self.viewer_box.configure(state="disabled")
        self.refresh_summaries()


if __name__ == "__main__":
    root = tk.Tk()
    app = LectureDesktopApp(root)
    root.mainloop()