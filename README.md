# interview-sim

A local interview simulator for technical interviews. It runs fully offline on your own
machine with a local model through [Ollama](https://ollama.com): no API keys, nothing sent
to the cloud.

- **Candidate mode** (you're the interviewer): ask any question and it answers the way a
  strong candidate would say it out loud. Follow-ups build on earlier answers, like a real
  interview. Add your profile and it answers as *you*.
- **Live mode:** the same, hands-free. Point a dictation app at `questions.txt`, speak the
  interviewer's question, and the answer appears (or is spoken) as soon as you pause.
- **Quiz mode:** it interviews you, grades your answer 0–10, lists what you missed, gives a
  model answer and a follow-up. Weak areas come back more often.
- **Ask mode:** a tutor that answers from your own study notes.

Standard-library Python only. No `pip install` needed.

## Setup

```bash
# macOS (on Linux/Windows install Ollama from https://ollama.com/download)
brew install ollama
brew services start ollama
ollama pull qwen3:8b
```

```bash
git clone https://github.com/vandanabachu/interview-sim.git
cd interview-sim
python3 coach.py
```

## Make it yours (all optional, all ignored by git)

| File | What it does |
|---|---|
| `profile.md` | Your résumé, projects, numbers and stories. Copy `profile-template.md`. The coach then answers as you and turns your real projects into STAR stories. It never invents results: anything not in your profile becomes a `[placeholder]`. |
| `role.md` | The job you're preparing for: first line a short label, then the job description. See `role.example.md`. |
| `prep/*.md` | Your study guides. Each `## ` heading becomes a quiz section and grounds answers. See `prep/README.md` and `prep/example-kafka.md`. |
| `notes/*.md` | Detailed write-ups of your own projects (architecture, code, decisions). Used when the interviewer digs into your work. |

Without any of these it still works, using a built-in catalog of 17 areas (SQL, data
modelling, pipelines, big data, system design, cloud, statistics, experimentation, ML, deep
learning and LLMs, GenAI and agents, MLOps, backend, DevOps, Python, behavioural) and any
topic you type.

### Target role

```bash
python3 coach.py candidate --role ai-engineer      # presets: general, data-engineer, ml-engineer, ai-engineer, backend
python3 coach.py candidate --role "Staff Platform Engineer at a bank: Kubernetes, Terraform, Go"
export COACH_ROLE=data-engineer                     # or set a default
```

Order of precedence: `--role`, then `COACH_ROLE`, then `role.md`, then `general`.

## Run

```bash
python3 coach.py                        # menu
python3 coach.py candidate              # you ask, it answers as the candidate
python3 coach.py candidate --style short   # ~30-second answers (fastest)
python3 coach.py live --clear --speak   # live interview from questions.txt, answers spoken (macOS)
python3 coach.py live --file ~/Desktop/dictation.txt   # whatever file your dictation app writes
python3 coach.py quiz --topic kafka     # or: sql, "window functions", RAG, "A/B test" ...
python3 coach.py ask
python3 coach.py stats
python3 coach.py --model qwen3:14b quiz # larger model: better grading, slower
```

Press Enter on an empty line to submit.

- **Candidate commands:** `/short` (30-second version), `/deep` (more depth), `/notes`
  (what the interviewer is checking), `/next` (likely follow-ups), `/new` (start over), `/quit`.
- **Quiz commands:** `/hint`, `/skip`, `/reveal`, `/topic`, `/stats`, `/quit`.

### Live mode details

- A 1-second pause ends a question (2 s if the text doesn't end in `?`, `.` or `!`). Change it with `--pause 1.5`.
- Say these on their own as commands: "short version", "go deeper", "notes", "next questions", "new interview", "end interview".
- `--speak` reads answers aloud with macOS voices (`--voice Daniel`); it stops when you start the next question.
- **No dictation app?** Run `python3 dictate.py` in a second terminal: type a question and it is written into `questions.txt` at speaking speed (`--wpm 200` to talk faster).
- Text already in the file is ignored at start; `--clear` empties it, `--from-start` answers it.

### Long profiles

Up to ~6,000 characters, the whole profile goes into every answer. Longer, and the coach
keeps the top section plus a list of headings, then adds the 1–2 `##`/`###` sections that
match each question. So give each project its own `### ` heading. `<!-- comments -->` are ignored.

### Speed and model choice

`qwen3:8b` (about 5 GB) is a good default: about 1 s to the first word on an Apple-silicon
Mac. `qwen3:14b` (about 9 GB) grades more accurately but is slower. Set a default with
`export COACH_MODEL=qwen3:14b`, or point at another Ollama server with `OLLAMA_URL`.
