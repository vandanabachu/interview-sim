#!/usr/bin/env python3
"""
interview-sim: a local interview simulator and coach.

Uses a local LLM through Ollama (http://localhost:11434). Answers are grounded in your
own markdown notes when you add them (prep/, notes/, profile.md), otherwise in a
built-in catalog of interview topics.

Modes
  candidate : you're the interviewer; it answers as a strong candidate (as YOU with profile.md).
  live      : the same, but questions arrive by dictation into a text file.
  quiz      : it interviews you, grades your answer, gives a model answer and a follow-up.
  ask       : tutor mode; you ask questions, it answers from your notes.

Usage
  python3 coach.py                     # menu
  python3 coach.py candidate --role ai-engineer
  python3 coach.py live --clear --speak
  python3 coach.py quiz --topic kafka
  python3 coach.py --role "Staff Data Engineer at a fintech: Spark, Kafka, Iceberg" candidate

Standard library only. No pip install needed.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PREP_DIR = os.path.join(HERE, "prep")
PROGRESS_FILE = os.path.join(HERE, "progress.json")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("COACH_MODEL", "qwen3:8b")
NUM_CTX = 8192
NOTES_BUDGET = int(os.environ.get("COACH_NOTES_CHARS", "900"))  # chars of notes per answer
HISTORY_TURNS = 2           # previous exchanges remembered for follow-ups
HISTORY_ANSWER_CHARS = 500  # each remembered answer is cut to this excerpt  # same value for warm-up and chat, or Ollama reloads the model

# Target job the coach prepares for. Pick with --role (a preset name below, or any job
# description in quotes), COACH_ROLE, or a role.md file (first line: short label; the rest:
# the job description in a few sentences). Default: "general".
ROLES = {
    "general": ("General software, data and AI engineering",
                "senior software, data engineering, data science and AI engineering roles"),
    "data-engineer": ("Senior Data Engineer",
                      "Senior Data Engineer: SQL, data modelling, batch and streaming pipelines "
                      "(Spark, Kafka, Flink), orchestration, lakehouse table formats, cloud data "
                      "platforms, data quality and governance"),
    "ml-engineer": ("ML Engineer",
                    "Machine Learning Engineer: ML fundamentals, feature engineering, model "
                    "training and evaluation, MLOps, model serving and monitoring, Python"),
    "ai-engineer": ("AI / GenAI Engineer",
                    "AI Engineer building LLM applications: RAG, vector databases, agents and "
                    "tool calling, evaluation, prompt design, LLM serving and cost, Python APIs"),
    "backend": ("Senior Backend Engineer",
                "Senior Backend Engineer: APIs, data structures and algorithms, databases, "
                "caching, queues, distributed systems, system design, reliability"),
}
ROLE_FILE = os.path.join(HERE, "role.md")
ROLE_LABEL, ROLE_TARGET, ROLE = "", "", ""


def set_role(name=None):
    """Set the target job used by every prompt. Order: --role, COACH_ROLE, role.md, general.
    A name that isn't a preset is taken as the job description itself."""
    global ROLE_LABEL, ROLE_TARGET, ROLE
    name = name or os.environ.get("COACH_ROLE")
    if not name and os.path.exists(ROLE_FILE):
        with open(ROLE_FILE, encoding="utf-8") as fh:
            lines = [l.strip() for l in fh.read().strip().splitlines() if l.strip()]
        ROLE_LABEL, ROLE_TARGET = lines[0].lstrip("# "), " ".join(lines[1:]) or lines[0]
    elif name and name not in ROLES:
        ROLE_LABEL, ROLE_TARGET = name[:60], name
    else:
        ROLE_LABEL, ROLE_TARGET = ROLES[name or "general"]
    ROLE = (f"a senior technical interviewer hiring for this role: {ROLE_TARGET}. You also "
            "interview well on anything technical the question is about (data engineering, "
            "GenAI and agents, ML, backend, system design, cloud, DevOps), and you pitch "
            "questions at the seniority the role calls for.")


set_role()

# Broad catalog so the coach is not limited to the study guides. Each subtopic
# becomes a "general" section: questions come from the model's own knowledge.
TOPIC_CATALOG = {
    "SQL": ["window functions (ROW_NUMBER, RANK, LAG/LEAD, running totals)",
            "joins, anti/semi joins and NULL semantics", "GROUP BY, HAVING, GROUPING SETS/ROLLUP",
            "CTEs and recursive queries", "query optimization, indexes and EXPLAIN plans",
            "deduplication and gaps-and-islands problems", "SQL interview puzzle: write a query"],
    "Data modeling & warehousing": ["Kimball star schema, facts and dimensions",
            "slowly changing dimensions (SCD type 1/2/3)", "Data Vault and normalization (3NF)",
            "OLTP vs OLAP, columnar storage", "medallion architecture (bronze/silver/gold)",
            "Snowflake / BigQuery / Redshift internals", "dbt: models, tests, incremental, snapshots",
            "semantic layers and metrics definitions"],
    "Data pipelines & ETL": ["batch vs streaming vs micro-batch", "idempotency, backfills and late data",
            "CDC and the outbox pattern", "data quality, contracts and observability",
            "orchestration (Airflow, Dagster, Prefect)", "file formats: Parquet, ORC, Avro, compression",
            "partitioning and small files", "ELT vs ETL and modern data stack"],
    "Big data & distributed processing": ["Spark internals and tuning", "MapReduce, HDFS and YARN",
            "Kafka design and guarantees", "Flink and stateful stream processing",
            "lakehouse table formats (Iceberg, Delta, Hudi)", "query engines (Trino, Presto, Druid, ClickHouse)",
            "NoSQL stores: Cassandra, HBase, DynamoDB, MongoDB", "CAP, consistency and consensus"],
    "Data system design": ["design a clickstream analytics pipeline", "design a real-time fraud detection system",
            "design a data lake / lakehouse for a large enterprise", "design a feature store",
            "design a metrics/experimentation platform", "design a CDC-based replication pipeline",
            "design a data catalog and lineage system", "design a recommendation data pipeline"],
    "Cloud & infrastructure": ["AWS data services (S3, EMR, Glue, Kinesis, Redshift, Athena)",
            "GCP / Azure data services", "Kubernetes for data workloads", "infrastructure as code and CI/CD for data",
            "security, IAM, encryption and PII handling", "cost optimization of data platforms"],
    "Statistics & probability": ["probability puzzles and Bayes' theorem", "distributions (normal, binomial, Poisson, exponential)",
            "hypothesis testing, p-values and confidence intervals", "central limit theorem and sampling",
            "Bayesian vs frequentist inference", "correlation vs causation, confounding, Simpson's paradox",
            "statistical power and sample size"],
    "Experimentation & product analytics": ["A/B test design and metrics", "multiple testing, peeking and sequential tests",
            "CUPED and variance reduction", "network effects and interference in experiments",
            "causal inference: diff-in-diff, IV, propensity scores, RDD", "product metric investigation (metric dropped 10%: why?)",
            "funnel, cohort and retention analysis"],
    "Machine learning": ["bias-variance trade-off, regularization (L1/L2)", "linear and logistic regression internals",
            "decision trees, random forests, gradient boosting (XGBoost/LightGBM)", "evaluation metrics (precision/recall, ROC-AUC, PR-AUC, calibration)",
            "class imbalance and fraud detection modeling", "feature engineering and leakage", "cross-validation and time-series validation",
            "clustering (k-means, DBSCAN) and dimensionality reduction (PCA)", "recommender systems",
            "time-series forecasting", "model interpretability (SHAP, LIME)"],
    "Deep learning & LLMs": ["neural network training: backprop, optimizers, normalization", "CNNs, RNNs and transformers / attention",
            "embeddings and vector search", "LLM fine-tuning (LoRA), RLHF and evaluation",
            "RAG system design", "prompting, hallucinations and guardrails", "serving LLMs: latency, batching, quantization"],
    "MLOps": ["ML system design end to end", "feature stores and training/serving skew", "model deployment patterns (batch, online, shadow, canary)",
            "model monitoring: drift, performance decay", "experiment tracking and model registry (MLflow)",
            "ML pipelines on Spark / Kubeflow / SageMaker"],
    "GenAI & AI agents": ["LangGraph: state, nodes, reducers, conditional edges and cycles",
            "LangGraph checkpointers, human-in-the-loop and memory", "LangChain LCEL chains vs LangGraph agents",
            "multi-agent architectures (supervisor, swarm, hierarchical)", "tool / function calling and tool design",
            "Model Context Protocol (MCP) servers and clients", "agentic RAG and query rewriting",
            "evaluating agents and LLM apps (LLM-as-judge, Ragas, LangSmith)", "prompt injection and agent guardrails",
            "LlamaIndex, CrewAI, AutoGen and vendor agent SDKs compared", "design a customer-support AI agent",
            "LLM cost and latency optimization (caching, routing, quantization)"],
    "Backend & software engineering": ["REST vs gRPC vs GraphQL API design", "microservices vs monolith trade-offs",
            "caching strategies (write-through, write-back, cache stampede)", "concurrency: threads, async, locks, deadlocks",
            "databases: indexing, transactions, isolation levels, sharding", "message queues and event-driven architecture",
            "rate limiting, retries, circuit breakers and idempotency keys", "testing strategy, code review and clean architecture",
            "object-oriented design and design patterns"],
    "General system design": ["design a URL shortener", "design a rate limiter", "design a chat / messaging system",
            "design a news feed", "design a distributed cache", "design a payment system (idempotency, ledgers)",
            "design a notification service", "design a search autocomplete system", "scaling a service from 1k to 10M users"],
    "DevOps & SRE": ["Docker and container internals", "Kubernetes: pods, deployments, services, autoscaling",
            "CI/CD pipelines and deployment strategies (blue-green, canary)", "observability: metrics, logs, traces, SLOs",
            "incident response and postmortems", "Terraform and infrastructure as code"],
    "Python & coding for data": ["pandas: groupby, merge, pivot, performance", "NumPy vectorization and broadcasting",
            "Python internals: GIL, generators, decorators, memory", "PySpark DataFrame API and UDFs",
            "data structures & algorithms coding question", "write clean, testable data transformation code"],
    "Behavioral & leadership": ["tell me about a production incident you led", "a design decision you disagreed with",
            "mentoring and raising engineering standards", "estimating and handling a slipping project",
            "working with stakeholders on ambiguous requirements"],
}


def catalog_sections():
    out = []
    for area, subs in TOPIC_CATALOG.items():
        for sub in subs:
            out.append({"id": f"catalog::{area}::{sub}", "file": "", "topic": area,
                        "part": area, "title": sub, "text": "", "general": True})
    return out


def adhoc_sections(keyword):
    """Any topic the user types, even if it is in neither the guides nor the catalog."""
    angles = ["fundamentals", "internals and how it works", "trade-offs and alternatives",
              "production pitfalls and debugging", "applied design scenario"]
    return [{"id": f"adhoc::{keyword}::{a}", "file": "", "topic": keyword, "part": keyword,
             "title": f"{keyword}: {a}", "text": "", "general": True} for a in angles]

# ---------------------------------------------------------------- terminal UI
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(t): return c(t, "1")
def dim(t): return c(t, "2")
def cyan(t): return c(t, "36")
def green(t): return c(t, "32")
def yellow(t): return c(t, "33")
def red(t): return c(t, "31")


def read_multiline(prompt):
    """Read until an empty line. A single-line /command returns immediately."""
    print(prompt)
    lines = []
    while True:
        try:
            line = input(dim("> ") if not lines else dim(". "))
        except EOFError:
            return "/quit"
        if not lines and line.strip().startswith("/"):
            return line.strip()
        if line.strip() == "" and lines:
            break
        if line.strip() == "" and not lines:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


# ---------------------------------------------------------------- study guides
# Your own project write-ups (notes/*.md), loaded alongside prep/. They are reference
# material for "how would you" questions and design detail for questions about your own
# projects; numbers missing from profile.md stay as [placeholders].
NOTES_DIR = os.path.join(HERE, "notes")


def reference_files():
    if not os.path.isdir(NOTES_DIR):
        return []
    return [os.path.join(NOTES_DIR, f) for f in sorted(os.listdir(NOTES_DIR))
            if f.endswith(".md") and f.lower() != "readme.md"]


def parse_guide(path, topic, skip=None):
    """Split one markdown guide into sections at '## ' headings, tracking '# ' parts."""
    fname = os.path.basename(path)
    sections, part, title, buf = [], "", None, []

    def flush():
        body = "\n".join(buf).strip()
        if title and len(body) > 200 and not (skip and skip.search(title)):
            sections.append({"id": f"{fname}::{part}::{title}", "file": fname, "topic": topic,
                             "part": part, "title": title, "text": body[:6000]})

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("# "):
                flush()
                part, title, buf = line[2:].strip(), None, []
            elif line.startswith("## "):
                flush()
                title, buf = line[3:].strip(), []
            else:
                buf.append(line.rstrip("\n"))
    flush()
    return sections


def load_sections():
    sections = []
    for fname in sorted(os.listdir(PREP_DIR)) if os.path.isdir(PREP_DIR) else []:
        if fname.endswith(".md") and fname.lower() != "readme.md":
            sections += parse_guide(os.path.join(PREP_DIR, fname),
                                    re.sub(r"^(\d+-|example-)", "", fname[:-3]))
    for path in reference_files():
        if os.path.exists(path):
            for sec in parse_guide(path, os.path.basename(path)[:-3]):
                sec["reference"] = True     # project deep dive: no topic-name bonus in search
                sections.append(sec)
    return sections   # may be empty: the built-in topic catalog still works


TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOP = set("the a an and or of to in for on with is are be by as at it this that "
           "from how what why when which do does you your i we can use using vs "
           "tell me about explain describe give example would should could walk through "
           "yourself talk please time let us our my did was were have has had into "
           "if there their they them would like know".split())


def stem(t):
    """Very light suffix stripping: 'checkpointing'/'checkpointers' -> 'checkpoint',
    'validate'/'validating'/'validated' -> 'validat', 'queries' -> 'query'."""
    if len(t) > 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 6 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 5 and t.endswith(("er", "ed")):
        t = t[:-2]
    if len(t) > 5 and t.endswith("e"):
        t = t[:-1]
    return t


def tokens(text):
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1]


class Retriever:
    """Small BM25 over sections, for ask mode."""

    def __init__(self, sections, k1=1.5, b=0.75):
        self.sections = sections
        self.docs = [Counter(tokens(s["title"] * 3 + " " + s["part"] + " " + s["text"]))
                     for s in sections]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0   # no guides: empty index
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b
        # words naming what a section is about (its guide's topic and PART heading):
        # "how does Iceberg handle concurrent writes" should land in Iceberg, not Java concurrency
        self.scope = [set() if s.get("reference") else
                      set(tokens(s["topic"].replace("-", " ") + " " + s["part"])) - self.SCOPE_STOP
                      for s in sections]

    SCOPE_BONUS = 6.0
    REFERENCE_WEIGHT = 0.8   # project deep dives lose ties to the general guides
    # generic words in guide names and PART headings that shouldn't earn the bonus
    SCOPE_STOP = set(tokens("part apache complete interview guide management systems fundamentals "
                            "agent agents agentic frameworks protocols building services python "
                            "deployment integrations design system retrieval ai engineering query "
                            "engines rag llm genai formerly project deep dive team multi service "
                            "projects notes"))

    def search(self, query, k=3, min_score=5.0):
        q = tokens(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            if s:
                s += self.SCOPE_BONUS * len(set(q) & self.scope[i])
                if self.sections[i].get("reference"):
                    s *= self.REFERENCE_WEIGHT
            scores.append((s, i))
        scores.sort(reverse=True)
        if len(set(q)) == 1:   # one-word question ("explain nDCG"): a single rare term is enough
            min_score = min(min_score, 4.0)
        if not scores or scores[0][0] < min_score:
            return []
        top = scores[0][0]
        return [self.sections[i] for s, i in scores[:k] if s >= max(min_score, 0.6 * top)]


# ---------------------------------------------------------------- progress
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_progress(p):
    tmp = PROGRESS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(p, fh, indent=2)
    os.replace(tmp, PROGRESS_FILE)


def record(progress, section, score):
    e = progress.setdefault(section["id"], {"attempts": 0, "scores": [], "last": 0})
    e["attempts"] += 1
    e["scores"] = (e["scores"] + [score])[-5:]
    e["last"] = time.time()
    save_progress(progress)


def pick_section(sections, progress, recent):
    """Weighted pick: unseen and low-scoring sections come up more often."""
    weights = []
    for s in sections:
        e = progress.get(s["id"])
        if s["id"] in recent:
            w = 0.05
        elif not e or not e["scores"]:
            w = 8.0
        else:
            avg = sum(e["scores"]) / len(e["scores"])
            w = 1.0 + (10 - avg) * 1.2
        weights.append(w)
    return random.choices(sections, weights=weights, k=1)[0]


# ---------------------------------------------------------------- Ollama client
class Ollama:
    def __init__(self, model, url=OLLAMA_URL):
        self.model, self.url = model, url.rstrip("/")
        self.send_think = True
        self.last_raw = ""
        self.keep_alive = os.environ.get("COACH_KEEP_ALIVE", "2h")  # don't unload between questions

    def warm(self, background=True, system=None):
        """Load the model into memory now so the first question doesn't pay ~5s.
        With a system prompt, also pre-read it so Ollama's prompt cache already holds it
        (a long profile.md otherwise costs several seconds on the first question)."""
        def _load():
            try:
                if system:
                    body = {"model": self.model, "keep_alive": self.keep_alive, "stream": False,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": "Ready?"}],
                            "options": {"num_ctx": NUM_CTX, "num_predict": 1}}
                    if self.send_think:
                        body["think"] = False
                    url = self.url + "/api/chat"
                else:
                    body = {"model": self.model, "keep_alive": self.keep_alive,
                            "options": {"num_ctx": NUM_CTX}}
                    url = self.url + "/api/generate"
                req = urllib.request.Request(
                    url, data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=120).read()
            except (urllib.error.URLError, OSError):
                pass
        if background:
            import threading
            threading.Thread(target=_load, daemon=True).start()
        else:
            _load()

    def check(self):
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=3) as r:
                names = [m["name"] for m in json.load(r).get("models", [])]
        except (urllib.error.URLError, OSError):
            sys.exit(red("Can't reach Ollama at " + self.url) +
                     "\nStart it with:  ollama serve   (or open the Ollama app)")
        base = self.model if ":" in self.model else self.model + ":latest"
        if self.model not in names and base not in names:
            sys.exit(red(f"Model '{self.model}' isn't pulled.") +
                     f"\nInstalled: {', '.join(names) or 'none'}"
                     f"\nPull it with:  ollama pull {self.model}")

    def chat(self, system, user, temperature=0.4, stream_to_screen=True, history=None,
             on_token=None):
        msgs = [{"role": "system", "content": system}] + (history or [])
        msgs.append({"role": "user", "content": user})
        self.last_raw = ""
        payload = {
            "model": self.model,
            "messages": msgs,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "num_ctx": NUM_CTX},
        }
        if self.send_think:
            payload["think"] = False  # skip hidden reasoning on thinking models
        try:
            try:
                return self._stream(payload, stream_to_screen, on_token)
            except urllib.error.HTTPError as e:
                if e.code == 400 and "think" in payload:
                    self.send_think = False
                    payload.pop("think", None)
                    return self._stream(payload, stream_to_screen, on_token)
                raise
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as e:
            print(red(f"\n[model error: {e}]  Is Ollama still running? Try again."))
            return ""

    def _stream(self, payload, stream_to_screen, on_token=None):
        req = urllib.request.Request(
            self.url + "/api/chat", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        raw_parts, pending, shown = [], "", False
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                if not raw.strip():
                    continue
                msg = json.loads(raw)
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                piece = msg.get("message", {}).get("content", "")
                if piece:
                    raw_parts.append(piece)
                    if not shown:
                        # hide a leading (usually empty) <think>...</think> block
                        pending += piece
                        head = pending.lstrip()
                        if head.startswith("<think>") or "<think>".startswith(head):
                            if "</think>" not in head:
                                continue
                            pending = head.split("</think>", 1)[1].lstrip()
                            if not pending:
                                continue
                        piece, pending, shown = pending, "", True
                    if stream_to_screen:
                        print(piece, end="", flush=True)
                    if on_token:
                        on_token(piece)
                if msg.get("done"):
                    break
        if stream_to_screen:
            print()
        self.last_raw = "".join(raw_parts)
        return re.sub(r"<think>.*?</think>", "", self.last_raw, flags=re.S).strip()


# ---------------------------------------------------------------- prompts
def notes_block(section):
    if not section.get("text"):
        return (f"TOPIC: {section['topic']} / {section['title']}\n"
                "(No reference notes for this topic: rely on accurate, current expert "
                "knowledge. Do not invent facts; if unsure of a detail, avoid it.)")
    return (f"REFERENCE NOTES ({section['topic']} / {section['part']} / "
            f"{section['title']}):\n\"\"\"\n{section['text']}\n\"\"\"")


def compact_notes(section, query, budget=1200):
    """Only the paragraphs/bullets of a section most relevant to the query, so the
    prompt stays short and the first words appear sooner."""
    text = section.get("text", "")
    if not text:
        return notes_block(section)
    chunks = [c.strip() for c in re.split(r"\n\s*\n|\n(?=\s*(?:[-*|]|\d+\.)\s)", text) if c.strip()]
    q = set(tokens(query))
    ranked = sorted(range(len(chunks)),
                    key=lambda i: (-len(q & set(tokens(chunks[i]))), i))
    keep, used = [], 0
    for i in ranked:
        if used + len(chunks[i]) > budget and keep:
            continue
        keep.append(i)
        used += len(chunks[i])
        if used >= budget:
            break
    body = "\n".join(chunks[i] for i in sorted(keep))[:budget + 200]
    return (f"REFERENCE NOTES ({section['topic']} / {section['title']}):\n\"\"\"\n{body}\n\"\"\"")


QUESTION_STYLES = [
    "a conceptual 'explain how X works internally' question",
    "a trade-off question ('when would you choose X over Y and why')",
    "a production scenario or debugging question ('a job/query got slow / failed, how do you investigate')",
    "an applied design or modeling question at large scale (e.g. a global payments network)",
    "a sharp follow-up style question probing a specific detail or edge case",
]


def gen_question(llm, section, style):
    system = (f"You are {ROLE} You ask one interview question at a time. "
              "When reference notes are given, base the question on them so it can be "
              "graded against them. Never reveal or hint at the answer.")
    user = (f"{notes_block(section)}\n\nAsk {style} about this topic (adapt the style "
            "if it doesn't fit, e.g. a coding/SQL task or a probability puzzle). "
            "Make it specific, the kind a "
            "senior engineer must answer in 2-4 minutes. Output ONLY the question, "
            "no preamble, no numbering.")
    return llm.chat(system, user, temperature=0.8, stream_to_screen=False).strip().strip('"')


def gen_hint(llm, section, question):
    system = f"You are {ROLE} You are giving a candidate a small nudge."
    user = (f"{notes_block(section)}\n\nQUESTION: {question}\n\nGive ONE short hint "
            "(max 2 sentences) pointing at the key concept, without giving the answer.")
    return llm.chat(system, user, temperature=0.3)


def grade(llm, section, question, answer):
    system = (f"You are {ROLE} You grade answers strictly but fairly against the "
              "reference notes and general expert knowledge, and coach the candidate. "
              "Be concise and concrete.")
    user = (f"{notes_block(section)}\n\nQUESTION: {question}\n\n"
            f"CANDIDATE ANSWER:\n\"\"\"\n{answer}\n\"\"\"\n\n"
            "Respond in exactly this format:\n"
            "Score: <0-10>/10\n"
            "Got right: <bullets>\n"
            "Missing or wrong: <bullets; include key terms a senior interviewer expects>\n"
            "Model answer: <a crisp senior-level answer, 5-10 lines>\n"
            "Follow-up: <one deeper follow-up question>")
    return llm.chat(system, user, temperature=0.2)


def answer_question(llm, hits, question):
    notes = "\n\n".join(notes_block(s) for s in hits)
    system = (f"You are an expert tutor preparing a candidate for interviews as {ROLE} "
              "Answer using the reference notes first; if they don't cover something, "
              "say so and answer from general knowledge, marked as such. Be concise, "
              "structured, interview-ready.")
    user = f"{notes}\n\nQUESTION: {question}"
    return llm.chat(system, user, temperature=0.3)


def parse_score(text):
    m = re.search(r"Score:\s*\**\s*(\d+(?:\.\d+)?)\s*/\s*10", text)
    return max(0.0, min(10.0, float(m.group(1)))) if m else None


def parse_followup(text):
    m = re.search(r"Follow-up:\s*\**\s*(.+)", text)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------- modes
QUIZ_HELP = dim("Type your answer, then press Enter on an empty line to submit.  "
                "Commands: /hint  /skip  /reveal  /topic  /stats  /quit")


def filter_topic(sections, topic):
    """Match guide sections and catalog entries; otherwise make an ad-hoc topic."""
    if not topic:
        return sections
    t = topic.lower().strip()
    word = re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])")
    # 1) exact topic / catalog area name  2) whole word in topic or part
    # 3) whole word in section titles (e.g. "watermarks", "SCD")
    sel = [s for s in sections if s["topic"].lower() == t]
    if not sel:
        sel = [s for s in sections if word.search((s["topic"] + " " + s["part"]).lower())]
    if not sel:
        sel = [s for s in sections if word.search(s["title"].lower())]
    if not sel:  # 4) search the guide text itself (e.g. "raft" inside "Consensus")
        q = set(tokens(topic))
        grounded = [s for s in sections if s.get("text") and q and
                    q <= set(tokens(s["title"] + " " + s["text"]))]
        hits = Retriever(grounded).search(topic, k=4, min_score=0.1) if grounded else []
        if hits:
            # mix grounded sections with general angles so it's not just one section
            sel = hits + adhoc_sections(topic)[:3]
    if not sel:
        print(yellow(f"'{topic}' isn't in the guides or catalog. Quizzing it from general knowledge."))
        return adhoc_sections(topic)
    return sel


def topic_list(sections):
    guides = sorted({s["topic"] for s in sections if not s.get("general")})
    return guides + [a for a in TOPIC_CATALOG if a not in guides]


def choose_topic(sections):
    topics = topic_list(sections)
    n_guides = len({s["topic"] for s in sections if not s.get("general")})
    print(bold("\nTopics:"))
    print("  0. everything (mixed)")
    for i, t in enumerate(topics, 1):
        if i == 1 and n_guides:
            print(dim("  -- from your study guides --"))
        if i == n_guides + 1:
            print(dim("  -- general topics (from the model's own knowledge) --"))
        print(f"  {i}. {t}")
    raw = input("Pick a number, or type any topic (e.g. kafka, window functions, xgboost, RAG): ").strip()
    if raw.isdigit():
        n = int(raw)
        return None if n == 0 or n > len(topics) else topics[n - 1]
    return raw or None


def quiz(llm, sections, topic):
    progress = load_progress()
    pool = filter_topic(sections, topic)
    recent, session = [], []
    print(bold(f"\nQuiz mode · {len(pool)} sections · model {llm.model}"))
    print(QUIZ_HELP)
    pending = None  # (section, question) for a follow-up
    while True:
        if pending:
            section, question = pending
            pending = None
        else:
            section = pick_section(pool, progress, recent)
            recent = (recent + [section["id"]])[-8:]
            print(dim("\nThinking of a question..."))
            question = gen_question(llm, section, random.choice(QUESTION_STYLES))
        print(f"\n{cyan('[' + section['topic'] + ' · ' + section['title'] + ']')}")
        print(bold("Q: ") + question)

        while True:
            ans = read_multiline("")
            if ans == "/hint":
                print(yellow("Hint: "), end="")
                gen_hint(llm, section, question)
                continue
            break

        if ans == "/quit":
            break
        if ans == "/stats":
            stats(sections)
            continue
        if ans == "/topic":
            pool = filter_topic(sections, choose_topic(sections))
            continue
        if ans == "/skip":
            continue
        if ans == "/reveal":
            ans = "(I don't know. Please teach me the answer.)"
        elif ans.startswith("/"):
            print(yellow("Unknown command.") + " " + QUIZ_HELP)
            continue

        print(dim("\nGrading...\n"))
        feedback = grade(llm, section, question, ans)
        score = parse_score(feedback)
        if score is not None:
            record(progress, section, score)
            session.append(score)
            color = green if score >= 7 else yellow if score >= 4 else red
            print(color(f"\nRecorded {score:g}/10") +
                  dim(f"  ·  session avg {sum(session)/len(session):.1f} over {len(session)}"))
        follow = parse_followup(feedback)
        nxt = input(dim("\n[Enter] next question · [f] answer the follow-up · [q] quit: ")).strip().lower()
        if nxt == "q":
            break
        if nxt == "f" and follow:
            pending = (section, follow)
    if session:
        print(bold(f"\nSession: {len(session)} answered, average {sum(session)/len(session):.1f}/10"))


def ask(llm, sections):
    r = Retriever([s for s in sections if s.get("text")])
    print(bold(f"\nAsk mode · model {llm.model}"))
    print(dim("Ask anything (e.g. 'copy-on-write vs merge-on-read'). "
              "Press Enter on an empty line to send. /quit to exit."))
    while True:
        q = read_multiline("")
        if q == "/quit":
            break
        hits = r.search(q, k=3)
        if hits:
            print(dim("Sources: " + "; ".join(f"{h['topic']} › {h['title']}" for h in hits)))
        print()
        answer_question(llm, hits, q)


PROFILE_FILE = os.path.join(HERE, "profile.md")

BEHAVIORAL_RE = re.compile(
    r"tell me about (a|an|the|your)|a time (when|you)|describe a (situation|time|project)|"
    r"yourself|your (experience|background|role|career|biggest|greatest|strength|weakness)|"
    r"you (led|owned|drove|mentored|handled|faced|disagreed|failed|built|designed|delivered)|"
    r"conflict|proud|mistake|failure|disagree|stakeholder|walk me through (a|your)|"
    r"why (this (role|company|team|job)|us\b|our company|do you want|are you leaving)", re.I)

# questions about the candidate's own past work (answered from profile.md only)
PERSONAL_RE = re.compile(
    r"\b(did|have|had|were) you\b|\byou('ve| have)? (built|led|designed|measured|used|"
    r"implemented|delivered|chose|owned|ran|shipped|handled|worked|evaluated|deployed|"
    r"scaled|rolled|migrated|tested)\b|\byour (project|agent|team|role|work|experience|"
    r"system|platform|pipeline|model|approach)|\b(did|does|was|were|has) your\b|"
    r"\byour [\w-]+ (model|detection|agent|forecast|platform|system|pipeline|service|work)",
    re.I)
HYPOTHETICAL_RE = re.compile(r"\b(would|will|could|should) you\b|\bif you were\b|\bhow do you\b", re.I)

CANDIDATE_STYLES = {
    "full": ("Answer as you would out loud in the interview, in about 120-200 words of plain "
             "spoken prose. No headings, labels, bullet points or bold."),
    "short": ("Answer in 3-5 spoken sentences (about 80 words), the essentials only. Plain "
              "prose: no headings, labels, bullet points or bold."),
    "deep": ("Go deeper: internals, trade-offs, edge cases, numbers and a production example, "
             "in short spoken paragraphs without headings."),
}

CANDIDATE_HELP = dim(
    "You're the interviewer. Type a question, then press Enter on an empty line.\n"
    "Follow-up questions build on the earlier answers.  Commands:\n"
    "  /short   30-second version of the last answer    /deep     deeper version\n"
    "  /notes   key points + what the interviewer is checking\n"
    "  /next    likely follow-up questions you could ask\n"
    "  /new     start a fresh interview (clears the conversation)\n"
    "  /quit")


PROFILE_INLINE_LIMIT = 6000   # a profile up to this size goes whole into the system prompt


def load_profile():
    """profile.md without <!-- comments --> (so template hints aren't read as facts)."""
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE, encoding="utf-8") as fh:
            text = re.sub(r"<!--.*?-->", "", fh.read(), flags=re.S)
        return re.sub(r"\n{3,}", "\n\n", text).strip()[:60000]
    return ""


def profile_sections(profile):
    """Split the profile at '## ' and '### ' headings so long profiles can be searched."""
    out, h2, title, buf = [], "", None, []

    def flush():
        body = "\n".join(buf).strip()
        if title and body:
            out.append({"id": f"profile::{h2}::{title}", "topic": "profile", "part": h2,
                        "title": title, "text": body})

    for line in profile.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            flush()
            if line.startswith("## "):
                h2 = line[3:].strip()
                title = h2
            else:
                title = f"{h2} › {line[4:].strip()}"
            buf = []
        elif title is not None:
            buf.append(line)
    flush()
    return out


def profile_summary(profile, sections):
    """For a long profile: the text up to and including its first section, plus a list of
    the other sections (their content is added per question when relevant)."""
    head = profile.split("\n## ", 2)
    summary = "\n## ".join(head[:2])[:2500]
    titles = [s["title"] for s in sections][1:]
    return summary + ("\n\nOther profile sections (provided with a question when relevant): "
                      + "; ".join(titles) if titles else "")


def candidate_system(profile):
    who = ("You are an excellent senior engineer interviewing for this role: "
           f"{ROLE_TARGET}. Answer EVERY question on its own terms: for each topic answer as a "
           "specialist in it, and connect to the target role only where it genuinely helps "
           "(e.g. motivation and 'why this role' questions). Be concrete: name the actual "
           "components, APIs, classes and trade-offs, not generic descriptions. ")
    if profile:
        who += ("Answer as THIS candidate, drawing on their real background below. STRICT RULE: "
                "every claim about what the candidate did, used, built or achieved must come from "
                "the profile. Never invent numbers, percentages, tools, frameworks, team sizes or "
                "results; where a story needs a detail the profile lacks, write [placeholder]. "
                "Reference notes are general knowledge, NOT the candidate's experience: never "
                "present them as things the candidate built. For 'how would you' questions, say "
                "what you WOULD do, separately from what you did. For behavioral questions, "
                "adapt their real projects into STAR stories.\n\nCANDIDATE PROFILE:\n"
                f"\"\"\"\n{profile}\n\"\"\"\n")
    else:
        who += ("No profile was given, so for behavioral or experience questions give a "
                "realistic STAR-structured TEMPLATE with [placeholders] for the candidate's "
                "own project, team and numbers. ")
    return who + (
        "Speak in the first person, as spoken English, confident and structured. "
        "For technical questions: give a one-line direct answer first, then the reasoning "
        "and internals, then trade-offs or alternatives, then a brief production example. "
        "For design questions: clarify requirements and scale, sketch the high-level design, "
        "go deep on 1-2 components, cover failure modes and trade-offs. "
        "For SQL/coding: state the approach, write the code, give complexity and edge cases. "
        "Use the reference notes when they're relevant; stay accurate and don't make up facts, "
        "APIs or version numbers. If you are unsure of a detail, say so briefly and give the "
        "concept instead.")


class CandidateSession:
    """One interview: answers questions as the candidate, keeping conversation history."""

    def __init__(self, llm, sections, style="full"):
        self.llm = llm
        self.style = style if style in CANDIDATE_STYLES else "full"
        self.retriever = Retriever([s for s in sections if s.get("text")])
        projects = [s for s in sections if s.get("reference")]
        self.project_retriever = Retriever(projects) if projects else None
        self.profile = load_profile()
        self.profile_retriever = None
        inline = self.profile
        if len(self.profile) > PROFILE_INLINE_LIMIT:   # long profile: summary inline, rest searched
            secs = profile_sections(self.profile)
            if secs:
                self.profile_retriever = Retriever(secs)
                inline = profile_summary(self.profile, secs)
        self.system = candidate_system(inline)
        self.history = []     # alternating user/assistant turns of the interview
        self.last_q = None

    def banner(self, title):
        print(bold(f"\n{title} · model {self.llm.model}") + dim(f"  · role: {ROLE_LABEL}") +
              dim(("  · profile.md loaded" + (" (searched by section)" if self.profile_retriever else ""))
                  if self.profile else
                  "  · tip: add profile.md (your resume/projects) for personalised answers"))

    def reset(self):
        self.history, self.last_q = [], None
        print(dim("New interview started."))

    def command(self, cmd, on_token=None):
        """Handle /short /deep /notes /next. Returns the text produced (or "")."""
        if not self.last_q:
            print(yellow("Ask a question first."))
            return ""
        if cmd == "/notes":
            prompt = (f"Step out of the candidate role. For the question \"{self.last_q}\", list: "
                      "(1) what the interviewer is really testing, (2) the 4-6 key points a "
                      "strong answer must hit, (3) common mistakes or red flags, "
                      "(4) one memorable detail that makes the answer stand out.")
        elif cmd == "/next":
            prompt = ("Step out of the candidate role. As an interviewer, list 4 likely "
                      f"follow-up questions to \"{self.last_q}\" given the answer so far, from "
                      "easier to harder, each with a one-line hint of the expected answer.")
        else:
            prompt = f"Answer the question \"{self.last_q}\" again. " + CANDIDATE_STYLES[cmd[1:]]
        is_answer = cmd in ("/short", "/deep")
        print("\n" + green("Candidate:" if is_answer else "Coach:"))
        out = self.llm.chat(self.system, prompt, temperature=0.4, history=self.history,
                            on_token=on_token)
        if is_answer:
            self._remember(f"INTERVIEWER: give that answer again, {cmd[1:]} version.", out)
        return out

    def answer(self, q, on_token=None):
        hypothetical = bool(HYPOTHETICAL_RE.search(q))
        # With a profile, questions about the candidate's own work are answered from the
        # profile alone: generic notes (e.g. a sample design with made-up scale) get blended
        # into "their" story by a small model otherwise.
        personal = bool(self.profile) and not hypothetical and bool(
            BEHAVIORAL_RE.search(q) or PERSONAL_RE.search(q))
        hits = []
        if personal and self.project_retriever:
            # Your own project: use its write-up for design detail; numbers stay placeholders.
            # All write-ups share vocabulary, so terms score lower here: lower threshold.
            hits = self.project_retriever.search(q, k=1, min_score=2.5)
            if not hits and self.last_q:
                hits = self.project_retriever.search(self.last_q + " " + q, k=1, min_score=2.5)
        elif not personal:
            # Short notes = fast first word: the model reads ~400 prompt tokens/s on this Mac.
            hits = self.retriever.search(q, k=1)
            if not hits and self.last_q:   # vague follow-up ("what if it fails?"): use context
                hits = self.retriever.search(self.last_q + " " + q, k=1)
        notes = "\n\n".join(compact_notes(s, q + " " + (self.last_q or ""), NOTES_BUDGET)
                             for s in hits)
        if personal and hits:
            print(dim("Profile + project write-up: " + "; ".join(h["title"] for h in hits)))
            notes = "PROJECT WRITE-UP (design reference for your project):\n" + notes
        elif hits:
            print(dim("Notes used: " + "; ".join(f"{h['topic']} › {h['title']}" for h in hits)))
        elif personal:
            print(dim("Answering from profile.md only"))
        mine = ""
        if self.profile_retriever:     # long profile: add the sections this question is about
            phits = self.profile_retriever.search(q, k=2, min_score=3.0)
            if not phits and self.last_q:
                phits = self.profile_retriever.search(self.last_q + " " + q, k=2, min_score=3.0)
            if phits:
                print(dim("Profile sections: " + "; ".join(h["title"] for h in phits)))
                mine = ("FROM YOUR PROFILE (your real experience):\n" + "\n\n".join(
                    f"{h['title']}\n{h['text']}" for h in phits))[:3000]
        guard = ""
        if personal and hits:
            guard = ("\nThis is about your own project: tell it from your profile, using the "
                     "write-up above for design and technical detail. Every number, percentage, "
                     "volume or result that is NOT in your profile must appear as a labelled "
                     "placeholder such as [error rate before → after] or [hours saved per week]. That "
                     "includes illustrative examples: no made-up customer counts, multipliers "
                     "or volumes.")
        elif personal:
            guard = ("\nThis is about your own experience: use ONLY facts from your profile. "
                     "Any number, tool, framework or result not in the profile must be written "
                     "as [placeholder]. Do not add scale, percentages or technologies.")
        elif self.profile and hypothetical:
            guard = ("\nThis is hypothetical: answer with 'I would…'. You may mention related "
                     "real work from your profile, but don't claim you already did what you "
                     "describe, and the notes above are not your experience.")
        elif self.profile:
            guard = ("\nThe notes above are general reference, not your experience; only "
                     "state facts about yourself that are in your profile.")
        elif BEHAVIORAL_RE.search(q):
            guard = ("\nThis is an experience question. Answer it as a STAR template and put "
                     "EVERY specific in square brackets, e.g. [company], [system], "
                     "[data volume], [% improvement]. Do not invent numbers, names or results.")
        user = ((notes + "\n\n") if notes else "") + ((mine + "\n\n") if mine else "") + \
            f"INTERVIEWER QUESTION: {q}\n\n{CANDIDATE_STYLES[self.style]}{guard}"
        print("\n" + green("Candidate:"))
        out = self.llm.chat(self.system, user, temperature=0.3 if personal else 0.5,
                            history=self.history, on_token=on_token)
        self._remember(f"INTERVIEWER QUESTION: {q}", out)
        self.last_q = q
        return out

    def _remember(self, question, answer):
        """Keep a compact interview memory: the last HISTORY_TURNS exchanges, answers cut
        to an excerpt. The model re-reads all of it every turn (~400 tokens/s here), so a
        short memory keeps the first word fast while still supporting follow-ups."""
        if len(answer) > HISTORY_ANSWER_CHARS:
            answer = answer[:HISTORY_ANSWER_CHARS].rsplit(" ", 1)[0] + " …"
        self.history += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]
        self.history = self.history[-2 * HISTORY_TURNS:]


def candidate(llm, sections, speak=False, voice=None, style="full"):
    s = CandidateSession(llm, sections, style)
    llm.warm(system=s.system)
    speaker = Speaker(speak, voice)
    feed = speaker.feed
    s.banner("Candidate mode")
    print(CANDIDATE_HELP)
    try:
        while True:
            q = read_multiline("\n" + cyan("Interviewer:"))
            speaker.stop()
            if q == "/quit":
                break
            if q == "/new":
                s.reset()
            elif q in ("/short", "/deep", "/notes", "/next"):
                speaker.begin()
                s.command(q, on_token=feed)
                speaker.end()
            elif q.startswith("/"):
                print(yellow("Unknown command.") + "\n" + CANDIDATE_HELP)
            else:
                speaker.begin()
                s.answer(q, on_token=feed)
                speaker.end()
    finally:
        speaker.stop()


# ---------------------------------------------------------------- live mode
# Spoken commands: a short utterance on its own, e.g. "short version", "go deeper".
VOICE_COMMANDS = [
    (re.compile(r"^(short|shorter|short version|give me the short version|summari[sz]e( that)?|tldr)$"), "/short"),
    (re.compile(r"^(deeper|go deeper|more detail|more details|elaborate|can you elaborate)$"), "/deep"),
    (re.compile(r"^(notes|coach notes|coaching notes|key points|hint)$"), "/notes"),
    (re.compile(r"^(next|follow ups?|followups?|what should i ask next|next questions?)$"), "/next"),
    (re.compile(r"^(new interview|reset|start over|new session)$"), "/new"),
    (re.compile(r"^(stop|end( the)? interview|quit|exit|that'?s all|thank you that'?s all)$"), "/quit"),
]


def voice_command(text):
    t = re.sub(r"[^a-z' ]", "", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if len(t) > 40:
        return None
    for rx, cmd in VOICE_COMMANDS:
        if rx.match(t):
            return cmd
    return None


class Speaker:
    """Reads answers aloud with macOS `say`, sentence by sentence AS they stream in,
    so speech starts about a second after the question. A new question cuts it off."""

    BOUNDARY = re.compile(r"(?<=[.!?:;])(?<![0-9]\.)\s+|\n+")

    default_rate = 190

    def __init__(self, enabled, voice=None, rate=None):
        import queue
        import threading
        self.enabled = enabled and sys.platform == "darwin"
        self.voice, self.rate = voice, rate or Speaker.default_rate
        self.proc, self.buf, self.in_code, self.gen = None, "", False, 0
        self.q = queue.Queue()
        self.lock = threading.Lock()
        if self.enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        import subprocess
        while True:
            gen, text = self.q.get()
            if gen != self.gen:
                continue                       # stale sentence from a cut-off answer
            args = ["say", "-r", str(self.rate)] + (["-v", self.voice] if self.voice else [])
            with self.lock:
                if gen != self.gen:
                    continue
                p = self.proc = subprocess.Popen(args + [text])
            p.wait()

    def stop(self):
        if not self.enabled:
            return
        with self.lock:
            self.gen += 1
            self.buf, self.in_code = "", False
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
            self.proc = None

    def begin(self):
        self.stop()

    def _emit(self, text):
        text = re.sub(r"[*_`#>|]", "", text)
        text = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", text, flags=re.M).strip()
        if re.search(r"[A-Za-z0-9]", text):
            self.q.put((self.gen, text))

    def feed(self, piece):
        if not self.enabled:
            return
        self.buf += piece
        # drop fenced code: say it once instead of reading symbols aloud
        while "```" in self.buf:
            before, _, after = self.buf.partition("```")
            if not self.in_code:
                self._emit(before)
                self._emit("I'll put the code on screen.")
            self.in_code = not self.in_code
            self.buf = after
        if self.in_code:
            self.buf = self.buf[-3:]           # keep a tail in case a fence is split
            return
        parts = self.BOUNDARY.split(self.buf)
        if len(parts) > 1:
            for sentence in parts[:-1]:
                self._emit(sentence)
            self.buf = parts[-1]
        elif len(self.buf) > 120:
            # long sentence: start speaking at a natural pause rather than waiting
            cut = max(self.buf.rfind(", "), self.buf.rfind(" — "), self.buf.rfind(" - "))
            if cut > 40:
                self._emit(self.buf[:cut + 1])
                self.buf = self.buf[cut + 1:]

    def end(self):
        if self.enabled and not self.in_code:
            self._emit(self.buf)
        self.buf = ""

    def say(self, text):
        self.begin()
        self.feed(text)
        self.end()


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def new_text(processed, current):
    """What was added since `processed`. Handles appends, edits and a cleared file."""
    if current.startswith(processed):
        return current[len(processed):]
    n = 0
    for a, b in zip(processed, current):
        if a != b:
            break
        n += 1
    return current[n:]


def live(llm, sections, path, pause, speak, voice, from_start, clear, style="full"):
    s = CandidateSession(llm, sections, style)
    llm.warm(system=s.system)
    speaker = Speaker(speak, voice)
    feed = speaker.feed
    path = os.path.abspath(path)
    if clear or not os.path.exists(path):
        open(path, "w", encoding="utf-8").close()
    s.banner("Live interview")
    print(f"Watching {bold(path)}")
    print(dim(f"Dictate or type a question into that file. When it stops changing for "
              f"{pause:g}s (longer if it doesn't end in ? . or !), the candidate answers.\n"
              "Say these on their own to control it: 'short version', 'go deeper', 'notes', "
              "'next questions', 'new interview', 'end interview'.  Ctrl-C to stop."
              + ("  Answers are read aloud." if speaker.enabled else "")))

    processed = "" if from_start else read_text(path)
    if processed.strip() and not from_start:
        print(dim("(Ignoring text already in the file; use --from-start to answer it.)"))
    last_seen, last_change = processed, time.time()
    print(cyan("\nListening..."))
    try:
        while True:
            time.sleep(0.3)
            current = read_text(path)
            now = time.time()
            if current != last_seen:
                last_seen, last_change = current, now
                if speaker.enabled and new_text(processed, current).strip():
                    speaker.stop()          # interviewer is talking again
                continue
            if current == processed:
                continue
            delta = new_text(processed, current)
            if not delta.strip():           # only deletions or whitespace
                processed = current
                continue
            finished = delta.rstrip().endswith(("?", ".", "!"))
            if now - last_change < (pause if finished else pause * 2):
                continue

            processed = current
            q = " ".join(delta.split())
            cmd = voice_command(q)
            print("\n" + cyan("Interviewer: ") + q)
            if cmd == "/quit":
                break
            speaker.begin()
            if cmd == "/new":
                s.reset()
            elif cmd:
                s.command(cmd, on_token=feed)
            else:
                s.answer(q, on_token=feed)
            speaker.end()
            # anything dictated while the model was answering is picked up next loop
            last_seen = processed
            print(cyan("\nListening..."))
    except KeyboardInterrupt:
        pass
    speaker.stop()
    print("\nInterview ended.")


def stats(sections):
    progress = load_progress()
    by_topic = {}
    for s in sections:
        e = progress.get(s["id"])
        t = by_topic.setdefault(s["topic"], {"total": 0, "seen": 0, "scores": []})
        t["total"] += 1
        if e and e["scores"]:
            t["seen"] += 1
            t["scores"].append(sum(e["scores"]) / len(e["scores"]))
    print(bold("\nProgress by topic"))
    for topic, t in sorted(by_topic.items()):
        avg = f"{sum(t['scores'])/len(t['scores']):.1f}" if t["scores"] else "  -"
        print(f"  {topic:38s} seen {t['seen']:3d}/{t['total']:<3d}  avg {avg}")
    weak = []
    for s in sections:
        e = progress.get(s["id"])
        if e and e["scores"]:
            weak.append((sum(e["scores"]) / len(e["scores"]), s))
    weak.sort(key=lambda x: x[0])
    if weak:
        print(bold("\nWeakest sections"))
        for avg, s in weak[:8]:
            print(f"  {avg:4.1f}  {s['topic']} › {s['title']}")


def main():
    ap = argparse.ArgumentParser(description="interview-sim: local interview simulator")
    ap.add_argument("mode", nargs="?", choices=["quiz", "ask", "candidate", "live", "stats"])
    ap.add_argument("--role", metavar="ROLE",
                    help="target job: a preset (" + ", ".join(ROLES) + ") or a job "
                         "description in quotes (default: COACH_ROLE, else role.md, else general)")
    ap.add_argument("--topic", help="keyword to filter sections, e.g. iceberg, kafka, spark")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    ap.add_argument("--file", default=os.path.join(HERE, "questions.txt"),
                    help="live mode: file your dictation app writes questions into")
    ap.add_argument("--pause", type=float, default=1.0,
                    help="live mode: seconds without changes that end a question (default 1.0)")
    ap.add_argument("--speak", action="store_true",
                    help="candidate/live: read answers aloud as they stream (macOS say)")
    ap.add_argument("--voice", help="voice for --speak, e.g. Samantha, Daniel")
    ap.add_argument("--rate", type=int, default=190, help="speaking rate for --speak (words/min)")
    ap.add_argument("--style", choices=["short", "full", "deep"], default="full",
                    help="candidate/live answer length: short (~30s, fastest), full, deep")
    ap.add_argument("--from-start", action="store_true",
                    help="live mode: also answer text already in the file")
    ap.add_argument("--clear", action="store_true", help="live mode: empty the file before starting")
    args = ap.parse_args()
    set_role(args.role)

    sections = load_sections() + catalog_sections()
    Speaker.default_rate = args.rate
    mode = args.mode
    if mode == "stats":
        return stats(sections)

    llm = Ollama(args.model)
    llm.check()

    if not mode:
        print(bold("interview-sim") + dim(f"  ({len(sections)} sections loaded)"))
        print("  1. Quiz me (it interviews you and grades your answers)\n"
              "  2. I'm the interviewer (it answers as a strong candidate)\n"
              "  3. Live interview (it answers questions as you dictate them into a file)\n"
              "  4. Ask questions (tutor mode)\n"
              "  5. Progress stats")
        choice = input("Choose 1-5: ").strip()
        mode = {"1": "quiz", "2": "candidate", "3": "live", "4": "ask",
                "5": "stats"}.get(choice, "quiz")
        if mode == "stats":
            return stats(sections)
        if mode == "quiz" and not args.topic:
            args.topic = choose_topic(sections)

    try:
        if mode == "quiz":
            quiz(llm, sections, args.topic)
        elif mode == "candidate":
            candidate(llm, sections, args.speak, args.voice, args.style)
        elif mode == "live":
            live(llm, sections, args.file, args.pause, args.speak, args.voice,
                 args.from_start, args.clear, args.style)
        else:
            ask(llm, sections)
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
