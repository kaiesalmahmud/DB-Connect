# DB-Connect (connectDB)

Ask questions about a PostgreSQL database in plain English. DB-Connect is a multipage
[Streamlit](https://streamlit.io) app that wraps a LangChain SQL agent around OpenAI's GPT-4:
the agent reads the schema, writes a read-only SQL query, runs it, and answers in natural
language. A second GPT-3.5 call explains the logic of the query in a sentence or two so
non-technical users can trust the result.

It was built in 2023 for AD-IQ's internal data (daily screen play logs and the accounts
ledger) and also has general-purpose pages for any Postgres database, chatting with PDFs, and
a plain chatbot.

## Pages

| Page | What it does | Data source |
|---|---|---|
| **Home** | Landing page; pick a tool in the sidebar. | – |
| **anyDB** | Connect to any PostgreSQL database from a form, optionally upload a text file describing the database (added to the agent's prompt), then ask questions. Shows the answer and a short explanation of the query. | Any Postgres |
| **anyDOC** | Upload one or more PDFs, split them into chunks, embed them with OpenAI embeddings into an in-memory FAISS index, and chat with them (conversational retrieval with memory). | Your PDFs |
| **basicChat** | Minimal LLM chatbot with conversation memory kept in Streamlit session state. | – |
| **dailyLogDB** | Q&A over the AD-IQ `dailyLog` table (per-shop screen play time, start/end, efficiency). Answer plus explanation. | Local `ReportDB` |
| **dailyLogChat** | Chat-style version of dailyLogDB that streams the agent's reasoning steps. | Local `ReportDB` |
| **accountsDB** | Q&A over the AD-IQ cash ledger (`ledger` table: cash in/out, cost categories, vendors). The prompt lists known values of key columns so the agent can match them. | Hosted accounts DB |
| **accountsChat** | Chat-style version of accountsDB. | Hosted accounts DB |
| **adiq-report** | Not LLM-based. Pick a date and it runs a set of SQL queries on the live AD-IQ database and builds a per-zone daily report (shops opened, efficiency vs. a 10-hour target, under-performing shops, opening times before 10 AM / 10–11 AM / after 11 AM). The report can be downloaded as CSV. | Live AD-IQ DB |

All SQL agent prompts tell the model not to run DML (`INSERT`, `UPDATE`, `DELETE`, `DROP`).
That is a prompt instruction, not a guarantee, so connect with a **read-only database user**.

## How it works

```
question ──► LangChain SQL agent (GPT-4, OpenAI functions)
               │  sql_db_list_tables → sql_db_schema → sql_db_query
               ▼
            PostgreSQL (SQLAlchemy + psycopg2)
               │
               ▼
answer ◄── agent final answer
explanation ◄── GPT-3.5 explains the last query, using the schema and the query output
```

The agent is built with `create_sql_agent(..., agent_type=AgentType.OPENAI_FUNCTIONS)` and a
custom prefix prompt (with example questions and queries for the AD-IQ pages). The
`*DB` pages return intermediate steps so the app can pick out the schema, the final query and
its output for the explanation step.

## Repository structure

```
DB-Connect/
├── app/                    # The Streamlit app
│   ├── Home.py             # Entry point (streamlit run app/Home.py)
│   ├── htmlTemplates.py    # Chat bubble HTML/CSS used by anyDOC
│   └── pages/              # One file per sidebar page (see table above)
│       ├── anyDB.py
│       ├── anyDOC.py
│       ├── basicChat.py
│       ├── dailyLogDB.py
│       ├── dailyLogChat.py
│       ├── accountsDB.py
│       ├── accountsChat.py
│       └── adiq-report.py
├── legacy/
│   └── withPsycopg.py      # Earlier single-page version (sidebar connection form + raw psycopg2)
├── .env.example            # All settings the app reads
├── requirements.txt
└── LICENSE                 # Apache 2.0
```

## Setup

Requires Python 3.9 to 3.11 and access to the PostgreSQL databases you want to query.

```bash
git clone https://github.com/kaiesalmahmud/DB-Connect.git
cd DB-Connect
python -m venv .venv && source .venv/bin/activate   # or: conda create -n dbconnect python=3.10
pip install -r requirements.txt

cp .env.example .env    # then fill in the values
```

The pinned versions matter: the code uses LangChain 0.0.x import paths
(`langchain.sql_database`, `langchain.agents.agent_toolkits`) and the pre-1.0 OpenAI SDK
(`openai.ChatCompletion`). Newer releases of either will break it.

### Configuration (`.env`)

| Variable | Used by | Notes |
|---|---|---|
| `OPENAI_API_KEY` | all LLM pages | Required. |
| `REPORT_DB_HOST`, `_PORT`, `_NAME`, `_USER`, `_PASSWORD` | dailyLogDB, dailyLogChat, legacy | Default to `localhost:5432/ReportDB` as `postgres`/`postgres`. |
| `ACCOUNTS_DB_HOST`, `_PORT`, `_NAME`, `_USER`, `_PASSWORD` | accountsDB, accountsChat | Host, user and password are required. |
| `ADIQ_DB_HOST`, `_PORT`, `_NAME`, `_USER`, `_PASSWORD` | adiq-report | Host, user and password are required. |

Pages only read the variables they need, so you can leave the AD-IQ ones empty if you only use
anyDB, anyDOC and basicChat. A page whose variables are missing will show a `KeyError`.

Earlier versions read the keys from `key.txt`, `pass.txt` and `adiq_db_pass.txt`; those files
are no longer used.

## Usage

```bash
streamlit run app/Home.py
```

Open http://localhost:8501 and pick a page in the sidebar.

- **anyDB**: fill in host, port, user, password and database, tick **Connect**, press
  **Process**, then type a question and press **Submit**. Optionally upload a `.txt` file
  describing tables and columns to improve answers.
- **anyDOC**: upload PDFs, press **Process**, then ask questions.
- **dailyLogDB / accountsDB**: type a question and press **Submit**. The *FAQs* expander has
  sample questions, for example "Who are the top 5 retailers for the month of May in terms of
  total play time?" or "What is the total ISP cost in May?".
- **adiq-report**: choose a date and press **Generate Daily Report**, then
  **Download Report as CSV**.

The legacy single-page app can be run with `streamlit run legacy/withPsycopg.py`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
