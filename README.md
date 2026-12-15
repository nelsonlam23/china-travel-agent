# China Travel Concierge (`china-travel-agent`)

A production-oriented, multi-agent AI travel concierge for planning and booking trips across China — covering international & domestic flights, China Railway High-Speed (CRH / 高铁) tickets, foreign-guest-registered (`涉外`) hotels, regional dining with allergy/dietary awareness, and China travel logistics (240-hour visa-free transit, Alipay/WeChat Pay, eSIM/maps, and PSB hotel registration).

Built with the **Google Agent Development Kit (ADK)**, **FastAPI**, **A2A Protocol**, **OpenTelemetry**, **Google Cloud Run**, and **Terraform** (scaffolded with `google-agents-cli`).

> **Synthetic Demo Notice:** All flight schedules, CRH train timetables, hotel inventories, restaurant listings, and confirmation codes in this repository are **strictly synthetic/simulated**. No real tickets are issued, no real payments are processed, and no real credentials or sensitive data are stored.

---

## Architecture

```mermaid
flowchart TD
    User([Traveler]) --> FastAPI["FastAPI + ADK + A2A Server<br/>SecurityHeadersMiddleware + OTel Cloud Trace"]
    FastAPI --> Guard["TravelSafetyPolicyPlugin<br/>Prompt Injection + Policy + Model Armor + PII Scrub"]
    Guard --> Obs["AgentObservabilityPlugin<br/>Structured JSON Intent vs. Outcome + OTel Spans"]
    Obs --> Root["china_travel_agent (Coordinator)<br/>Model: gemini-2.5-flash<br/>Compaction + Context Cache + Resumability"]

    Root --> FR["flight_and_rail_agent (Flash)<br/>Flights & CRH High-Speed Rail<br/>HITL Confirmation on Bookings"]
    Root --> HTL["hotel_booking_agent (Flash)<br/>Foreign-Friendly (涉外) Hotels<br/>HITL Confirmation on Reservations"]
    Root --> DINE["dining_and_food_agent (Flash)<br/>Regional Cuisine & Allergies<br/>HITL Confirmation on Tables"]
    Root --> SEQ["itinerary_planner_pipeline (SequentialAgent)"]

    SEQ --> S1["1. china_logistics_researcher (Flash)<br/>SQLite FTS5 Knowledge Base"]
    S1 --> S2["2. itinerary_architect_agent (Pro)<br/>Deep Multi-City Route Planning"]
    S2 --> S3["3. itinerary_quality_critic (Flash)<br/>Structured Pydantic Self-Eval"]
    S3 --> S4["4. itinerary_finalizer_agent (Flash)<br/>Traveler-Ready Plan"]

    Root -.->|"after_agent_callback (non-blocking asyncio.create_task)"| MEM["AsyncMemoryConsolidator<br/>PII Redaction -> MemoryService & SQLite"]
    Root --> DB["Persistent Sessions & Bookings<br/>Cloud SQL PostgreSQL (Prod) / SQLite (Local)"]
    Root --> GSM["SecretManagerClient<br/>GCP Secret Manager (Zero Hardcoded Keys)"]
```

---

## AgentOps Capabilities

| Area | Implemented Capability | Key Modules |
| --- | --- | --- |
| **Tool & Interface Design** | Verb-noun tool names, comprehensive Google-style docstrings, strict Pydantic v2 input/output schemas, guided `ToolErrorResponse` recovery hints | `app/tools/*.py`, `app/schemas/travel.py` |
| **Context & Memory** | Constitutional prompts, `EventsCompactionConfig` (`LlmEventSummarizer`), `ContextCacheConfig`, persistent `DatabaseSessionService` (Cloud SQL / SQLite) + SQLite FTS5 travel KB, non-blocking `asyncio.create_task` memory consolidation | `app/prompts.py`, `app/agent.py`, `app/persistence/store.py`, `app/memory/async_memory.py` |
| **Orchestration & Logic** | Coordinator + 3 specialist agents + 4-stage `SequentialAgent` with automated self-evaluation critic, strategic Flash (`gemini-2.5-flash`) / Pro (`gemini-2.5-pro`) routing, `TravelSafetyPolicyPlugin` (Model Armor + injection/policy filters), ADK HITL `require_confirmation=True` + `ResumabilityConfig` | `app/sub_agents/specialists.py`, `app/plugins/safety_policy_plugin.py`, `app/tools/*.py` |
| **Observability & Tracing** | Structured JSON logging (`StructuredJsonFormatter`) with Cloud Logging trace correlation, explicit **Intent vs. Outcome** capture (`tool_intent`/`tool_outcome`, `intent_outcome_match`), OpenTelemetry distributed tracing (`CloudTraceSpanExporter` + `otel_to_cloud=True`), active PII redaction (Cloud DLP + deterministic regex scrubbing) | `app/observability/*.py`, `app/plugins/observability_plugin.py` |
| **Infrastructure & CI/CD** | Deterministic unit test suite, ADK golden evaluation dataset + LLM-as-judge (`tests/eval/`), Terraform IaC (`single-project/` & `cicd/`), `SecretManagerClient` (zero hardcoded secrets), GitHub Actions PR lint/test/Terraform validate + staging/prod CD workflows | `tests/`, `deployment/terraform/`, `app/security/secrets.py`, `.github/workflows/` |

---

## Project Structure

```text
china-travel-agent/
├── app/
│   ├── agent.py                        # Root coordinator & ADK App assembly
│   ├── config.py                       # Typed Pydantic settings & model routing tiers
│   ├── fast_api_app.py                 # FastAPI + ADK + A2A + SecurityHeadersMiddleware
│   ├── prompts.py                      # Constitutional system instructions
│   ├── app_utils/                      # Persistent session/memory/artifact & A2A wiring
│   ├── data/catalog.py                 # Strictly synthetic China travel catalog
│   ├── memory/async_memory.py          # Non-blocking background memory consolidation
│   ├── observability/                  # JSON logging, OpenTelemetry tracing, PII redaction
│   ├── persistence/store.py            # Parameterized SQLite bookings + FTS5 knowledge base
│   ├── plugins/                        # TravelSafetyPolicyPlugin & AgentObservabilityPlugin
│   ├── schemas/travel.py               # Strict Pydantic v2 input/output/error/critic models
│   ├── security/secrets.py             # Google Cloud Secret Manager client
│   ├── sub_agents/specialists.py       # Flight/Rail, Hotel, Dining & Sequential Itinerary pipeline
│   └── tools/                          # 11 domain tools (5 HITL confirmation-gated)
├── deployment/terraform/
│   ├── single-project/                 # Cloud Run, Cloud SQL, Secret Manager, DLP, Telemetry
│   └── cicd/                           # Multi-env Staging/Prod + WIF + GitHub Actions IaC
├── .github/workflows/                  # PR lint/test/Terraform validate, Staging & Prod CD
├── tests/
│   ├── unit/                           # Deterministic offline unit & security tests
│   ├── integration/                    # ADK Runner & FastAPI/A2A E2E tests
│   ├── eval/                           # Golden China travel eval dataset + LLM-as-judge
│   └── load_test/                      # Locust load testing suite
├── DESIGN_SPEC.md                      # Detailed architecture & security verification plan
├── Dockerfile                          # Non-root Python 3.12 + uv Cloud Run container
├── agents-cli-manifest.yaml            # google-agents-cli project manifest
└── pyproject.toml                      # Dependencies, Ruff, Ty, Codespell, Pytest config
```

---

## Quick Start

### Prerequisites
- Python 3.11–3.13 & [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [`google-agents-cli`](https://pypi.org/project/google-agents-cli/): `uv tool install google-agents-cli`
- (Optional, for cloud deployment) Google Cloud SDK (`gcloud`) & Terraform >= 1.11

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/<your-username>/china-travel-agent.git
cd china-travel-agent
cp .env.example .env
uv sync --extra lint --extra eval
```

Configure `.env` with either your Vertex AI project (`GOOGLE_CLOUD_PROJECT` + `gcloud auth application-default login`) or a Google AI Studio key (`GOOGLE_GENAI_USE_VERTEXAI=false` and `GEMINI_API_KEY=...`).

### 2. Run Locally (ADK Playground or FastAPI)

```bash
# Interactive ADK web playground
agents-cli playground

# Or single CLI prompt
agents-cli run "Plan a 5-day trip to Beijing and Shanghai with high-speed rail and Alipay tips"

# Or start local FastAPI + A2A server on loopback (127.0.0.1:8000)
uv run python -m app.fast_api_app
```

---

## Testing, Linting & Evaluation

```bash
# Static quality & type checks
uv run ruff check .
uv run ruff format --check .
uv run codespell
uv run ty check

# Deterministic offline unit test suite (no LLM/cloud credentials required)
uv run pytest tests/unit -v

# ADK golden evaluation suite (requires Vertex AI ADC or GEMINI_API_KEY)
agents-cli eval run --evalset tests/eval/datasets/china-travel-golden.json
```

---

## Infrastructure as Code & Deployment

Provision single-project GCP resources (Cloud Run v2, Cloud SQL PostgreSQL 15, Secret Manager, Cloud DLP, Cloud Trace, BigQuery Telemetry, and IAM):

```bash
cd deployment/terraform/single-project
terraform init
terraform plan -var="project_id=<your-gcp-project-id>"
```

Or use `agents-cli` workflows:

```bash
# Provision single-project infra and deploy to Cloud Run
agents-cli infra single-project
agents-cli deploy

# Or provision full multi-environment GitHub Actions CI/CD with Workload Identity Federation
agents-cli infra cicd \
  --staging-project <staging-project-id> \
  --prod-project <prod-project-id> \
  --repository-name china-travel-agent
```

See [DESIGN_SPEC.md](DESIGN_SPEC.md) for the full design specification, grading rubric mapping, and security verification plan.
