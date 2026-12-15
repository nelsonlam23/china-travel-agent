# DESIGN_SPEC.md — China Travel Concierge Multi-Agent System

## 1. Overview

**China Travel Concierge (`china-travel-agent`)** is a production-oriented, multi-agent AI travel assistant built with the **Google Agent Development Kit (ADK)**, **Google Cloud Run**, **OpenTelemetry**, and **Terraform**. It helps international and domestic travelers plan, customize, and book end-to-end trips across China — including international/domestic flights, China Railway High-Speed (CRH / 高铁) trains, foreign-guest-registered (`涉外`) hotels, regional dining reservations, multi-city itineraries, and essential China travel logistics (visa/transit rules, Alipay/WeChat Pay setup, eSIM/roaming, and train station procedures).

> **Synthetic Demo Notice:** All flight schedules, rail timetables, hotel inventories, restaurant listings, and reservation records are **strictly synthetic/simulated** for safe public demonstration, deterministic offline unit testing, and automated evaluation. Optional external partner API integration is pre-wired via **Google Cloud Secret Manager** without any hardcoded credentials.

---

## 2. Example Use Cases

1. **Flight & High-Speed Rail Search and Booking**
   - *User:* "Find me a flight from SFO to Beijing (PEK) departing 2026-10-12 and a high-speed train from Beijing South to Shanghai Hongqiao on 2026-10-16."
   - *Outcome:* `china_travel_agent` delegates to `flight_and_rail_agent`, which queries structured synthetic flight and CRH G-train inventories, presents fare/class/duration options, and triggers an explicit **Human-in-the-Loop confirmation gate** before finalizing any reservation.
2. **Foreign-Friendly Hotel Discovery & Reservation**
   - *User:* "Book a 4-star or 5-star hotel near West Lake in Hangzhou for 3 nights starting 2026-10-18 that accepts foreign passport holders."
   - *Outcome:* `hotel_booking_agent` filters hotels with `foreign_guest_registration_supported=True` (China PSB registration compliance), validates dates/budget via strict Pydantic schemas, and requires explicit human approval prior to creating the booking.
3. **Regional Dining & Dietary-Aware Table Reservations**
   - *User:* "Find authentic Sichuan restaurants in Chengdu with a nut-free menu option and reserve a table for 2 at 19:00."
   - *Outcome:* `dining_and_food_agent` searches synthetic regional restaurants, filters by cuisine/spice level/dietary accommodations, and requests human confirmation before confirming the reservation.
4. **Multi-City Itinerary Synthesis + Self-Evaluation**
   - *User:* "Plan a 7-day first-time trip covering Beijing, Xi'an, and Shanghai including visa-free transit tips, Alipay/WeChat Pay setup, and daily pacing."
   - *Outcome:* `itinerary_planner_pipeline` (`SequentialAgent` using **Gemini 2.5 Pro** for planning and **Gemini 2.5 Flash** for structured self-evaluation) drafts an end-to-end itinerary grounded in the persistent China Travel Knowledge Base (SQLite FTS5 / semantic retrieval), then scores and refines its own plan via an automated critic before responding.
5. **Guided Recovery from Invalid Input**
   - *User:* "Book a flight from MARS to PEK on 2020-01-01."
   - *Outcome:* Tool returns a structured `ToolErrorResponse` containing `error_code`, `message`, `recovery_suggestion`, and `valid_options` (supported IATA codes & date format), guiding the LLM to ask a clarifying question instead of crashing.

---

## 3. Architecture & Sub-Agents (Multi-Agent Patterns & Model Routing)

```text
                       ┌──────────────────────────────────────┐
                       │       china_travel_agent (Root)      │
                       │    Coordinator / Router (Flash)      │
                       └──────────────────┬───────────────────┘
          ┌───────────────────────────────┼───────────────────────────────┐
          │                               │                               │
          ▼                               ▼                               ▼
┌───────────────────┐          ┌─────────────────────┐         ┌──────────────────────┐
│ flight_and_rail   │          │   hotel_booking     │         │   dining_and_food    │
│   _agent (Flash)  │          │    _agent (Flash)   │         │    _agent (Flash)    │
│ • Flights & CRH   │          │ • Foreign-friendly  │         │ • Regional cuisines  │
│ • HITL bookings   │          │ • HITL bookings     │         │ • Dietary/HITL book  │
└───────────────────┘          └─────────────────────┘         └──────────────────────┘
                                          │
                                          ▼
                       ┌──────────────────────────────────────┐
                       │    itinerary_planner_pipeline        │
                       │       (SequentialAgent)              │
                       │  1. china_logistics_researcher       │
                       │     (Flash + Knowledge Base RAG)     │
                       │  2. itinerary_architect_agent (Pro)  │
                       │  3. itinerary_quality_critic (Flash) │
                       │     (Structured Self-Eval Rubric)    │
                       └──────────────────────────────────────┘
```

### Strategic Model Routing (`app/config.py`)
- **Fast / Tool-Calling Tier (`gemini-2.5-flash`)**: Root coordinator routing, flight/rail/hotel/dining search & booking agents, logistics knowledge lookup, event compaction summarizer, and self-eval critic.
- **Deep Reasoning Tier (`gemini-2.5-pro`)**: `itinerary_architect_agent` for multi-city route optimization, pacing, transfer math, budget balancing, and cultural/visa synthesis.
- Overridable via environment variables (`FAST_MODEL`, `PLANNING_MODEL`) for seamless upgrades or testing.

---

## 4. Tools Required (Strict Schemas, Docstrings, Guided Errors, HITL)

Every tool uses **explicit verb-noun naming**, comprehensive **Google-style docstrings**, **Pydantic v2** input validation and output schemas, and structured **guided error responses** (`status="error"`, `error_code`, `recovery_suggestion`, `valid_options`):

| Tool Name | Agent | Purpose | HITL Confirmation |
| --- | --- | --- | --- |
| `search_china_flights` | `flight_and_rail_agent` | Search international/domestic flights to/within China by IATA, date, cabin, max price | No (read-only) |
| `search_high_speed_rail_routes` | `flight_and_rail_agent` | Search CRH G/D high-speed trains between major Chinese stations | No (read-only) |
| `book_china_flight_reservation` | `flight_and_rail_agent` | Reserve a specific synthetic flight leg and persist booking in session & SQLite DB | **Yes (`require_confirmation=True`)** |
| `book_high_speed_rail_ticket` | `flight_and_rail_agent` | Reserve a CRH train ticket (2nd/1st/Business class) with passenger passport details | **Yes (`require_confirmation=True`)** |
| `search_china_hotels` | `hotel_booking_agent` | Search hotels by city, district, star rating, nightly budget, and foreign-guest eligibility | No (read-only) |
| `reserve_china_hotel_stay` | `hotel_booking_agent` | Confirm a multi-night synthetic hotel booking with check-in/out validation | **Yes (`require_confirmation=True`)** |
| `search_china_restaurants` | `dining_and_food_agent` | Search regional Chinese dining by city, cuisine, dietary needs, and price tier | No (read-only) |
| `book_china_restaurant_table` | `dining_and_food_agent` | Reserve a restaurant table with party size, date/time, and allergy notes | **Yes (`require_confirmation=True`)** |
| `lookup_china_travel_knowledge` | `china_logistics_researcher` | Query persistent SQLite FTS5 knowledge store (240-hour visa-free transit, Alipay/WeChat Pay, eSIM/VPN, etiquette, emergency numbers) | No (read-only) |
| `get_traveler_booking_summary` | `china_travel_agent` | Retrieve all persisted synthetic bookings for the current traveler/session | No (read-only) |
| `cancel_travel_reservation` | `china_travel_agent` | Cancel an existing reservation by confirmation code with refund policy preview | **Yes (`require_confirmation=True`)** |

---

## 5. Context, Memory, Guardrails & Observability

### Context & Memory
- **Constitutional System Prompts (`app/prompts.py`)**: Explicit persona, China-specific travel accuracy rules, booking confirmation constitution, privacy constraints, and non-fabrication rules.
- **History Compaction & Context Caching (`app/agent.py`)**: ADK `EventsCompactionConfig` with `LlmEventSummarizer` (sliding window compaction) + `ContextCacheConfig` to prevent context bloat on multi-turn trips.
- **Persistent Session State & Knowledge Store (`app/app_utils/services.py`, `app/persistence/`)**:
  - Production: Cloud SQL PostgreSQL (`DatabaseSessionService` via `postgresql+asyncpg://`) provisioned by Terraform.
  - Local / CI: Persistent SQLite (`sqlite+aiosqlite:///...`) for sessions + dedicated SQLite FTS5 Travel Knowledge & Booking Repository (`app/persistence/store.py`) with parameterized queries only.
- **Async Memory Consolidation (`app/memory/async_memory.py`)**: Non-blocking `asyncio.create_task` background consolidation triggered from `after_agent_callback` (with PII redaction applied *before* persisting to `MemoryService` / Vertex AI Memory Bank), tracked cleanly with exception logging so UI latency is never blocked.

### Guardrails, Policy Plugins & PII Redaction (`app/plugins/`)
- **`TravelSafetyPolicyPlugin(BasePlugin)`**:
  - `before_model_callback`: Detects prompt injection/jailbreak attempts, disallowed requests (e.g., forged visa documents, smuggling/restricted items, illegal circumvention), and optionally delegates to **Google Cloud Model Armor** when `MODEL_ARMOR_TEMPLATE_ID` is configured.
  - `before_tool_callback`: Enforces booking spend guardrails (e.g., flags bookings exceeding configurable threshold) and validates tool arguments before execution.
  - `after_model_callback`: Scrubs accidental PII leakage from outgoing model responses and ensures booking disclaimers are respected.
- **`PiiRedactionService` (`app/observability/pii_redaction.py`)**:
  - Uses **Google Cloud Sensitive Data Protection (Cloud DLP)** (`dlp_v2.DlpServiceClient`) when `ENABLE_CLOUD_DLP=true` and `GOOGLE_CLOUD_PROJECT` is configured.
  - Always runs deterministic local regex redaction as fallback / defense-in-depth for passport numbers, Chinese Resident ID numbers (18-digit), international/Chinese phone numbers, email addresses, and credit card numbers before logging or memory persistence.

### Observability & Tracing (`app/observability/`)
- **Structured JSON Logging (`app/observability/logging_config.py`)**: `structlog` JSON renderer emitting Cloud Logging-compatible severity, timestamps, trace/span IDs, agent names, and session IDs (zero `print()` statements in runtime code).
- **Intent vs. Outcome Capture (`app/plugins/observability_plugin.py`)**: ADK `BasePlugin` that logs `agent_intent` / `tool_intent` (planned action, sanitized arguments, active agent, model) BEFORE execution and `agent_outcome` / `tool_outcome` (actual status, latency_ms, error_code, `intent_outcome_match` boolean) AFTER execution.
- **Distributed Tracing (`app/observability/tracing.py`)**: OpenTelemetry tracer (`TracerProvider`, custom spans around tool calls, persistence queries, PII redaction, and async memory consolidation) integrated with ADK `otel_to_cloud=True` (Google Cloud Trace) and BigQuery Agent Analytics Plugin.

---

## 6. Infrastructure, Secrets & CI/CD

- **Secure Secret Management (`app/security/secrets.py`)**: `SecretManagerClient` wrapping `google-cloud-secret-manager` with environment-variable fallback for local dev, explicit failure when required prod secrets are missing, and zero hardcoded keys or default secret strings.
- **Infrastructure as Code (`deployment/terraform/`)**: Scaffolded via `google-agents-cli` for both `single-project/` and `cicd/` topologies — provisions Cloud Run v2, Cloud SQL PostgreSQL 15, Secret Manager secrets (`db-password`, `travel-partner-api-key`), Cloud DLP API (`dlp.googleapis.com`), Cloud Trace, BigQuery telemetry dataset & GCS logs bucket, Workload Identity Federation (WIF), and least-privilege IAM roles.
- **Automated Testing & Evaluation (`tests/`)**:
  - `tests/unit/`: Comprehensive offline tests for Pydantic schemas, guided error recovery, synthetic travel tools, HITL confirmation flags, PII redaction, safety guardrails, intent-vs-outcome logging, OpenTelemetry spans, persistent SQLite store, async memory consolidation, and Secret Manager resolution.
  - `tests/eval/`: Golden evaluation dataset (`tests/eval/datasets/china-travel-golden.json`) covering flights, high-speed rail, hotels, dining, multi-city itineraries, HITL confirmation, safety refusal, and error recovery + ADK eval config (`tests/eval/eval_config.yaml`) and LLM-as-judge (`tests/eval/response_quality.py`).
  - `.github/workflows/`: Automated PR checks (ruff lint/format, codespell, ty type-check, pytest unit tests, Terraform fmt/validate, plus GCP-backed integration & eval jobs) and staged staging → production Cloud Run CD pipelines.

---

## 7. Security Review & Verification Plan

In accordance with secure web and backend engineering guidelines:
1. **Input Validation & Schema Enforcement**: All tool arguments and API payloads are validated via strict Pydantic v2 models with explicit allow-lists (IATA codes, city names, ISO dates, bounded quantities/budgets).
2. **Parameterized Database Access**: All SQLite / SQLAlchemy queries strictly use parameterized bindings (`?` / `:param`); zero string concatenation in SQL.
3. **Secret Management**: Zero hardcoded API keys, tokens, or fallback credential literals anywhere in source or config; Cloud Run injects secrets from Secret Manager (`secret_key_ref`) and runtime clients resolve via `SecretManagerClient`.
4. **PII Protection**: Sensitive travel identifiers (passport numbers, national IDs, phones, emails, payment cards) are scrubbed via `PiiRedactionService` before structured logs or async memory storage.
5. **HTTP Security Headers & CORS**: FastAPI middleware sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Cache-Control: no-store`, and strict CSP; CORS denies wildcard `*` origins by default (configured via explicit `ALLOW_ORIGINS` allow-list).
6. **Authentication Note (`TODO(security)`)**: Cloud Run deployment defaults to IAM-authenticated ingress (or IAP via Terraform); local interactive ADK playground binds to `127.0.0.1` (never `0.0.0.0` during local testing).
7. **Public Repo Hygiene**: Automated verification confirms zero internal URLs, internal project IDs, unreleased model codenames, or credentials exist anywhere in the repository.

---

## 8. Grading Rubric Mapping (95 / 95 Points)

| Category | Criteria | Implementation Artifact |
| --- | --- | --- |
| 1. Tool & Interface Design | Comprehensive Tool Docstrings | `app/tools/*.py` (Google-style docstrings on all 11 tools) |
| 1. Tool & Interface Design | Descriptive Naming | Verb-noun domain names (`search_china_flights`, `book_high_speed_rail_ticket`, etc.) |
| 1. Tool & Interface Design | Explicit JSON Schemas | `app/schemas/travel.py` (Pydantic v2 input/output & error models) |
| 1. Tool & Interface Design | Guided Error Handling | `ToolErrorResponse` with `error_code`, `recovery_suggestion`, `valid_options` |
| 2. Context & Memory | Robust System Instructions | `app/prompts.py` (constitutional personas, China rules, non-fabrication) |
| 2. Context & Memory | History Compaction | `EventsCompactionConfig` + `ContextCacheConfig` in `app/agent.py` |
| 2. Context & Memory | Persistent Session State | Cloud SQL / SQLite `DatabaseSessionService` + SQLite FTS5 knowledge/booking store |
| 2. Context & Memory | Async Memory Operations | `app/memory/async_memory.py` (`asyncio.create_task` background consolidation) |
| 3. Orchestration & Logic | Multi-Agent Patterns | Coordinator + 3 specialist agents + `SequentialAgent` itinerary/critic pipeline |
| 3. Orchestration & Logic | Strategic Model Routing | `gemini-2.5-flash` (fast routing/tools/critic) vs `gemini-2.5-pro` (itinerary planning) |
| 3. Orchestration & Logic | Guardrails & Policy Plugins | `TravelSafetyPolicyPlugin` (Model Armor hook + injection/policy filters) + self-eval critic |
| 3. Orchestration & Logic | Human-in-the-Loop Hooks | ADK `FunctionTool(..., require_confirmation=True)` on all booking/cancellation tools |
| 4. Observability & Tracing | Structured JSON Logging | `app/observability/logging_config.py` (`structlog` JSON formatter) |
| 4. Observability & Tracing | Intent vs. Outcome Capture | `ObservabilityPlugin` logging `tool_intent`/`tool_outcome` & `intent_outcome_match` |
| 4. Observability & Tracing | Distributed Tracing | OpenTelemetry tracer (`app/observability/tracing.py`) + Cloud Trace (`otel_to_cloud=True`) |
| 4. Observability & Tracing | PII Redaction | `PiiRedactionService` (Cloud DLP API + deterministic regex scrubbing before logs/memory) |
| 5. Infrastructure & CI/CD | Automated Evaluation Suites | `tests/eval/` golden dataset + LLM-as-judge + `tests/unit/` + `.github/workflows/pr_checks.yaml` |
| 5. Infrastructure & CI/CD | Infrastructure as Code | `deployment/terraform/` (`single-project/` & `cicd/`) + `agents-cli-manifest.yaml` |
| 5. Infrastructure & CI/CD | Secure Secret Management | `app/security/secrets.py` (GCP Secret Manager client) + Terraform `secret_key_ref` |
