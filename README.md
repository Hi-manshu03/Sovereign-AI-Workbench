# SIH 26117 — Sovereign Agentic AI Workbench

**Project Status:** Integrated local demonstration; not production-ready
**Primary Objective:** Local-first, secure and modular Agentic AI Workbench
**Runtime:** Python 3.12 + Ollama
**Protocol:** Model Context Protocol (MCP)

---

## 1. Project Overview

The Sovereign Agentic AI Workbench is a local-first AI platform designed to support confidential industrial workflows.

The platform aims to combine local language models, supervised machine learning, agent orchestration, MCP-based tool integration, retrieval-augmented generation (RAG), document understanding and controlled tool execution.

The primary objective is to enable users to interact with local AI capabilities while maintaining control over their data, models, tools and execution environment.

## 2. Core Objectives

- Support local LLM inference.
- Classify user tasks using supervised machine learning.
- Route requests to suitable local AI capabilities.
- Execute tools through an agent orchestration layer.
- Integrate local tools using MCP.
- Process and retrieve information from local documents.
- Support document analysis and generation.
- Maintain security, auditability and controlled execution.
- Prefer local processing; network isolation and data-sovereignty claims require separate verification.

## 3. Proposed System Architecture

The platform will contain the following logical components:

1. **Frontend:** User interaction and workspace management.
2. **Backend:** API services, validation and application coordination.
3. **Supervised ML:** Task classification and prediction.
4. **Local Model Runtime:** Ollama-based model inference.
5. **Model Router:** Capability-based model selection.
6. **Agent Engine:** Planning, orchestration, execution and verification.
7. **MCP Integration:** Discovery and invocation of local tools.
8. **RAG Pipeline:** Local document ingestion and TF-IDF retrieval.
9. **Document Processing:** Text extraction from supported office and text formats; OCR is not implemented.
10. **Tool Layer:** Controlled data processing and file generation.
11. **Security Layer:** Authentication, authorization, validation and audit logging.
12. **Testing and Monitoring:** Quality, performance and reliability evaluation.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Local model runtime | Ollama |
| General model candidate | Qwen3 8B |
| Additional model candidate | Llama 3.1 8B |
| Backend | FastAPI |
| Frontend | Streamlit |
| Supervised ML | Scikit-learn |
| Data processing | NumPy, Pandas |
| Tool protocol | MCP Python SDK |
| Database | SQLite |
| Document processing | PyMuPDF, python-docx, openpyxl |
| Testing | Pytest |
| Code quality | Ruff |
| Version control | Git |

Technology selections remain subject to compatibility, performance and hardware testing.

## 5. Repository Structure

```text
SIH26117/
│
├── .venv/
│
├── backend/
│   └── app/
│       ├── api/
│       ├── core/
│       ├── services/
│       ├── database/
│       └── schemas/
│
├── frontend/
│
├── ml/
│   ├── dataset/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   └── models/
│
├── ai_models/
│
├── agent/
│   ├── planner/
│   ├── executor/
│   ├── router/
│   └── verifier/
│
├── mcp_server/
│   └── first_server.py
│
├── mcp_client/
│
├── rag/
│   ├── ingestion/
│   ├── retrieval/
│   └── embeddings/
│
├── multimodal/
│   └── ocr/
│
├── tools/
│   ├── python/
│   ├── filesystem/
│   └── documents/
│
├── security/
├── tests/
│   ├── unit/
│   └── integration/
├── docs/
│   ├── architecture/
│   ├── api/
│   ├── security/
│   └── testing/
├── deployment/
│
├── AGENTS.md
├── README.md
├── requirements.txt
├── requirements-lock.txt
└── .env.example
```

The directory map includes both implemented code and planned placeholders. The working API, UI, classifier, agent, MCP client and persistent TF-IDF RAG components are described below; empty/planned directories do not imply implemented features.

## 6. Development Environment Setup

### Prerequisites

- Windows 11
- Python 3.12
- Git
- Ollama
- Node.js and npm for MCP development tooling
- Visual Studio Code

### Clone or open the repository

Open the SIH26117 repository in VS Code.

### Create a virtual environment

```powershell
python -m venv .venv
```

### Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Verify dependency compatibility

```powershell
python -m pip check
```

### Check local models

```powershell
ollama list
```

### Configure inference timeouts

Set `INFERENCE_TIMEOUT_SECONDS` in both the backend and Streamlit process
environments (default: 600; valid range: greater than 0 and at most 3600). It
controls the Ollama generation read timeout and the frontend's base API wait.
The frontend waits an additional `API_TIMEOUT_GRACE_SECONDS` (default: 60) for
agent orchestration and for FastAPI to return its timeout or inference error.
If a deployment adds a reverse proxy, configure its request timeout to exceed
the frontend API wait.

## 7. Local MCP Development

The project includes an initial MCP server prototype.

Permitted MCP tools:

- `get_project_info` — return Workbench project information.
- `get_system_status` — check FastAPI and Ollama status and report the configured model.
- `list_indexed_documents` — list metadata from the existing document API.
- `search_knowledge_base` — search passages through the existing RAG API.
- `classify_task` — classify a request through the existing supervised ML API.
- `add_numbers` — developer test tool; not an industrial capability.

The MCP process calls the existing FastAPI endpoints. Configure its loopback
backend URL with `BACKEND_API_URL` (default: `http://127.0.0.1:8000`); non-loopback
targets are rejected.

Start the prototype using:

```powershell
.\.venv\Scripts\python.exe -m mcp_server.first_server
```

The server uses STDIO transport and can be inspected through MCP Inspector.

The application client discovers the tools and argument schemas over STDIO, filters
discovery through a server-side allowlist, validates calls, and records discovery and
execution outcomes in the SQLite audit log.

Run MCP unit and STDIO integration tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_mcp_server.py tests\unit\test_mcp_client.py tests\unit\test_mcp_api.py tests\integration\test_mcp_live.py -q
```

### Persistent document knowledge (RAG)

The backend accepts TXT, PDF, DOCX and XLSX documents. Extracted text, metadata and
chunks are stored in the configured local SQLite database (`DATABASE_URL`); uploaded
source files are stored under `LOCAL_DATA_DIR/uploads`. Metadata includes a SHA-256
content hash, byte size, extracted text length, chunk count, timestamp and processing
status. Failed validation or extraction does not create a completed document record.

At backend startup, the retrieval service loads stored chunks and reconstructs a
TF-IDF index. The index is cached in memory and invalidated when this process ingests
a document. Retrieval uses TF-IDF vectors and cosine similarity; it does not use
semantic embedding models. The Streamlit document panel lists indexed files, displays
retrieved excerpts and source identifiers, and can submit document questions to the
central agent. The Knowledge Retrieval page can also create bar or line charts from
explicitly labelled numeric values in retrieved passages. Chart points retain their
source references; conflicting values, incomparable units, or insufficient
measurements prevent chart generation. A local Ollama explanation is shown only when
its numeric values match the extracted measurements. Retrieved document text is
marked as untrusted context.

PDF text extraction is supported; scanned-PDF OCR is not implemented. SQLite and the
uploaded files remain local according to configured paths, but network egress and
complete data-sovereignty claims have not been independently verified.

Run the RAG tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_documents.py tests\integration\test_rag_persistence.py -q
```

## 8. Security and Data Sovereignty

The system is designed around local-first processing.

Security requirements include:

- Local processing of confidential information.
- Restricted network access.
- Input and output validation.
- Controlled filesystem access.
- Permission-based tool execution.
- Secure handling of credentials.
- Audit logging of sensitive operations.
- Isolation of potentially unsafe code execution.

Offline operation and network egress controls must be independently tested before making a data-sovereignty claim.

## 9. Classifier Dataset and Evaluation

The supervised task classifier uses `ml/dataset/tasks.csv`, a project-authored synthetic
seed dataset of 48 short prompts: 12 examples each for `general_question`,
`document_analysis`, `knowledge_retrieval` and `coding_data_analysis`. No external or
MRPL-supplied source is documented for these examples.

Training uses TF-IDF word n-grams and `LinearSVC`, with a stratified 75/25 split
(36 training and 12 test examples; `random_state=42`). The checked-in evaluation
reports 58.33% accuracy and approximately 0.506 macro F1 on that small holdout. The
split has no exact duplicate prompts; a character n-gram similarity check found a
maximum train/test cosine similarity of 0.3446, which is a heuristic and not proof
that all forms of leakage are absent. Re-running the split and training procedure
reproduced the saved test metrics. These results are preliminary and should not be
treated as industrial validation.

Classifier examples are separate from documents ingested into RAG. The Ollama model
weights are pre-trained local models; this project does not fine-tune an LLM. No
image classifier, scanned-PDF OCR, P&ID understanding or multimodal evaluation is
implemented. RAG accepts TXT, text-based PDF, DOCX and XLSX.

## 10. Testing and Quality Assurance

The project will use:

- Pytest for automated tests.
- Ruff for code quality and linting.
- Integration tests for module communication.
- MCP Inspector for MCP tool discovery and invocation.
- End-to-end testing for complete workflows.
- Resource and performance evaluation for local models.

Generated code must not be considered complete until its acceptance criteria have been tested.

## 11. Development Status

| Component | Current status |
|---|---|
| FastAPI backend | Implemented |
| Streamlit frontend | Implemented |
| Supervised ML classifier | Implemented; small synthetic dataset and preliminary evaluation |
| Agent orchestration | Implemented; coordinates classifier, router, RAG, MCP and Ollama |
| MCP STDIO integration | Six permitted tools backed by existing APIs, explicit allowlist and SQLite audit log |
| Persistent TF-IDF RAG | Implemented; SQLite persistence and process-restart retrieval verified |
| Document ingestion | TXT, PDF, DOCX and XLSX text extraction |
| Document export | DOCX, XLSX, PDF and PPTX |
| OCR | Not implemented |
| P&ID/image understanding | Not implemented |
| End-to-end workflow | Verified with a synthetic TXT inspection report; local Ollama inference is hardware-dependent |
| Offline/network isolation | Not verified |
| Production security/readiness | Not claimed |

## 12. Engineering Principles

1. Build modular and maintainable software.
2. Prefer local inference for confidential workflows.
3. Keep architectural decisions documented.
4. Validate every external and internal interface.
5. Apply least-privilege security.
6. Test each module before integration.
7. Maintain reproducible dependencies.
8. Use Git checkpoints for working milestones.
9. Avoid unnecessary dependencies and abstractions.
10. Prioritize verified functionality over untested features.

## 13. Project Goal

Deliver a functional, locally executable and demonstrable Sovereign Agentic AI Workbench with modular architecture, controlled tool execution, local model inference, document intelligence and measurable security and reliability.

**All production capabilities must be demonstrated through implementation and testing rather than assumed from the architecture.**