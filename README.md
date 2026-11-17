# SIH 26117 — Sovereign Agentic AI Workbench

**Project Status:** Initial Development  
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
- Demonstrate offline operation and data sovereignty.

## 3. Proposed System Architecture

The platform will contain the following logical components:

1. **Frontend:** User interaction and workspace management.
2. **Backend:** API services, validation and application coordination.
3. **Supervised ML:** Task classification and prediction.
4. **Local Model Runtime:** Ollama-based model inference.
5. **Model Router:** Capability-based model selection.
6. **Agent Engine:** Planning, orchestration, execution and verification.
7. **MCP Integration:** Discovery and invocation of local tools.
8. **RAG Pipeline:** Document ingestion, embeddings and retrieval.
9. **OCR and Document Processing:** Extraction and understanding of documents.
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

These directories establish the modular foundation; most application capabilities remain unimplemented. The existing MCP server is preserved.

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

## 7. Local MCP Development

The project includes an initial MCP server prototype.

Current demonstration tools:

- `add_numbers`
- `get_project_info`

Start the prototype using:

```powershell
python mcp_server/first_server.py
```

The server uses STDIO transport and can be inspected through MCP Inspector.

The current prototype establishes the basic local MCP tool integration. Production tools, permission enforcement, client orchestration and application integration remain future implementation tasks.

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

## 9. Testing and Quality Assurance

The project will use:

- Pytest for automated tests.
- Ruff for code quality and linting.
- Integration tests for module communication.
- MCP Inspector for MCP tool discovery and invocation.
- End-to-end testing for complete workflows.
- Resource and performance evaluation for local models.

Generated code must not be considered complete until its acceptance criteria have been tested.

## 10. Development Status

| Component | Current status |
|---|---|
| Python environment | Set up |
| Virtual environment | Set up |
| Ollama installation | Set up |
| Local model downloads | Present |
| MCP SDK | Installed |
| MCP demonstration server | Implemented |
| MCP Inspector connection | Verified |
| MCP demonstration tools | Execution verified |
| Project-wide instructions | Drafted |
| Dependency configuration | Prepared |
| FastAPI backend | Pending |
| Streamlit frontend | Pending |
| Supervised ML classifier | Pending |
| Agent orchestration | Pending |
| RAG and OCR | Pending |
| Security integration | Pending |
| End-to-end system | Pending |

## 11. Engineering Principles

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

## 12. Project Goal

Deliver a functional, locally executable and demonstrable Sovereign Agentic AI Workbench with modular architecture, controlled tool execution, local model inference, document intelligence and measurable security and reliability.

**All production capabilities must be demonstrated through implementation and testing rather than assumed from the architecture.**