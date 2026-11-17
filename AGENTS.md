# SIH 26117 — Sovereign AI Workbench
## AI Coding Agent Instructions

### 1. Project Objective

Build a local-first, sovereign, agentic AI workbench for confidential industrial workflows.

The system must support local AI inference, supervised task classification, agent orchestration, MCP-based tool integration, document analysis, RAG, data processing and file generation.

The system must prioritize data sovereignty, security, modularity, reliability and maintainability.

### 2. Development Environment

- Operating System: Windows 11
- Python: 3.12
- Local model runtime: Ollama
- Current general model candidate: Qwen3 8B
- Tool integration: Official Python MCP SDK
- MCP transport: STDIO
- Backend: FastAPI
- Frontend: Streamlit
- ML: Scikit-learn
- Database: SQLite
- Testing: Pytest
- Code quality: Ruff

Verify actual installed versions before changing dependencies.

### 3. Architecture

Maintain separate modules for:

1. Frontend and user interface
2. Backend and API services
3. Supervised ML task classifier
4. Local model management and routing
5. Agent planning and orchestration
6. MCP client and local MCP servers
7. RAG and document ingestion
8. OCR and document understanding
9. Data analysis and controlled execution
10. File generation
11. Security and audit logging
12. Testing and documentation

Do not combine unrelated responsibilities into a single large module.

### 4. MCP Requirements

- Use the installed official MCP Python SDK API.
- Verify SDK compatibility before implementing MCP components.
- Keep MCP servers local.
- Use STDIO transport for initial local integrations.
- Implement tool discovery and invocation through an MCP client.
- Validate tool inputs and outputs.
- Apply explicit permission checks before executing sensitive tools.
- Do not expose local MCP servers publicly.
- Do not assume MCP itself provides authentication or authorization.

### 5. Local AI Requirements

- Use Ollama for local model inference.
- Do not introduce external LLM APIs for confidential project workflows.
- Select models based on actual hardware and performance testing.
- Avoid loading multiple large models simultaneously.
- Handle inference failures and resource limitations gracefully.
- Keep model selection configurable.

### 6. Supervised ML Requirements

Build a supervised task classifier to identify:

- General question answering
- Document analysis
- Knowledge-base retrieval
- Coding and data analysis

Evaluate appropriate classification algorithms using reproducible experiments.

Record accuracy, precision, recall, F1-score and confusion matrix.

The classifier must not independently authorize sensitive tool execution.

Unsupervised learning is outside the current implementation scope.

### 7. Security Requirements

- Process confidential documents locally.
- Validate file types, sizes and paths.
- Prevent arbitrary filesystem access.
- Restrict Python execution.
- Apply least-privilege permissions.
- Keep secrets outside source code.
- Maintain audit logs for sensitive operations.
- Never execute untrusted tool instructions automatically.
- Do not claim complete data sovereignty without testing network egress and local processing.

### 8. Coding Standards

- Use clear Python naming conventions.
- Prefer small, reusable functions.
- Use type hints.
- Add meaningful docstrings.
- Handle errors explicitly.
- Avoid duplicated logic.
- Avoid unnecessary dependencies.
- Do not introduce unnecessary abstractions.
- Keep configuration separate from application logic.

### 9. AI Coding Agent Rules

Before modifying files:

1. Inspect the existing project structure.
2. Read the relevant source files.
3. Understand existing dependencies.
4. Explain the intended changes.
5. Identify affected modules.

During implementation:

1. Modify only files required for the task.
2. Preserve working functionality.
3. Do not overwrite existing work without approval.
4. Do not silently change architectural decisions.
5. Do not install additional dependencies without explaining why.

After implementation:

1. Run relevant tests.
2. Check imports and syntax.
3. Report changed files.
4. Report test results.
5. Identify remaining limitations.
6. Suggest a Git checkpoint.

### 10. Testing and Quality Assurance

Every major module must have:

- Unit tests
- Input validation tests
- Error-handling tests
- Integration tests where applicable

Never claim a feature is complete merely because code was generated.

A feature is complete only after its acceptance criteria have been tested.

### 11. Project Management

- Work on one assigned task at a time.
- Follow the agreed project architecture.
- Prioritize a functioning integrated system over unnecessary features.
- Maintain working Git checkpoints.
- Document implementation decisions.
- Do not silently expand project scope.

### 12. Final Engineering Principle

Build a functional, secure, locally executable Sovereign AI Workbench.

Prefer verified functionality, reproducibility and maintainable engineering over impressive but untested features.