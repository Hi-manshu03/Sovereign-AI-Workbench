"""Minimal Streamlit interface for the local Ollama API."""

import os

import httpx
import streamlit as st

API_URL = os.getenv("SIH_API_URL", "http://127.0.0.1:8000")

st.set_page_title("Sovereign AI Workbench")
st.title("Sovereign AI Workbench")
st.caption("Local inference through Ollama")

with st.sidebar:
    st.subheader("Service status")
    try:
        with httpx.Client(timeout=5.0) as client:
            health = client.get(f"{API_URL}/health")
            health.raise_for_status()
        st.success("Connected to local workbench")
    except httpx.HTTPError:
        st.error("Workbench API unavailable")

st.subheader("Local MCP tools")

try:
    with httpx.Client(timeout=10.0) as client:
        tools_response = client.get(f"{API_URL}/mcp/tools")
        tools_response.raise_for_status()
    tool_names = [tool["name"] for tool in tools_response.json()["tools"]]
    selected_tool = st.selectbox("Tool", tool_names)

    if selected_tool == "add_numbers":
        left = st.number_input("A", value=2, step=1)
        right = st.number_input("B", value=3, step=1)
        arguments = {"a": int(left), "b": int(right)}
    else:
        arguments = {}

    if st.button("Run MCP tool"):
        with httpx.Client(timeout=30.0) as client:
            result = client.post(
                f"{API_URL}/mcp/tools/{selected_tool}/call",
                json={"arguments": arguments},
            )
            result.raise_for_status()
        st.json(result.json())
except httpx.HTTPError:
    st.info("MCP tools unavailable until the Workbench API is running.")

st.subheader("Task routing")
routing_prompt = st.text_input("Text to classify")
if st.button("Classify and route"):
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.post(
                f"{API_URL}/ml/classify",
                json={"text": routing_prompt},
            )
            response.raise_for_status()
        routing = response.json()
        st.write(f"Task: **{routing['label']}**")
        st.write(f"Routed model: **{routing['model']}**")
    except httpx.HTTPError as exc:
        st.error(f"Routing failed: {exc}")

st.subheader("Documents and RAG")
uploaded = st.file_uploader(
    "Upload a local document",
    type=["txt", "pdf", "docx", "xlsx"],
)
if uploaded is not None and st.button("Ingest document"):
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{API_URL}/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
            )
            response.raise_for_status()
        st.success("Document ingested")
        st.json(response.json())
    except httpx.HTTPError as exc:
        st.error(f"Document upload failed: {exc}")

rag_query = st.text_input("Search ingested documents")
if st.button("Search local documents"):
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{API_URL}/rag/search",
                json={"query": rag_query, "limit": 3},
            )
            response.raise_for_status()
        st.json(response.json()["results"])
    except httpx.HTTPError as exc:
        st.error(f"Document search failed: {exc}")

st.subheader("Document export")
export_title = st.text_input("Export title", value="Industrial Report")
export_format = st.selectbox("Export format", ["docx", "xlsx", "pdf", "pptx"])
export_content = st.text_area("Export content", height=120)
if st.button("Generate document"):
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{API_URL}/documents/export/{export_format}",
                json={"title": export_title, "content": export_content},
            )
            response.raise_for_status()
        st.download_button(
            "Download generated document",
            data=response.content,
            file_name=f"{export_title.replace(' ', '_')}.{export_format}",
        )
    except httpx.HTTPError as exc:
        st.error(f"Document generation failed: {exc}")

prompt = st.text_area("Prompt", height=180)

if st.button("Send", type="primary", disabled=not prompt.strip()):
    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{API_URL}/chat",
                json={"prompt": prompt},
            )
            response.raise_for_status()
        result = response.json()
        st.success(f"{result['model']} - {result['latency_ms']} ms")
        st.markdown(result["response"])
    except httpx.HTTPError as exc:
        detail = "Workbench request failed."
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                detail = exc.response.json().get("detail", detail)
            except ValueError:
                pass
        st.error(detail)
    except ValueError:
        st.error("The workbench returned an invalid response.")
