"""Bohrium MCP server based on skill bundle.

This server wraps Bohrium OpenAPI capabilities from:
- paper search
- patent search
- PDF parsing
- knowledge base operations
"""

from __future__ import annotations

import json
import logging
import os
import sys
from enum import Enum
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, field_validator

API_BASE_URL = "https://openapi.dp.tech/openapi/v1"
REQUEST_TIMEOUT_SECONDS = 90.0
CHAR_LIMIT = 25_000
SUCCESS_CODES = (0, 200)

logger = logging.getLogger("bohrium_mcp")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)

mcp = FastMCP(
    "bohrium_mcp",
    instructions=(
        "Bohrium MCP: paper/patent search, PDF parsing, and knowledge base "
        "operations. Requires ACCESS_KEY or BOHRIUM_API_KEY."
    ),
)


class ResponseFormat(str, Enum):
    """Output response format."""

    MARKDOWN = "markdown"
    JSON = "json"


class DateRange(BaseModel):
    """Date range input."""

    model_config = ConfigDict(extra="forbid")

    start: str = Field(..., description="Start date in YYYY-MM-DD.")
    end: str = Field(..., description="End date in YYYY-MM-DD.")

    @field_validator("start", "end")
    @classmethod
    def _validate_date(cls, value: str) -> str:
        if len(value) != 10 or value[4] != "-" or value[7] != "-":
            raise ValueError("Date must be in YYYY-MM-DD format.")
        return value


class PaperSearchInput(BaseModel):
    """Input for paper search."""

    model_config = ConfigDict(extra="forbid")

    words: list[str] = Field(
        ...,
        description="Keywords, recommended 3-8 scientific terms.",
        min_length=1,
        max_length=20,
    )
    question: str = Field(
        ...,
        description="Natural language research question.",
        min_length=3,
        max_length=1000,
    )
    search_type: int = Field(
        5,
        description="Paper search type: 0/1/2/3/4/5.",
        ge=0,
        le=5,
    )
    start_time: str | None = Field(
        default=None,
        description="Optional start date YYYY-MM-DD.",
    )
    end_time: str | None = Field(
        default=None,
        description="Optional end date YYYY-MM-DD.",
    )
    jcr_zones: list[str] = Field(
        default_factory=list,
        description="Optional JCR zones, e.g. ['Q1', 'Q2'].",
        max_length=10,
    )
    include_dbs: list[str] = Field(
        default_factory=list,
        description="Optional databases, e.g. ['SCI'].",
        max_length=10,
    )
    page_size: int = Field(
        10,
        description="Returned result count, range 1-100.",
        ge=1,
        le=100,
    )
    response_format: ResponseFormat = Field(
        ResponseFormat.MARKDOWN,
        description="Output format: markdown or json.",
    )

    @field_validator("words")
    @classmethod
    def _validate_words(cls, words: list[str]) -> list[str]:
        cleaned = [word.strip() for word in words if word.strip()]
        if not cleaned:
            raise ValueError("words must contain at least one non-empty value.")
        return cleaned


class PatentSearchInput(BaseModel):
    """Input for patent search."""

    model_config = ConfigDict(extra="forbid")

    words: list[str] = Field(..., min_length=1, max_length=20)
    question: str = Field(..., min_length=3, max_length=1000)
    search_type: int = Field(3, ge=0, le=3)
    rerank: int = Field(1, ge=0, le=1)
    assignees: list[str] = Field(default_factory=list, max_length=20)
    examiners: list[str] = Field(default_factory=list, max_length=20)
    publication_date_range: DateRange | None = Field(default=None)
    page_size: int = Field(10, ge=1, le=100)
    response_format: ResponseFormat = Field(ResponseFormat.MARKDOWN)


class PdfParseByUrlInput(BaseModel):
    """Input for parse PDF by URL."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(..., min_length=10, max_length=4000)
    sync: bool = Field(False)
    textual: bool = Field(True)
    table: bool = Field(True)
    molecule: bool = Field(False)
    chart: bool = Field(False)
    figure: bool = Field(False)
    expression: bool = Field(True)
    equation: bool = Field(True)
    pages: list[int] = Field(default_factory=list, max_length=200)
    timeout: int = Field(1800, ge=30, le=7200)


class PdfParseByFileInput(BaseModel):
    """Input for parse PDF by local file."""

    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(..., min_length=1, max_length=5000)
    sync: bool = Field(False)
    textual: bool = Field(True)
    table: bool = Field(True)
    molecule: bool = Field(False)
    chart: bool = Field(False)
    figure: bool = Field(False)
    expression: bool = Field(True)
    equation: bool = Field(True)
    page: int = Field(
        0,
        description="Multipart mode supports one page integer only.",
        ge=0,
        le=5000,
    )
    timeout: int = Field(1800, ge=30, le=7200)


class PdfResultInput(BaseModel):
    """Input for parse result polling."""

    model_config = ConfigDict(extra="forbid")

    token: str = Field(..., min_length=8, max_length=200)
    content: bool = Field(True)
    objects: bool = Field(False)
    pages_dict: bool = Field(False)
    response_format: ResponseFormat = Field(ResponseFormat.MARKDOWN)


class KnowledgeBaseListInput(BaseModel):
    """Input for listing knowledge bases."""

    model_config = ConfigDict(extra="forbid")

    keyword: str = Field("", max_length=200)
    page_num: int = Field(1, ge=1, le=9999)
    page_size: int = Field(10, ge=1, le=100)
    response_format: ResponseFormat = Field(ResponseFormat.MARKDOWN)


class KnowledgeBaseCreateInput(BaseModel):
    """Input for creating a knowledge base."""

    model_config = ConfigDict(extra="forbid")

    knowledge_base_name: str = Field(..., min_length=1, max_length=200)
    introduction: str = Field("", max_length=4000)
    privilege: int = Field(1, ge=1, le=2)
    cover: str = Field("", max_length=1000)


class KnowledgeFileSearchInput(BaseModel):
    """Input for searching literature content in KB."""

    model_config = ConfigDict(extra="forbid")

    query_content: str = Field(..., min_length=2, max_length=1000)
    nodes_id: int = Field(..., ge=1)
    knowledge_base_id: int | None = Field(default=None, ge=1)
    response_format: ResponseFormat = Field(ResponseFormat.MARKDOWN)


def _get_access_key() -> str:
    """Get access key from environment variables."""
    key = (
        os.environ.get("ACCESS_KEY", "").strip()
        or os.environ.get("BOHRIUM_API_KEY", "").strip()
    )
    if not key:
        raise ValueError(
            "Missing ACCESS_KEY or BOHRIUM_API_KEY. "
            "Please set one of them before starting this MCP server."
        )
    return key


def _extract_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Validate Bohrium response code and return payload."""
    code = data.get("code", 0)
    if code not in SUCCESS_CODES:
        message = data.get("message") or data.get("msg") or "Unknown error."
        raise ValueError(f"Bohrium API error (code={code}): {message}")
    return data


def _truncate_text(text: str) -> str:
    """Limit response size for MCP context safety."""
    if len(text) <= CHAR_LIMIT:
        return text
    return text[:CHAR_LIMIT] + "\n\n...[truncated]..."


def _json_or_markdown(
    payload: dict[str, Any],
    markdown_builder: callable,
    response_format: ResponseFormat,
) -> str:
    """Return JSON string or markdown by desired format."""
    if response_format == ResponseFormat.JSON:
        return _truncate_text(
            json.dumps(payload, ensure_ascii=False, indent=2)
        )
    return _truncate_text(markdown_builder(payload))


async def _request_json(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call Bohrium OpenAPI with JSON request."""
    key = _get_access_key()
    url = f"{API_BASE_URL}{path}"
    headers = {"accessKey": key, "Content-Type": "application/json"}
    query = dict(params or {})

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        resp = await client.request(
            method=method,
            url=url,
            json=json_body,
            params=query,
            headers=headers,
        )
        resp.raise_for_status()
        return _extract_payload(resp.json())


async def _request_file_upload(
    path: str,
    *,
    file_path: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    """Call Bohrium OpenAPI file upload endpoint."""
    key = _get_access_key()
    url = f"{API_BASE_URL}{path}"
    headers = {"accessKey": key}

    if not os.path.exists(file_path):
        raise ValueError(f"File does not exist: {file_path}")

    with open(file_path, "rb") as input_file:
        files = {
            "file": (os.path.basename(file_path), input_file, "application/pdf")
        }
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                url=url,
                headers=headers,
                data=fields,
                files=files,
            )
            resp.raise_for_status()
            return _extract_payload(resp.json())


def _format_paper_result(payload: dict[str, Any]) -> str:
    """Format paper search output to markdown."""
    papers = payload.get("data", []) or []
    lines = [f"Found {len(papers)} papers."]
    for idx, paper in enumerate(papers, start=1):
        title = paper.get("enName") or paper.get("zhName") or "Untitled"
        doi = paper.get("doi") or ""
        date = paper.get("coverDateStart") or "N/A"
        journal = paper.get("publicationEnName") or "N/A"
        citations = paper.get("citationNums") or 0
        lines.append(f"{idx}. {title}")
        lines.append(f"   - DOI: {doi or 'N/A'}")
        lines.append(f"   - Date: {date}")
        lines.append(f"   - Journal: {journal}")
        lines.append(f"   - Citations: {citations}")
    return "\n".join(lines)


def _format_patent_result(payload: dict[str, Any]) -> str:
    """Format patent search output to markdown."""
    patents = payload.get("data", []) or []
    lines = [f"Found {len(patents)} patents."]
    for idx, patent in enumerate(patents, start=1):
        title_obj = patent.get("title", {}) or {}
        title = (
            title_obj.get("enName")
            or title_obj.get("zhName")
            or title_obj.get("originName")
            or "Untitled"
        )
        patent_id = patent.get("patentId") or "N/A"
        status = patent.get("status") or "N/A"
        year = patent.get("publicationYear") or "N/A"
        assignees = ", ".join(patent.get("assignees", [])[:3]) or "N/A"
        lines.append(f"{idx}. {title}")
        lines.append(f"   - Patent ID: {patent_id}")
        lines.append(f"   - Status: {status}, Publication Year: {year}")
        lines.append(f"   - Assignees: {assignees}")
    return "\n".join(lines)


def _format_parse_submit(payload: dict[str, Any]) -> str:
    """Format parse submission output."""
    token = payload.get("token", "")
    status = payload.get("status", "undefined")
    created = payload.get("created_time", "")
    lines = [
        "PDF parse task submitted.",
        f"- token: {token}",
        f"- status: {status}",
    ]
    if created:
        lines.append(f"- created_time: {created}")
    return "\n".join(lines)


def _format_parse_result(payload: dict[str, Any]) -> str:
    """Format parse polling output."""
    status = payload.get("status", "unknown")
    token = payload.get("token", "")
    content = payload.get("content", "")
    lines = [
        "PDF parse result:",
        f"- token: {token}",
        f"- status: {status}",
        f"- lang: {payload.get('lang', 'N/A')}",
    ]
    if status == "success":
        lines.append(f"- content_length: {len(content)}")
        if content:
            preview = content[:500].replace("\n", " ")
            lines.append(f"- content_preview: {preview}")
    else:
        lines.append(
            f"- progress: page {payload.get('proc_page', 0)}"
            f"/{payload.get('total_page', 0)}"
        )
    return "\n".join(lines)


def _format_kb_list(payload: dict[str, Any]) -> str:
    """Format knowledge base list output."""
    data = payload.get("data", {}) or {}
    kb_list = data.get("list", []) or []
    lines = [
        "Knowledge base list:",
        f"- total: {data.get('total', len(kb_list))}",
    ]
    for idx, kb in enumerate(kb_list, start=1):
        lines.append(
            f"{idx}. [{kb.get('id')}] {kb.get('name', '')} "
            f"(nodeId={kb.get('nodeId')}, privilege={kb.get('privilege')})"
        )
    return "\n".join(lines)


def _format_kb_file_search(payload: dict[str, Any]) -> str:
    """Format knowledge base file search output."""
    data = payload.get("data", {}) or {}
    files = data.get("Files", []) or []
    lines = [
        f"Found {data.get('total', len(files))} matched snippets.",
    ]
    for idx, item in enumerate(files, start=1):
        snippet = (item.get("content", "") or "").replace("\n", " ")
        lines.append(
            f"{idx}. [{item.get('userResourceId')}] {item.get('fileName', '')}"
        )
        lines.append(f"   - snippet: {snippet[:200]}")
    return "\n".join(lines)


def _render_error(error: Exception) -> str:
    """Render user friendly error."""
    if isinstance(error, ValueError):
        return f"Error: {error}"
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        if code == 401:
            return (
                "Error: Unauthorized (401). Check ACCESS_KEY and permission."
            )
        if code == 429:
            return "Error: Too many requests (429). Please retry later."
        return f"Error: HTTP {code}. {error}"
    if isinstance(error, httpx.TimeoutException):
        return (
            "Error: Request timeout. Try smaller page size or retry later."
        )
    return f"Error: {type(error).__name__}: {error}"


@mcp.tool(
    name="bohrium_search_papers",
    annotations={
        "title": "Search papers with Bohrium RAG",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def bohrium_search_papers(params: PaperSearchInput) -> str:
    """Search English papers through Bohrium paper RAG endpoint."""
    try:
        payload: dict[str, Any] = {
            "words": params.words,
            "question": params.question,
            "type": params.search_type,
            "pageSize": params.page_size,
        }
        if params.start_time:
            payload["startTime"] = params.start_time
        if params.end_time:
            payload["endTime"] = params.end_time
        if params.jcr_zones:
            payload["jcrZones"] = params.jcr_zones
        if params.include_dbs:
            payload["includeDbs"] = params.include_dbs

        data = await _request_json(
            "POST",
            "/paper/rag/pass/keyword",
            json_body=payload,
        )
        return _json_or_markdown(
            data,
            _format_paper_result,
            params.response_format,
        )
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_search_patents",
    annotations={
        "title": "Search patents with Bohrium RAG",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def bohrium_search_patents(params: PatentSearchInput) -> str:
    """Search patents through Bohrium patent RAG endpoint."""
    try:
        payload: dict[str, Any] = {
            "words": params.words,
            "question": params.question,
            "type": params.search_type,
            "rerank": params.rerank,
            "assignees": params.assignees,
            "examiners": params.examiners,
            "pageSize": params.page_size,
        }
        if params.publication_date_range:
            payload["publicationDateRange"] = (
                params.publication_date_range.model_dump()
            )

        data = await _request_json(
            "POST",
            "/paper/rag/pass/patent",
            json_body=payload,
        )
        return _json_or_markdown(
            data,
            _format_patent_result,
            params.response_format,
        )
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_parse_pdf_by_url",
    annotations={
        "title": "Submit PDF parse task by URL",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def bohrium_parse_pdf_by_url(params: PdfParseByUrlInput) -> str:
    """Submit PDF parsing task by URL."""
    try:
        payload: dict[str, Any] = {
            "url": params.url,
            "sync": params.sync,
            "textual": params.textual,
            "table": params.table,
            "molecule": params.molecule,
            "chart": params.chart,
            "figure": params.figure,
            "expression": params.expression,
            "equation": params.equation,
            "timeout": params.timeout,
        }
        if params.pages:
            payload["pages"] = params.pages

        data = await _request_json(
            "POST",
            "/parse/trigger-url-async",
            json_body=payload,
        )
        return _format_parse_submit(data)
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_parse_pdf_by_file",
    annotations={
        "title": "Submit PDF parse task by file",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def bohrium_parse_pdf_by_file(params: PdfParseByFileInput) -> str:
    """Submit PDF parsing task by uploading a local PDF."""
    try:
        fields = {
            "sync": str(params.sync).lower(),
            "textual": str(params.textual).lower(),
            "table": str(params.table).lower(),
            "molecule": str(params.molecule).lower(),
            "chart": str(params.chart).lower(),
            "figure": str(params.figure).lower(),
            "expression": str(params.expression).lower(),
            "equation": str(params.equation).lower(),
            "pages": str(params.page),
            "timeout": str(params.timeout),
        }
        data = await _request_file_upload(
            "/parse/trigger-file-async",
            file_path=params.file_path,
            fields=fields,
        )
        return _format_parse_submit(data)
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_get_pdf_parse_result",
    annotations={
        "title": "Get PDF parse result by token",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def bohrium_get_pdf_parse_result(params: PdfResultInput) -> str:
    """Get PDF parse result using token."""
    try:
        payload = {
            "token": params.token,
            "content": params.content,
            "objects": params.objects,
            "pages_dict": params.pages_dict,
        }
        data = await _request_json(
            "POST",
            "/parse/get-result",
            json_body=payload,
        )
        return _json_or_markdown(
            data,
            _format_parse_result,
            params.response_format,
        )
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_list_knowledge_bases",
    annotations={
        "title": "List my knowledge bases",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def bohrium_list_knowledge_bases(
    params: KnowledgeBaseListInput,
) -> str:
    """List current user's knowledge bases."""
    try:
        data = await _request_json(
            "GET",
            "/knowledge/knowledge_base/list",
            params={
                "keyword": params.keyword,
                "pageNum": params.page_num,
                "pageSize": params.page_size,
            },
        )
        return _json_or_markdown(
            data,
            _format_kb_list,
            params.response_format,
        )
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_create_knowledge_base",
    annotations={
        "title": "Create a new knowledge base",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def bohrium_create_knowledge_base(
    params: KnowledgeBaseCreateInput,
) -> str:
    """Create a new Bohrium knowledge base."""
    try:
        payload = {
            "knowledgeBaseName": params.knowledge_base_name,
            "cover": params.cover,
            "introduction": params.introduction,
            "privilege": params.privilege,
        }
        data = await _request_json(
            "POST",
            "/knowledge/knowledge_base/create",
            json_body=payload,
        )
        return _truncate_text(
            json.dumps(data, ensure_ascii=False, indent=2)
        )
    except Exception as error:
        return _render_error(error)


@mcp.tool(
    name="bohrium_search_kb_file_content",
    annotations={
        "title": "Search snippets in KB literature",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def bohrium_search_kb_file_content(
    params: KnowledgeFileSearchInput,
) -> str:
    """Search literature snippets inside a knowledge base."""
    try:
        payload: dict[str, Any] = {
            "queryContent": params.query_content,
            "nodesId": params.nodes_id,
        }
        if params.knowledge_base_id is not None:
            payload["knowledgeBaseId"] = params.knowledge_base_id

        data = await _request_json(
            "POST",
            "/knowledge/file/search",
            json_body=payload,
        )
        return _json_or_markdown(
            data,
            _format_kb_file_search,
            params.response_format,
        )
    except Exception as error:
        return _render_error(error)


def main() -> None:
    """Run MCP server with stdio transport."""
    logger.info("Starting bohrium_mcp server...")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
