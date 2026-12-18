# rag/mcp_hub.py
# One client for every Model Context Protocol (MCP) server the app talks to.
#
# The agents never call Tavily, Google, Canvas or Notion APIs directly. They call tools on MCP servers
# listed in mcp_servers.json (or the file named by MCP_CONFIG):
#
#   web_search       Tavily's MCP server              tavily_search
#   google_drive     Google's Drive MCP server         search_files, read_file_content
#   google_calendar  Google's Calendar MCP server      list_events, create_event
#   canvas           a Canvas LMS MCP server           canvas_list_courses, canvas_list_files, canvas_get_file
#   notion           Notion's MCP server               notion-search / notion-fetch (or the local server's API-*)
#
# Swapping a provider (say Brave instead of Tavily) is a config change, not a code change.
#
# Config format (the same shape Claude Desktop and Cursor use, plus two keys of our own):
#   {"servers": {"<name>": {
#        "transport": "stdio", "command": "npx", "args": [...], "env": {"KEY": "${KEY}"}      # local process
#     or "transport": "streamable_http", "url": "https://...", "headers": {"Authorization": "Bearer ${TOKEN}"},
#        "requires": ["KEY"],        # the server is skipped (not an error) until these are set
#        "allow": ["tool", ...]      # optional: the only tools the app may call on this server
#   }}}
# "${NAME}" is replaced from the environment; "${google_access_token}" is a fresh Google OAuth token
# (rag/google_auth.py), so an hour-long token never goes stale in a long-running API process.
#
# MCP's Python SDK is async; the rest of the app (LangGraph nodes, FastAPI sync routes) is sync. The hub
# runs one event loop on a background thread, keeps one open session per server (a stdio server is
# started once, not per call) and exposes plain blocking methods.

import asyncio
import json
import os
import re
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import timedelta

CONFIG_PATH = os.getenv("MCP_CONFIG", "mcp_servers.json")
CALL_TIMEOUT = float(os.getenv("MCP_TIMEOUT", "60"))
CONNECT_TIMEOUT = float(os.getenv("MCP_CONNECT_TIMEOUT", "30"))

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MCPError(RuntimeError):
    """A server is not configured, a tool is not allowed, or a tool call failed."""


@dataclass
class ServerConfig:
    name: str
    transport: str = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    requires: list[str] = field(default_factory=list)
    allow: list[str] | None = None
    description: str = ""

    def missing(self) -> list[str]:
        """Settings this server needs that are not set yet."""
        return [k for k in self.requires if not _setting(k)]


def _setting(name: str) -> str | None:
    if name == "google_access_token":
        from rag.google_auth import google_configured

        return "yes" if google_configured() else None
    return os.getenv(name) or None


def _expand(value: str) -> str:
    def sub(m):
        name = m.group(1)
        if name == "google_access_token":
            from rag.google_auth import google_access_token

            return google_access_token()
        return os.getenv(name, "")

    return _VAR.sub(sub, value)


def load_config(path: str | None = None) -> dict[str, ServerConfig]:
    path = path or CONFIG_PATH
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    servers = raw.get("servers", raw.get("mcpServers", {}))
    out = {}
    for name, spec in servers.items():
        spec = dict(spec)
        if "transport" not in spec:
            spec["transport"] = "streamable_http" if "url" in spec else "stdio"
        known = ServerConfig.__dataclass_fields__
        out[name] = ServerConfig(name=name, **{k: v for k, v in spec.items() if k in known and k != "name"})
    return out


def parse_result(result) -> object:
    """An MCP CallToolResult -> structured content when the server sends it, else JSON parsed from the text
    blocks, else the text itself. Errors reported by the tool raise MCPError."""
    texts = [getattr(c, "text", "") for c in (result.content or []) if getattr(c, "type", "") == "text"]
    if result.isError:
        raise MCPError(" ".join(texts) or "tool call failed")
    structured = getattr(result, "structuredContent", None)
    if structured:
        # FastMCP wraps non-object returns as {"result": ...}
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    text = "\n".join(texts)
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


class MCPHub:
    def __init__(self, servers: dict[str, ServerConfig] | None = None, config_path: str | None = None):
        self.servers = load_config(config_path) if servers is None else servers
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-hub", daemon=True)
        self._thread.start()
        self._sessions: dict[str, object] = {}
        self._stacks: dict[str, tuple] = {}   # name -> (stop event, owner task)
        self._tools: dict[str, list] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # ---------------------------------------------------------------- plumbing
    def _run(self, coro, timeout: float | None = None):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout or CALL_TIMEOUT + 30)

    def available(self, server: str) -> bool:
        cfg = self.servers.get(server)
        return cfg is not None and not cfg.missing()

    async def _connect(self, cfg: ServerConfig, stack: AsyncExitStack):
        from mcp import ClientSession

        if cfg.transport == "stdio":
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            env = {**os.environ, **{k: _expand(v) for k, v in cfg.env.items()}}
            params = StdioServerParameters(command=cfg.command, args=[_expand(a) for a in cfg.args], env=env)
            read, write = await stack.enter_async_context(stdio_client(params))
        elif cfg.transport in ("streamable_http", "http"):
            from mcp.client.streamable_http import streamablehttp_client

            headers = {k: _expand(v) for k, v in cfg.headers.items()}
            read, write, _ = await stack.enter_async_context(streamablehttp_client(_expand(cfg.url), headers=headers))
        else:
            raise MCPError(f"Unknown transport {cfg.transport!r} for MCP server {cfg.name!r}")
        session = await stack.enter_async_context(
            ClientSession(read, write, read_timeout_seconds=timedelta(seconds=CALL_TIMEOUT)))
        await session.initialize()
        return session

    async def _serve(self, cfg: ServerConfig, ready: asyncio.Future, stop: asyncio.Event):
        """Owns one server connection for its whole life. The SDK's transports are anyio context managers,
        which must be entered and exited by the same task, so one task opens, holds and closes each."""
        try:
            async with AsyncExitStack() as stack:
                session = await self._connect(cfg, stack)
                ready.set_result(session)
                await stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else MCPError(str(exc)))
            elif not isinstance(exc, (Exception, asyncio.CancelledError)):
                raise

    async def _open(self, name: str):
        cfg = self.servers.get(name)
        if cfg is None:
            raise MCPError(f"MCP server {name!r} is not in {CONFIG_PATH}")
        if cfg.missing():
            raise MCPError(f"MCP server {name!r} needs {', '.join(cfg.missing())} (see docs/MCP.md)")
        ready, stop = self._loop.create_future(), asyncio.Event()
        task = asyncio.ensure_future(self._serve(cfg, ready, stop))
        try:
            session = await asyncio.wait_for(asyncio.shield(ready), CONNECT_TIMEOUT)
        except Exception as exc:
            stop.set()
            task.cancel()
            hint = " (a wrong or expired token on an HTTP server shows up as a timeout)" \
                if isinstance(exc, TimeoutError) or "Timed out" in str(exc) else ""
            raise MCPError(f"Could not start MCP server {name!r}: {exc or type(exc).__name__}{hint}") from exc
        self._sessions[name], self._stacks[name] = session, (stop, task)
        return session

    async def _session(self, name: str):
        lock = self._locks.setdefault(name, asyncio.Lock())
        async with lock:
            return self._sessions.get(name) or await self._open(name)

    async def _drop(self, name: str):
        self._sessions.pop(name, None)
        self._tools.pop(name, None)
        handle = self._stacks.pop(name, None)
        if handle is not None:
            stop, task = handle
            stop.set()
            try:
                await asyncio.wait_for(task, 10)
            except BaseException:  # the server may already be gone
                task.cancel()

    # ---------------------------------------------------------------- public API
    def list_tools(self, server: str) -> list:
        """Tools the server offers (mcp.types.Tool), filtered by the server's allow list."""
        async def go():
            if server not in self._tools:
                session = await self._session(server)
                tools, cursor = [], None
                while True:
                    page = await session.list_tools(cursor) if cursor else await session.list_tools()
                    tools += page.tools
                    cursor = page.nextCursor
                    if not cursor:
                        break
                self._tools[server] = tools
            allow = self.servers[server].allow
            return [t for t in self._tools[server] if allow is None or t.name in allow]

        return self._run(go())

    def tool_names(self, server: str) -> set[str]:
        return {t.name for t in self.list_tools(server)}

    def call(self, server: str, tool: str, arguments: dict | None = None) -> object:
        """Call one tool and return its parsed result (see parse_result). Reconnects once if the session died."""
        cfg = self.servers.get(server)
        if cfg is not None and cfg.allow is not None and tool not in cfg.allow:
            raise MCPError(f"Tool {tool!r} on {server!r} is not in its allow list")

        async def go():
            for attempt in (1, 2):
                session = await self._session(server)
                try:
                    result = await session.call_tool(tool, arguments or {})
                    return parse_result(result)
                except MCPError:
                    raise
                except Exception as exc:  # broken pipe, expired HTTP session, ...
                    await self._drop(server)
                    if attempt == 2:
                        raise MCPError(f"{server}.{tool} failed: {exc}") from exc

        return self._run(go())

    def status(self) -> list[dict]:
        """Which servers are configured, which are ready, and the tools of the ready ones."""
        out = []
        for name, cfg in self.servers.items():
            row = {"name": name, "transport": cfg.transport, "description": cfg.description,
                   "missing": cfg.missing(), "ready": False, "tools": []}
            if not row["missing"]:
                try:
                    row["tools"] = sorted(t.name for t in self.list_tools(name))
                    row["ready"] = True
                except Exception as exc:
                    row["error"] = str(exc)
            out.append(row)
        return out

    def close(self):
        async def go():
            for name in list(self._sessions):
                await self._drop(name)

        try:
            self._run(go(), timeout=15)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)


_hub: MCPHub | None = None
_hub_lock = threading.Lock()


def get_hub() -> MCPHub:
    """Process-wide hub, created on first use from mcp_servers.json."""
    global _hub
    with _hub_lock:
        if _hub is None:
            _hub = MCPHub()
        return _hub


def set_hub(hub: MCPHub | None):
    """Swap the process-wide hub (tests)."""
    global _hub
    with _hub_lock:
        _hub = hub
