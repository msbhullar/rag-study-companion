# MCP integrations

The study companion reaches every outside service through the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). The agents call tools on MCP servers instead of hard-coding each service's API, so adding or swapping a service is a change to [`mcp_servers.json`](../mcp_servers.json), not to the agents.

| Server (`mcp_servers.json`) | MCP server used | What the app does with it | Settings |
|---|---|---|---|
| `web_search` | [Tavily MCP](https://docs.tavily.com/documentation/mcp) (`npx tavily-mcp`) | Corrective RAG's web fallback (`WEB_SEARCH_PROVIDER=mcp`) | `TAVILY_API_KEY` |
| `google_drive` | [Google Drive MCP](https://developers.google.com/workspace/guides/mcp-server-tools) (remote, `drivemcp.googleapis.com`) | Import lecture slides and notes | Google OAuth (below) |
| `google_calendar` | [Google Calendar MCP](https://developers.google.com/workspace/guides/mcp-server-tools) (remote, `calendarmcp.googleapis.com`) | Save study-plan sessions; read old and upcoming ones | Google OAuth (below) |
| `canvas` | [canvas-mcp-server](https://github.com/DMontgomery40/mcp-canvas-lms) (community, `npx`) | List courses and import course files (PDF, PPTX) | `CANVAS_DOMAIN`, `CANVAS_API_TOKEN` |
| `notion` | [Notion MCP](https://github.com/makenotion/notion-mcp-server) (`npx @notionhq/notion-mcp-server`) | Import study-notes pages | `NOTION_TOKEN` |

A server stays off until its settings are set, and the rest of the app works without any of them. `GET /mcp/status` shows which servers are ready and the tools each one offers.

## How it works

```mermaid
flowchart LR
  subgraph App
    CRAG[Corrective RAG] -->|tavily_search| HUB
    IMP[Import: /sources] -->|search_files, read_file_content<br/>canvas_list_files, canvas_get_file<br/>API-post-search, API-retrieve-page-markdown| HUB
    CAL[Planner -> calendar] -->|list_events, create_event| HUB
    AST[Course assistant] -->|any read-only tool| HUB
    HUB[MCPHub<br/>rag/mcp_hub.py]
  end
  HUB -- stdio --> T[Tavily] & C[Canvas] & N[Notion]
  HUB -- streamable HTTP + OAuth --> D[Google Drive] & G[Google Calendar]
```

- **One client for all servers** (`rag/mcp_hub.py`). Built on the official MCP Python SDK. It reads `mcp_servers.json` (same shape as Claude Desktop's config), fills in `${VARIABLES}` from `.env`, and keeps one open session per server, so a local server starts once and not on every call. The SDK is async and the app is sync (LangGraph nodes, FastAPI routes), so the hub runs its own event loop on a background thread and gives the app plain blocking calls. A dropped session is reopened once.
- **Allow lists.** Each server lists the only tools the app may call (`"allow"`). Canvas' server, for example, can also create courses and grade submissions; the app cannot reach those tools.
- **Human in the loop for writes.** Reads happen freely. The two kinds of write need a person first: imports only store the items the student picked from search results, and calendar events are created only from a preview the student approved.
- **Course assistant** (`rag/mcp_agent.py`, `POST /assistant`). A tool-calling agent that is given the read-only tools of every ready server (by the server's `readOnlyHint`, or by name). It can answer "what's due in my Canvas courses this week, and when am I studying for it?" by calling `canvas_list_assignments` and `list_events` itself. Tool results are treated as data, not instructions.

## API

| Endpoint | What it does |
|---|---|
| `GET /mcp/status` | Configured servers, which are ready, and their tools |
| `GET /sources/{drive\|canvas\|notion}/search?q=&course_id=` | What could be imported. For Canvas, no `course_id` lists your courses |
| `POST /sources/{provider}/import` `{"items": ["id", ...]}` | Fetch, chunk, embed and store the chosen items. Re-importing replaces the old chunks |
| `POST /plan/{learner}/calendar/preview` `{"days": 7, "at": "18:00", "minutes": 30, "per_day": 2}` | The study plan as sessions in free calendar slots. Nothing is written |
| `POST /plan/{learner}/calendar/save` `{"sessions": [...]}` | Create the approved sessions as calendar events |
| `GET /plan/{learner}/calendar?days_back=30&days_ahead=14` | Saved sessions: upcoming, and past ones marked done or missed |
| `POST /assistant` `{"message": "..."}` | The course assistant (needs `OPENAI_API_KEY`) |

There is also a command line for imports:

```bash
python -m rag.course_sources canvas search                   # your courses
python -m rag.course_sources canvas search slides --course 12345
python -m rag.course_sources canvas import 987654
python -m rag.course_sources drive search "lecture 3"
python -m rag.course_sources notion import <page-id>
```

### Imported material

Slides keep their slide numbers (a citation reads "Lecture 3, p. 4" for slide 4), and every chunk keeps a `url` back to the deck in Drive, the file in Canvas or the page in Notion, which the UI shows with the citation. Drive returns text for Google Slides, Docs and PDFs. Canvas files are found through MCP and then downloaded from Canvas' signed link (an MCP tool result is text, not a 50 MB file); PDF and PPTX are supported. The Canvas token is only ever sent to `CANVAS_DOMAIN`.

### Study plans on the calendar

The preview reads your calendar for the coming days and places one session per plan task at `at` (default 18:00), moving a session past any event it would overlap, up to `per_day` sessions a day. Saved events carry a tag line in their description:

```
#study-companion learner="ana" concept="backpropagation" kind="review"
```

so the app finds its own events again without its own database. History marks a past session **done** when the learner model recorded answers on that topic that day, and **missed** otherwise. Time zone: `STUDY_TIMEZONE` (default `America/Phoenix`).

## Setup

Add the settings to `.env`; each server switches on by itself. The local servers run with `npx`, so they need Node.js 20 or newer (the Docker image includes it).

### Tavily web search

1. Get an API key at [tavily.com](https://tavily.com).
2. `.env`: `TAVILY_API_KEY=tvly-...` and `WEB_SEARCH_PROVIDER=mcp`.

### Google Drive and Google Calendar

Google's MCP servers take an OAuth access token. The app keeps a refresh token and gets a fresh access token every hour.

1. In the [Google Cloud console](https://console.cloud.google.com), create a project (or use one) and enable the Drive API, the Google Calendar API, and the two MCP services. Google's [MCP setup guide](https://developers.google.com/workspace/guides/configure-mcp-servers) has a personal-mode path that does this for you; by hand it is:
   ```bash
   gcloud services enable drive.googleapis.com calendar-json.googleapis.com drivemcp.googleapis.com calendarmcp.googleapis.com
   ```
2. Set up the OAuth consent screen (External, add yourself as a test user) and create an OAuth client ID of type **Desktop app**. If Google asks whether the client is for an AI agent, say yes.
3. `.env`: `GOOGLE_CLIENT_ID=...` and `GOOGLE_CLIENT_SECRET=...`
4. Run `python -m rag.google_auth login`, sign in, and paste the `GOOGLE_REFRESH_TOKEN=...` line it prints into `.env`.

Scopes asked for: read-only Drive, calendar events, and the calendar list. For a quick test without step 4, `GOOGLE_ACCESS_TOKEN=<token>` also works, until it expires an hour later.

### Canvas LMS

1. In Canvas: **Account → Settings → + New Access Token**. (Some schools turn this off for students; then ask your Canvas admin.)
2. `.env`: `CANVAS_DOMAIN=canvas.asu.edu` (your school's Canvas host) and `CANVAS_API_TOKEN=...`

The token has your permissions in Canvas, so keep it out of git. The app's allow list only lets it read courses, files, modules and assignments.

### Notion

1. Create an internal integration at [notion.so/profile/integrations](https://www.notion.so/profile/integrations) with read content access, and copy its token.
2. In Notion, open each page or parent page to import → **⋯ → Connections** → add the integration.
3. `.env`: `NOTION_TOKEN=ntn_...`

Notion now recommends its hosted server (`https://mcp.notion.com/mcp`, OAuth sign-in). The importer works with either: it uses `notion-search` / `notion-fetch` when the server offers them and the local server's `API-post-search` / `API-retrieve-page-markdown` otherwise. Hosted servers that need an interactive OAuth sign-in aren't wired up in this app yet.

### Swapping a server

Any MCP server can replace one in `mcp_servers.json`, as long as it offers the same tools. For web search, any server whose search tool returns JSON results or Tavily-style text works: point `MCP_WEB_SEARCH_SERVER` / `MCP_WEB_SEARCH_TOOL` at it.

## Tests

`tests/test_mcp.py` (24 tests) runs the whole path over the real protocol: `tests/fixtures/fake_mcp_server.py` is an MCP server built with the same SDK that imitates the tool names and result shapes of the five servers above, and the tests talk to it through `MCPHub` over stdio. No network or accounts are needed, so CI runs them on every push.

What the tests can't cover is the live services themselves: result shapes are taken from each server's published schema and source, and the first real run against each service is worth checking by hand with `GET /mcp/status` and a search.
