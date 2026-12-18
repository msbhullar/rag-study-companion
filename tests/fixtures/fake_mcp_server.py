# tests/fixtures/fake_mcp_server.py
# A real MCP server (stdio, official Python SDK) that imitates the tools and result shapes of the servers in
# mcp_servers.json, so tests run the whole MCP protocol path without network access or accounts.
#
#   python tests/fixtures/fake_mcp_server.py <web_search|google_drive|google_calendar|canvas|notion>

import json
import sys

from mcp.server.fastmcp import FastMCP

group = sys.argv[1]
mcp = FastMCP(f"fake-{group}")

if group == "web_search":
    @mcp.tool(name="tavily_search", structured_output=False)
    def tavily_search(query: str, max_results: int = 5, search_depth: str = "basic") -> str:
        """Search the web (Tavily-style text result)."""
        rows = [
            ("ReLU - Wikipedia", "https://en.wikipedia.org/wiki/Rectifier_(neural_networks)",
             f"The rectified linear unit (ReLU) returns max(0, x). Query was: {query}"),
            ("Activation functions", "https://example.org/activations", "Sigmoid, tanh and ReLU compared.\nSecond line."),
        ][:max_results]
        out = ["Answer: ReLU is max(0, x).", "Detailed Results:"]
        for title, url, content in rows:
            out += [f"\nTitle: {title}", f"URL: {url}", f"Content: {content}"]
        return "\n".join(out)

elif group == "google_drive":
    FILES = {
        "deck1": {"id": "deck1", "title": "Lecture 3 - Backpropagation", "mimeType":
                  "application/vnd.google-apps.presentation", "viewUrl": "https://docs.google.com/presentation/d/deck1"},
        "folder": {"id": "folder", "title": "Lecture slides", "mimeType": "application/vnd.google-apps.folder"},
    }

    @mcp.tool()
    def search_files(query: str = "", pageSize: int = 10) -> dict:
        """Search for Drive files using a structured query."""
        hits = [f for f in FILES.values() if "Backprop" in query or "title contains" not in query]
        return {"files": hits[:pageSize], "query_seen": query}

    @mcp.tool()
    def read_file_content(fileId: str) -> dict:
        """Read a file's text."""
        if fileId not in FILES:
            raise ValueError(f"File not found: {fileId}")
        text = ("Backpropagation applies the chain rule layer by layer.\f"
                "Gradients flow from the loss back to every weight.")
        return {"title": FILES[fileId]["title"], "fileContent": text, "viewUrl": FILES[fileId].get("viewUrl")}

elif group == "google_calendar":
    EVENTS: list[dict] = [{
        "id": "class1", "summary": "CSE 575 lecture", "status": "confirmed",
        "start": {"dateTime": "2027-01-11T18:00:00-07:00"}, "end": {"dateTime": "2027-01-11T19:15:00-07:00"},
    }]

    @mcp.tool()
    def list_events(startTime: str = "", endTime: str = "", timeZone: str = "", orderBy: str = "",
                    pageSize: int = 100, fullText: str = "", pageToken: str = "") -> dict:
        """Events in a time range."""
        hits = [e for e in EVENTS if not fullText or fullText.lower() in json.dumps(e).lower()]
        return {"events": hits, "timeZone": timeZone}

    @mcp.tool()
    def create_event(summary: str, startTime: str, endTime: str, timeZone: str = "", calendarId: str = "primary",
                     description: str = "", notificationLevel: str = "", overrideReminders: list | None = None) -> dict:
        """Create an event."""
        ev = {"id": f"ev{len(EVENTS)}", "summary": summary, "description": description, "status": "confirmed",
              "start": {"dateTime": startTime, "timeZone": timeZone}, "end": {"dateTime": endTime, "timeZone": timeZone},
              "htmlLink": f"https://calendar.google.com/event?eid=ev{len(EVENTS)}"}
        EVENTS.append(ev)
        return ev

    @mcp.tool()
    def delete_event(eventId: str) -> str:
        """Delete an event (a write tool, never given to the assistant)."""
        return "deleted"

elif group == "canvas":
    # canvas-mcp-server returns JSON as text
    @mcp.tool(structured_output=False)
    def canvas_list_courses(include_ended: bool = False) -> str:
        """List all courses for the current user"""
        return json.dumps([{"id": 101, "name": "CSE 575 Statistical Machine Learning", "course_code": "CSE575"},
                           {"id": 102, "name": "CSE 551 Algorithms", "course_code": "CSE551"}])

    @mcp.tool(structured_output=False)
    def canvas_list_files(course_id: int, folder_id: int | None = None) -> str:
        """List files in a course or folder"""
        return json.dumps([{"id": 7, "display_name": "week2-gradient-descent.pptx", "content-type":
                            "application/vnd.openxmlformats-officedocument.presentationml.presentation", "size": 100},
                           {"id": 8, "display_name": "syllabus.pdf", "content-type": "application/pdf"}])

    @mcp.tool(structured_output=False)
    def canvas_get_file(file_id: int) -> str:
        """Get information about a specific file"""
        return json.dumps({"id": file_id, "display_name": "week2-gradient-descent.pptx",
                           "content-type": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                           "url": f"https://canvas.example.edu/files/{file_id}/download?verifier=abc"})

    @mcp.tool(structured_output=False)
    def canvas_create_course(name: str) -> str:
        """Create a course (not in the allow list)"""
        return "{}"

elif group == "notion":
    @mcp.tool(name="API-post-search", structured_output=False)
    def post_search(query: str = "", filter: dict | None = None, page_size: int = 10) -> str:
        return json.dumps({"results": [{"id": "abc-123", "url": "https://www.notion.so/abc123", "properties": {
            "Name": {"type": "title", "title": [{"plain_text": "Week 4 notes: "}, {"plain_text": "SVMs"}]}}}]})

    @mcp.tool(name="API-retrieve-page-markdown", structured_output=False)
    def page_markdown(page_id: str) -> str:
        return json.dumps({"object": "page_markdown", "id": page_id,
                           "markdown": "# SVMs\n\nA support vector machine maximises the margin between classes."})

    @mcp.tool(name="API-retrieve-a-page", structured_output=False)
    def retrieve_page(page_id: str) -> str:
        return json.dumps({"id": page_id, "properties": {"Name": {"type": "title", "title": [{"plain_text": "SVMs"}]}}})

if __name__ == "__main__":
    mcp.run()
