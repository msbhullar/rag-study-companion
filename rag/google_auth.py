# rag/google_auth.py
# OAuth access tokens for Google's Drive and Calendar MCP servers.
#
# Google's remote MCP servers (drivemcp.googleapis.com, calendarmcp.googleapis.com) take a normal
# OAuth 2.0 bearer token. An access token lasts an hour, so the app keeps a refresh token instead
# and mints access tokens as needed:
#
#   GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REFRESH_TOKEN   (recommended)
#   GOOGLE_ACCESS_TOKEN                                             (quick test: expires in an hour)
#
# Get a refresh token once with:
#   python -m rag.google_auth login
# which opens Google's consent screen in the browser and prints the line to paste into .env.
# Setup of the OAuth client itself is in docs/MCP.md.

import os
import threading
import time

TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"

# Read Drive files, read the calendar and write the events the app creates.
SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
]

_cache = {"token": None, "expires": 0.0}
_lock = threading.Lock()


def google_configured() -> bool:
    has_refresh = all(os.getenv(k) for k in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REFRESH_TOKEN"))
    return has_refresh or bool(os.getenv("GOOGLE_ACCESS_TOKEN"))


def google_access_token(http=None) -> str:
    """A valid access token: refreshed (and cached until a minute before expiry) when a refresh token is set,
    else GOOGLE_ACCESS_TOKEN as is."""
    if not os.getenv("GOOGLE_REFRESH_TOKEN"):
        token = os.getenv("GOOGLE_ACCESS_TOKEN")
        if not token:
            raise RuntimeError("Set GOOGLE_REFRESH_TOKEN (python -m rag.google_auth login) or GOOGLE_ACCESS_TOKEN")
        return token
    with _lock:
        if _cache["token"] and time.time() < _cache["expires"] - 60:
            return _cache["token"]
        import httpx

        post = (http or httpx).post
        r = post(TOKEN_URL, data={
            "client_id": os.environ["GOOGLE_CLIENT_ID"],
            "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
            "refresh_token": os.environ["GOOGLE_REFRESH_TOKEN"],
            "grant_type": "refresh_token",
        }, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"Google token refresh failed ({r.status_code}): {r.text[:200]}")
        body = r.json()
        _cache["token"] = body["access_token"]
        _cache["expires"] = time.time() + float(body.get("expires_in", 3600))
        return _cache["token"]


def login(port: int = 8765) -> str:
    """Installed-app OAuth flow on a loopback port. Returns the refresh token."""
    import http.server
    import secrets
    import urllib.parse
    import webbrowser

    import httpx

    client_id, client_secret = os.environ["GOOGLE_CLIENT_ID"], os.environ["GOOGLE_CLIENT_SECRET"]
    redirect = f"http://127.0.0.1:{port}/"
    state = secrets.token_urlsafe(16)
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": client_id, "redirect_uri": redirect, "response_type": "code", "scope": " ".join(SCOPES),
        "access_type": "offline", "prompt": "consent", "state": state,
    })
    got: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            got.update({k: v[0] for k, v in q.items()})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Signed in. You can close this tab and go back to the terminal.")

        def log_message(self, *args):
            pass

    print("Opening Google sign-in. If no browser opens, visit:\n" + url)
    webbrowser.open(url)
    with http.server.HTTPServer(("127.0.0.1", port), Handler) as server:
        while "code" not in got and "error" not in got:
            server.handle_request()
    if got.get("state") != state or "code" not in got:
        raise SystemExit(f"Sign-in failed: {got.get('error', 'state mismatch')}")
    r = httpx.post(TOKEN_URL, data={"code": got["code"], "client_id": client_id, "client_secret": client_secret,
                                     "redirect_uri": redirect, "grant_type": "authorization_code"}, timeout=30)
    r.raise_for_status()
    refresh = r.json().get("refresh_token")
    if not refresh:
        raise SystemExit("Google sent no refresh token; remove the app's access at myaccount.google.com and retry")
    return refresh


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    load_dotenv()
    if sys.argv[1:] != ["login"]:
        raise SystemExit("usage: python -m rag.google_auth login")
    print("\nAdd this line to .env (keep it secret):\nGOOGLE_REFRESH_TOKEN=" + login())
