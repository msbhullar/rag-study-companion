# rag/calendar_plans.py
# Study plans on the student's calendar, through Google's Calendar MCP server.
#
#   propose()  turns the study planner's plan (rag/planner.py) into study sessions in free time slots:
#              it reads the calendar (list_events) and skips slots that clash with classes or other events.
#              Nothing is written yet: the student sees the sessions first (human in the loop).
#   save()     writes the sessions the student approved (create_event).
#   history()  reads saved sessions back, old and upcoming (list_events with a text search), and marks each
#              past one done or missed by checking the learner model for answers on that topic that day.
#
# Each saved event carries a tag line in its description ("#study-companion learner=... concept=... kind=...")
# so the app finds its own events again without a database of its own.

import datetime as dt
import os
import re
from zoneinfo import ZoneInfo

from rag.planner import KIND_LABEL

SERVER = "google_calendar"
TAG = "#study-companion"
TIMEZONE = os.getenv("STUDY_TIMEZONE", "America/Phoenix")
_TAG_LINE = re.compile(re.escape(TAG) + r"\s+(.*)$", re.M)
_PAIR = re.compile(r'(\w+)="([^"]*)"')


def _tz(tz: str | None) -> ZoneInfo:
    return ZoneInfo(tz or TIMEZONE)


def _local(ts: dt.datetime, tz: ZoneInfo) -> str:
    """Calendar MCP wants local wall-clock time without an offset, plus a timeZone field."""
    return ts.astimezone(tz).replace(tzinfo=None).isoformat(timespec="seconds")


def _parse_when(when: dict | str | None, tz: ZoneInfo) -> dt.datetime | None:
    if not when:
        return None
    if isinstance(when, dict):
        value = when.get("dateTime") or when.get("date")
        zone = ZoneInfo(when["timeZone"]) if when.get("timeZone") else tz
    else:
        value, zone = when, tz
    if not value:
        return None
    ts = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return ts if ts.tzinfo else ts.replace(tzinfo=zone)


def list_events(hub, start: dt.datetime, end: dt.datetime, tz: ZoneInfo, text: str | None = None) -> list[dict]:
    events, token = [], None
    while True:
        args = {"startTime": _local(start, tz), "endTime": _local(end, tz), "timeZone": tz.key,
                "orderBy": "startTime", "pageSize": 100}
        if text:
            args["fullText"] = text
        if token:
            args["pageToken"] = token
        raw = hub.call(SERVER, "list_events", args)
        raw = raw if isinstance(raw, dict) else {}
        events += raw.get("events", [])
        token = raw.get("nextPageToken")
        if not token or len(events) > 1000:
            return events


def busy_times(hub, start: dt.datetime, end: dt.datetime, tz: ZoneInfo) -> list[tuple[dt.datetime, dt.datetime]]:
    out = []
    for e in list_events(hub, start, end, tz):
        if e.get("status") == "cancelled" or e.get("availability") == "AVAILABILITY_FREE":
            continue
        s, f = _parse_when(e.get("start"), tz), _parse_when(e.get("end"), tz)
        if s and f:
            out.append((s, f))
    return out


def propose(plan: dict, hub, *, start: dt.date | None = None, days: int = 7, at: str = "18:00",
            minutes: int = 30, per_day: int = 2, gap: int = 10, tz: str | None = None,
            now: dt.datetime | None = None) -> dict:
    """One session per plan task, earliest free slot first. Sessions start at `at` each day, `per_day` at most,
    `gap` minutes apart; a slot that overlaps an existing event moves to after that event (same evening)."""
    zone = _tz(tz)
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(zone)
    first = start or now.date()
    hour, minute = (int(x) for x in at.split(":"))
    window_end = dt.datetime.combine(first + dt.timedelta(days=days), dt.time(0), zone)
    busy = busy_times(hub, dt.datetime.combine(first, dt.time(0), zone), window_end, zone)
    tasks = list(plan.get("tasks", []))
    sessions = []
    for d in range(days):
        if not tasks:
            break
        day = first + dt.timedelta(days=d)
        slot = dt.datetime.combine(day, dt.time(hour, minute), zone)
        latest = dt.datetime.combine(day, dt.time(23, 0), zone)
        placed = 0
        while tasks and placed < per_day and slot + dt.timedelta(minutes=minutes) <= latest:
            end = slot + dt.timedelta(minutes=minutes)
            clash = [b for b in busy if b[0] < end and slot < b[1]]
            if slot < now:
                slot = now.replace(second=0, microsecond=0) + dt.timedelta(minutes=5)
                continue
            if clash:
                slot = max(b[1] for b in clash) + dt.timedelta(minutes=gap)
                continue
            task = tasks.pop(0)
            sessions.append(_session(task, slot, end, zone))
            busy.append((slot, end))
            placed += 1
            slot = end + dt.timedelta(minutes=gap)
    skipped = [t["concept"] for t in tasks]
    return {"learner": plan.get("learner"), "time_zone": zone.key, "sessions": sessions, "not_scheduled": skipped}


def _session(task: dict, start: dt.datetime, end: dt.datetime, zone: ZoneInfo) -> dict:
    label = KIND_LABEL.get(task["kind"], task["kind"].title())
    return {"concept": task["concept"], "kind": task["kind"], "reason": task.get("reason", ""),
            "summary": f"Study: {label} {task['concept']}",
            "start": _local(start, zone), "end": _local(end, zone), "time_zone": zone.key}


def _description(learner_id: str, s: dict) -> str:
    return (f"{s.get('reason', '').capitalize()}.\n"
            f"Open the study companion and say \"quiz me on {s['concept']}\".\n\n"
            f'{TAG} learner="{learner_id}" concept="{s["concept"]}" kind="{s["kind"]}"')


def save(hub, learner_id: str, sessions: list[dict], calendar_id: str = "primary", reminder: int = 10) -> list[dict]:
    """Create one calendar event per approved session. Returns what was created (with links), or the error."""
    out = []
    for s in sessions:
        args = {"summary": s["summary"], "startTime": s["start"], "endTime": s["end"],
                "timeZone": s.get("time_zone") or TIMEZONE, "calendarId": calendar_id,
                "description": _description(learner_id, s), "notificationLevel": "NONE"}
        if reminder:
            args["overrideReminders"] = [{"method": "popup", "minutes": reminder}]
        try:
            ev = hub.call(SERVER, "create_event", args)
            ev = ev if isinstance(ev, dict) else {}
            out.append({**s, "ok": True, "event_id": ev.get("id"), "link": ev.get("htmlLink")})
        except Exception as exc:
            out.append({**s, "ok": False, "error": str(exc)})
    return out


def parse_tag(description: str | None) -> dict | None:
    m = _TAG_LINE.search(description or "")
    return dict(_PAIR.findall(m.group(1))) if m else None


def history(hub, learner_id: str, learner=None, *, days_back: int = 30, days_ahead: int = 14, tz: str | None = None,
            now: dt.datetime | None = None) -> dict:
    """Saved study sessions from `days_back` days ago to `days_ahead` days ahead. Past sessions are marked
    "done" when the student answered questions on that topic that day, else "missed"."""
    zone = _tz(tz)
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(zone)
    events = list_events(hub, now - dt.timedelta(days=days_back), now + dt.timedelta(days=days_ahead), zone, text=TAG)
    sessions = []
    for e in events:
        tag = parse_tag(e.get("description"))
        if not tag or tag.get("learner") != learner_id or e.get("status") == "cancelled":
            continue
        start, end = _parse_when(e.get("start"), zone), _parse_when(e.get("end"), zone)
        if start is None:
            continue
        row = {"concept": tag.get("concept"), "kind": tag.get("kind"), "summary": e.get("summary"),
               "start": start.isoformat(), "end": end.isoformat() if end else None, "link": e.get("htmlLink"),
               "event_id": e.get("id")}
        if start > now:
            row["status"] = "upcoming"
        elif learner is not None and row["concept"]:
            day_start = start.replace(hour=0, minute=0, second=0, microsecond=0)
            practised = learner.practised(learner_id, row["concept"], day_start, day_start + dt.timedelta(days=1))
            row["status"], row["answers"] = ("done" if practised else "missed"), practised
        else:
            row["status"] = "past"
        sessions.append(row)
    sessions.sort(key=lambda r: r["start"])
    past = [s for s in sessions if s["status"] != "upcoming"]
    return {"learner": learner_id, "time_zone": zone.key, "sessions": sessions,
            "counts": {"upcoming": len(sessions) - len(past), "done": sum(s["status"] == "done" for s in past),
                       "missed": sum(s["status"] == "missed" for s in past)}}
