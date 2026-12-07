"""Deterministic relative-date resolver for English / Hinglish deadline phrases.

LLMs are unreliable at calendar arithmetic, so every extractor returns the *phrase* ("kal subah tak")
and this module turns it into an ISO-8601 timestamp using the message time. The conventions below are
the same ones written in data/annotation_guide.md; the unit tests check the parser against every gold label.

Conventions (Asia/Kolkata):
  date only (tomorrow, kal, Friday, 4 Dec, today)  -> that day 23:59
  EOD / end of day / COB                           -> 18:00
  morning|subah 12:00, afternoon|dopahar 15:00, evening|shaam 18:00, noon 12:00, tonight|raat 23:59
  weekday names (Friday, "next Monday", "on Monday") -> first such weekday strictly after the message date
  "by 5" / "4 baje"                                -> 1-7 are read as pm (business hours), 8-11 as am
  in N minutes/hours (also "N ghante mein")        -> exact offset from the message time
  within N business days                           -> N weekdays later, 23:59
  event-relative ("after lunch", "once CI passes") -> None (no calendar date is stated)
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Kolkata")

_WEEKDAYS = {"monday": 0, "mon": 0, "somvar": 0, "tuesday": 1, "tue": 1, "tues": 1, "mangalvar": 1,
             "wednesday": 2, "wed": 2, "budhvar": 2, "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
             "guruvar": 3, "friday": 4, "fri": 4, "shukravar": 4, "saturday": 5, "sat": 5, "shanivar": 5,
             "sunday": 6, "ravivar": 6}
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "panch": 5, "das": 10, "half": 30}
_NUM = r"(\d+|" + "|".join(_NUMWORDS) + r")"
_WD = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_MON = "|".join(_MONTHS)

RE_REL = re.compile(rf"\bin\s+{_NUM}\s*(minutes?|mins?|hours?|hrs?|days?)\b|\b{_NUM}\s*(minute|min|ghante|ghanta|din)\s*(?:mein|me|baad)\b")
RE_BIZ = re.compile(rf"\bwithin\s+{_NUM}\s+(?:business|working)\s+days?\b")
RE_DAY2 = re.compile(r"\bday after tomorrow\b|\bparso\b")
RE_TOM = re.compile(r"\btomorrow\b|\btmrw\b|\bkal\b")
RE_TONIGHT = re.compile(r"\btonight\b|\baaj raat\b|\braat tak\b")
RE_TODAY = re.compile(r"\btoday\b|\baaj\b")
RE_WEEKDAY = re.compile(rf"\b(?:(next|this)\s+)?({_WD})\b")
RE_ABSDATE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MON})[a-z]*\b|\b({_MON})[a-z]*\s+(\d{{1,2}})(?:st|nd|rd|th)?\b")
RE_ENDWEEK = re.compile(r"\bend of (?:the )?week\b")
RE_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b")
RE_BAJE = re.compile(r"\b(\d{1,2})\s*baje\b")
RE_BYN = re.compile(rf"\b(?:by|before)\s+(\d{{1,2}})\b(?!\s*(?:st|nd|rd|th|{_MON}|:|\s*(?:am|pm)))")
RE_EOD = re.compile(r"\beod\b|\bend of (?:the )?day\b|\bcob\b|\bclose of business\b")
RE_NOON = re.compile(r"\bnoon\b")
RE_MORNING = re.compile(r"\bmorning\b|\bsubah\b")
RE_AFTERNOON = re.compile(r"\bafternoon\b|\bdopahar\b")
RE_EVENING = re.compile(r"\bevening\b|\bshaam\b")


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUMWORDS[s]


def _base(ts) -> datetime:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return (ts.replace(tzinfo=TZ) if ts.tzinfo is None else ts.astimezone(TZ))


def _at(d, h: int, m: int) -> datetime:
    return datetime(d.year, d.month, d.day, h, m, 0, tzinfo=TZ)


def _add_business_days(d, n: int):
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def _next_weekday(base: datetime, wd: int, this: bool = False):
    delta = (wd - base.weekday()) % 7
    if delta == 0 and not this:
        delta = 7
    return base.date() + timedelta(days=delta)


def _hour_from_bare(h: int) -> int:
    return h + 12 if 1 <= h <= 7 else h


def resolve_due(text: Optional[str], ts) -> Optional[str]:
    """Return an ISO timestamp (seconds precision, +05:30) or None when no calendar anchor is stated."""
    if not text:
        return None
    base = _base(ts).replace(second=0, microsecond=0)
    low = text.lower().replace("’", "'")
    low = re.sub(r"\binstead of\b.*$", "", low)        # "Friday instead of tomorrow" -> the new date is Friday

    m = RE_REL.search(low)
    if m:
        n = _num(m.group(1) or m.group(3))
        unit = (m.group(2) or m.group(4))
        if unit.startswith(("min",)):
            return (base + timedelta(minutes=n)).isoformat(timespec="seconds")
        if unit.startswith(("hour", "hr", "ghant")):
            return (base + timedelta(hours=n)).isoformat(timespec="seconds")
        return _at(base.date() + timedelta(days=n), 23, 59).isoformat(timespec="seconds")
    m = RE_BIZ.search(low)
    if m:
        return _at(_add_business_days(base.date(), _num(m.group(1))), 23, 59).isoformat(timespec="seconds")

    date, time_, explicit_clock = None, None, False
    if RE_DAY2.search(low):
        date = base.date() + timedelta(days=2)
    elif RE_TOM.search(low):
        date = base.date() + timedelta(days=1)
    elif RE_TONIGHT.search(low):
        date, time_ = base.date(), (23, 59)
    elif RE_ABSDATE.search(low):
        a = RE_ABSDATE.search(low)
        day, mon = (int(a.group(1)), _MONTHS[a.group(2)]) if a.group(1) else (int(a.group(4)), _MONTHS[a.group(3)])
        date = datetime(base.year, mon, day).date()
        if date < base.date():
            date = datetime(base.year + 1, mon, day).date()
    elif RE_ENDWEEK.search(low):
        date, time_ = _next_weekday(base, 4, this=True), (18, 0)
    elif RE_WEEKDAY.search(low):
        w = RE_WEEKDAY.search(low)
        date = _next_weekday(base, _WEEKDAYS[w.group(2)], this=(w.group(1) == "this"))
    elif RE_TODAY.search(low):
        date = base.date()

    c = RE_CLOCK.search(low)
    b = RE_BAJE.search(low)
    n = RE_BYN.search(low)
    if c:
        h = int(c.group(1)) % 12 + (12 if c.group(3) == "pm" else 0)
        time_, explicit_clock = (h, int(c.group(2) or 0)), True
    elif b:
        time_, explicit_clock = (_hour_from_bare(int(b.group(1))), 0), True
    elif n and int(n.group(1)) <= 12:
        time_, explicit_clock = (_hour_from_bare(int(n.group(1))), 0), True
    elif RE_EOD.search(low):
        time_ = (18, 0)
    elif RE_NOON.search(low):
        time_ = (12, 0)
    elif RE_MORNING.search(low):
        time_ = (12, 0)
    elif RE_AFTERNOON.search(low):
        time_ = (15, 0)
    elif RE_EVENING.search(low):
        time_ = (18, 0)
    elif RE_TONIGHT.search(low):
        time_ = (23, 59)

    if date is None and time_ is None:
        return None
    if date is None:
        date = base.date()
        if explicit_clock and _at(date, *time_) <= base:
            date += timedelta(days=1)
    if time_ is None:
        time_ = (23, 59)
    return _at(date, *time_).isoformat(timespec="seconds")


def same_instant(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return datetime.fromisoformat(a) == datetime.fromisoformat(b)
