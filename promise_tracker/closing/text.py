"""Tiny dependency-free text normalisation shared by the linker: tokenise, stem, canonicalise synonyms.
Works on English, Hinglish and attachment file names ("analytics_events.csv")."""
from __future__ import annotations
import re

_STOP = set("""a an the to of for and or in on at by with from is are was were be been it its this that these those i you he she we
they me my your his her our their us them please pls bro bhai hai hain ho hua gaya gayi gaye kar karo kiya diya diye di do dena lena le
lo mein me se ko ka ki ke ne tak bhi ab aur toh yeah ok okay sure thanks thank yes no not just will would can could should shall may
might up out now here there then also all any some one two three have has had get got going go did does wala wali liye hun hoon rahe hi
na nahi dunga dungi lunga lungi karunga karungi rakhunga rakhungi deta main haan fine great ll ve re s t csv pdf zip png jpg md xlsx docx
txt mat hum tum aap woh yeh jo ho hoga hogi kab kaun kya kuch bas sab only really still back again soon later bhej bheja""".split())
_DATE = set("""today tomorrow tonight morning evening noon afternoon eod day week monday tuesday wednesday thursday friday saturday sunday next
kal aaj parso shaam subah raat dopahar mon tue wed thu fri sat before after once when until instead anymore minutes minute hours hour
mins min business within""".split())
_CUES = set("""done sent shared attached uploaded pushed merged finished completed reviewed approved updated fixed closed countersigned
started ready live granted booked created released submitted posted signed gaya gayi gaye diya diye diya mil""".split())
_DELIVER = set("""send sent sending share shared sharing mail mailed email emailed forward forwarded bheja bhejna bhejdo bhejdunga attach
attached attachment upload uploaded post posted give gave provide drop link""".split())
_CANON = {"approval": "approv", "approve": "approv", "approved": "approv", "approving": "approv",
          "called": "call", "calling": "call", "baat": "call", "spoke": "call", "phone": "call",
          "pr": "pr", "prs": "pr"}
FILLER = {"bro", "bhai", "dude", "guys", "team", "all"}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s", "e"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tokens(text: str, drop_cues: bool = False) -> list:
    out = []
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if w.isdigit() or len(w) < 2 or w in _STOP or w in _DATE or w in _DELIVER or w in FILLER:
            continue
        if drop_cues and w in _CUES:
            continue
        w = _CANON.get(w, w)
        out.append(_CANON.get(_stem(w), _stem(w)))
    return out


def content_tokens(text: str) -> set:
    """Tokens left after removing stop words, dates, delivery verbs AND completion cues ("done", "sent")."""
    return set(tokens(text, drop_cues=True))
