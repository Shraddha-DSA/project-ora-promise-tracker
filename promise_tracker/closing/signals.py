"""Cue lexicons for completion / cancellation / rescheduling evidence (English + Hinglish)."""
import re

DONE = re.compile(
    r"\b(?:done|sent|shared|attached|uploaded|pushed|merged|finished|completed|reviewed|approved|updated|fixed|closed|"
    r"countersigned|started|ready|live|booked|created|released|submitted|posted|here you go|access granted|"
    r"is up|are up|is out|are out|is in the (?:shared folder|vault|store console|wiki)|in the (?:shared folder|vault|wiki|store console)|"
    r"on the shared drive|(?:ho|kar|bhej|de|mil|rakh)\s+(?:gaya|gayi|gaye|diya|diye|di|liya)|ho gaya|baat ho gayi)\b", re.I)
NOT_DONE = re.compile(
    r"\b(?:not yet|haven'?t|have not|yet to|still (?:working|waiting|chasing|pending)|wrong file|will (?:send|share|resend|upload|do)|"
    r"abhi nahi|nahi hua|pending|going to|almost|nearly|not (?:yet )?done)\b", re.I)
CANCEL = re.compile(
    r"\b(?:cancel(?:led)?|scratch (?:that|the)|forget (?:the|it|about)|no need|don'?t need|do not need|not needed|don'?t wait|"
    r"taken (?:it )?over|called off|never ?mind|dropp(?:ed|ing))\b", re.I)
RESCHEDULE = re.compile(
    r"\b(?:slipping|slips?|postpone[d]?|push(?:ed|ing)?\s+(?:it\s+)?(?:back\s+)?to|moved?\s+to|moving\s+\w+(?:\s+\w+)?\s+to|has moved|"
    r"instead|now due|delayed?)\b", re.I)
QUESTION_END = re.compile(r"\?\s*$")
URL = re.compile(r"https?://", re.I)
