"""Answer extraction and scoring used for the frozen grid."""
import re
from decimal import Decimal, InvalidOperation

_ANS = re.compile(r"ANSWER\s*[:：]\s*\**\s*([^\n*]+)", re.IGNORECASE)

def _num(s):
    s = s.strip().replace(",", "").replace("$", "").replace("\\", "").strip().rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        v = Decimal(m.group(0))
    except InvalidOperation:
        return None
    v = v.normalize()
    return format(v, "f") if v != v.to_integral() else str(int(v))

def parse_answer(text, benchmark):
    """Return the parsed final answer, or '' if no final answer can be read."""
    if not isinstance(text, str) or not text.strip():
        return ""
    hits = _ANS.findall(text)
    if not hits:
        return ""
    last = hits[-1].strip()
    if benchmark == "GSM8K":
        return _num(last) or ""
    m = re.match(r"\(?([A-E])\b", last.strip().upper())
    return m.group(1) if m else ""

def is_correct(parsed, reference, benchmark):
    if parsed == "":
        return 0
    if benchmark == "GSM8K":
        return int(_num(parsed) == _num(str(reference)))
    return int(parsed.strip().upper() == str(reference).strip().upper())
