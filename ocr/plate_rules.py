"""Turkish licence plate format.

A plate is a province code 01-81 followed by one of
    1 letter  + 4-5 digits
    2 letters + 3-4 digits
    3 letters + 2-3 digits
Letters come from a 23-letter set: the Latin alphabet without Q, W and X
(Ç, Ğ, İ, Ö, Ş and Ü are not used either).

Step 3 adds the OCR corrections (position-based character fixes, the "TR" strip,
two-line plates) on top of this.
"""
import re

LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"
_L = "[A-PR-VYZ]"
PLATE_RE = re.compile(rf"^(0[1-9]|[1-7]\d|8[01])({_L}\d{{4,5}}|{_L}{{2}}\d{{3,4}}|{_L}{{3}}\d{{2,3}})$")


def is_valid(text):
    return PLATE_RE.match(text) is not None


def pretty(text):
    """'34ABC123' -> '34 ABC 123'; text that is not a plate comes back unchanged."""
    m = PLATE_RE.match(text)
    if not m:
        return text
    rest = m.group(2)
    split = len(rest.rstrip("0123456789"))
    return f"{m.group(1)} {rest[:split]} {rest[split:]}"
