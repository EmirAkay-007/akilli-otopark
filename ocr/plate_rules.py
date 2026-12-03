"""Turkish licence plate format, and the correction of OCR output against it.

A plate is a province code 01-81 followed by one of
    1 letter  + 4-5 digits
    2 letters + 3-4 digits
    3 letters + 2-3 digits
Letters come from a 23-letter set: the Latin alphabet without Q, W and X
(Ç, Ğ, İ, Ö, Ş and Ü are not used either).

correct() turns raw OCR text into a valid plate, or None:
- keeps letters and digits only, in upper case
- drops the "TR" of the blue band, free; any other character trimmed from the
  start (at most 2) or the end (at most 1) costs one fix: a frame edge or a screw
  read as I / 1
- tries every way of splitting the rest into province, letters and digits; at
  each position a look-alike character is swapped for the expected kind
  (0 where a digit belongs and O was read, O where a letter belongs and 0 was
  read, ...), each swap costing one fix
- keeps the valid plate that needs the fewest fixes; above max_fixes it gives up
  (None), because a heavily rewritten plate is more likely wrong than right and
  a wrong plate opens someone else's parking record
"""
import re

LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"
DIGITS = "0123456789"
ALLOWED = DIGITS + LETTERS          # what the OCR engines are allowed to output
_L = "[A-PR-VYZ]"
PLATE_RE = re.compile(rf"^(0[1-9]|[1-7]\d|8[01])({_L}\d{{4,5}}|{_L}{{2}}\d{{3,4}}|{_L}{{3}}\d{{2,3}})$")
DIGIT_COUNTS = {1: (4, 5), 2: (3, 4), 3: (2, 3)}   # letters -> allowed digit counts

# character read -> character meant, for look-alikes
AS_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
AS_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B", "Q": "O"}
TURKISH = str.maketrans({"i": "I", "ı": "I", "İ": "I", "Ç": "C", "ç": "C", "Ş": "S", "ş": "S",
                         "Ğ": "G", "ğ": "G", "Ö": "O", "ö": "O", "Ü": "U", "ü": "U"})


def clean(text):
    """Raw OCR text -> upper-case letters and digits only (Turkish letters folded to Latin)."""
    return "".join(ch for ch in text.translate(TURKISH).upper() if ch.isascii() and ch.isalnum())


def is_valid(text):
    return PLATE_RE.match(text) is not None


def pretty(text):
    """'34ABC123' -> '34 ABC 123'; text that is not a plate comes back unchanged."""
    m = PLATE_RE.match(text)
    if not m:
        return text
    rest = m.group(2)
    split = len(rest.rstrip(DIGITS))
    return f"{m.group(1)} {rest[:split]} {rest[split:]}"


def _fit(text, kinds):
    """Make text match a pattern of 'D' (digit) / 'L' (letter); returns (fixed text, swaps) or None."""
    out, swaps = [], 0
    for ch, kind in zip(text, kinds):
        if kind == "D":
            if ch in DIGITS:
                out.append(ch)
            elif ch in AS_DIGIT:
                out.append(AS_DIGIT[ch])
                swaps += 1
            else:
                return None
        else:
            if ch in LETTERS:
                out.append(ch)
            elif ch in AS_LETTER:
                out.append(AS_LETTER[ch])
                swaps += 1
            else:
                return None
    return "".join(out), swaps


def _best_split(text):
    """Cheapest valid plate the whole of text can be read as: (plate, swaps) or None."""
    best = None
    for n_letters, (lo, hi) in DIGIT_COUNTS.items():
        n_digits = len(text) - 2 - n_letters
        if not lo <= n_digits <= hi:
            continue
        fitted = _fit(text, "DD" + "L" * n_letters + "D" * n_digits)
        if fitted and is_valid(fitted[0]) and (best is None or fitted[1] < best[1]):
            best = fitted
    return best


def correct(raw, max_fixes=2):
    """Raw OCR text -> (plate, fixes), or (None, None) when no valid plate is within max_fixes."""
    text = clean(raw)
    best = None
    for head in range(0, 3):
        for tail in range(0, 2):
            core = text[head:len(text) - tail]
            if len(core) < 7:
                continue
            trim_cost = tail + (0 if head == 2 and text.startswith("TR") else head)
            found = _best_split(core)
            if found is None:
                continue
            cost = trim_cost + found[1]
            if best is None or cost < best[1]:
                best = (found[0], cost)
    if best is None or best[1] > max_fixes:
        return None, None
    return best
