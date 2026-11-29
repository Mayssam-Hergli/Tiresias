"""ITU Morse code, PARIS timing and the CTC vocabulary.

Purpose: the single place where Morse knowledge lives, so the simulator,
         alignment, decoders and evaluation all agree on codes, element names,
         timing units and the CTC alphabet (docs/data_format.md).
Owner:   shared (Mayssam + Youssef), maintained by Youssef

Inputs:  text (letters, digits, . , ? / = and spaces), element sequences
         ('dot', 'dash', 'gap_symbol', 'gap_letter', 'gap_word'), speeds in WPM.
Outputs: element sequences, decoded text, nominal timings in ms, CTC indices.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

# ITU-R M.1677 codes for every character in the CTC vocabulary.
MORSE_TABLE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.", "=": "-...-",
}
CODE_TO_CHAR: dict[str, str] = {code: char for char, code in MORSE_TABLE.items()}

# CTC output alphabet: fixed order, index = position (docs/data_format.md).
BLANK = "<blank>"
CTC_VOCAB: list[str] = (
    [BLANK, " "]
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + [".", ",", "?", "/", "="]
)
BLANK_INDEX = 0
CHAR_TO_INDEX: dict[str, int] = {char: i for i, char in enumerate(CTC_VOCAB)}

# Element names and their nominal length in dot units.
MARKS: tuple[str, ...] = ("dot", "dash")
GAPS: tuple[str, ...] = ("gap_symbol", "gap_letter", "gap_word")
ELEMENTS: tuple[str, ...] = MARKS + GAPS
UNITS: dict[str, int] = {"dot": 1, "dash": 3, "gap_symbol": 1, "gap_letter": 3, "gap_word": 7}

_SYMBOL_TO_MARK = {".": "dot", "-": "dash"}
_MARK_TO_SYMBOL = {"dot": ".", "dash": "-"}


def unit_ms(wpm: float) -> float:
    """Dot length in ms for a speed in WPM (PARIS standard: 1200 / wpm)."""
    if wpm <= 0:
        raise ValueError(f"wpm must be positive, got {wpm}")
    return 1200.0 / wpm


def normalize_text(text: str) -> str:
    """Uppercase, collapse whitespace runs to one space, strip the ends.

    Raises ValueError naming the first character that has no Morse code.
    """
    cleaned = " ".join(text.upper().split())
    for char in cleaned:
        if char != " " and char not in MORSE_TABLE:
            raise ValueError(f"character {char!r} has no Morse code in the TIRESIAS alphabet")
    return cleaned


def char_to_elements(char: str) -> list[str]:
    """One character -> its marks with gap_symbol between them, e.g. 'A' -> [dot, gap_symbol, dash]."""
    code = MORSE_TABLE.get(char.upper())
    if code is None:
        raise ValueError(f"character {char!r} has no Morse code in the TIRESIAS alphabet")
    elements: list[str] = []
    for i, symbol in enumerate(code):
        if i:
            elements.append("gap_symbol")
        elements.append(_SYMBOL_TO_MARK[symbol])
    return elements


def text_to_elements(text: str) -> list[str]:
    """Text -> nominal element sequence.

    Letters are joined by gap_letter and every space becomes one gap_word.
    Whitespace runs are collapsed but leading/trailing spaces are kept, so
    "PARIS " ends with a gap_word (50 units in total).
    """
    words = text.split()
    elements: list[str] = []
    if text[:1].isspace():
        elements.append("gap_word")
    for w, word in enumerate(words):
        if w:
            elements.append("gap_word")
        for c, char in enumerate(word):
            if c:
                elements.append("gap_letter")
            elements.extend(char_to_elements(char))
    if words and text[-1:].isspace():
        elements.append("gap_word")
    return elements


def elements_to_text(elements: Iterable[str], unknown: str | None = None) -> str:
    """Element sequence -> text; leading/trailing gaps are ignored.

    A mark pattern that is not in the table raises ValueError, unless
    `unknown` is given, in which case that string replaces the letter.
    """
    text: list[str] = []
    code = ""

    def flush() -> None:
        nonlocal code
        if not code:
            return
        char = CODE_TO_CHAR.get(code)
        if char is None:
            if unknown is None:
                raise ValueError(f"mark pattern {code!r} is not a Morse character")
            char = unknown
        text.append(char)
        code = ""

    for element in elements:
        if element in _MARK_TO_SYMBOL:
            code += _MARK_TO_SYMBOL[element]
        elif element == "gap_symbol":
            continue
        elif element == "gap_letter":
            flush()
        elif element == "gap_word":
            flush()
            if text and text[-1] != " ":
                text.append(" ")
        else:
            raise ValueError(f"unknown element {element!r}; expected one of {ELEMENTS}")
    flush()
    return "".join(text).strip()


def total_units(elements: Iterable[str]) -> int:
    """Sum of nominal dot units of an element sequence."""
    return sum(UNITS[e] for e in elements)


def nominal_timing(text: str, wpm: float, start_ms: float = 0.0) -> list[tuple[str, float, float]]:
    """Zero-jitter timing: [(element, t_start_ms, t_end_ms), ...], contiguous, in ms."""
    dot = unit_ms(wpm)
    rows: list[tuple[str, float, float]] = []
    t = start_ms
    for element in text_to_elements(text):
        end = t + UNITS[element] * dot
        rows.append((element, t, end))
        t = end
    return rows


def text_to_indices(text: str) -> list[int]:
    """Normalized text -> CTC target indices (no blanks)."""
    return [CHAR_TO_INDEX[char] for char in normalize_text(text)]


def indices_to_text(indices: Sequence[int]) -> str:
    """CTC indices -> text, dropping blanks (no repeat-collapsing: that is the decoder's job)."""
    return "".join(CTC_VOCAB[i] for i in indices if i != BLANK_INDEX)
