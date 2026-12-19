"""Numbers to English words for the voice (the lead's ruling D-LIC, 2026-10-19).

Replaces num2words (LGPL-2.1), which the voice's phonemiser (misaki) imported to say numbers.
Written here, independently, to give the SAME words for the four ways misaki asks — a cardinal,
an ordinal, a year, a decimal — checked against num2words 0.5.14's own output recorded before
it was removed (`tests/test_numbers.py`, 8,640 cases). British-style "and" after the hundreds and
before a final group under a hundred; commas between the larger groups; short-scale names up to
the centillion, past which it refuses, as num2words did.

It shapes only how her spoken text is pronounced; nothing here reaches her model or her memory.
`install()` registers this module under the name `num2words`, so misaki's own
`from num2words import num2words` finds it without misaki being edited.
"""

from __future__ import annotations

import sys
from decimal import Decimal

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_FIRST_SCALES = ["thousand", "million", "billion", "trillion", "quadrillion", "quintillion",
                 "sextillion", "septillion", "octillion", "nonillion"]
_UNIT_PREFIX = ["", "un", "duo", "tre", "quattuor", "quin", "sex", "sept", "octo", "novem"]
_TEN_PREFIX = ["", "dec", "vigint", "trigint", "quadragint", "quinquagint", "sexagint",
               "septuagint", "octogint", "nonagint"]


def _scale_name(index: int) -> str:
    """The name of 1000**index: thousand, million, …, nonillion, decillion, …, centillion."""
    if index < len(_FIRST_SCALES):
        return _FIRST_SCALES[index]
    n = index                         # the Latin count: 1000**10 → decillion, 1000**100 → centillion
    if n == 100:
        return "centillion"
    return f"{_UNIT_PREFIX[n % 10]}{_TEN_PREFIX[n // 10]}illion"


_LIMIT = 10 ** 306                    # one thousand centillion: the first number with no name


def _under_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] if ones == 0 else f"{_TENS[tens]}-{_ONES[ones]}"


def _under_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    if hundreds == 0:
        return _under_hundred(rest)
    head = f"{_ONES[hundreds]} hundred"
    return head if rest == 0 else f"{head} and {_under_hundred(rest)}"


def cardinal(n: int) -> str:
    if n < 0:
        return f"minus {cardinal(-n)}"
    if n >= _LIMIT:
        raise OverflowError(f"abs({n}) must be less than {_LIMIT}.")
    if n < 1000:
        return _under_thousand(n)
    groups = []                       # (value, scale index or -1 for the units), largest first
    index = -1
    while n:
        n, value = divmod(n, 1000)
        if value:
            groups.append((value, index))
        index += 1
    groups.reverse()
    words = [_under_thousand(v) if i < 0 else f"{_under_thousand(v)} {_scale_name(i)}" for v, i in groups]
    out = words[0]
    for (value, i), word in zip(groups[1:], words[1:]):
        last = (value, i) == groups[-1]
        out += (" and " if last and i < 0 and value < 100 else ", ") + word
    return out


_IRREGULAR_ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                       "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def _ordinal_word(word: str) -> str:
    if word in _IRREGULAR_ORDINALS:
        return _IRREGULAR_ORDINALS[word]
    if word.endswith("y"):
        return word[:-1] + "ieth"
    return word + "th"


def ordinal(n: int) -> str:
    if n < 0:
        raise TypeError(f"an ordinal of a negative number ({n}) is not defined")
    words = cardinal(n)
    head, space, last = words.rpartition(" ")
    stem, hyphen, tail = last.rpartition("-")
    last = f"{stem}{hyphen}{_ordinal_word(tail)}"
    return f"{head}{space}{last}"


def year(n: int) -> str:
    suffix = None
    if n < 0:
        n, suffix = -n, "BC"
    high, low = divmod(n, 100)
    if high == 0 or (high % 10 == 0 and low < 10) or high >= 100:
        text = cardinal(n)
    else:
        low_text = "hundred" if low == 0 else (f"oh-{cardinal(low)}" if low < 10 else cardinal(low))
        text = f"{cardinal(high)} {low_text}"
    return text if suffix is None else f"{text} {suffix}"


def decimal(value: float) -> str:
    """A non-integral number, digit by digit after "point", to the digits its own written form
    has (as num2words reads them: from `str(value)`)."""
    whole = int(value)
    precision = abs(Decimal(str(value)).as_tuple().exponent)
    fraction = abs(value - whole) * 10 ** precision
    fraction = int(round(fraction)) if abs(round(fraction) - fraction) < 0.01 else int(fraction // 1)
    digits = str(fraction).rjust(precision, "0")
    words = [cardinal(whole)]
    if precision:
        words.append("point")
    words.extend(cardinal(int(digit)) for digit in digits[:precision])
    return " ".join(words)


def num2words(number, to: str = "cardinal", lang: str = "en") -> str:
    """The call misaki makes: `num2words(n)`, `num2words(n, to="ordinal" | "year" | "cardinal")`,
    `num2words(x)` for a float. English only, as misaki uses it."""
    if lang != "en":
        raise ValueError(f"only English is provided, not {lang!r}")
    if to == "cardinal":
        if isinstance(number, float) and int(number) != number:
            return decimal(number)
        return cardinal(int(number))
    if to == "ordinal":
        return ordinal(int(number))
    if to == "year":
        return year(int(number))
    raise ValueError(f"unknown form {to!r}: cardinal, ordinal and year are provided")


def install() -> None:
    """Make `import num2words` (as misaki does) resolve to this module (D-LIC)."""
    sys.modules["num2words"] = sys.modules[__name__]
