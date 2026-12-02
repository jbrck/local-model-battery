"""Format-tolerant MATH-500 answer reading: find the final answer in prose and compare it.

The battery prompt never asks for a format, so a model answers the way it likes: a bare
number, a number with units, a sentence, a display block, an answer on the first line with
the working below it. The strict grader reads one shape and scores the rest as wrong, which
grades format rather than math. This module reads those shapes and compares by value.

Two readings are tried, in order: the span a person would call the final answer (the end of
the reply), then the first line for a model that leads with the answer.
"""
from __future__ import annotations

import logging
import re
from tokenize import TokenError

from sympy import SympifyError, simplify
from sympy.polys.polyerrors import BasePolynomialError
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TIER_LAST_LINE = "last-line"
TIER_ANSWER_FIRST = "answer-first"

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
# Two expressions that differ by less than this are the same number (a 6-digit gold against
# a 12-digit decimal, or sympy leaving a radical unsimplified).
NUMERIC_TOLERANCE = 1e-9
# Rewrites bounded by the nesting a real answer has; a fixed point ends the loop sooner.
MAX_LATEX_PASSES = 8
DISPLAY_CLOSERS = ("\\]", "$$")
INLINE_DELIMITERS = (("\\(", "\\)"), ("$$", "$$"), ("\\[", "\\]"), ("$", "$"))
ANSWER_PREFIX = re.compile(r"^(the )?(final )?answer( is)?\s*[:\-]?\s*", re.I)
# What sympy raises on text it cannot read as an expression. An unreadable answer is not
# equal; it never ends the leg.
# Each family below was seen on a real saved answer; add a new one by name, never `Exception`.
PARSE_ERRORS = (SympifyError, BasePolynomialError, TokenError, ValueError, TypeError,
                AttributeError, SyntaxError, ArithmeticError, KeyError, IndexError,
                NotImplementedError, RecursionError)
LOGGER = logging.getLogger(__name__)


# ---------- answer extraction ----------


def _last_pair(text: str, opener: str, closer: str) -> str | None:
    """The content of the last opener..closer pair, or None when there is none."""
    if opener in ("$", "$$"):
        pairs = re.findall(re.escape(opener) + r"([^$]+?)" + re.escape(closer), text)
        return pairs[-1] if pairs else None
    start = text.rfind(opener)
    if start < 0:
        return None
    end = text.find(closer, start + len(opener))
    return None if end < 0 else text[start + len(opener):end]


def _boxed(text: str) -> str | None:
    """The content of the last \\boxed{...}, braces balanced."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    brace = text.find("{", start)
    if brace < 0:
        return None
    depth, index = 1, brace + 1
    while depth and index < len(text):
        depth += (text[index] == "{") - (text[index] == "}")
        index += 1
    return text[brace + 1:index - 1] if depth == 0 else None


def _nonblank_lines(text: str) -> list[str]:
    return [line.strip() for line in text.split("\n") if line.strip()]


def final_span(content: str | None) -> str | None:
    """The span a person would read as the final answer, or None for an empty reply."""
    text = (content or "").strip()
    if not text:
        return None
    boxed = _boxed(text)
    if boxed:
        return boxed
    last = _nonblank_lines(text)[-1]
    tail_bold = re.search(r"\*\*([^*]+)\*\*[\s.]*$", last)
    if tail_bold:
        return re.sub(r"^(?:final )?answer\s*[:\-]?\s*", "", tail_bold.group(1), flags=re.I)
    said = re.search(r"answer\s*(?:is|:)\s*(.+?)\.?$", last, flags=re.I)
    if said:
        inner = said.group(1).strip("* ")
        return final_span(inner) if inner != last else inner
    if last in DISPLAY_CLOSERS:
        for opener, closer in (("\\[", "\\]"), ("$$", "$$")):
            blocks = re.findall(re.escape(opener) + r"(.*?)" + re.escape(closer), text, re.S)
            if blocks:
                return blocks[-1].strip()
    for opener, closer in INLINE_DELIMITERS:
        span = _last_pair(last, opener, closer)
        if span:
            return span
    return ANSWER_PREFIX.sub("", last).strip().rstrip(".")


def first_span(content: str | None) -> str | None:
    """The answer when the model leads with it: the first line, delimiters and bold peeled."""
    text = (content or "").strip()
    if not text:
        return None
    first = _nonblank_lines(text)[0]
    boxed = _boxed(first)
    if boxed:
        return boxed
    if first in ("\\[", "$$"):
        block = re.match(r"(?:\\\[|\$\$)(.*?)(?:\\\]|\$\$)", text, re.S)
        return block.group(1).strip() if block else None
    first = re.sub(r"^\*\*(.+?)\*\*", r"\1", first)
    whole = re.fullmatch(r"\\\((.+?)\\\)[.\s]*", first)
    return (whole.group(1) if whole else first).strip().rstrip(".")


# ---------- canonical form ----------


def _unwrap(text: str) -> str:
    """Strip LaTeX decoration and unicode math signs so two spellings of a value meet."""
    text = re.sub(r"\\(?:text|mbox|textbf|mathrm)\{([^{}]*)\}", r"\1", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\!", "")
    text = re.sub(r"\\[,;: ]", " ", text).replace("\\$", "").replace("$", "")
    text = text.replace("\\%", "").replace("%", "").replace("\\{", "{").replace("\\}", "}")
    for sign, word in (("√", "\\sqrt"), ("±", "\\pm"), ("°", ""), ("π", "\\pi"),
                       ("∞", "\\infty"), ("²", "^2"), ("³", "^3"), ("≈", "\\approx"),
                       ("÷", "/"), ("×", "*")):
        text = text.replace(sign, word)
    text = re.sub(r"(\d)\s*½", r"\1 \\frac{1}{2}", text).replace("½", "\\frac{1}{2}")
    text = text.replace("^\\circ", "").replace("^{\\circ}", "").replace("{,}", "")
    text = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\\sqrt\s*(\d+|[a-z])", r"\\sqrt{\1}", text)
    text = re.sub(r"\[\d+pt\]", "", text)
    return text.replace("**", "").strip()


def _to_expression(text: str) -> str:
    """LaTeX-ish text to a string sympy can parse, or the cleaned text when it cannot."""
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    text = text.replace("\\infty", "oo")
    for _ in range(MAX_LATEX_PASSES):
        step = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
        step = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"((\2)**(1/\1))", step)
        step = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", step)
        step = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", step)
        if step == text:
            break
        text = step
    text = re.sub(r"\^(\w)", r"**\1", text)
    return text.replace("{", "(").replace("}", ")").replace("\\", "")


def _strip_decoration(text: str) -> set[str]:
    """Variants of one answer with the usual decoration removed (units, 'x =', commas)."""
    variants = {text}
    variants.add(re.sub(r"^[a-zA-Z]\w*\s*(?:=|\\in)\s*", "", text))
    for separator in ("=", "\\approx", "\\in"):
        variants.add(text.rsplit(separator, 1)[-1].strip())
    for variant in list(variants):
        variants.add(re.sub(r"(?<=\d),\s?(?=\d{3}\b)", "", variant))
        variants.add(re.sub(r"\s+[A-Za-z][A-Za-z .]*(\^\{?\d\}?)?$", "", variant))
        variants.add(re.sub(r"\s*\([^)]*\)\s*$", "", variant))
        if variant.startswith("{") and variant.endswith("}"):
            variants.add(variant[1:-1])
    for variant in list(variants):
        lead = re.match(r"^([-+]?\d[\d,]*(?:\.\d+)?)(?![\d.^*/+\-])(?=\s|$|[.,;:(])", variant)
        numbers = re.findall(r"\d[\d,]*(?:\.\d+)?", variant)
        if lead and not re.search(r"[=\\]", variant[len(lead.group(1)):]):
            variants.add(lead.group(1))
        if len(numbers) == 1 and not re.search(r"[=\\^]", variant):
            variants.add(numbers[0])
        if re.fullmatch(r"[A-Za-z]+", text.strip()) is None and re.match(r"^[A-Za-z]+\s*:", variant):
            variants.add(variant.split(":", 1)[0])
    return {variant.strip().rstrip(".") for variant in variants if variant.strip()}


# ---------- comparison ----------


def _numbers_equal(left: str, right: str) -> bool:
    try:
        first = parse_expr(_to_expression(left), transformations=TRANSFORMS)
        second = parse_expr(_to_expression(right), transformations=TRANSFORMS)
        if simplify(first - second) == 0:
            return True
        return abs(complex(first.evalf()) - complex(second.evalf())) < NUMERIC_TOLERANCE
    except PARSE_ERRORS as error:
        LOGGER.info("unreadable answer pair %r vs %r: %s", left, right, type(error).__name__)
        return False


def _split_top_level(text: str) -> list[str]:
    """Split on commas that sit outside every bracket, so (1,2), 3 is two parts."""
    parts: list[str] = []
    depth = 0
    current = ""
    for char in text:
        depth += char in "([{"
        depth -= char in ")]}"
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)
    return [part.strip() for part in parts if part.strip()]


def _expand_plus_minus(parts: list[str]) -> list[str]:
    expanded: list[str] = []
    for part in parts:
        if "\\pm" in part:
            expanded += [part.replace("\\pm", "+"), part.replace("\\pm", "-")]
        else:
            expanded.append(part)
    return expanded


def _atoms_equal(left: str, right: str) -> bool:
    left, right = left.strip(), right.strip()
    if re.sub(r"\s+", "", left).lower() == re.sub(r"\s+", "", right).lower():
        return True
    if re.sub(r"[{}]", "", left).replace(" ", "").lower() == \
            re.sub(r"[{}]", "", right).replace(" ", "").lower():
        return True
    # Subscripts and matrices are not scalar values; only a textual match counts.
    if "_" in left or "_" in right or "pmatrix" in left or "pmatrix" in right:
        return False
    return _numbers_equal(left, right)


def _matrix_entries(text: str) -> list[str] | None:
    found = re.search(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", text, re.S)
    if not found:
        return None
    body = re.sub(r"\[\d+pt\]", "", found.group(1))
    return [entry.strip() for entry in re.split(r"\\\\|&", body) if entry.strip()]


def _word_answer_matches(gold: str, pred: str) -> bool:
    """A word-valued gold ('Evelyn', 'even') matches a reply that opens with that word."""
    word = re.sub(r"\\text\{([^}]*)\}", r"\1", gold).strip()
    if not re.fullmatch(r"[A-Za-z]+", word):
        return False
    first = re.match(r"[A-Za-z]+", re.sub(r"^[\\*\s(]+", "", pred))
    return bool(first) and first.group(0).lower() == word.lower()


def tolerant_equal(gold: str, pred: str) -> bool:
    """True when the two answers are the same value, ignoring format."""
    if _word_answer_matches(gold, pred):
        return True
    if "pmatrix" in pred and "=" in pred:
        pred = pred.rsplit("=", 1)[-1]
    gold_matrix, pred_matrix = _matrix_entries(gold), _matrix_entries(pred)
    if gold_matrix is not None or pred_matrix is not None:
        return (gold_matrix is not None and pred_matrix is not None
                and len(gold_matrix) == len(pred_matrix)
                and all(_atoms_equal(_unwrap(left), _unwrap(right))
                        for left, right in zip(gold_matrix, pred_matrix)))
    gold, pred = _unwrap(gold), _unwrap(pred)
    for gold_variant in _strip_decoration(gold):
        for pred_variant in _strip_decoration(pred):
            if _atoms_equal(gold_variant, pred_variant):
                return True
            gold_parts = _expand_plus_minus(_split_top_level(gold_variant))
            pred_parts = _expand_plus_minus(_split_top_level(pred_variant))
            multiple = len(gold_parts) > 1 or "\\pm" in gold_variant
            if multiple and len(gold_parts) == len(pred_parts) and all(
                    any(_atoms_equal(left, right) for right in pred_parts)
                    for left in gold_parts):
                return True
    return False


def tolerant_grade(gold: str, content: str | None) -> str:
    """The tier that accepts the reply ('last-line' or 'answer-first'), or '' when none does."""
    span = final_span(content)
    if span and tolerant_equal(gold, span):
        return TIER_LAST_LINE
    lead = first_span(content)
    if lead and tolerant_equal(gold, lead):
        return TIER_ANSWER_FIRST
    return ""
