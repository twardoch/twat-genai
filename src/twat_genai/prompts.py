# this_file: src/twat_genai/prompts.py
"""Expand one prompt into several: ``;`` separates prompts, ``{a,b}`` lists alternatives."""

from __future__ import annotations


def split_top_level(text: str, delimiter: str) -> list[str]:
    """Split outside braces only. A backslash before the delimiter keeps it literal."""
    parts, depth, escaped = [""], 0, False
    for char in text:
        depth += (char == "{") - (char == "}" and depth > 0)
        if char == delimiter and depth == 0 and not escaped:
            parts.append("")
        else:
            parts[-1] += char
        escaped = char == "\\" and not escaped
    return parts


def _closing_brace(text: str, start: int) -> int:
    depth = 0
    for index in range(start, len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            return index
    msg = f"Unmatched brace in prompt: {text}"
    raise ValueError(msg)


def expand_permutations(prompt: str) -> list[str]:
    """Return every combination of the ``{a,b}`` groups, which may be nested."""
    start = prompt.find("{")
    if start < 0:
        return [prompt]
    end = _closing_brace(prompt, start)
    return [
        prompt[:start] + rest
        for option in split_top_level(prompt[start + 1 : end], ",")
        for rest in expand_permutations(option.strip() + prompt[end + 1 :])
    ]


def expand_prompts(text: str) -> list[str]:
    """Split on ``;``, expand each part and drop empty results.

    Raises:
        ValueError: A brace is not closed.
    """
    expanded = (result for part in split_top_level(text, ";") for result in expand_permutations(part.strip()))
    literal = (result.replace("\\,", ",").replace("\\;", ";").strip() for result in expanded)
    return [result for result in literal if result]
