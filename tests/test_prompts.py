# this_file: tests/test_prompts.py
"""Prompt expansion."""

from __future__ import annotations

import pytest

from twat_genai.prompts import expand_prompts


@pytest.mark.parametrize(
    ("text", "prompts"),
    [
        ("plain, with commas", ["plain, with commas"]),
        ("one; two;", ["one", "two"]),
        ("a {red,blue} car", ["a red car", "a blue car"]),
        ("{a,b} {c,d}", ["a c", "a d", "b c", "b d"]),
        ("{a,{b,c} d}", ["a", "b d", "c d"]),
        ("{x;y,z} w", ["x;y w", "z w"]),
        (r"{red\, warm,blue} sky", ["red, warm sky", "blue sky"]),
        (r"one\; still one", ["one; still one"]),
        ("a }", ["a }"]),
        ("", []),
    ],
)
def test_expand_prompts(text, prompts):
    assert expand_prompts(text) == prompts


def test_expand_prompts_when_brace_is_open_then_value_error():
    with pytest.raises(ValueError, match="Unmatched brace"):
        expand_prompts("a {b,c")
