# Copyright (C) 2026 JoeyZzZzZz
# SPDX-License-Identifier: Apache-2.0
"""``sink_vocabulary.arg_ref`` — one call argument read into (form, root, path, cast, lead).

The shared reader behind every "the variable behind an argument" site. Synthetic, vendor-neutral
inputs only; the shapes are the ones real decompiler output takes."""

from __future__ import annotations

import time

import pytest

from treasure_map.lib.pattern.sink_vocabulary import (
    SAFE_FORMS,
    ArgRef,
    _is_type_text,
    arg_ref,
    format_string_ref,
    is_type_word,
)

# (text, form, lead, root, path, cast_type)
_TABLE = [
    ('"/x/y z"', "literal", None, None, None, None),
    ("*(char **)(p_2 + 4)", "load", "load", "p_2", "*(char **)(p_2 + 4)", None),
    ("(size_t)n0", "cast", "var", "n0", None, "size_t"),
    ("0xe - v3", "arith", "var", "v3", None, None),
    ("0x400U - v3", "arith", "var", "v3", None, None),
    ("p->len", "load", "load", "p", "p->len", None),
    ("p[7]", "load", "load", "p", "p[7]", None),
    ("p[7] - v5", "arith", "load", "p", "p[7]", None),
    ("s.u.e.length", "load", "load", "s", "s.u.e.length", None),
    ("(char *)p_2[1]", "load", "load", "p_2", "p_2[1]", "char *"),
    ("(char *)&buf", "addr_of", "var", "buf", None, "char *"),
    ("(char *)(p + 4)", "arith", "var", "p", None, "char *"),
    ("(char *)*p", "load", "load", "p", "*p", "char *"),
    ("(uint)n & 0x1f", "arith", "var", "n", None, "uint"),
    ("(Cls *)p_1", "cast", "var", "p_1", None, "Cls *"),
    ("(Box<int> *)0x40", "const_addr", None, None, None, "Box<int> *"),
    ("(Box<int>) *ptr", "load", "load", "ptr", "*ptr", "Box<int>"),
    ("(n) - 1", "arith", "var", "n", None, None),
    ("(Box<int>) -n", "arith", "var", "n", None, "Box<int>"),
    ("((Box<int>) (  ))", "none", None, None, None, "Box<int>"),
    ("strlen(src)", "call", "call", "src", None, None),
    ("(size_t)0x40", "literal", None, None, None, "size_t"),
    ("(char *)0x401234", "const_addr", None, None, None, "char *"),
    ("(char *)0x0", "const_addr", None, None, None, "char *"),
    ("buf + 4", "arith", "var", "buf", None, None),
    ("n * sizeof(int)", "arith", "var", "n", None, None),
    ("&arr[1]", "arith", "load", "arr", "arr[1]", None),
    ("PTR_s_HDD<_d>_write_error__x___0080f218", "none", None, None, None, None),
    ("size_t", "none", None, None, None, None),
]


@pytest.mark.parametrize("text,form,lead,root,path,cast", _TABLE)
def test_arg_ref_reads_each_shape(
    text: str, form: str, lead: str | None, root: str | None, path: str | None, cast: str | None
) -> None:
    r = arg_ref(text)
    assert (r.form, r.lead, r.root, r.path, r.cast_type) == (form, lead, root, path, cast), text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Box<Pair<int, long>, sizeof(x)> *", True),
        ("A<>B<C> *", True),
        ("<X>* T", True),  # the leading template leaves a space before the star
        ("sizeof*", True),  # only a whitespace-delimited sizeof is excluded
        ("*Box<int>", False),
        ("<Box<int>>", False),
        ("Box<int>2", False),
        ("Box<int>sizeof", False),
        ("Box<int>>", False),
        ("Box><int>", False),
        ("Box<Pair<int>", False),
        ("Box<int>::value", False),
    ],
)
def test_template_contents_are_opaque_word_separators(text: str, expected: bool) -> None:
    assert _is_type_text(text) is expected


def test_template_cast_in_a_call_preserves_the_outer_type_and_argument() -> None:
    body = "printf((  Box< Pair<int, long>, 4 >  * ) ( (size_t) p ), n);"
    assert format_string_ref(body, "printf") == ArgRef(
        "cast", "p", cast_type="Box< Pair<int, long>, 4 > *", lead="var"
    )
    assert format_string_ref('printf((Box<")"> *)p);', "printf") == ArgRef(
        "cast", "p", cast_type='Box<")"> *', lead="var"
    )
    assert format_string_ref("printf((Box<int> *)p", "printf") is None


@pytest.mark.parametrize("missing", [0, 1])
def test_deep_template_casts_are_read_without_rescanning_each_layer(missing: int) -> None:
    """The call and cast parentheses close even when the outer template does not.

    MUTATION (verified RED): remove one template layer per pass, with or without the last '>'.
    """
    depth = 16_384
    name = "T<" * depth + "int" + ">" * (depth - missing)
    start = time.process_time()
    ref = format_string_ref(f"printf(({name} *)p);", "printf")
    assert time.process_time() - start < 1.0
    if missing:
        assert ref == ArgRef("none")
    else:
        assert ref == ArgRef("cast", "p", cast_type=name + " *", lead="var")


def test_bad_suffix_does_not_retry_partitions_of_the_type_name() -> None:
    """MUTATION (verified RED): let an identifier backtrack into adjacent identifiers."""
    start = time.process_time()
    assert not _is_type_text("A" * 27 + ">")
    assert time.process_time() - start < 1.0


def test_angle_label_with_an_index_does_not_retry_every_angle() -> None:
    """MUTATION (verified RED): let the label prefix consume angles before the required one."""
    label = "PTR_" + "T<" * 16_384 + "int" + ">" * 16_384
    start = time.process_time()
    assert arg_ref(f"(T<int>){label}[i]") == ArgRef("load", None, label + "[i]", "T<int>", "load")
    assert time.process_time() - start < 1.0


def test_a_symbol_label_with_angles_is_one_atom_not_a_comparison() -> None:
    """A Ghidra ``PTR_``/``s_`` label carrying ``<``/``>`` is a single non-variable token.

    Two rules guard this, either enough on its own: the symbol-label match, and ``<``/``>`` being
    an operator only with whitespace on both sides. MUTATION (verified RED, compound): disabling
    BOTH (the label match AND the whitespace rule) splits the label into an ``arith`` with a bogus
    root; disabling either alone leaves the other."""
    r = arg_ref("PTR_s_HDD<_d>_write_error__x___0080f218")
    assert r.form == "none" and r.root is None


def test_a_number_cast_to_a_pointer_is_a_constant_address() -> None:
    """``(char *)0x401234`` is a constant address, not a loaded value and not a plain literal — so
    a sink argument of this form reports a constant-address boundary, never reached_sink.

    MUTATION (verified RED): drop the pointer-cast test -> it reads as a plain literal."""
    assert arg_ref("(char *)0x401234").form == "const_addr"
    assert arg_ref("(size_t)0x40").form == "literal"  # a non-pointer numeric cast stays a number


def test_safe_forms_are_only_var_addr_of_cast() -> None:
    assert SAFE_FORMS == frozenset({"var", "addr_of", "cast"})
    assert arg_ref("(char *)*p").form not in SAFE_FORMS  # a load is never a safe form
    assert arg_ref("x + y").form not in SAFE_FORMS


def test_is_type_word_covers_ghidra_and_fixed_width() -> None:
    for t in ("char", "size_t", "uint32", "int8", "uint16_t", "undefined4", "ushort", "FILE"):
        assert is_type_word(t), t
    for v in ("buf", "n0", "param_1", "inet_aton", "init_config"):
        assert not is_type_word(v), v
