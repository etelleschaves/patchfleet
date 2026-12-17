"""Tests for patchfleet.codemods.modern_typing."""

from __future__ import annotations

import ast

import libcst as cst

from patchfleet.codemods.modern_typing import (
    RULE_CLEANUP_IMPORTS,
    RULE_DATETIME_UTCNOW,
    RULE_PEP585,
    RULE_PEP604_OPTIONAL,
    RULE_PEP604_UNION,
    ModernTypingTransformer,
    transform_modern_typing,
)


def _assert_idempotent(code: str, path: str = "sample.py") -> str:
    """Assert first pass produces valid Python and second pass is a strict no-op."""
    first = transform_modern_typing(code, path=path)
    assert first.error is None
    ast.parse(first.transformed_code)

    second = transform_modern_typing(first.transformed_code, path=path)
    assert second.error is None
    assert second.changed is False
    assert second.transformed_code == first.transformed_code
    assert second.edits == []
    return first.transformed_code


def test_nested_generics_and_full_import_removal() -> None:
    code = (
        "from typing import Dict, List, Optional, Tuple\n"
        "\n"
        "def fetch() -> Dict[str, Optional[List[Tuple[int, str]]]]:\n"
        "    return {}\n"
    )
    res = transform_modern_typing(code, path="nested.py")

    assert res.error is None
    assert res.changed is True
    assert res.path == "nested.py"
    assert res.transformed_code == (
        "def fetch() -> dict[str, list[tuple[int, str]] | None]:\n    return {}\n"
    )
    rule_ids = {e.rule_id for e in res.edits}
    assert rule_ids == {RULE_PEP585, RULE_PEP604_OPTIONAL, RULE_CLEANUP_IMPORTS}
    assert all(e.path == "nested.py" and e.applied for e in res.edits)
    _assert_idempotent(code, path="nested.py")


def test_all_pep585_generics() -> None:
    code = (
        "from typing import Dict, FrozenSet, List, Set, Tuple, Type\n"
        "\n"
        "a: List[int]\n"
        "b: Dict[str, float]\n"
        "c: Set[str]\n"
        "d: FrozenSet[bytes]\n"
        "e: Tuple[int, ...]\n"
        "f: Type[Exception]\n"
    )
    res = transform_modern_typing(code, path="pep585.py")

    assert res.changed is True
    assert res.transformed_code == (
        "a: list[int]\n"
        "b: dict[str, float]\n"
        "c: set[str]\n"
        "d: frozenset[bytes]\n"
        "e: tuple[int, ...]\n"
        "f: type[Exception]\n"
    )
    pep585_edits = [e for e in res.edits if e.rule_id == RULE_PEP585]
    assert len(pep585_edits) == 6
    cleanup_edits = [e for e in res.edits if e.rule_id == RULE_CLEANUP_IMPORTS]
    assert len(cleanup_edits) == 1
    _assert_idempotent(code)


def test_union_rewrites() -> None:
    code = (
        "from typing import List, Optional, Union\n"
        "\n"
        "x: Union[int, str] = 1\n"
        "y: Union[int, str, bytes] = b'a'\n"
        "z: Union[int] = 2\n"
        "nested: Union[List[int], Optional[str]] = None\n"
    )
    res = transform_modern_typing(code, path="unions.py")

    assert res.changed is True
    assert res.transformed_code == (
        "x: int | str = 1\n"
        "y: int | str | bytes = b'a'\n"
        "z: int = 2\n"
        "nested: list[int] | str | None = None\n"
    )
    rule_ids = [e.rule_id for e in res.edits]
    assert rule_ids.count(RULE_PEP604_UNION) == 4
    assert rule_ids.count(RULE_PEP604_OPTIONAL) == 1
    assert rule_ids.count(RULE_PEP585) == 1
    assert rule_ids.count(RULE_CLEANUP_IMPORTS) == 1
    _assert_idempotent(code)


def test_optional_deduplicates_none_and_handles_attribute_precedence() -> None:
    code = (
        "from typing import Optional\n"
        "\n"
        "a: Optional[Optional[int]] = None\n"
        "args = Optional[int].__args__\n"
    )
    res = transform_modern_typing(code)

    assert res.changed is True
    assert res.transformed_code == ("a: int | None = None\nargs = (int | None).__args__\n")
    _assert_idempotent(code)


def test_partial_import_cleanup_single_and_multiline() -> None:
    single = (
        "from typing import Any, Callable, Dict, List, Optional\n"
        "\n"
        "def run(cb: Callable[[List[int]], Dict[str, Optional[Any]]]) -> Any:\n"
        "    return cb([])\n"
    )
    res_single = transform_modern_typing(single)
    assert res_single.changed is True
    assert res_single.transformed_code == (
        "from typing import Any, Callable\n"
        "\n"
        "def run(cb: Callable[[list[int]], dict[str, Any | None]]) -> Any:\n"
        "    return cb([])\n"
    )
    assert any(e.rule_id == RULE_CLEANUP_IMPORTS for e in res_single.edits)
    _assert_idempotent(single)

    multiline = (
        "from typing import (\n"
        "    Any,  # keep me\n"
        "    Dict,\n"
        "    List,\n"
        "    Optional,\n"
        ")\n"
        "\n"
        "x: Dict[str, Optional[List[Any]]] = {}\n"
    )
    res_multi = transform_modern_typing(multiline)
    assert res_multi.changed is True
    assert res_multi.transformed_code == (
        "from typing import (\n    Any,  # keep me\n)\n\nx: dict[str, list[Any] | None] = {}\n"
    )
    _assert_idempotent(multiline)


def test_import_kept_when_still_referenced() -> None:
    code = (
        "from typing import Dict, List, Optional\n"
        "\n"
        "ALIAS = List\n"
        "x: List[int] = []\n"
        "y: Dict[str, Optional[int]] = {}\n"
    )
    res = transform_modern_typing(code)

    assert res.changed is True
    assert res.transformed_code == (
        "from typing import List\n"
        "\n"
        "ALIAS = List\n"
        "x: list[int] = []\n"
        "y: dict[str, int | None] = {}\n"
    )
    _assert_idempotent(code)


def test_import_cleanup_preserves_comments_and_type_checking_block() -> None:
    code_with_header = (
        "# File header comment\nfrom typing import List\n\nx: List[int] = []  # inline comment\n"
    )
    res_header = transform_modern_typing(code_with_header)
    assert res_header.changed is True
    assert "# File header comment" in res_header.transformed_code
    assert "# inline comment" in res_header.transformed_code
    assert "from typing import List" not in res_header.transformed_code
    assert "x: list[int] = []  # inline comment" in res_header.transformed_code
    _assert_idempotent(code_with_header)

    code_tc = (
        "from typing import TYPE_CHECKING\n"
        "\n"
        "if TYPE_CHECKING:\n"
        "    from typing import List\n"
        "\n"
        "def f(x: List[int]) -> List[int]:\n"
        "    return x\n"
    )
    res_tc = transform_modern_typing(code_tc)
    assert res_tc.changed is True
    assert "from typing import List" not in res_tc.transformed_code
    assert "pass" in res_tc.transformed_code
    _assert_idempotent(code_tc)


def test_aliased_and_module_qualified_typing() -> None:
    code = (
        "import typing\n"
        "from typing import List as TList, Optional as Opt\n"
        "\n"
        "a: TList[Opt[int]] = []\n"
        "b: typing.Dict[str, typing.Union[int, str]] = {}\n"
    )
    res = transform_modern_typing(code)

    assert res.changed is True
    assert res.transformed_code == (
        "import typing\n\na: list[int | None] = []\nb: dict[str, int | str] = {}\n"
    )
    _assert_idempotent(code)


def test_datetime_utcnow_adds_timezone_import() -> None:
    code = (
        "from datetime import datetime\n\ndef stamp() -> datetime:\n    return datetime.utcnow()\n"
    )
    res = transform_modern_typing(code, path="clock.py")

    assert res.changed is True
    assert res.transformed_code == (
        "from datetime import datetime, timezone\n"
        "\n"
        "def stamp() -> datetime:\n"
        "    return datetime.now(timezone.utc)\n"
    )
    assert [e.rule_id for e in res.edits] == [RULE_DATETIME_UTCNOW]
    _assert_idempotent(code, path="clock.py")


def test_datetime_utcnow_with_existing_timezone_multiline_and_module_import() -> None:
    already_imported = "from datetime import datetime, timezone\n\nnow = datetime.utcnow()\n"
    res1 = transform_modern_typing(already_imported)
    assert res1.transformed_code == (
        "from datetime import datetime, timezone\n\nnow = datetime.now(timezone.utc)\n"
    )
    _assert_idempotent(already_imported)

    multiline_import = "from datetime import (\n    datetime,\n)\n\nnow = datetime.utcnow()\n"
    res2 = transform_modern_typing(multiline_import)
    assert res2.transformed_code == (
        "from datetime import (\n"
        "    datetime,\n"
        "    timezone,\n"
        ")\n"
        "\n"
        "now = datetime.now(timezone.utc)\n"
    )
    _assert_idempotent(multiline_import)

    module_style = "import datetime\n\nnow = datetime.datetime.utcnow()\n"
    res3 = transform_modern_typing(module_style)
    assert res3.transformed_code == (
        "import datetime\n\nnow = datetime.datetime.now(datetime.timezone.utc)\n"
    )
    _assert_idempotent(module_style)

    aliased_tz = "from datetime import datetime as dt, timezone as tz\n\nnow = dt.utcnow()\n"
    res4 = transform_modern_typing(aliased_tz)
    assert res4.transformed_code == (
        "from datetime import datetime as dt, timezone as tz\n\nnow = dt.now(tz.utc)\n"
    )
    _assert_idempotent(aliased_tz)


def test_non_typing_and_shadowed_names_untouched() -> None:
    non_typing = (
        "from custom_types import Dict, List, Optional, Union\n"
        "from .typing import Tuple\n"
        "from fake_dt import datetime\n"
        "\n"
        "x: Dict[str, Optional[List[Union[int, Tuple[int, int]]]]] = {}\n"
        "t = datetime.utcnow()\n"
    )
    res_non = transform_modern_typing(non_typing)
    assert res_non.changed is False
    assert res_non.transformed_code == non_typing
    assert res_non.edits == []

    unimported = (
        "x: List[int] = []\n"
        "y: Optional[str] = None\n"
        "z: Union[int, str] = 1\n"
        "t = datetime.utcnow()\n"
    )
    res_unimp = transform_modern_typing(unimported)
    assert res_unimp.changed is False
    assert res_unimp.transformed_code == unimported
    assert res_unimp.edits == []

    module_shadow = (
        "from typing import List, Optional\n"
        "\n"
        "class List:\n"
        "    pass\n"
        "\n"
        "a: List[int]\n"
        "b: Optional[int] = None\n"
    )
    res_mod_shadow = transform_modern_typing(module_shadow)
    assert res_mod_shadow.changed is True
    assert res_mod_shadow.transformed_code == (
        "from typing import List\n\nclass List:\n    pass\n\na: List[int]\nb: int | None = None\n"
    )
    _assert_idempotent(module_shadow)

    param_and_local_shadow = (
        "from typing import List, Optional\n"
        "from datetime import datetime\n"
        "\n"
        "def pick(List: List[int], Optional: Optional[str] = None) -> int:\n"
        "    first = List[0]\n"
        "    other = Optional[0] if Optional else 0\n"
        "    return first + other\n"
        "\n"
        "def shadow_tz(timezone: str) -> object:\n"
        "    return datetime.utcnow()\n"
        "\n"
        "comp = [List[0] for List in [[1], [2]]]\n"
        "fn = lambda Optional: Optional[0]\n"
    )
    res_local = transform_modern_typing(param_and_local_shadow)
    assert res_local.changed is True
    assert res_local.transformed_code == (
        "from datetime import datetime\n"
        "\n"
        "def pick(List: list[int], Optional: str | None = None) -> int:\n"
        "    first = List[0]\n"
        "    other = Optional[0] if Optional else 0\n"
        "    return first + other\n"
        "\n"
        "def shadow_tz(timezone: str) -> object:\n"
        "    return datetime.utcnow()\n"
        "\n"
        "comp = [List[0] for List in [[1], [2]]]\n"
        "fn = lambda Optional: Optional[0]\n"
    )
    _assert_idempotent(param_and_local_shadow)


def test_syntax_error_handled_safely() -> None:
    bad_code = "from typing import List\ndef broken(:\n    pass\n"
    res = transform_modern_typing(bad_code, path="broken.py")

    assert res.path == "broken.py"
    assert res.changed is False
    assert res.original_code == bad_code
    assert res.transformed_code == bad_code
    assert res.edits == []
    assert res.error is not None
    assert "ParserSyntaxError" in res.error


def test_direct_transformer_visit_without_metadata_wrapper() -> None:
    code = "from typing import List, Optional\n\nx: Optional[List[str]] = None\n"
    tree = cst.parse_module(code)
    transformer = ModernTypingTransformer(path="direct.py")
    new_tree = tree.visit(transformer)

    assert new_tree.code == "x: list[str] | None = None\n"
    assert {e.rule_id for e in transformer.edits} == {
        RULE_PEP585,
        RULE_PEP604_OPTIONAL,
        RULE_CLEANUP_IMPORTS,
    }
    assert all(e.line_start == 1 for e in transformer.edits)


def test_line_numbers_populated_by_transform_modern_typing() -> None:
    code = "from typing import List\n\ndef f(x: List[int]) -> int:\n    return len(x)\n"
    res = transform_modern_typing(code, path="lines.py")
    pep585 = next(e for e in res.edits if e.rule_id == RULE_PEP585)
    cleanup = next(e for e in res.edits if e.rule_id == RULE_CLEANUP_IMPORTS)
    assert pep585.line_start == 3
    assert cleanup.line_start == 1


def test_preserves_string_forward_ref_unions_without_future_annotations() -> None:
    no_future = (
        "from typing import Optional, Union\n\n"
        'x: Optional["Console"] = None\n'
        'y: Union[str, "PathLike"] = ""\n'
    )
    res_no = transform_modern_typing(no_future, path="no_future.py")
    assert res_no.changed is False
    assert res_no.transformed_code == no_future

    with_future = (
        "from __future__ import annotations\n"
        "from typing import Optional, Union\n\n"
        'x: Optional["Console"] = None\n'
        'y: Union[str, "PathLike"] = ""\n'
    )
    res_yes = transform_modern_typing(with_future, path="with_future.py")
    assert res_yes.changed is True
    assert '"Console" | None' in res_yes.transformed_code
    assert 'str | "PathLike"' in res_yes.transformed_code
