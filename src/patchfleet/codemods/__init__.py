"""LibCST codemod pack registry for patchfleet."""

from __future__ import annotations

from collections.abc import Callable

from patchfleet.codemods.modern_typing import transform_modern_typing
from patchfleet.codemods.pydantic_v2 import transform_pydantic_v2
from patchfleet.models import CodemodResult, FileEdit

CodemodFn = Callable[[str, str], CodemodResult]

PACKS: dict[str, tuple[CodemodFn, ...]] = {
    "pydantic_v2": (transform_pydantic_v2,),
    "modern_typing": (transform_modern_typing,),
    "all": (transform_pydantic_v2, transform_modern_typing),
}


def apply_pack_to_code(code: str, path: str, pack: str = "all") -> CodemodResult:
    """Apply a named codemod pack sequentially to source code."""
    if pack not in PACKS:
        raise ValueError(f"Unknown codemod pack {pack!r}. Choose from {sorted(PACKS)}")

    current = code
    all_edits: list[FileEdit] = []
    any_changed = False

    for fn in PACKS[pack]:
        res = fn(current, path)
        if res.error:
            return CodemodResult(
                path=path,
                changed=any_changed,
                original_code=code,
                transformed_code=current,
                edits=all_edits,
                error=res.error,
            )
        if res.changed:
            any_changed = True
            current = res.transformed_code
            all_edits.extend(res.edits)

    return CodemodResult(
        path=path,
        changed=any_changed,
        original_code=code,
        transformed_code=current,
        edits=all_edits,
    )


__all__ = [
    "PACKS",
    "apply_pack_to_code",
    "transform_modern_typing",
    "transform_pydantic_v2",
]
