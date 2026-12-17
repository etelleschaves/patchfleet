"""LibCST codemod for modernizing Python typing (PEP 585 / PEP 604) and datetime.utcnow()."""

from __future__ import annotations

import re
from collections.abc import Sequence

import libcst as cst
from libcst.metadata import PositionProvider

from patchfleet.models import CodemodResult, FileEdit

RULE_PEP585 = "typing.pep585_generics"
RULE_PEP604_OPTIONAL = "typing.pep604_optional"
RULE_PEP604_UNION = "typing.pep604_union"
RULE_CLEANUP_IMPORTS = "typing.cleanup_imports"
RULE_DATETIME_UTCNOW = "stdlib.datetime_utcnow"

PEP585_MAP: dict[str, str] = {
    "List": "list",
    "Dict": "dict",
    "Set": "set",
    "FrozenSet": "frozenset",
    "Tuple": "tuple",
    "Type": "type",
}

TARGET_TYPING_NAMES: frozenset[str] = frozenset(PEP585_MAP) | {"Optional", "Union"}

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _alias_name_str(alias: cst.ImportAlias) -> str | None:
    """Return the imported symbol name for a simple ImportAlias."""
    if isinstance(alias.name, cst.Name):
        return alias.name.value
    return None


def _alias_local_name(alias: cst.ImportAlias) -> str | None:
    """Return the local binding name created by an ImportAlias."""
    if alias.asname is not None and isinstance(alias.asname.name, cst.Name):
        return alias.asname.name.value
    if isinstance(alias.name, cst.Name):
        return alias.name.value
    if isinstance(alias.name, cst.Attribute):
        curr: cst.BaseExpression = alias.name
        while isinstance(curr, cst.Attribute):
            curr = curr.value
        if isinstance(curr, cst.Name):
            return curr.value
    return None


def _is_module_import_from(node: cst.ImportFrom, module_name: str) -> bool:
    """Check if an ImportFrom targets an absolute top-level module name."""
    return (
        len(node.relative) == 0
        and isinstance(node.module, cst.Name)
        and node.module.value == module_name
    )


def _extract_target_names(node: cst.CSTNode) -> set[str]:
    """Extract bound variable names from an assignment/for/with/except target."""
    if isinstance(node, cst.Name):
        return {node.value}
    if isinstance(node, cst.AssignTarget):
        return _extract_target_names(node.target)
    if isinstance(node, (cst.Tuple, cst.List)):
        names: set[str] = set()
        for el in node.elements:
            if isinstance(el, (cst.Element, cst.StarredElement)):
                names.update(_extract_target_names(el.value))
        return names
    if isinstance(node, cst.StarredElement):
        return _extract_target_names(node.value)
    if isinstance(node, cst.AsName):
        return _extract_target_names(node.name)
    return set()


def _extract_param_names(params: cst.Parameters) -> set[str]:
    """Extract all parameter names bound by a function or lambda signature."""
    names: set[str] = set()
    for p in (*params.posonly_params, *params.params, *params.kwonly_params):
        names.add(p.name.value)
    if isinstance(params.star_arg, cst.Param):
        names.add(params.star_arg.name.value)
    if isinstance(params.star_kwarg, cst.Param):
        names.add(params.star_kwarg.name.value)
    return names


def _extract_comp_targets(comp_for: cst.CompFor | None) -> set[str]:
    """Extract all target names bound by a comprehension's CompFor chain."""
    names: set[str] = set()
    curr = comp_for
    while curr is not None:
        names.update(_extract_target_names(curr.target))
        curr = curr.inner_for_in
    return names


class _LocalBindingsCollector(cst.CSTVisitor):
    """Collect names bound directly in a function or class body (non-recursive across scopes)."""

    def __init__(self, *, is_class_body: bool = False) -> None:
        self.is_class_body = is_class_body
        self.bound: set[str] = set()
        self.globals_or_nonlocals: set[str] = set()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self.bound.add(node.name.value)
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self.bound.add(node.name.value)
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_Assign(self, node: cst.Assign) -> bool:
        for target in node.targets:
            self.bound.update(_extract_target_names(target))
        return True

    def visit_AugAssign(self, node: cst.AugAssign) -> bool:
        self.bound.update(_extract_target_names(node.target))
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if not self.is_class_body or node.value is not None:
            self.bound.update(_extract_target_names(node.target))
        return True

    def visit_For(self, node: cst.For) -> bool:
        self.bound.update(_extract_target_names(node.target))
        return True

    def visit_WithItem(self, node: cst.WithItem) -> bool:
        if node.asname is not None:
            self.bound.update(_extract_target_names(node.asname))
        return True

    def visit_ExceptHandler(self, node: cst.ExceptHandler) -> bool:
        if node.name is not None:
            self.bound.update(_extract_target_names(node.name))
        return True

    def visit_NamedExpr(self, node: cst.NamedExpr) -> bool:
        self.bound.update(_extract_target_names(node.target))
        return True

    def visit_Import(self, node: cst.Import) -> bool:
        for alias in node.names:
            local = _alias_local_name(alias)
            if local:
                self.bound.add(local)
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        if not isinstance(node.names, cst.ImportStar):
            for alias in node.names:
                local = _alias_local_name(alias)
                if local:
                    self.bound.add(local)
        return False

    def visit_Global(self, node: cst.Global) -> bool:
        for item in node.names:
            self.globals_or_nonlocals.add(item.name.value)
        return False

    def visit_Nonlocal(self, node: cst.Nonlocal) -> bool:
        for item in node.names:
            self.globals_or_nonlocals.add(item.name.value)
        return False

    @property
    def local_names(self) -> set[str]:
        return self.bound - self.globals_or_nonlocals


class _ModuleImportCollector(cst.CSTVisitor):
    """Collect module-level typing/datetime imports and shadowed bindings."""

    def __init__(self) -> None:
        self.typing_imports: dict[str, str] = {}
        self.typing_module_names: set[str] = set()
        self.datetime_class_names: set[str] = set()
        self.datetime_timezone_alias: str | None = None
        self.datetime_module_names: set[str] = set()
        self.module_shadowed: set[str] = set()
        self.has_future_annotations: bool = False

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self.module_shadowed.add(node.name.value)
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self.module_shadowed.add(node.name.value)
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_Assign(self, node: cst.Assign) -> bool:
        for target in node.targets:
            self.module_shadowed.update(_extract_target_names(target))
        return True

    def visit_AugAssign(self, node: cst.AugAssign) -> bool:
        self.module_shadowed.update(_extract_target_names(node.target))
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if node.value is not None:
            self.module_shadowed.update(_extract_target_names(node.target))
        return True

    def visit_For(self, node: cst.For) -> bool:
        self.module_shadowed.update(_extract_target_names(node.target))
        return True

    def visit_WithItem(self, node: cst.WithItem) -> bool:
        if node.asname is not None:
            self.module_shadowed.update(_extract_target_names(node.asname))
        return True

    def visit_ExceptHandler(self, node: cst.ExceptHandler) -> bool:
        if node.name is not None:
            self.module_shadowed.update(_extract_target_names(node.name))
        return True

    def visit_Import(self, node: cst.Import) -> bool:
        for alias in node.names:
            local = _alias_local_name(alias)
            if not local:
                continue
            orig = _alias_name_str(alias)
            if orig == "typing":
                self.typing_module_names.add(local)
                self.typing_imports.pop(local, None)
            elif orig == "datetime":
                self.datetime_module_names.add(local)
                self.datetime_class_names.discard(local)
            else:
                self.module_shadowed.add(local)
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        if isinstance(node.names, cst.ImportStar):
            return False

        if _is_module_import_from(node, "__future__"):
            for alias in node.names:
                if _alias_name_str(alias) == "annotations":
                    self.has_future_annotations = True
            return False

        if _is_module_import_from(node, "typing"):
            for alias in node.names:
                orig = _alias_name_str(alias)
                local = _alias_local_name(alias)
                if orig and local and orig in TARGET_TYPING_NAMES:
                    self.typing_imports[local] = orig
                elif local:
                    self.module_shadowed.add(local)
            return False

        if _is_module_import_from(node, "datetime"):
            for alias in node.names:
                orig = _alias_name_str(alias)
                local = _alias_local_name(alias)
                if orig == "datetime" and local:
                    self.datetime_class_names.add(local)
                    self.datetime_module_names.discard(local)
                elif orig == "timezone" and local:
                    self.datetime_timezone_alias = local
                elif local:
                    self.module_shadowed.add(local)
            return False

        for alias in node.names:
            local = _alias_local_name(alias)
            if local:
                self.module_shadowed.add(local)
        return False


class _UsedNameCollector(cst.CSTVisitor):
    """Collect module-level names still referenced outside import statements."""

    def __init__(self) -> None:
        self.used_names: set[str] = set()
        self._shadow_stack: list[set[str]] = []
        self._pending_func_shadows: list[set[str]] = []
        self._pending_class_shadows: list[set[str]] = []
        self._pending_lambda_shadows: list[set[str]] = []
        self._in_string_ref_context: int = 0
        self._ignore_names: int = 0

    def _is_shadowed(self, name: str) -> bool:
        return any(name in scope for scope in self._shadow_stack)

    def visit_Import(self, node: cst.Import) -> bool:
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        return False

    def visit_Attribute_attr(self, node: cst.Attribute) -> None:
        self._ignore_names += 1

    def leave_Attribute_attr(self, node: cst.Attribute) -> None:
        self._ignore_names -= 1

    def visit_Arg_keyword(self, node: cst.Arg) -> None:
        self._ignore_names += 1

    def leave_Arg_keyword(self, node: cst.Arg) -> None:
        self._ignore_names -= 1

    def visit_Param_name(self, node: cst.Param) -> None:
        self._ignore_names += 1

    def leave_Param_name(self, node: cst.Param) -> None:
        self._ignore_names -= 1

    def visit_FunctionDef_name(self, node: cst.FunctionDef) -> None:
        self._ignore_names += 1

    def leave_FunctionDef_name(self, node: cst.FunctionDef) -> None:
        self._ignore_names -= 1

    def visit_ClassDef_name(self, node: cst.ClassDef) -> None:
        self._ignore_names += 1

    def leave_ClassDef_name(self, node: cst.ClassDef) -> None:
        self._ignore_names -= 1

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        collector = _LocalBindingsCollector(is_class_body=False)
        node.body.visit(collector)
        self._pending_func_shadows.append(_extract_param_names(node.params) | collector.local_names)
        return True

    def visit_FunctionDef_body(self, node: cst.FunctionDef) -> None:
        self._shadow_stack.append(self._pending_func_shadows[-1])

    def leave_FunctionDef_body(self, node: cst.FunctionDef) -> None:
        self._shadow_stack.pop()

    def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
        self._pending_func_shadows.pop()

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        collector = _LocalBindingsCollector(is_class_body=True)
        node.body.visit(collector)
        self._pending_class_shadows.append(collector.local_names)
        return True

    def visit_ClassDef_body(self, node: cst.ClassDef) -> None:
        self._shadow_stack.append(self._pending_class_shadows[-1])

    def leave_ClassDef_body(self, node: cst.ClassDef) -> None:
        self._shadow_stack.pop()

    def leave_ClassDef(self, node: cst.ClassDef) -> None:
        self._pending_class_shadows.pop()

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        self._pending_lambda_shadows.append(_extract_param_names(node.params))
        return True

    def visit_Lambda_body(self, node: cst.Lambda) -> None:
        self._shadow_stack.append(self._pending_lambda_shadows[-1])

    def leave_Lambda_body(self, node: cst.Lambda) -> None:
        self._shadow_stack.pop()

    def leave_Lambda(self, node: cst.Lambda) -> None:
        self._pending_lambda_shadows.pop()

    def visit_ListComp(self, node: cst.ListComp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_ListComp(self, node: cst.ListComp) -> None:
        self._shadow_stack.pop()

    def visit_SetComp(self, node: cst.SetComp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_SetComp(self, node: cst.SetComp) -> None:
        self._shadow_stack.pop()

    def visit_DictComp(self, node: cst.DictComp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_DictComp(self, node: cst.DictComp) -> None:
        self._shadow_stack.pop()

    def visit_GeneratorExp(self, node: cst.GeneratorExp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_GeneratorExp(self, node: cst.GeneratorExp) -> None:
        self._shadow_stack.pop()

    def visit_Annotation(self, node: cst.Annotation) -> bool:
        self._in_string_ref_context += 1
        return True

    def leave_Annotation(self, node: cst.Annotation) -> None:
        self._in_string_ref_context -= 1

    def visit_Assign(self, node: cst.Assign) -> bool:
        is_all = any(
            isinstance(t.target, cst.Name) and t.target.value == "__all__" for t in node.targets
        )
        if is_all:
            self._in_string_ref_context += 1
        return True

    def leave_Assign(self, node: cst.Assign) -> None:
        is_all = any(
            isinstance(t.target, cst.Name) and t.target.value == "__all__" for t in node.targets
        )
        if is_all:
            self._in_string_ref_context -= 1

    def visit_SimpleString(self, node: cst.SimpleString) -> bool:
        if self._in_string_ref_context > 0:
            for ident in _IDENT_RE.findall(node.value):
                if not self._is_shadowed(ident):
                    self.used_names.add(ident)
        return False

    def visit_Name(self, node: cst.Name) -> bool:
        if self._ignore_names == 0 and not self._is_shadowed(node.value):
            self.used_names.add(node.value)
        return False


def _make_bitor_op() -> cst.BitOr:
    return cst.BitOr(
        whitespace_before=cst.SimpleWhitespace(" "),
        whitespace_after=cst.SimpleWhitespace(" "),
    )


def _needs_parens_in_bitor(expr: cst.BaseExpression) -> bool:
    if expr.lpar and expr.rpar:
        return False
    if isinstance(
        expr,
        (
            cst.IfExp,
            cst.Lambda,
            cst.BooleanOperation,
            cst.Comparison,
            cst.NamedExpr,
            cst.Yield,
            cst.Tuple,
        ),
    ):
        return True
    if isinstance(expr, cst.UnaryOperation) and isinstance(expr.operator, cst.Not):
        return True
    return False


def _wrap_parens(expr: cst.BaseExpression) -> cst.BaseExpression:
    return expr.with_changes(
        lpar=(*expr.lpar, cst.LeftParen()),
        rpar=(cst.RightParen(), *expr.rpar),
    )


def _flatten_bitor_terms(expr: cst.BaseExpression) -> list[cst.BaseExpression]:
    if (
        isinstance(expr, cst.BinaryOperation)
        and isinstance(expr.operator, cst.BitOr)
        and not expr.lpar
        and not expr.rpar
    ):
        return _flatten_bitor_terms(expr.left) + _flatten_bitor_terms(expr.right)
    return [expr]


def _is_none_name(expr: cst.BaseExpression) -> bool:
    return isinstance(expr, cst.Name) and expr.value == "None"


def _build_bitor_chain(terms: Sequence[cst.BaseExpression]) -> cst.BaseExpression:
    flattened: list[cst.BaseExpression] = []
    seen_none = False
    for term in terms:
        for sub in _flatten_bitor_terms(term):
            if _is_none_name(sub):
                if seen_none:
                    continue
                seen_none = True
            flattened.append(_wrap_parens(sub) if _needs_parens_in_bitor(sub) else sub)

    result = flattened[0]
    for item in flattened[1:]:
        result = cst.BinaryOperation(left=result, operator=_make_bitor_op(), right=item)
    return result


def _needs_outer_parens_for_bitor(original_node: cst.CSTNode, parent: cst.CSTNode | None) -> bool:
    if parent is None:
        return False
    if isinstance(parent, cst.Attribute) and parent.value is original_node:
        return True
    if isinstance(parent, cst.Subscript) and parent.value is original_node:
        return True
    if isinstance(parent, cst.Call) and parent.func is original_node:
        return True
    if isinstance(parent, cst.Await) and parent.expression is original_node:
        return True
    if isinstance(parent, cst.UnaryOperation) and not isinstance(parent.operator, cst.Not):
        return True
    if isinstance(parent, cst.BinaryOperation) and not isinstance(parent.operator, cst.BitOr):
        return True
    return False


def _add_timezone_to_import(node: cst.ImportFrom) -> cst.ImportFrom:
    """Append `timezone` to an existing `from datetime import ...` statement."""
    if isinstance(node.names, cst.ImportStar) or len(node.names) == 0:
        return node

    aliases = list(node.names)
    last = aliases[-1]
    is_multiline = node.lpar is not None and isinstance(
        node.lpar.whitespace_after, cst.ParenthesizedWhitespace
    )

    if is_multiline:
        assert isinstance(node.lpar, cst.LeftParen)
        item_ws = node.lpar.whitespace_after
        if isinstance(last.comma, cst.Comma):
            closing_comma = last.comma
            aliases[-1] = last.with_changes(comma=cst.Comma(whitespace_after=item_ws))
            new_alias = cst.ImportAlias(name=cst.Name("timezone"), comma=closing_comma)
        else:
            aliases[-1] = last.with_changes(comma=cst.Comma(whitespace_after=item_ws))
            new_alias = cst.ImportAlias(name=cst.Name("timezone"))
    else:
        aliases[-1] = last.with_changes(comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))
        new_alias = cst.ImportAlias(name=cst.Name("timezone"))

    aliases.append(new_alias)
    return node.with_changes(names=aliases)


def _prune_typing_import(
    node: cst.ImportFrom, names_to_remove: set[str]
) -> tuple[cst.ImportFrom | None, list[str]]:
    """Remove unused typing aliases from `from typing import ...`.

    Returns `(updated_node_or_none, removed_names)`.
    """
    if isinstance(node.names, cst.ImportStar):
        return node, []

    orig_aliases = list(node.names)
    kept: list[cst.ImportAlias] = []
    removed: list[str] = []

    for alias in orig_aliases:
        local = _alias_local_name(alias)
        orig = _alias_name_str(alias)
        if local in names_to_remove and orig in TARGET_TYPING_NAMES:
            removed.append(orig)
        else:
            kept.append(alias)

    if not removed:
        return node, []

    if not kept:
        return None, removed

    # Fix comma / whitespace on the last kept alias if the original last alias was removed.
    if kept[-1] is not orig_aliases[-1]:
        last_kept = kept[-1]
        orig_last = orig_aliases[-1]
        if node.lpar is None:
            kept[-1] = last_kept.with_changes(comma=cst.MaybeSentinel.DEFAULT)
        else:
            is_multiline = isinstance(node.lpar.whitespace_after, cst.ParenthesizedWhitespace)
            if not is_multiline:
                kept[-1] = last_kept.with_changes(comma=cst.MaybeSentinel.DEFAULT)
            elif isinstance(last_kept.comma, cst.Comma):
                kept_ws = last_kept.comma.whitespace_after
                if isinstance(kept_ws, cst.ParenthesizedWhitespace):
                    closing_last_line = cst.SimpleWhitespace("")
                    if isinstance(orig_last.comma, cst.Comma) and isinstance(
                        orig_last.comma.whitespace_after, cst.ParenthesizedWhitespace
                    ):
                        closing_last_line = orig_last.comma.whitespace_after.last_line
                    kept[-1] = last_kept.with_changes(
                        comma=last_kept.comma.with_changes(
                            whitespace_after=kept_ws.with_changes(last_line=closing_last_line)
                        )
                    )

    return node.with_changes(names=kept), removed


def _extract_comment_lines(lines: Sequence[cst.EmptyLine]) -> list[cst.EmptyLine]:
    return [line for line in lines if line.comment is not None]


def _strip_leading_blank_lines(
    stmt: cst.SimpleStatementLine | cst.BaseCompoundStatement,
) -> cst.SimpleStatementLine | cst.BaseCompoundStatement:
    leading = list(stmt.leading_lines)
    idx = 0
    while idx < len(leading) and leading[idx].comment is None:
        idx += 1
    if idx == 0:
        return stmt
    return stmt.with_changes(leading_lines=leading[idx:])


class _ImportUpdater(cst.CSTTransformer):
    """Second-phase pass that cleans up unused typing imports and adds datetime.timezone."""

    def __init__(
        self,
        *,
        path: str,
        names_to_remove: set[str],
        add_timezone: bool,
        import_positions: dict[int, tuple[int, int]],
        edits: list[FileEdit],
    ) -> None:
        self._path = path
        self._names_to_remove = names_to_remove
        self._add_timezone = add_timezone
        self._timezone_added = False
        self._import_positions = import_positions
        self._edits = edits

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def _update_statement_list(
        self,
        body: Sequence[cst.SimpleStatementLine | cst.BaseCompoundStatement],
        *,
        is_module_top: bool,
    ) -> tuple[list[cst.SimpleStatementLine | cst.BaseCompoundStatement], list[cst.EmptyLine]]:
        new_body: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []
        pending_comments: list[cst.EmptyLine] = []
        removed_leading_stmt = False

        for idx, stmt in enumerate(body):
            if isinstance(stmt, cst.SimpleStatementLine):
                updated_smalls: list[cst.BaseSmallStatement] = []
                stmt_changed = False
                for small in stmt.body:
                    if isinstance(small, cst.ImportFrom):
                        new_small = self._process_import_from(small)
                        if new_small is None:
                            stmt_changed = True
                            continue
                        if new_small is not small:
                            stmt_changed = True
                        updated_smalls.append(new_small)
                    else:
                        updated_smalls.append(small)

                if not updated_smalls:
                    pending_comments.extend(_extract_comment_lines(stmt.leading_lines))
                    if idx == 0 and not new_body:
                        removed_leading_stmt = True
                    continue

                if stmt_changed:
                    if updated_smalls[-1] is not stmt.body[-1]:
                        updated_smalls[-1] = updated_smalls[-1].with_changes(
                            semicolon=cst.MaybeSentinel.DEFAULT
                        )
                    stmt = stmt.with_changes(body=updated_smalls)

            if pending_comments:
                stmt = stmt.with_changes(leading_lines=[*pending_comments, *stmt.leading_lines])
                pending_comments = []
            elif is_module_top and removed_leading_stmt and not new_body:
                stmt = _strip_leading_blank_lines(stmt)

            new_body.append(stmt)

        return new_body, pending_comments

    def _process_import_from(self, node: cst.ImportFrom) -> cst.ImportFrom | None:
        if self._names_to_remove and _is_module_import_from(node, "typing"):
            updated, removed = _prune_typing_import(node, self._names_to_remove)
            if removed:
                line_start, line_end = self._import_positions.get(id(node), (1, 1))
                names_desc = ", ".join(removed)
                action = (
                    f"Drop unused typing import ({names_desc})"
                    if updated is None
                    else f"Remove unused typing import(s): {names_desc}"
                )
                self._edits.append(
                    FileEdit(
                        path=self._path,
                        rule_id=RULE_CLEANUP_IMPORTS,
                        description=action,
                        line_start=line_start,
                        line_end=line_end,
                    )
                )
            return updated

        if (
            self._add_timezone
            and not self._timezone_added
            and _is_module_import_from(node, "datetime")
            and not isinstance(node.names, cst.ImportStar)
        ):
            has_datetime = any(_alias_name_str(a) == "datetime" for a in node.names)
            has_timezone = any(_alias_name_str(a) == "timezone" for a in node.names)
            if has_datetime and not has_timezone:
                self._timezone_added = True
                return _add_timezone_to_import(node)

        return node

    def leave_IndentedBlock(
        self, original_node: cst.IndentedBlock, updated_node: cst.IndentedBlock
    ) -> cst.IndentedBlock:
        new_body, pending_comments = self._update_statement_list(
            updated_node.body, is_module_top=False
        )
        if not new_body and len(original_node.body) > 0:
            pass_stmt = cst.SimpleStatementLine(
                body=[cst.Pass()],
                leading_lines=pending_comments,
            )
            return updated_node.with_changes(body=[pass_stmt])
        if pending_comments:
            return updated_node.with_changes(
                body=new_body, footer=[*pending_comments, *updated_node.footer]
            )
        return updated_node.with_changes(body=new_body)

    def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
        new_body, pending_comments = self._update_statement_list(
            updated_node.body, is_module_top=True
        )
        if pending_comments:
            return updated_node.with_changes(
                body=new_body, footer=[*pending_comments, *updated_node.footer]
            )
        return updated_node.with_changes(body=new_body)


class ModernTypingTransformer(cst.CSTTransformer):
    """LibCST transformer modernizing typing annotations and datetime.utcnow()."""

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, path: str = "<memory>") -> None:
        super().__init__()
        self.path = path
        self.edits: list[FileEdit] = []

        self._typing_imports: dict[str, str] = {}
        self._typing_module_names: set[str] = set()
        self._datetime_class_names: set[str] = set()
        self._datetime_timezone_alias: str | None = None
        self._datetime_module_names: set[str] = set()
        self._shadow_stack: list[set[str]] = []
        self._parent_stack: list[cst.CSTNode] = []

        self._pending_func_shadows: list[set[str]] = []
        self._pending_class_shadows: list[set[str]] = []
        self._pending_lambda_shadows: list[set[str]] = []

        self._rewritten_typing_locals: set[str] = set()
        self._need_timezone_import: bool = False
        self._has_future_annotations: bool = False
        self._import_positions: dict[int, tuple[int, int]] = {}

    def _is_shadowed(self, name: str) -> bool:
        return any(name in scope for scope in self._shadow_stack)

    def _node_lines(self, node: cst.CSTNode) -> tuple[int, int]:
        if PositionProvider not in self.metadata:
            return 1, 1
        pos = self.get_metadata(PositionProvider, node, default=None)
        if pos is None:
            return 1, 1
        return pos.start.line, pos.end.line

    def _record_edit(self, node: cst.CSTNode, rule_id: str, description: str) -> None:
        line_start, line_end = self._node_lines(node)
        self.edits.append(
            FileEdit(
                path=self.path,
                rule_id=rule_id,
                description=description,
                line_start=line_start,
                line_end=line_end,
            )
        )

    def on_visit(self, node: cst.CSTNode) -> bool:
        should_descend = super().on_visit(node)
        self._parent_stack.append(node)
        return should_descend

    def on_leave(
        self, original_node: cst.CSTNode, updated_node: cst.CSTNode
    ) -> cst.CSTNode | cst.RemovalSentinel:
        self._parent_stack.pop()
        return super().on_leave(original_node, updated_node)

    def visit_Module(self, node: cst.Module) -> bool:
        collector = _ModuleImportCollector()
        node.visit(collector)
        self._typing_imports = collector.typing_imports
        self._typing_module_names = collector.typing_module_names
        self._datetime_class_names = collector.datetime_class_names
        self._datetime_timezone_alias = collector.datetime_timezone_alias
        self._datetime_module_names = collector.datetime_module_names
        self._has_future_annotations = collector.has_future_annotations
        self._shadow_stack = [collector.module_shadowed]
        return True

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        if _is_module_import_from(node, "typing"):
            self._import_positions[id(node)] = self._node_lines(node)
        return False

    def visit_Import(self, node: cst.Import) -> bool:
        return False

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        collector = _LocalBindingsCollector(is_class_body=False)
        node.body.visit(collector)
        self._pending_func_shadows.append(_extract_param_names(node.params) | collector.local_names)
        return True

    def visit_FunctionDef_body(self, node: cst.FunctionDef) -> None:
        self._shadow_stack.append(self._pending_func_shadows[-1])

    def leave_FunctionDef_body(self, node: cst.FunctionDef) -> None:
        self._shadow_stack.pop()

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        self._pending_func_shadows.pop()
        return updated_node

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        collector = _LocalBindingsCollector(is_class_body=True)
        node.body.visit(collector)
        self._pending_class_shadows.append(collector.local_names)
        return True

    def visit_ClassDef_body(self, node: cst.ClassDef) -> None:
        self._shadow_stack.append(self._pending_class_shadows[-1])

    def leave_ClassDef_body(self, node: cst.ClassDef) -> None:
        self._shadow_stack.pop()

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.ClassDef:
        self._pending_class_shadows.pop()
        return updated_node

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        self._pending_lambda_shadows.append(_extract_param_names(node.params))
        return True

    def visit_Lambda_body(self, node: cst.Lambda) -> None:
        self._shadow_stack.append(self._pending_lambda_shadows[-1])

    def leave_Lambda_body(self, node: cst.Lambda) -> None:
        self._shadow_stack.pop()

    def leave_Lambda(self, original_node: cst.Lambda, updated_node: cst.Lambda) -> cst.Lambda:
        self._pending_lambda_shadows.pop()
        return updated_node

    def visit_ListComp(self, node: cst.ListComp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_ListComp(
        self, original_node: cst.ListComp, updated_node: cst.ListComp
    ) -> cst.ListComp:
        self._shadow_stack.pop()
        return updated_node

    def visit_SetComp(self, node: cst.SetComp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_SetComp(self, original_node: cst.SetComp, updated_node: cst.SetComp) -> cst.SetComp:
        self._shadow_stack.pop()
        return updated_node

    def visit_DictComp(self, node: cst.DictComp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_DictComp(
        self, original_node: cst.DictComp, updated_node: cst.DictComp
    ) -> cst.DictComp:
        self._shadow_stack.pop()
        return updated_node

    def visit_GeneratorExp(self, node: cst.GeneratorExp) -> bool:
        self._shadow_stack.append(_extract_comp_targets(node.for_in))
        return True

    def leave_GeneratorExp(
        self, original_node: cst.GeneratorExp, updated_node: cst.GeneratorExp
    ) -> cst.GeneratorExp:
        self._shadow_stack.pop()
        return updated_node

    def _resolve_typing_target(self, value: cst.BaseExpression) -> tuple[str | None, str | None]:
        """Resolve a Subscript target to `(typing_symbol, local_import_name_or_none)`."""
        if isinstance(value, cst.Name):
            local = value.value
            if local in self._typing_imports and not self._is_shadowed(local):
                return self._typing_imports[local], local
            return None, None

        if isinstance(value, cst.Attribute) and isinstance(value.value, cst.Name):
            mod_local = value.value.value
            attr_name = value.attr.value
            if (
                mod_local in self._typing_module_names
                and not self._is_shadowed(mod_local)
                and attr_name in TARGET_TYPING_NAMES
            ):
                return attr_name, None

        return None, None

    def leave_Subscript(
        self, original_node: cst.Subscript, updated_node: cst.Subscript
    ) -> cst.BaseExpression:
        typing_symbol, local_name = self._resolve_typing_target(updated_node.value)
        if typing_symbol is None:
            return updated_node

        # Rule 1: PEP 585 built-in generics
        if typing_symbol in PEP585_MAP:
            builtin_name = PEP585_MAP[typing_symbol]
            if local_name is not None:
                self._rewritten_typing_locals.add(local_name)
            self._record_edit(
                original_node,
                RULE_PEP585,
                f"Rewrite {typing_symbol}[...] -> {builtin_name}[...]",
            )
            return updated_node.with_changes(value=cst.Name(builtin_name))

        # Rule 2: PEP 604 Optional[T] -> T | None
        if typing_symbol == "Optional":
            if len(updated_node.slice) != 1:
                return updated_node
            first_slice = updated_node.slice[0].slice
            if not isinstance(first_slice, cst.Index):
                return updated_node
            # Evaluating `"ForwardRef" | None` raises TypeError at runtime without PEP 563
            if not self._has_future_annotations and isinstance(first_slice.value, cst.BaseString):
                return updated_node
            if local_name is not None:
                self._rewritten_typing_locals.add(local_name)
            self._record_edit(
                original_node,
                RULE_PEP604_OPTIONAL,
                "Rewrite Optional[T] -> T | None",
            )
            expr = _build_bitor_chain([first_slice.value, cst.Name("None")])
            return self._apply_outer_parens(original_node, updated_node, expr)

        # Rule 3: PEP 604 Union[A, B, ...] -> A | B | ...
        if typing_symbol == "Union":
            if not updated_node.slice:
                return updated_node
            terms: list[cst.BaseExpression] = []
            for element in updated_node.slice:
                if not isinstance(element.slice, cst.Index):
                    return updated_node
                terms.append(element.slice.value)
            if not self._has_future_annotations and any(isinstance(t, cst.BaseString) for t in terms):
                return updated_node
            if local_name is not None:
                self._rewritten_typing_locals.add(local_name)
            self._record_edit(
                original_node,
                RULE_PEP604_UNION,
                "Rewrite Union[A, B, ...] -> A | B | ...",
            )
            expr = _build_bitor_chain(terms)
            return self._apply_outer_parens(original_node, updated_node, expr)

        return updated_node

    def _apply_outer_parens(
        self,
        original_node: cst.Subscript,
        updated_node: cst.Subscript,
        expr: cst.BaseExpression,
    ) -> cst.BaseExpression:
        if updated_node.lpar or updated_node.rpar:
            expr = expr.with_changes(
                lpar=(*updated_node.lpar, *expr.lpar),
                rpar=(*expr.rpar, *updated_node.rpar),
            )
        parent = self._parent_stack[-1] if self._parent_stack else None
        if (
            isinstance(expr, cst.BinaryOperation)
            and not expr.lpar
            and _needs_outer_parens_for_bitor(original_node, parent)
        ):
            expr = _wrap_parens(expr)
        return expr

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.Call:
        # Rule 5: stdlib.datetime_utcnow
        if updated_node.args:
            return updated_node

        func = updated_node.func
        if not isinstance(func, cst.Attribute) or func.attr.value != "utcnow":
            return updated_node

        # Case 1: from datetime import datetime -> datetime.utcnow()
        if isinstance(func.value, cst.Name):
            cls_name = func.value.value
            if cls_name in self._datetime_class_names and not self._is_shadowed(cls_name):
                tz_name = self._datetime_timezone_alias or "timezone"
                if self._is_shadowed(tz_name):
                    return updated_node
                if self._datetime_timezone_alias is None:
                    self._need_timezone_import = True
                self._record_edit(
                    original_node,
                    RULE_DATETIME_UTCNOW,
                    f"Rewrite {cls_name}.utcnow() -> {cls_name}.now({tz_name}.utc)",
                )
                return updated_node.with_changes(
                    func=func.with_changes(attr=cst.Name("now")),
                    args=[
                        cst.Arg(
                            value=cst.Attribute(
                                value=cst.Name(tz_name),
                                attr=cst.Name("utc"),
                            )
                        )
                    ],
                )

        # Case 2: import datetime -> datetime.datetime.utcnow()
        if (
            isinstance(func.value, cst.Attribute)
            and func.value.attr.value == "datetime"
            and isinstance(func.value.value, cst.Name)
        ):
            mod_name = func.value.value.value
            if mod_name in self._datetime_module_names and not self._is_shadowed(mod_name):
                self._record_edit(
                    original_node,
                    RULE_DATETIME_UTCNOW,
                    f"Rewrite {mod_name}.datetime.utcnow() -> {mod_name}.datetime.now({mod_name}.timezone.utc)",
                )
                return updated_node.with_changes(
                    func=func.with_changes(attr=cst.Name("now")),
                    args=[
                        cst.Arg(
                            value=cst.Attribute(
                                value=cst.Attribute(
                                    value=cst.Name(mod_name),
                                    attr=cst.Name("timezone"),
                                ),
                                attr=cst.Name("utc"),
                            )
                        )
                    ],
                )

        return updated_node

    def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
        names_to_remove: set[str] = set()
        if self._rewritten_typing_locals:
            used_collector = _UsedNameCollector()
            updated_node.visit(used_collector)
            names_to_remove = self._rewritten_typing_locals - used_collector.used_names

        if not names_to_remove and not self._need_timezone_import:
            return updated_node

        updater = _ImportUpdater(
            path=self.path,
            names_to_remove=names_to_remove,
            add_timezone=self._need_timezone_import,
            import_positions=self._import_positions,
            edits=self.edits,
        )
        return updated_node.visit(updater)


def transform_modern_typing(code: str, path: str = "<memory>") -> CodemodResult:
    """Apply PEP 585, PEP 604, typing import cleanup, and datetime.utcnow() codemods."""
    try:
        tree = cst.parse_module(code)
    except cst.ParserSyntaxError as exc:
        return CodemodResult(
            path=path,
            changed=False,
            original_code=code,
            transformed_code=code,
            edits=[],
            error=f"ParserSyntaxError: {exc}",
        )

    wrapper = cst.MetadataWrapper(tree)
    transformer = ModernTypingTransformer(path=path)
    new_tree = wrapper.visit(transformer)
    transformed_code = new_tree.code
    return CodemodResult(
        path=path,
        changed=transformed_code != code,
        original_code=code,
        transformed_code=transformed_code,
        edits=transformer.edits,
        error=None,
    )
