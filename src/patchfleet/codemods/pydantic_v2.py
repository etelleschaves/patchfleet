"""LibCST codemod for migrating Pydantic v1 idioms to Pydantic v2."""

from __future__ import annotations

from collections.abc import Sequence

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider

from patchfleet.models import CodemodResult, FileEdit

_CONFIG_KEY_MAP: dict[str, str] = {
    "orm_mode": "from_attributes",
    "anystr_strip_whitespace": "str_strip_whitespace",
    "anystr_lower": "str_to_lower",
    "anystr_upper": "str_to_upper",
    "min_anystr_length": "str_min_length",
    "max_anystr_length": "str_max_length",
    "allow_population_by_field_name": "populate_by_name",
    "schema_extra": "json_schema_extra",
    "validate_all": "validate_default",
    "keep_untouched": "ignored_types",
}

_NON_MODEL_DICT_RECEIVERS: frozenset[str] = frozenset(
    {"builtins", "typing", "collections", "types"}
)


def _dotted_name(node: cst.BaseExpression | None) -> str | None:
    """Return dotted string for a Name or Attribute chain, else None."""
    if node is None:
        return None
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        prefix = _dotted_name(node.value)
        if prefix is not None:
            return f"{prefix}.{node.attr.value}"
    return None


def _is_pydantic_module(mod_name: str | None) -> bool:
    """Return True if module name refers to pydantic (excluding pydantic.v1)."""
    if not mod_name:
        return False
    if mod_name == "pydantic":
        return True
    return mod_name.startswith("pydantic.") and not mod_name.startswith("pydantic.v1")


def _asname_str(asname: cst.AsName | None) -> str | None:
    """Extract alias string from a LibCST AsName node."""
    if asname is None:
        return None
    return _dotted_name(asname.name)


class _PydanticImportScanner(cst.CSTVisitor):
    """Pre-scan a module to detect Pydantic imports and aliases."""

    def __init__(self) -> None:
        self.imports_pydantic: bool = False
        self.has_config_dict_import: bool = False
        self.has_field_validator_import: bool = False
        self.pydantic_module_aliases: set[str] = set()
        self.base_model_names: set[str] = set()
        self.validator_names: set[str] = set()

    def visit_Import(self, node: cst.Import) -> None:
        for alias in node.names:
            mod_name = _dotted_name(alias.name)
            if _is_pydantic_module(mod_name):
                self.imports_pydantic = True
                if mod_name == "pydantic":
                    bound = _asname_str(alias.asname) or "pydantic"
                    self.pydantic_module_aliases.add(bound)
                    self.base_model_names.add(f"{bound}.BaseModel")
                    self.validator_names.add(f"{bound}.validator")

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        if node.relative:
            return
        mod_name = _dotted_name(node.module)
        if not _is_pydantic_module(mod_name):
            return

        self.imports_pydantic = True
        if isinstance(node.names, cst.ImportStar):
            self.has_config_dict_import = True
            self.has_field_validator_import = True
            self.base_model_names.add("BaseModel")
            self.validator_names.add("validator")
            return

        for alias in node.names:
            imported = _dotted_name(alias.name)
            bound = _asname_str(alias.asname) or imported
            if imported == "ConfigDict":
                self.has_config_dict_import = True
            elif imported == "field_validator":
                self.has_field_validator_import = True
            elif imported in {"BaseModel", "GenericModel"} and bound:
                self.base_model_names.add(bound)
            elif imported == "validator" and bound:
                self.validator_names.add(bound)


def _base_expr_name(expr: cst.BaseExpression) -> str | None:
    """Extract class name from a base-class expression (unwrapping subscripts)."""
    if isinstance(expr, cst.Subscript):
        return _dotted_name(expr.value)
    return _dotted_name(expr)


def _is_classmethod_decorator(dec: cst.Decorator) -> bool:
    """Return True if decorator is @classmethod."""
    return isinstance(dec.decorator, cst.Name) and dec.decorator.value == "classmethod"


def _is_docstring_stmt(stmt: cst.BaseSmallStatement) -> bool:
    """Return True if a small statement is a standalone string literal."""
    if not isinstance(stmt, cst.Expr):
        return False
    return isinstance(stmt.value, (cst.SimpleString, cst.ConcatenatedString))


def _invert_bool_expr(expr: cst.BaseExpression) -> cst.BaseExpression:
    """Invert a boolean expression (used for allow_mutation -> frozen)."""
    if isinstance(expr, cst.Name):
        if expr.value == "False":
            return expr.with_changes(value="True")
        if expr.value == "True":
            return expr.with_changes(value="False")
    return cst.UnaryOperation(
        operator=cst.Not(whitespace_after=cst.SimpleWhitespace(" ")),
        expression=expr,
    )


def _extract_simple_config_entries(
    class_node: cst.ClassDef,
) -> tuple[list[tuple[str, cst.BaseExpression]], list[cst.EmptyLine]] | None:
    """Extract mapped (key, value) pairs from a simple inner ``class Config:``.

    Returns None if the class contains unsupported statements or no assignments.
    """
    if class_node.decorators:
        return None
    if class_node.bases:
        if len(class_node.bases) != 1 or _dotted_name(class_node.bases[0].value) != "object":
            return None

    small_stmts: list[cst.BaseSmallStatement] = []
    inner_comments: list[cst.EmptyLine] = []

    if isinstance(class_node.body, cst.IndentedBlock):
        for stmt in class_node.body.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                return None
            for line in stmt.leading_lines:
                if line.comment is not None:
                    inner_comments.append(line)
            small_stmts.extend(stmt.body)
    elif isinstance(class_node.body, cst.SimpleStatementSuite):
        small_stmts.extend(class_node.body.body)
    else:
        return None

    entries: list[tuple[str, cst.BaseExpression]] = []
    for small in small_stmts:
        if isinstance(small, cst.Pass) or _is_docstring_stmt(small):
            continue
        if isinstance(small, cst.Assign):
            if len(small.targets) != 1 or not isinstance(small.targets[0].target, cst.Name):
                return None
            key = small.targets[0].target.value
            val = small.value
        elif isinstance(small, cst.AnnAssign):
            if not isinstance(small.target, cst.Name) or small.value is None:
                return None
            key = small.target.value
            val = small.value
        else:
            return None

        if key == "allow_mutation":
            entries.append(("frozen", _invert_bool_expr(val)))
        else:
            mapped_key = _CONFIG_KEY_MAP.get(key, key)
            entries.append((mapped_key, val))

    if not entries:
        return None
    return entries, inner_comments


def _make_config_dict_stmt(
    entries: Sequence[tuple[str, cst.BaseExpression]],
    leading_lines: Sequence[cst.EmptyLine],
) -> cst.SimpleStatementLine:
    """Build ``model_config = ConfigDict(...)`` preserving leading lines."""
    no_space = cst.SimpleWhitespace("")
    args = [
        cst.Arg(
            keyword=cst.Name(key),
            value=value,
            equal=cst.AssignEqual(whitespace_before=no_space, whitespace_after=no_space),
        )
        for key, value in entries
    ]
    return cst.SimpleStatementLine(
        body=[
            cst.Assign(
                targets=[cst.AssignTarget(target=cst.Name("model_config"))],
                value=cst.Call(func=cst.Name("ConfigDict"), args=args),
            )
        ],
        leading_lines=list(leading_lines),
    )


def _append_import_alias(import_from: cst.ImportFrom, symbol: str) -> cst.ImportFrom:
    """Append a symbol to a ``from pydantic import ...`` statement cleanly."""
    if not isinstance(import_from.names, Sequence):
        return import_from
    names = list(import_from.names)
    for alias in names:
        if _dotted_name(alias.name) == symbol:
            return import_from

    if not names:
        return import_from.with_changes(names=[cst.ImportAlias(name=cst.Name(symbol))])

    last = names[-1]
    if isinstance(last.comma, cst.Comma):
        if len(names) >= 2 and isinstance(names[-2].comma, cst.Comma):
            names[-1] = last.with_changes(comma=names[-2].comma)
            names.append(cst.ImportAlias(name=cst.Name(symbol), comma=last.comma))
        elif isinstance(import_from.lpar, cst.LeftParen) and isinstance(
            import_from.lpar.whitespace_after, cst.ParenthesizedWhitespace
        ):
            names[-1] = last.with_changes(
                comma=cst.Comma(whitespace_after=import_from.lpar.whitespace_after)
            )
            names.append(cst.ImportAlias(name=cst.Name(symbol), comma=last.comma))
        else:
            names[-1] = last.with_changes(
                comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
            )
            names.append(cst.ImportAlias(name=cst.Name(symbol)))
    else:
        names[-1] = last.with_changes(comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))
        names.append(cst.ImportAlias(name=cst.Name(symbol)))

    return import_from.with_changes(names=names)


def _is_future_import(stmt: cst.BaseStatement) -> bool:
    if not isinstance(stmt, cst.SimpleStatementLine):
        return False
    return any(
        isinstance(small, cst.ImportFrom) and _dotted_name(small.module) == "__future__"
        for small in stmt.body
    )


def _is_pydantic_import_stmt(stmt: cst.BaseStatement) -> bool:
    if not isinstance(stmt, cst.SimpleStatementLine):
        return False
    for small in stmt.body:
        if isinstance(small, cst.Import):
            if any(_is_pydantic_module(_dotted_name(a.name)) for a in small.names):
                return True
        elif isinstance(small, cst.ImportFrom) and not small.relative:
            if _is_pydantic_module(_dotted_name(small.module)):
                return True
    return False


class PydanticV2Transformer(cst.CSTTransformer):
    """LibCST transformer migrating Pydantic v1 patterns to Pydantic v2.

    Only mutates files that import from ``pydantic`` to avoid false positives
    on non-Pydantic modules.
    """

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, path: str = "<memory>") -> None:
        super().__init__()
        self.path = path
        self.edits: list[FileEdit] = []
        self._imports_pydantic: bool = False
        self._has_config_dict_import: bool = False
        self._has_field_validator_import: bool = False
        self._pydantic_module_aliases: set[str] = set()
        self._base_model_names: set[str] = set()
        self._validator_names: set[str] = set()
        self._converted_config_class: bool = False
        self._first_pydantic_import_node: cst.CSTNode | None = None
        # Tracks nested scopes; True means directly inside a BaseModel subclass.
        self._scope_is_base_model: list[bool] = []

    def _record_edit(
        self,
        original_node: cst.CSTNode,
        rule_id: str,
        description: str,
    ) -> None:
        pos = (
            self.get_metadata(PositionProvider, original_node, None)
            if PositionProvider in self.metadata
            else None
        )
        if pos is None:
            start_line, end_line = 1, 1
        else:
            start_line, end_line = pos.start.line, pos.end.line
        self.edits.append(
            FileEdit(
                path=self.path,
                rule_id=rule_id,
                description=description,
                line_start=start_line,
                line_end=end_line,
            )
        )

    def visit_Module(self, node: cst.Module) -> bool | None:
        scanner = _PydanticImportScanner()
        node.visit(scanner)
        self._imports_pydantic = scanner.imports_pydantic
        self._has_config_dict_import = scanner.has_config_dict_import
        self._has_field_validator_import = scanner.has_field_validator_import
        self._pydantic_module_aliases = scanner.pydantic_module_aliases
        self._base_model_names = scanner.base_model_names or {"BaseModel"}
        self._validator_names = scanner.validator_names or {"validator"}
        if not self._imports_pydantic:
            return False
        return True

    def visit_Import(self, node: cst.Import) -> bool | None:
        if self._first_pydantic_import_node is None and any(
            _is_pydantic_module(_dotted_name(a.name)) for a in node.names
        ):
            self._first_pydantic_import_node = node
        return True

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool | None:
        if (
            self._first_pydantic_import_node is None
            and not node.relative
            and _is_pydantic_module(_dotted_name(node.module))
        ):
            self._first_pydantic_import_node = node
        return True

    def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
        is_base_model = any(
            _base_expr_name(base.value) in self._base_model_names for base in node.bases
        )
        if is_base_model:
            self._base_model_names.add(node.name.value)
        self._scope_is_base_model.append(is_base_model)
        return True

    def leave_ClassDef(
        self,
        original_node: cst.ClassDef,
        updated_node: cst.ClassDef,
    ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
        self._scope_is_base_model.pop()
        in_base_model = bool(self._scope_is_base_model and self._scope_is_base_model[-1])
        if not in_base_model or updated_node.name.value != "Config":
            return updated_node

        extracted = _extract_simple_config_entries(updated_node)
        if extracted is None:
            return updated_node

        entries, inner_comments = extracted
        leading_lines = [*updated_node.leading_lines, *inner_comments]
        self._converted_config_class = True
        self._record_edit(
            original_node,
            "pydantic_v2.config_class",
            "Convert inner class Config to model_config = ConfigDict(...)",
        )
        return _make_config_dict_stmt(entries, leading_lines)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
        self._scope_is_base_model.append(False)
        return True

    def _is_validator_decorator(self, dec: cst.Decorator) -> bool:
        expr = dec.decorator
        if not isinstance(expr, cst.Call):
            return False
        func_name = _dotted_name(expr.func)
        return func_name in self._validator_names

    def _rewrite_validator_decorator(self, dec: cst.Decorator) -> cst.Decorator:
        call = dec.decorator
        assert isinstance(call, cst.Call)
        if isinstance(call.func, cst.Name) and call.func.value == "validator":
            new_func: cst.BaseExpression = call.func.with_changes(value="field_validator")
        elif isinstance(call.func, cst.Attribute) and call.func.attr.value == "validator":
            new_func = call.func.with_changes(
                attr=call.func.attr.with_changes(value="field_validator")
            )
        else:
            new_func = call.func
        return dec.with_changes(decorator=call.with_changes(func=new_func))

    def leave_FunctionDef(
        self,
        original_node: cst.FunctionDef,
        updated_node: cst.FunctionDef,
    ) -> cst.FunctionDef:
        self._scope_is_base_model.pop()
        if not updated_node.decorators:
            return updated_node

        has_classmethod = any(_is_classmethod_decorator(d) for d in updated_node.decorators)
        new_decorators: list[cst.Decorator] = []
        last_validator_idx: int | None = None
        converted_any = False

        for orig_dec, upd_dec in zip(
            original_node.decorators, updated_node.decorators, strict=False
        ):
            if self._is_validator_decorator(upd_dec):
                converted_any = True
                rewritten = self._rewrite_validator_decorator(upd_dec)
                new_decorators.append(rewritten)
                last_validator_idx = len(new_decorators) - 1
                self._record_edit(
                    orig_dec,
                    "pydantic_v2.validator_decorator",
                    "Replace @validator(...) with @field_validator(...)",
                )
            else:
                new_decorators.append(upd_dec)

        if not converted_any:
            return updated_node

        if not has_classmethod and last_validator_idx is not None:
            classmethod_dec = cst.Decorator(decorator=cst.Name("classmethod"))
            new_decorators.insert(last_validator_idx + 1, classmethod_dec)

        return updated_node.with_changes(decorators=new_decorators)

    def leave_ImportFrom(
        self,
        original_node: cst.ImportFrom,
        updated_node: cst.ImportFrom,
    ) -> cst.ImportFrom | cst.RemovalSentinel:
        if updated_node.relative:
            return updated_node
        if not _is_pydantic_module(_dotted_name(updated_node.module)):
            return updated_node
        if isinstance(updated_node.names, cst.ImportStar):
            return updated_node

        names = list(updated_node.names)
        changed = False
        new_names: list[cst.ImportAlias] = []
        already_has_fv = self._has_field_validator_import or any(
            _dotted_name(a.name) == "field_validator" for a in names
        )

        for alias in names:
            if _dotted_name(alias.name) == "validator":
                changed = True
                if already_has_fv and alias.asname is None:
                    # Drop duplicate validator import when field_validator is already imported.
                    continue
                new_alias = alias.with_changes(name=cst.Name("field_validator"))
                new_names.append(new_alias)
                already_has_fv = True
                self._has_field_validator_import = True
            else:
                new_names.append(alias)

        if not changed:
            return updated_node

        self._record_edit(
            original_node,
            "pydantic_v2.validator_decorator",
            "Update import 'validator' to 'field_validator'",
        )

        if not new_names:
            return cst.RemoveFromParent()

        # Clean up a trailing comma left behind if the removed alias was last on a single line.
        if (
            len(new_names) < len(names)
            and isinstance(new_names[-1].comma, cst.Comma)
            and not isinstance(updated_node.lpar, cst.LeftParen)
        ):
            new_names[-1] = new_names[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)

        return updated_node.with_changes(names=new_names)

    def leave_Call(
        self,
        original_node: cst.Call,
        updated_node: cst.Call,
    ) -> cst.Call:
        func = updated_node.func
        if not isinstance(func, cst.Attribute):
            return updated_node

        method = func.attr.value
        if method == "dict":
            if isinstance(func.value, (cst.Dict, cst.DictComp)):
                return updated_node
            if isinstance(func.value, cst.Name) and func.value.value in _NON_MODEL_DICT_RECEIVERS:
                return updated_node
            self._record_edit(
                original_node,
                "pydantic_v2.method_dict",
                "Replace .dict(...) with .model_dump(...)",
            )
            new_func = func.with_changes(attr=func.attr.with_changes(value="model_dump"))
            return updated_node.with_changes(func=new_func)

        if method == "json":
            if isinstance(func.value, cst.Name) and func.value.value in _NON_MODEL_DICT_RECEIVERS:
                return updated_node
            self._record_edit(
                original_node,
                "pydantic_v2.method_json",
                "Replace .json(...) with .model_dump_json(...)",
            )
            new_func = func.with_changes(attr=func.attr.with_changes(value="model_dump_json"))
            return updated_node.with_changes(func=new_func)

        if method == "parse_obj":
            self._record_edit(
                original_node,
                "pydantic_v2.method_parse_obj",
                "Replace .parse_obj(...) with .model_validate(...)",
            )
            new_func = func.with_changes(attr=func.attr.with_changes(value="model_validate"))
            return updated_node.with_changes(func=new_func)

        if method == "parse_raw":
            self._record_edit(
                original_node,
                "pydantic_v2.method_parse_raw",
                "Replace .parse_raw(...) with .model_validate_json(...)",
            )
            new_func = func.with_changes(attr=func.attr.with_changes(value="model_validate_json"))
            return updated_node.with_changes(func=new_func)

        return updated_node

    def leave_Module(
        self,
        original_node: cst.Module,
        updated_node: cst.Module,
    ) -> cst.Module:
        if not self._converted_config_class or self._has_config_dict_import:
            return updated_node

        body = list(updated_node.body)
        # Prefer appending ConfigDict to an existing top-level ``from pydantic import ...``.
        for idx, stmt in enumerate(body):
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small_idx, small in enumerate(stmt.body):
                if (
                    isinstance(small, cst.ImportFrom)
                    and not small.relative
                    and _dotted_name(small.module) == "pydantic"
                    and isinstance(small.names, Sequence)
                ):
                    updated_small = _append_import_alias(small, "ConfigDict")
                    new_smalls = list(stmt.body)
                    new_smalls[small_idx] = updated_small
                    body[idx] = stmt.with_changes(body=new_smalls)
                    self._has_config_dict_import = True
                    self._record_edit(
                        self._first_pydantic_import_node or original_node,
                        "pydantic_v2.config_class",
                        "Import ConfigDict from pydantic",
                    )
                    return updated_node.with_changes(body=body)

        # Fallback: insert ``from pydantic import ConfigDict`` after the first pydantic import
        # (or after module docstring / __future__ imports).
        insert_idx = 0
        for idx, stmt in enumerate(body):
            if _is_pydantic_import_stmt(stmt):
                insert_idx = idx + 1
                break
        else:
            for idx, stmt in enumerate(body):
                if (
                    idx == 0
                    and isinstance(stmt, cst.SimpleStatementLine)
                    and len(stmt.body) == 1
                    and _is_docstring_stmt(stmt.body[0])
                ):
                    insert_idx = idx + 1
                elif _is_future_import(stmt):
                    insert_idx = idx + 1
                else:
                    break

        new_import = cst.SimpleStatementLine(
            body=[
                cst.ImportFrom(
                    module=cst.Name("pydantic"),
                    names=[cst.ImportAlias(name=cst.Name("ConfigDict"))],
                )
            ]
        )
        body.insert(insert_idx, new_import)
        self._has_config_dict_import = True
        self._record_edit(
            self._first_pydantic_import_node or original_node,
            "pydantic_v2.config_class",
            "Add 'from pydantic import ConfigDict'",
        )
        return updated_node.with_changes(body=body)


def transform_pydantic_v2(code: str, path: str = "<memory>") -> CodemodResult:
    """Apply Pydantic v1 -> v2 LibCST codemod rules to Python source code."""
    try:
        module = cst.parse_module(code)
    except cst.ParserSyntaxError as exc:
        return CodemodResult(
            path=path,
            changed=False,
            original_code=code,
            transformed_code=code,
            edits=[],
            error=str(exc),
        )

    transformer = PydanticV2Transformer(path=path)
    wrapper = MetadataWrapper(module)
    transformed_module = wrapper.visit(transformer)
    transformed_code = transformed_module.code
    changed = transformed_code != code

    return CodemodResult(
        path=path,
        changed=changed,
        original_code=code,
        transformed_code=transformed_code,
        edits=transformer.edits,
        error=None,
    )
