"""Tests for the Pydantic v1 -> v2 LibCST codemod."""

from __future__ import annotations

import ast
import textwrap

import libcst as cst
import pytest
from pydantic import ValidationError

from patchfleet.codemods.pydantic_v2 import PydanticV2Transformer, transform_pydantic_v2


def _assert_valid_python(code: str) -> None:
    ast.parse(code)


def _assert_idempotent(code: str, path: str = "sample.py") -> None:
    first = transform_pydantic_v2(code, path=path)
    assert first.error is None
    _assert_valid_python(first.transformed_code)
    second = transform_pydantic_v2(first.transformed_code, path=path)
    assert second.error is None
    assert second.changed is False
    assert second.edits == []
    assert second.transformed_code == first.transformed_code


def test_method_dict_and_preserves_plain_dict_calls() -> None:
    code = textwrap.dedent(
        """\
        import builtins
        from pydantic import BaseModel

        class User(BaseModel):
            name: str

            def export(self):
                return self.dict(exclude_none=True)

        u = User(name="Ada")
        as_dict = u.dict()
        plain = dict(a=1, b=2)
        builtin_plain = builtins.dict(x=3)
        """
    )
    res = transform_pydantic_v2(code, path="users.py")
    assert res.error is None
    assert res.changed is True
    assert "self.model_dump(exclude_none=True)" in res.transformed_code
    assert "u.model_dump()" in res.transformed_code
    assert "plain = dict(a=1, b=2)" in res.transformed_code
    assert "builtin_plain = builtins.dict(x=3)" in res.transformed_code
    rule_ids = [e.rule_id for e in res.edits]
    assert rule_ids == ["pydantic_v2.method_dict", "pydantic_v2.method_dict"]
    assert all(e.path == "users.py" for e in res.edits)
    _assert_idempotent(code)


def test_method_json_and_preserves_stdlib_json() -> None:
    code = textwrap.dedent(
        """\
        import json
        from pydantic import BaseModel

        class Item(BaseModel):
            sku: str

        item = Item(sku="abc")
        encoded = item.json(indent=2)
        parsed = json.loads(encoded)
        dumped = json.dumps(parsed)
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    assert "item.model_dump_json(indent=2)" in res.transformed_code
    assert "json.loads(encoded)" in res.transformed_code
    assert "json.dumps(parsed)" in res.transformed_code
    assert [e.rule_id for e in res.edits] == ["pydantic_v2.method_json"]
    _assert_idempotent(code)


def test_method_parse_obj_and_parse_raw_and_chaining() -> None:
    code = textwrap.dedent(
        """\
        from pydantic import BaseModel

        class Order(BaseModel):
            total: float

        o1 = Order.parse_obj({"total": 9.5})
        o2 = Order.parse_raw('{"total": 12.0}')
        d = Order.parse_obj({"total": 1.0}).dict()
        j = Order.parse_raw('{"total": 2.0}').json()
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    assert 'o1 = Order.model_validate({"total": 9.5})' in res.transformed_code
    assert """o2 = Order.model_validate_json('{"total": 12.0}')""" in res.transformed_code
    assert 'd = Order.model_validate({"total": 1.0}).model_dump()' in res.transformed_code
    assert """j = Order.model_validate_json('{"total": 2.0}').model_dump_json()""" in (
        res.transformed_code
    )
    rule_ids = [e.rule_id for e in res.edits]
    assert rule_ids.count("pydantic_v2.method_parse_obj") == 2
    assert rule_ids.count("pydantic_v2.method_parse_raw") == 2
    assert rule_ids.count("pydantic_v2.method_dict") == 1
    assert rule_ids.count("pydantic_v2.method_json") == 1
    _assert_idempotent(code)


def test_validator_decorator_updates_import_and_adds_classmethod() -> None:
    code = textwrap.dedent(
        """\
        from pydantic import BaseModel, validator

        class Account(BaseModel):
            email: str
            username: str

            @validator("email")
            def check_email(cls, v: str) -> str:
                if "@" not in v:
                    raise ValueError("invalid")
                return v

            @validator("username")
            @classmethod
            def check_username(cls, v: str) -> str:
                return v.strip()
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    assert "from pydantic import BaseModel, field_validator" in res.transformed_code
    assert (
        '    @field_validator("email")\n    @classmethod\n    def check_email'
        in res.transformed_code
    )
    # Existing @classmethod must not be duplicated.
    assert (
        '    @field_validator("username")\n    @classmethod\n    def check_username'
        in res.transformed_code
    )
    assert res.transformed_code.count("@classmethod") == 2
    assert all(e.rule_id == "pydantic_v2.validator_decorator" for e in res.edits)
    _assert_idempotent(code)


def test_validator_with_module_import_and_stacked_decorators() -> None:
    code = textwrap.dedent(
        """\
        import pydantic

        class Record(pydantic.BaseModel):
            a: str
            b: str

            @pydantic.validator("a")
            @pydantic.validator("b")
            def non_empty(cls, v: str) -> str:
                return v
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    assert (
        '    @pydantic.field_validator("a")\n'
        '    @pydantic.field_validator("b")\n'
        "    @classmethod\n"
        "    def non_empty"
    ) in res.transformed_code
    assert res.transformed_code.count("@classmethod") == 1
    _assert_idempotent(code)


def test_validator_import_deduplicated_when_field_validator_already_imported() -> None:
    code = textwrap.dedent(
        """\
        from pydantic import BaseModel, field_validator, validator

        class Widget(BaseModel):
            name: str

            @validator("name")
            def clean(cls, v: str) -> str:
                return v
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    assert "from pydantic import BaseModel, field_validator\n" in res.transformed_code
    assert res.transformed_code.count("field_validator") == 2  # 1 import + 1 decorator
    _assert_idempotent(code)


def test_config_class_conversion_and_import_injection() -> None:
    code = textwrap.dedent(
        """\
        from pydantic import BaseModel

        class Product(BaseModel):
            name: str
            price: float

            class Config:
                orm_mode = True
                allow_mutation = False
                extra = "forbid"
                anystr_strip_whitespace = True
                validate_assignment = True
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    assert "from pydantic import BaseModel, ConfigDict" in res.transformed_code
    assert "class Config:" not in res.transformed_code
    assert (
        'model_config = ConfigDict(from_attributes=True, frozen=True, extra="forbid", '
        "str_strip_whitespace=True, validate_assignment=True)"
    ) in res.transformed_code
    assert all(e.rule_id == "pydantic_v2.config_class" for e in res.edits)
    _assert_idempotent(code)


def test_config_class_import_handling_variants() -> None:
    # 1. Existing ConfigDict import is not duplicated.
    already_imported = textwrap.dedent(
        """\
        from pydantic import BaseModel, ConfigDict

        class A(BaseModel):
            x: int

            class Config:
                orm_mode = True
        """
    )
    res1 = transform_pydantic_v2(already_imported)
    assert res1.transformed_code.count("ConfigDict") == 2  # 1 import + 1 call
    _assert_idempotent(already_imported)

    # 2. Module-style `import pydantic` inserts `from pydantic import ConfigDict`.
    mod_import = textwrap.dedent(
        """\
        import pydantic

        class B(pydantic.BaseModel):
            x: int

            class Config:
                allow_mutation = True
        """
    )
    res2 = transform_pydantic_v2(mod_import)
    assert "import pydantic\nfrom pydantic import ConfigDict\n" in res2.transformed_code
    assert "model_config = ConfigDict(frozen=False)" in res2.transformed_code
    _assert_idempotent(mod_import)

    # 3. Multiline parenthesized import preserves clean formatting.
    multiline_import = textwrap.dedent(
        """\
        from pydantic import (
            BaseModel,
            Field,
        )

        class C(BaseModel):
            x: int = Field(default=1)

            class Config:
                orm_mode = True
        """
    )
    res3 = transform_pydantic_v2(multiline_import)
    assert "    ConfigDict,\n)" in res3.transformed_code
    _assert_idempotent(multiline_import)


def test_config_class_only_converted_in_basemodel_subclasses_and_simple_bodies() -> None:
    code = textwrap.dedent(
        """\
        from pydantic import BaseModel

        class BaseEntity(BaseModel):
            id: int

        class ChildEntity(BaseEntity):
            label: str

            class Config:
                orm_mode = True

        class PlainNonPydantic:
            class Config:
                orm_mode = True

        class ComplexModel(BaseModel):
            name: str

            class Config:
                orm_mode = True

                @staticmethod
                def helper():
                    return 1
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    # Transitive BaseModel subclass IS converted.
    assert "model_config = ConfigDict(from_attributes=True)" in res.transformed_code
    # Non-BaseModel class and complex Config class remain untouched.
    assert res.transformed_code.count("class Config:") == 2
    _assert_idempotent(code)


def test_non_pydantic_file_untouched() -> None:
    code = textwrap.dedent(
        """\
        from dataclasses import dataclass

        def validator(name):
            return lambda fn: fn

        @dataclass
        class Thing:
            name: str

            class Config:
                orm_mode = True

            @validator("name")
            def check(cls, v):
                return v

        t = Thing(name="x")
        _ = t.dict()
        _ = t.json()
        _ = Thing.parse_obj({})
        _ = Thing.parse_raw("{}")
        """
    )
    res = transform_pydantic_v2(code, path="non_pydantic.py")
    assert res.error is None
    assert res.changed is False
    assert res.edits == []
    assert res.transformed_code == code


def test_pydantic_v1_compat_import_untouched() -> None:
    code = textwrap.dedent(
        """\
        from pydantic.v1 import BaseModel

        class Legacy(BaseModel):
            x: int

        _ = Legacy.parse_obj({"x": 1}).dict()
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is False
    assert res.edits == []
    assert res.transformed_code == code


def test_preserves_comments_and_whitespace() -> None:
    code = textwrap.dedent(
        """\
        # Header comment explaining the module
        from pydantic import BaseModel, validator  # pydantic import comment


        class Customer(BaseModel):
            # Field comment
            name: str

            # Config section comment
            class Config:
                # Keep ORM compatibility
                orm_mode = True
                anystr_strip_whitespace = True

            # Validate customer name
            @validator("name")  # inline validator comment
            def check_name(cls, v: str) -> str:
                # Body comment
                return v


        def serialize(c: Customer) -> tuple[dict, str]:
            # Dump comments
            return c.dict(), c.json()  # serialize inline
        """
    )
    res = transform_pydantic_v2(code)
    assert res.error is None
    assert res.changed is True
    for comment in [
        "# Header comment explaining the module",
        "# pydantic import comment",
        "# Field comment",
        "# Config section comment",
        "# Keep ORM compatibility",
        "# Validate customer name",
        "# inline validator comment",
        "# Body comment",
        "# Dump comments",
        "# serialize inline",
    ]:
        assert comment in res.transformed_code
    _assert_idempotent(code)


def test_full_end_to_end_migration_executes_under_pydantic_v2() -> None:
    code = textwrap.dedent(
        """\
        from pydantic import BaseModel, validator

        class User(BaseModel):
            name: str
            age: int

            class Config:
                orm_mode = True
                allow_mutation = False
                anystr_strip_whitespace = True
                extra = "forbid"
                validate_assignment = True

            @validator("name")
            def name_non_empty(cls, v: str) -> str:
                if not v:
                    raise ValueError("name must not be empty")
                return v

        def roundtrip() -> tuple[dict, str, str]:
            u1 = User.parse_obj({"name": "  Ada  ", "age": 36})
            raw = u1.json()
            u2 = User.parse_raw(raw)
            return u2.dict(), raw, u2.name
        """
    )
    res = transform_pydantic_v2(code, path="app.py")
    assert res.error is None
    assert res.changed is True
    _assert_idempotent(code, path="app.py")

    expected_rules = {
        "pydantic_v2.method_dict",
        "pydantic_v2.method_json",
        "pydantic_v2.method_parse_obj",
        "pydantic_v2.method_parse_raw",
        "pydantic_v2.validator_decorator",
        "pydantic_v2.config_class",
    }
    assert expected_rules.issubset({e.rule_id for e in res.edits})

    namespace: dict[str, object] = {}
    exec(compile(res.transformed_code, "app.py", "exec"), namespace)
    roundtrip = namespace["roundtrip"]
    assert callable(roundtrip)
    dumped, raw_json, stripped_name = roundtrip()
    assert dumped == {"name": "Ada", "age": 36}
    assert '"Ada"' in raw_json
    assert stripped_name == "Ada"

    # Verify frozen=True from allow_mutation=False actually works at runtime.
    user_cls = namespace["User"]
    user = user_cls.model_validate({"name": "Grace", "age": 40})
    with pytest.raises(ValidationError):
        user.age = 41


def test_syntax_error_caught_cleanly() -> None:
    bad_code = "from pydantic import BaseModel\nclass Broken(:\n    pass\n"
    res = transform_pydantic_v2(bad_code, path="broken.py")
    assert res.changed is False
    assert res.error is not None
    assert res.original_code == bad_code
    assert res.transformed_code == bad_code
    assert res.edits == []


def test_direct_transformer_without_metadata_wrapper() -> None:
    code = "from pydantic import BaseModel\n\nclass M(BaseModel):\n    x: int\n\nM(x=1).dict()\n"
    tree = cst.parse_module(code)
    transformer = PydanticV2Transformer(path="direct.py")
    updated = tree.visit(transformer)
    assert "M(x=1).model_dump()" in updated.code
    assert len(transformer.edits) == 1
    assert transformer.edits[0].rule_id == "pydantic_v2.method_dict"
