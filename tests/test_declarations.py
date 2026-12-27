from __future__ import annotations

import json

import pytest

from maskroute.datasets import (
    built_in_conventions,
    cityscapes_training_classes,
    cityscapes_void_raw_ids,
    make_ade20k_style_declaration,
    make_binary_declaration,
    make_cityscapes_raw_declaration,
    make_cityscapes_train_ids_declaration,
    make_custom8_declaration,
    make_onebased8_declaration,
)
from maskroute.declarations import (
    ClassSpec,
    Declaration,
    DeclarationError,
    canonical_lut,
    load_declaration,
    save_declaration,
    validate_declaration,
)


def test_built_in_declaration_sizes_and_cityscapes_metadata():
    by_id = {c.convention_id: c.declaration for c in built_in_conventions()}
    assert by_id["cityscapes_train_ids"].num_classes == 19
    assert by_id["cityscapes_raw_ids"].num_classes == 19
    assert by_id["ade20k_style_one_based"].num_classes == 150
    assert by_id["binary_background_foreground"].num_classes == 2
    assert by_id["custom_8class"].num_classes == 8
    assert make_onebased8_declaration().num_classes == 8

    training = cityscapes_training_classes()
    assert len(training) == 19
    assert [c.train_id for c in training] == list(range(19))

    train_decl = make_cityscapes_train_ids_declaration()
    assert [c.name for c in train_decl.classes] == [c.name for c in training]
    assert [c.target_id for c in train_decl.classes] == list(range(19))
    assert [c.raw_value for c in train_decl.classes] == list(range(19))
    assert train_decl.ignored_raw == (255,)

    raw_decl = make_cityscapes_raw_declaration()
    assert [(c.name, c.raw_value, c.target_id) for c in raw_decl.classes] == [
        (c.name, c.id, c.train_id) for c in training
    ]
    void_ids = set(cityscapes_void_raw_ids())
    assert void_ids.issubset(set(raw_decl.ignored_raw))
    assert 255 not in {c.raw_value for c in raw_decl.classes}

    ade = make_ade20k_style_declaration()
    assert sorted(c.raw_value for c in ade.classes) == list(range(1, 151))
    assert all(c.target_id == c.raw_value - 1 for c in ade.classes)
    assert ade.ignored_raw == (0,)

    binary = make_binary_declaration()
    assert [(c.name, c.raw_value, c.target_id) for c in binary.classes] == [
        ("background", 0, 0),
        ("foreground", 1, 1),
    ]
    custom8 = make_custom8_declaration()
    assert sorted(c.raw_value for c in custom8.classes) == list(range(8))
    assert sorted(c.target_id for c in custom8.classes) == list(range(8))


def test_validate_declaration_rejects_missing_or_implicit_inputs():
    with pytest.raises(DeclarationError):
        validate_declaration(None)
    with pytest.raises(DeclarationError):
        validate_declaration("cityscapes_train_ids")
    with pytest.raises(DeclarationError):
        validate_declaration({})
    with pytest.raises(DeclarationError):
        validate_declaration({"name": "x", "classes": [{"name": "a"}]})


@pytest.mark.parametrize(
    "classes,ignored,ignore_index",
    [
        (
            (ClassSpec("a", 0, 0), ClassSpec("b", 0, 1)),
            (255,),
            255,
        ),
        (
            (ClassSpec("a", 0, 0), ClassSpec("a", 1, 1)),
            (255,),
            255,
        ),
        (
            (ClassSpec("a", 0, 0), ClassSpec("b", 1, 2)),
            (255,),
            255,
        ),
        (
            (ClassSpec("a", 0, 0), ClassSpec("b", 1, 1)),
            (0, 255),
            255,
        ),
        (
            (ClassSpec("a", 0, 0), ClassSpec("b", 1, 1)),
            (255,),
            0,
        ),
        (
            (ClassSpec("a", 256, 0),),
            (255,),
            255,
        ),
        ((), (255,), 255),
    ],
)
def test_declaration_rejects_ambiguous_or_invalid_mappings(classes, ignored, ignore_index):
    with pytest.raises(DeclarationError):
        Declaration(name="bad", classes=tuple(classes), ignored_raw=tuple(ignored), ignore_index=ignore_index)


def test_declaration_json_roundtrip_and_save_load(tmp_path):
    decl = make_binary_declaration()
    data = decl.to_dict()
    assert Declaration.from_dict(data) == decl
    path = tmp_path / "decl.json"
    save_declaration(decl, path)
    assert json.loads(path.read_text(encoding="utf-8")) == data
    assert load_declaration(path) == decl


def test_canonical_lut_maps_classes_ignored_and_unknowns():
    decl = make_ade20k_style_declaration()
    lut = canonical_lut(decl)
    assert len(lut) == 256
    assert lut[0] == 255
    assert lut[1] == 0
    assert lut[150] == 149
    assert lut[255] == 255
    assert lut[200] == 255


def test_eval_id_alias_supported_and_validated():
    decl = Declaration(
        name="alias",
        classes=(ClassSpec("a", 0, 0, eval_id=0), ClassSpec("b", 1, 1, eval_id=1)),
        ignored_raw=(255,),
        ignore_index=255,
    )
    assert decl.class_by_name("b").resolved_eval_id() == 1
    with pytest.raises(DeclarationError):
        Declaration(
            name="alias_bad",
            classes=(ClassSpec("a", 0, 0, eval_id=1), ClassSpec("b", 1, 1, eval_id=1)),
            ignored_raw=(255,),
            ignore_index=255,
        )
