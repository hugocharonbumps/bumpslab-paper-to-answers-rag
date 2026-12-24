"""``docs/configuration.md`` lists every setting, with its real default."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import SecretStr

from atlas_rag.config import Settings

_DOC = Path(__file__).parents[2] / "docs" / "configuration.md"
# Read by the code outside ``Settings``.
_OTHER = {
    "ATLAS_API_KEY",
    "ATLAS_TENANT_ID",
    "DATABASE_URL",
    "LOG_LEVEL",
    "LOG_FORMAT",
    "ATLAS_MINERU_BIN",
    "ATLAS_MINERU_TIER",
}


def _documented() -> dict[str, str]:
    rows = re.findall(r"^\| `([A-Z0-9_]+)` \| ([^|]*) \|", _DOC.read_text(), flags=re.M)
    return {name: default.strip() for name, default in rows}


def test_every_setting_is_documented_and_nothing_else() -> None:
    settings = {name.upper() for name in Settings.model_fields}
    assert set(_documented()) == settings | _OTHER


def test_documented_defaults_are_the_real_ones() -> None:
    documented = _documented()
    for name, field in Settings.model_fields.items():
        default = field.default
        if isinstance(default, bool):
            expected = f"`{str(default).lower()}`"
        elif isinstance(default, int | float) or (isinstance(default, str) and default):
            expected = f"`{default}`"
        else:
            assert default in (None, "") or isinstance(default, SecretStr), name
            continue  # no default: the page words it ("none", "provider default"...)
        assert documented[name.upper()] == expected, name
