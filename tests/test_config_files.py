"""Reject malformed settings even when a fixture supplies its own Spark master."""

from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_yaml_configuration_files_parse() -> None:
    for path in sorted(CONFIGS.rglob("*.y*ml")):
        with path.open(encoding="utf-8") as stream:
            yaml.safe_load(stream)


def test_spark_masters_preserve_local_thread_counts() -> None:
    path = CONFIGS / "spark" / "default.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["masters"] == ["local[1]", "local[2]", "local[4]"]
