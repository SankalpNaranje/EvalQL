"""A pipeline configuration: which model writes the SQL and which writes the answer.

Configurations are what Chat and Evals compare. A heavy model can write the SQL while a light,
cheap one writes the answer from the rows. Both are labels from the model registry (``evalql.settings``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from evalql.settings import model_registry

ARROW = "→"
PAIR_SEPARATORS = ("->", ARROW)


@dataclass(frozen=True)
class PipelineConfig:
    sql_model: str
    answer_model: str

    @classmethod
    def single(cls, model: str) -> "PipelineConfig":
        """One model for both steps."""
        return cls(model, model)

    @classmethod
    def parse(cls, text: str) -> "PipelineConfig":
        """``"SQL label -> Answer label"``, or one label for both steps."""
        for separator in PAIR_SEPARATORS:
            if separator in text:
                sql_model, _, answer_model = text.partition(separator)
                return cls(sql_model.strip(), answer_model.strip())
        return cls.single(text.strip())

    @classmethod
    def from_dict(cls, data: Mapping) -> "PipelineConfig":
        return cls(data["sql_model"], data["answer_model"])

    def to_dict(self) -> dict:
        return {"sql_model": self.sql_model, "answer_model": self.answer_model}

    @property
    def label(self) -> str:
        """The name shown in tables and used in result keys; unique within a run."""
        return self.sql_model if self.sql_model == self.answer_model else f"{self.sql_model} {ARROW} {self.answer_model}"

    @property
    def sql_model_id(self) -> str:
        return model_registry()[self.sql_model]

    @property
    def answer_model_id(self) -> str:
        return model_registry()[self.answer_model]

    @property
    def model_labels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.sql_model, self.answer_model)))


def validate_configs(configs: Iterable[PipelineConfig]) -> tuple[PipelineConfig, ...]:
    """At least one configuration, every model registered, no configuration listed twice."""
    configs = tuple(configs)
    if not configs:
        raise ValueError("Add at least one configuration.")
    registry = model_registry()
    unknown = sorted({label for config in configs for label in config.model_labels if label not in registry})
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}. Available: {', '.join(registry)}")
    labels = [config.label for config in configs]
    if duplicates := sorted({label for label in labels if labels.count(label) > 1}):
        raise ValueError(f"Configuration listed twice: {', '.join(duplicates)}")
    return configs


def models_used(configs: Iterable[PipelineConfig]) -> dict[str, str]:
    """Every model label the configurations use, mapped to its OpenRouter slug."""
    registry = model_registry()
    return {label: registry[label] for config in configs for label in config.model_labels}
