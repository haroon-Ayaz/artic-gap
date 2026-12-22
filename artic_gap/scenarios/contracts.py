"""Machine-readable contracts for files shared between stages."""

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator


class Site(BaseModel):
    model_config = ConfigDict(extra="forbid")
    radius: float = Field(ge=0)
    angles: list[float] = Field(min_length=3)
    length: float = Field(gt=0)
    left: bool
    lanes: int = Field(ge=1)
    speed: float = Field(gt=0)
    circle_speed: float = Field(default=8, gt=0)
    demand_vph: int | None = Field(default=None, gt=0)


class Scenario(BaseModel):
    version: int
    site: str
    recording: str
    frames: tuple[int, int]
    actors: list[tuple[int, str, float, float, float, float]]
    demand: int
    seed: int

    @model_validator(mode="after")
    def consistency(self):
        if self.frames[0] >= self.frames[1] or self.demand != len(self.actors):
            raise ValueError("invalid episode bounds or actor count")
        return self


class Metrics(RootModel[dict[str, tuple[str, str, float | None, str, bool]]]):
    """Each row holds formula, unit, optional threshold, source and geometry flag."""


def generate():
    cases: list[tuple[type[BaseModel], str]] = [
        (Site, "sites/*/site.yaml"),
        (Scenario, "data/scenarios/*/*.yaml"),
        (Metrics, "config/metrics.yaml"),
    ]
    for model, pattern in cases:
        for f in Path(".").glob(pattern):
            model.model_validate(yaml.safe_load(f.read_text()))
        Path(f"docs/{model.__name__}.schema.json").write_text(
            json.dumps(model.model_json_schema(), indent=2) + "\n"
        )


if __name__ == "__main__":
    generate()
