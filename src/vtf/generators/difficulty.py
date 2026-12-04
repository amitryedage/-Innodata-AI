from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DifficultyPreset = Literal["easy", "medium", "hard"]


class DifficultyKnobs(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    n_items: int = Field(default=6, ge=2, le=12)
    min_gap_pct: float = Field(default=5.0, gt=0.0, lt=100.0)
    clutter: float = Field(default=0.0, ge=0.0, le=1.0)
    label_font_size: int = Field(default=10, ge=7, le=16)
    noise: float = Field(default=0.0, ge=0.0, le=0.3)
    blur: float = Field(default=0.0, ge=0.0, le=2.5)
    rotation: int = Field(default=0, ge=0, le=45)
    contrast: float = Field(default=1.0, ge=0.3, le=1.0)
    distractors: int = Field(default=0, ge=0, le=3)


def knobs_for_preset(preset: DifficultyPreset) -> DifficultyKnobs:
    if preset == "easy":
        return DifficultyKnobs(
            n_items=5,
            min_gap_pct=15.0,
            clutter=0.0,
            label_font_size=11,
            noise=0.0,
            blur=0.0,
            rotation=0,
            contrast=1.0,
            distractors=0,
        )
    if preset == "medium":
        return DifficultyKnobs(
            n_items=7,
            min_gap_pct=6.0,
            clutter=0.4,
            label_font_size=9,
            noise=0.02,
            blur=0.3,
            rotation=15,
            contrast=0.85,
            distractors=1,
        )
    return DifficultyKnobs(
        n_items=10,
        min_gap_pct=3.0,
        clutter=0.8,
        label_font_size=8,
        noise=0.05,
        blur=0.8,
        rotation=30,
        contrast=0.65,
        distractors=2,
    )
