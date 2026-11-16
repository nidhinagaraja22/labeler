from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Point = tuple[float, float]
Kind = Literal["box", "polygon"]
Source = Literal["manual", "detector", "sam"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class LabelIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")


class LabelOut(ORM):
    id: int
    name: str
    color: str


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    labels: list[str] = []


class ProjectOut(ORM):
    id: int
    name: str
    created_at: datetime
    labels: list[LabelOut]
    image_count: int = 0
    done_count: int = 0


class ImageOut(ORM):
    id: int
    filename: str
    width: int
    height: int
    done: bool
    annotation_count: int = 0


class ImagePatch(BaseModel):
    done: bool


class UploadResult(BaseModel):
    added: list[ImageOut]
    rejected: list[str]


def check_shape(kind: str, points: list[Point]):
    if kind == "box" and len(points) != 2:
        raise ValueError("a box needs exactly two corner points")
    if kind == "polygon" and len(points) < 3:
        raise ValueError("a polygon needs at least three points")


class AnnotationIn(BaseModel):
    label_id: int
    kind: Kind
    points: list[Point]
    source: Source = "manual"
    score: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _shape(self):
        check_shape(self.kind, self.points)
        return self


class AnnotationPatch(BaseModel):
    label_id: int | None = None
    points: list[Point] | None = None


class AnnotationOut(ORM):
    id: int
    image_id: int
    label_id: int
    kind: Kind
    points: list[Point]
    source: Source
    score: float | None
    edited: bool
