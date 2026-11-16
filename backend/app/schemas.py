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
    detector: str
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


class DetectIn(BaseModel):
    conf: float = Field(default=0.25, ge=0.01, le=0.99)


class DetectOut(BaseModel):
    annotations: list[AnnotationOut]
    skipped: dict[str, int]  # detected class -> count, for classes the project has no label for


class SegmentIn(BaseModel):
    points: list[Point] = Field(min_length=1)
    labels: list[Literal[0, 1]]  # 1 = on the object, 0 = background

    @model_validator(mode="after")
    def _match(self):
        if len(self.points) != len(self.labels):
            raise ValueError("points and labels must have the same length")
        if 1 not in self.labels:
            raise ValueError("at least one point must be on the object")
        return self


class SegmentOut(BaseModel):
    points: list[Point]
    score: float
