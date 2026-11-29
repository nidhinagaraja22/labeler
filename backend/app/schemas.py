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
    assist: bool = True


class ProjectPatch(BaseModel):
    assist: bool | None = None
    detector: str | None = None


class SessionIn(BaseModel):
    active_ms: int = Field(ge=0, le=6 * 3600 * 1000)
    clicks: int = Field(ge=0)
    keys: int = Field(ge=0)


class ProjectOut(ORM):
    id: int
    name: str
    created_at: datetime
    detector: str
    assist: bool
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
    # The two fields below exist for undo. Putting a deleted shape back has to
    # restore its "edited" flag, and if it was an AI suggestion, take back the
    # rejection that was counted when it was deleted.
    edited: bool = False
    undo_reject: bool = False

    @model_validator(mode="after")
    def _shape(self):
        check_shape(self.kind, self.points)
        return self


class AnnotationPatch(BaseModel):
    label_id: int | None = None
    points: list[Point] | None = None
    # set by undo, to return a shape to exactly the state it was in
    edited: bool | None = None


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
    points: list[Point] = []
    labels: list[Literal[0, 1]] = []  # 1 = on the object, 0 = background
    box: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2 drawn around the object

    @model_validator(mode="after")
    def _match(self):
        if len(self.points) != len(self.labels):
            raise ValueError("points and labels must have the same length")
        if self.box is None and 1 not in self.labels:
            raise ValueError("needs a box or at least one point on the object")
        return self


class SegmentOut(BaseModel):
    points: list[Point]
    score: float
