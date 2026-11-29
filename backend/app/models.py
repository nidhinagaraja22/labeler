from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from .db import Base


def now():
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """SQLite stores datetimes without a timezone, so UTC is put back on read."""

    impl = DateTime
    cache_ok = True

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=timezone.utc) if value is not None else None


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    # weights file used for pre-labelling; a fine-tuned model replaces the stock one here
    detector: Mapped[str] = mapped_column(String(120), default="yolo11n.pt")
    # False turns the AI tools off for this project, which gives the
    # manual-only baseline that assisted labelling is compared against
    assist: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)

    # passive_deletes: children are removed by the database's ON DELETE CASCADE,
    # so SQLAlchemy doesn't load them first just to delete them one by one
    labels: Mapped[list["Label"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Label.id",
    )
    images: Mapped[list["Image"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Image.id",
    )


class Label(Base):
    __tablename__ = "labels"
    __table_args__ = (UniqueConstraint("project_id", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(60))
    color: Mapped[str] = mapped_column(String(7))

    project: Mapped[Project] = relationship(back_populates="labels")


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(255))  # name the user uploaded it under
    stored_as: Mapped[str] = mapped_column(String(64))  # name on disk inside IMAGE_DIR
    width: Mapped[int]
    height: Mapped[int]
    done: Mapped[bool] = mapped_column(default=False)
    # AI suggestions the user deleted. Once deleted the annotation row is gone,
    # so without these counters a rejected suggestion would leave no trace.
    rejected_detector: Mapped[int] = mapped_column(default=0)
    rejected_sam: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(
        back_populates="image",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Annotation.id",
    )


class Annotation(Base):
    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"))
    label_id: Mapped[int] = mapped_column(ForeignKey("labels.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(10))  # "box" or "polygon"
    # Pixel coordinates in the stored image. A box is [[x1, y1], [x2, y2]],
    # a polygon is its vertices in order.
    points: Mapped[list] = mapped_column(JSON)
    source: Mapped[str] = mapped_column(String(10), default="manual")  # manual | detector | sam
    score: Mapped[float | None] = mapped_column(default=None)
    # set when a model-made annotation has had its geometry changed by the user
    edited: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)

    image: Mapped[Image] = relationship(back_populates="annotations")


class WorkSession(Base):
    """Effort spent during one visit to an image in the editor."""

    __tablename__ = "work_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"))
    active_ms: Mapped[int]  # time with input, idle gaps left out (measured in the browser)
    clicks: Mapped[int]
    keys: Mapped[int]
    assist: Mapped[bool]  # whether the project had AI tools on at the time
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)
