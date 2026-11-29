import os
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATA_DIR = Path(os.environ.get("LABELER_DATA", Path(__file__).resolve().parents[1] / "data"))
IMAGE_DIR = DATA_DIR / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    f"sqlite:///{DATA_DIR / 'app.db'}",
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@event.listens_for(engine, "connect")
def _enable_foreign_keys(conn, _record):
    # SQLite ignores ON DELETE CASCADE unless this is switched on per connection
    conn.execute("PRAGMA foreign_keys=ON")


class Base(DeclarativeBase):
    pass


def _literal(value) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def create_schema():
    """Create missing tables, then add columns that newer code expects.

    create_all() never alters a table that already exists, so a database made
    by an older version would be missing columns. Adding a column with a
    default is the only kind of change made so far, which is simple enough to
    do here without bringing in a migration tool.
    """
    Base.metadata.create_all(engine)
    inspector = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            existing = {col["name"] for col in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                ddl = f"ALTER TABLE {table.name} ADD COLUMN {column.name} {column.type.compile(engine.dialect)}"
                if column.default is not None and column.default.is_scalar:
                    ddl += f" NOT NULL DEFAULT {_literal(column.default.arg)}"
                conn.execute(text(ddl))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_or_404(db: Session, model, pk: int):
    row = db.get(model, pk)
    if row is None:
        raise HTTPException(404, f"{model.__name__} {pk} not found")
    return row
