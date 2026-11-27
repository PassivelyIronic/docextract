import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from docextract.db.models import DocumentRecord, DocumentStatus
from docextract.db.repository import DocumentRepository

BASE_TIME = datetime(2024, 1, 1, tzinfo=UTC)


def make_record(
    sha256: str = "a" * 64,
    status: DocumentStatus = DocumentStatus.COMPLETED,
    model: str = "m1",
    prompt_version: str = "v1",
    minutes: int = 0,
) -> DocumentRecord:
    return DocumentRecord(
        filename="invoice.pdf",
        sha256=sha256,
        kind="pdf",
        status=status,
        model=model,
        prompt_version=prompt_version,
        result={"total": "10.00"} if status is DocumentStatus.COMPLETED else None,
        created_at=BASE_TIME + timedelta(minutes=minutes),
    )


def test_save_assigns_id_and_get_reads_it_back(session: Session) -> None:
    repository = DocumentRepository(session)

    saved = repository.save(make_record())

    assert isinstance(saved.id, uuid.UUID)
    loaded = repository.get(saved.id)
    assert loaded is not None
    assert loaded.result == {"total": "10.00"}
    assert loaded.status is DocumentStatus.COMPLETED


def test_get_unknown_id_returns_none(session: Session) -> None:
    assert DocumentRepository(session).get(uuid.uuid4()) is None


def test_list_is_newest_first_with_paging(session: Session) -> None:
    repository = DocumentRepository(session)
    records = [repository.save(make_record(sha256=f"{i}" * 64, minutes=i)) for i in range(5)]

    page = repository.list(limit=2, offset=1)

    assert [r.id for r in page] == [records[3].id, records[2].id]


def test_list_filters_by_status(session: Session) -> None:
    repository = DocumentRepository(session)
    repository.save(make_record(status=DocumentStatus.COMPLETED))
    failed = repository.save(make_record(status=DocumentStatus.FAILED))

    assert [r.id for r in repository.list(status=DocumentStatus.FAILED)] == [failed.id]


def test_find_completed_matches_hash_prompt_and_model(session: Session) -> None:
    repository = DocumentRepository(session)
    repository.save(make_record(status=DocumentStatus.FAILED, minutes=5))
    repository.save(make_record(model="m2"))
    repository.save(make_record(prompt_version="v2"))
    expected = repository.save(make_record(minutes=1))

    found = repository.find_completed("a" * 64, prompt_version="v1", model="m1")

    assert found is not None
    assert found.id == expected.id
    assert repository.find_completed("b" * 64, prompt_version="v1", model="m1") is None


def test_status_is_stored_as_lowercase_value(session: Session) -> None:
    DocumentRepository(session).save(make_record(status=DocumentStatus.FAILED))

    stored = session.connection().exec_driver_sql("SELECT status FROM documents").scalar()

    assert stored == "failed"
