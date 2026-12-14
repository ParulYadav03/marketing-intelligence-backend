import io

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _csv_bytes(text: str) -> bytes:
    return text.encode("utf-8")


VALID_CSV = """date,campaign,channel,spend,revenue,clicks,conversions,impressions
2026-04-01,Spring Sale,Meta,500,1200,300,20,10000
2026-04-02,Spring Sale,Meta,450,900,280,15,9500
2026-04-03,Brand Search,Google,700,2100,400,35,12000
2026-04-04,Newsletter,Email,100,600,150,25,3000
2026-04-05,B2B Lead Gen,LinkedIn,600,800,120,8,5000
"""


def test_upload_valid_csv_returns_200_and_summary():
    response = client.post(
        "/api/upload",
        files={"file": ("data.csv", io.BytesIO(_csv_bytes(VALID_CSV)), "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert "summary" in body
    assert "preview" in body

    summary = body["summary"]
    assert summary["total_rows"] == 5
    assert summary["columns"] == [
        "date",
        "campaign",
        "channel",
        "spend",
        "revenue",
        "clicks",
        "conversions",
        "impressions",
    ]
    assert summary["date_range"]["start"] == "2026-04-01"
    assert summary["date_range"]["end"] == "2026-04-05"
    assert set(summary["channels"]) == {"Meta", "Google", "Email", "LinkedIn"}
    assert len(body["preview"]) == 5


def test_upload_missing_column_returns_400():
    bad_csv = """date,campaign,channel,spend,revenue,clicks,conversions
2026-04-01,Spring Sale,Meta,500,1200,300,20
"""
    response = client.post(
        "/api/upload",
        files={"file": ("bad.csv", io.BytesIO(_csv_bytes(bad_csv)), "text/csv")},
    )
    assert response.status_code == 400
    body = response.json()
    assert "error" in body
    assert "impressions" in body["error"]


def test_upload_rejects_invalid_date_with_row_number():
    invalid_csv = VALID_CSV.replace("2026-04-01", "not-a-date", 1)

    response = client.post(
        "/api/upload",
        files={"file": ("invalid-date.csv", io.BytesIO(_csv_bytes(invalid_csv)), "text/csv")},
    )

    assert response.status_code == 400
    assert "Invalid date data" in response.json()["error"]
    assert "date at row 2" in response.json()["error"]


def test_upload_preserves_rows_with_zero_spend_and_revenue():
    zero_metrics_csv = (
        "date,campaign,channel,spend,revenue,clicks,conversions,impressions\n"
        "2026-04-01,Organic,Search,0,0,12,2,100"
    )

    response = client.post(
        "/api/upload",
        files={"file": ("zero-metrics.csv", io.BytesIO(_csv_bytes(zero_metrics_csv)), "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["summary"]["total_rows"] == 1
    assert response.json()["preview"][0]["spend"] == 0


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("spend", "not-a-number"),
        ("revenue", ""),
        ("clicks", "-1"),
        ("impressions", "Infinity"),
    ],
)
def test_upload_rejects_invalid_numeric_values(column, value):
    headers = VALID_CSV.splitlines()[0].split(",")
    row = VALID_CSV.splitlines()[1].split(",")
    row[headers.index(column)] = value
    invalid_csv = "\n".join([VALID_CSV.splitlines()[0], ",".join(row)])

    response = client.post(
        "/api/upload",
        files={"file": ("invalid.csv", io.BytesIO(_csv_bytes(invalid_csv)), "text/csv")},
    )

    assert response.status_code == 400
    assert "Invalid numeric data" in response.json()["error"]
    assert column in response.json()["error"]
    assert "row 2" in response.json()["error"]


def test_upload_non_csv_returns_400():
    response = client.post(
        "/api/upload",
        files={"file": ("data.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "Only CSV files allowed"


def test_sample_returns_200():
    response = client.get("/api/sample")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["summary"]["total_rows"] == 20
    assert len(body["preview"]) == 5
    assert set(body["summary"]["channels"]) == {"Meta", "Google", "Email", "LinkedIn"}
