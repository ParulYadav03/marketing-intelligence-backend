import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv


SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
PROJECT_DIR = BACKEND_DIR.parent
SCHEMA_PATH = PROJECT_DIR / "supabase" / "schema.sql"


def _load_environment() -> None:
    for env_path in (BACKEND_DIR / ".env", PROJECT_DIR / ".env"):
        if env_path.is_file():
            load_dotenv(env_path)
            break


def _normalize_database_url(value: str) -> str:
    value = value.strip()
    for prefix in ("DATABASE_URL=", "SUPABASE_DB_URL="):
        while value.startswith(prefix):
            value = value[len(prefix) :].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]

    if value.startswith(("postgres://", "postgresql://")):
        parts = urlsplit(value)
        query = [(key, item) for key, item in parse_qsl(parts.query) if key.lower() != "pgbouncer"]
        value = urlunsplit(parts._replace(query=urlencode(query)))
    return value


def _run_postgres_setup(database_url: str) -> None:
    import psycopg2

    connection = psycopg2.connect(database_url)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
    finally:
        connection.close()

    print(f"Supabase schema created successfully from {SCHEMA_PATH}")


def _check_postgrest_table(url: str, key: str, table: str) -> bool | None:
    request = Request(
        f"{url.rstrip('/')}/rest/v1/{table}?select=id&limit=1",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
        },
    )
    try:
        with urlopen(request, timeout=15) as response:
            return response.status == 200
    except HTTPError as error:
        if error.code == 404:
            return False
        print(f"Could not verify {table} through PostgREST (HTTP {error.code}).")
    except (URLError, TimeoutError) as error:
        print(f"Could not verify {table} through PostgREST ({error}).")
    return None


def main() -> int:
    _load_environment()
    database_url = _normalize_database_url(
        os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL") or ""
    )
    if database_url:
        if not SCHEMA_PATH.is_file():
            print(f"Schema file not found: {SCHEMA_PATH}", file=sys.stderr)
            return 1
        try:
            _run_postgres_setup(database_url)
        except Exception as error:
            print(f"Supabase schema setup failed: {error}", file=sys.stderr)
            return 1
        return 0

    supabase_url = os.getenv("SUPABASE_URL")
    anon_key = os.getenv("SUPABASE_ANON_KEY")
    if not supabase_url or not anon_key:
        print("SUPABASE_URL and SUPABASE_ANON_KEY are required to check tables.")
        print(f"SQL schema file: {SCHEMA_PATH}")
        print("Configure the Supabase environment variables, then run this script again.")
        return 0

    states = {
        table: _check_postgrest_table(supabase_url, anon_key, table)
        for table in (
            "uploaded_files",
            "analyses",
            "recommendations_state",
            "recommendation_decisions",
            "analyses_history",
        )
    }
    if all(state is True for state in states.values()):
        print("All required Supabase tables are available through PostgREST.")
        return 0

    print(f"SQL schema file: {SCHEMA_PATH}")
    print("Run this SQL file in the Supabase SQL Editor to create the tables and policies.")
    for table, exists in states.items():
        if exists is False:
            print(f"Table '{table}' is missing.")
        elif exists is None:
            print(f"Could not confirm table '{table}' is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
