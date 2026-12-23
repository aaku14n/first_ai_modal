"""Private, one-session connection. No database secret is written to disk or logs."""

import os
import re
import subprocess
import sys
from pathlib import Path

import psycopg
from psycopg.conninfo import conninfo_to_dict

ROOT = Path("artifacts/clip-registry")
PROMPT = """tell current application
activate
set answerBox to display dialog "Paste the PostgreSQL URL for Aayam Voice. " & ¬
"This session keeps it in memory only." default answer "" with hidden answer ¬
buttons {"Cancel", "Connect"} default button "Connect" cancel button "Cancel" ¬
with title "SYSPIN clip registry"
return text returned of answerBox
end tell"""


def connect():
    result = subprocess.run(["/usr/bin/osascript", "-e", PROMPT], capture_output=True)
    if result.returncode:
        print("Prompt canceled" if b"-128" in result.stderr else "Prompt unavailable", flush=True)
        return
    return connect_url(result.stdout.decode())


def connect_url(value):
    url = value.strip().strip("\"'")
    url = re.sub(r"^(?:export +)?[A-Za-z_][A-Za-z_0-9]*\s*=\s*", "", url).strip().strip("\"'")
    url = re.sub(r"^(?:jdbc:)?postgres(?:ql)?(?:\+[a-z0-9_]+)?://", "postgresql://", url, flags=re.I)
    if not url.startswith("postgresql://"):
        print("Expected full PostgreSQL URL" if url else "Empty input", flush=True)
        return
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    u = urlsplit(url)
    opts = [
        (k, v)
        for k, v in parse_qsl(u.query)
        if k not in ("schema", "connection_limit", "pool_timeout", "pgbouncer", "sslaccept")
    ]
    url = urlunsplit((u.scheme, u.netloc, u.path, urlencode(opts), ""))
    opt = conninfo_to_dict(url)
    if not opt.get("dbname") or not opt.get("host"):
        print("Database name and host required", flush=True)
        return
    if not set(opt) <= set(
        (
            "host port user password dbname sslmode sslrootcert sslcert sslkey "
            "connect_timeout channel_binding application_name"
        ).split()
    ):
        print("Unexpected connection options", flush=True)
        return
    if opt.get("sslmode") not in ("verify-full", "verify-ca", "require"):
        opt["sslmode"] = "require"
    opt.update(connect_timeout=12, application_name="SYSPIN registry setup")
    return psycopg.connect(**opt, autocommit=True)


def main():
    if sys.argv[1:] != ["--apply"]:
        raise SystemExit("Use --apply to import the reviewed stage snapshot")
    os.umask(0o077)
    db = connect()
    if not db:
        return
    with db:
        ok, create, exists, member = (
            db.execute("""SELECT ssl,has_database_privilege(current_database(),'CREATE'),
        to_regnamespace('syspin') IS NOT NULL,current_database()='tts_registry'
        FROM pg_stat_ssl WHERE pid=pg_backend_pid()""").fetchone()
        )
        print(
            "Verified session. TLS",
            ok,
            "schema creation",
            create,
            "existing schema",
            exists,
            "dedicated name",
            member,
            flush=True,
        )
        if not ok or not (create or exists):
            return
        from .sync import sync

        sync(db)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Connection or import failed", type(exc).__name__, getattr(exc, "sqlstate", None), flush=True)
        sys.exit(1)
