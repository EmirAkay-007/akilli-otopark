"""MySQL connection settings, read from the environment or from the .env file at the repo root.

The password never goes into code: .env is git-ignored. Variables already set in the
environment win over the file, so a different machine can override them without editing it.

    MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE
"""
import os
from pathlib import Path

import mysql.connector

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("MYSQL_HOST", "MYSQL_PORT", "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE")


def settings(env_file=ROOT / ".env"):
    values = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    values.update({k: os.environ[k] for k in KEYS if k in os.environ})
    missing = [k for k in KEYS if k not in values]
    if missing:
        raise SystemExit(f"missing database settings {missing}: put them in {env_file} or the environment")
    return values


def connect():
    s = settings()
    return mysql.connector.connect(host=s["MYSQL_HOST"], port=int(s["MYSQL_PORT"]), user=s["MYSQL_USER"],
                                   password=s["MYSQL_PASSWORD"], database=s["MYSQL_DATABASE"])


def engine():
    """SQLAlchemy engine with the same settings, for pandas.read_sql.

    pandas only supports SQLAlchemy connections (and sqlite3); given a mysql.connector
    connection it warns and is not tested against it. URL.create escapes the password,
    so characters such as @ or / in it cannot break the address.
    """
    from sqlalchemy import URL, create_engine
    s = settings()
    url = URL.create("mysql+mysqlconnector", username=s["MYSQL_USER"], password=s["MYSQL_PASSWORD"],
                     host=s["MYSQL_HOST"], port=int(s["MYSQL_PORT"]), database=s["MYSQL_DATABASE"])
    return create_engine(url)
