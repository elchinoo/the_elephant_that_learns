"""
init_db — create the lab schema and seed data. Run once after `docker compose up`.

    python bin/init_db.py
"""

import _bootstrap_path  # noqa: F401  (adds project root to sys.path)

from lab import db


def main() -> None:
    print("init_db: bootstrapping schema and seeding tables ...")
    db.bootstrap()
    print("init_db: done. Tables: lab_control, lab_metrics, lab_events, lab_bigtable.")


if __name__ == "__main__":
    main()
