# ===========================================================================
# PostgreSQL 16 + HypoPG for the lab.
#
# HypoPG (https://github.com/HypoPG/hypopg) adds HYPOTHETICAL indexes: you tell
# the planner "pretend this index exists" and ask EXPLAIN what it would do —
# with NO index build, NO disk, NO lock. That lets the missing-index advisor
# test and RANK many candidate index designs instantly against the current
# (no-index) baseline. It's the professional tool for exactly this job.
#
# It is a third-party extension, so it isn't in the base postgres image; we add
# it from the PGDG apt repo that the official image already trusts.
# ===========================================================================
FROM postgres:16

RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-16-hypopg \
    && rm -rf /var/lib/apt/lists/*
