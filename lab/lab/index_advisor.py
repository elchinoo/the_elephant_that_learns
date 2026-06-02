"""
index_advisor
=============

Two complementary index analyses on the LIVE database:

1. **Index Overkill** (``analyze`` / ``drop_suggestions``) — indexes that cost a
   lot to maintain (their table is written constantly) yet are almost never used
   by a query. Pure write tax — safe removal candidates.

2. **Missing Indexes** (``suggest_missing_indexes`` / ``estimate_index_benefit``
   / ``apply_index``) — expensive queries that the planner satisfies with a full
   **sequential scan** because the column they filter on isn't indexed. We find
   them by taking the costliest queries from ``pg_stat_statements`` and running
   ``EXPLAIN (GENERIC_PLAN)`` (PostgreSQL 16+) on each — which plans the
   normalized, parameterized query **without executing it** — then looking for
   Seq Scan nodes with a Filter on an unindexed column. We estimate the savings
   by building the candidate index inside a transaction and re-planning, then
   ROLLING BACK (so nothing is persisted until a human approves it).

This is the talk's Section IV.B — both "drop the useless" and "add the missing".

Overkill method note: the static demo in ../src/index_advisor.py uses KMeans. On
a live DB you usually have only a handful of indexes per table, where k-means is
unstable — so we use a transparent rule (near-zero scans AND meaningful write
cost). Same Utility-vs-Cost idea, stable on small N.

This is the talk's Section IV.B, applied to the lab's real ``pg_stat_*`` stats
rather than synthetic data. We frame each index on a Utility-vs-Cost plane:

    Utility = idx_scan        (how often a query actually used this index)
    Cost    = table writes    (INSERT+UPDATE+DELETE on the parent table)

The lab seeds three never-queried decoy indexes on ``lab_events``; once the
churn knob runs, their parent table is written heavily while their scan count
stays at zero — so they land squarely in the low-utility / high-cost corner.

Note on method: the static demo in ../src/index_advisor.py uses KMeans here. On
a live DB you typically have only a handful of indexes per table, where k-means
is unstable — so we use a transparent rule (zero/near-zero scans AND meaningful
write cost). Same Utility-vs-Cost idea, stable on small N. The clustering
version is the scale-up when you analyse thousands of indexes at once.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import psycopg
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from lab import db


# An index is "overkill" if it's been scanned at most this many times while its
# parent table has taken at least this many writes. Deliberately simple and
# explainable — a DBA can see exactly why each index was flagged.
_SCAN_CEILING = 5
_WRITE_FLOOR = 1000


# Pull every user index with its utility (scans), its parent table's write
# volume (cost), and its on-disk size.
_INDEX_SQL = """
    SELECT
        i.relname        AS table,
        i.indexrelname   AS index,
        i.idx_scan       AS idx_scan,
        (t.n_tup_ins + t.n_tup_upd + t.n_tup_del) AS table_writes,
        pg_relation_size(i.indexrelid) / 1024.0 / 1024.0 AS size_mb,
        pg_get_indexdef(i.indexrelid) AS indexdef
    FROM pg_stat_user_indexes i
    JOIN pg_stat_user_tables  t ON i.relid = t.relid
    ORDER BY table_writes DESC, idx_scan ASC;
"""


def analyze(conn: psycopg.Connection) -> pd.DataFrame:
    """Return every index with utility, cost, size, and an overkill verdict.

    The returned DataFrame has a boolean ``is_overkill`` column and a
    human-readable ``verdict`` for each index.
    """
    with conn.cursor() as cur:
        cur.execute(_INDEX_SQL)
        rows = cur.fetchall()
        cols = [d.name for d in cur.description]
    df = pd.DataFrame(rows, columns=cols)

    if df.empty:
        return df

    # Numeric coercion (psycopg may hand back Decimal for the size division).
    df["idx_scan"] = df["idx_scan"].astype(int)
    df["table_writes"] = df["table_writes"].astype(int)
    df["size_mb"] = df["size_mb"].astype(float).round(2)

    # The overkill rule: barely scanned AND on a heavily-written table. Primary
    # keys are excluded — dropping them is never the advice here.
    is_pk = df["index"].str.endswith("_pkey")
    df["is_overkill"] = (
        (df["idx_scan"] <= _SCAN_CEILING)
        & (df["table_writes"] >= _WRITE_FLOOR)
        & (~is_pk)
    )

    # A friendly per-row verdict.
    def _verdict(row: pd.Series) -> str:
        if row["is_overkill"]:
            return "DROP candidate — write tax, never scanned"
        if row["index"].endswith("_pkey"):
            return "keep — primary key"
        if row["idx_scan"] > _SCAN_CEILING:
            return "keep — actively used"
        return "review — low writes so far"

    df["verdict"] = df.apply(_verdict, axis=1)
    return df


def drop_suggestions(df: pd.DataFrame) -> list[str]:
    """Build COMMENTED-OUT DROP statements for the flagged overkill indexes.

    Commented out on purpose: per the talk's Golden Rule, the model proposes and
    the DBA disposes. CONCURRENTLY avoids locking the table on a real system.
    """
    if df.empty or "is_overkill" not in df:
        return []
    statements: list[str] = []
    for _, row in df[df["is_overkill"]].iterrows():
        statements.append(
            f"-- {row['index']} on {row['table']}: scanned {row['idx_scan']} "
            f"times, table written {row['table_writes']} times "
            f"({row['size_mb']} MB)\n"
            f"-- DROP INDEX CONCURRENTLY {row['index']};"
        )
    return statements


# ===========================================================================
# MISSING INDEXES — find expensive seq-scan queries and propose indexes.
# ===========================================================================

# Only bother flagging a sequential scan whose planner cost is at least this —
# tiny tables are fine to scan, indexing them adds maintenance for no win.
_MIN_SEQ_SCAN_COST = 500.0

# How many top queries (by total time) to inspect from pg_stat_statements.
_TOP_QUERIES = 15

# Only surface a suggestion if the verified planner cost drop is at least this %
# — filters out indexes the planner wouldn't actually use.
_MIN_SAVINGS_PCT = 20.0

# Pull the costliest application queries to inspect. Excludes monitoring noise
# and the lab's own bookkeeping so we focus on the real workload.
_TOP_QUERIES_SQL = """
    SELECT queryid, query, calls, total_exec_time, mean_exec_time, rows
    FROM pg_stat_statements
    WHERE query ILIKE 'select%%'
      AND query NOT ILIKE '%%pg_stat_%%'
      AND query NOT ILIKE '%%lab_metrics%%'
      AND query NOT ILIKE '%%lab_control%%'
      AND query NOT ILIKE '%%lab_query_stats%%'
      AND query NOT ILIKE '%%explain%%'
    ORDER BY total_exec_time DESC
    LIMIT %s;
"""


def _explain_generic_plan(conn: psycopg.Connection, query: str) -> dict | None:
    """Return the top plan node from EXPLAIN (GENERIC_PLAN, FORMAT JSON), or None.

    GENERIC_PLAN (PostgreSQL 16+) plans a parameterized query (with ``$1``
    placeholders) WITHOUT executing it — exactly what we need for the normalized
    text stored in pg_stat_statements. Anything that can't be generic-planned
    (utility statements, multi-statement text) raises and we just skip it.
    """
    # One retry: an occasional transient (e.g. a stats race while the workload
    # is hammering the same tables) shouldn't make us silently drop a candidate.
    for attempt in range(2):
        try:
            with conn.cursor() as cur:
                cur.execute(f"EXPLAIN (GENERIC_PLAN, FORMAT JSON) {query}")
                result = cur.fetchone()[0]
            if isinstance(result, str):
                result = json.loads(result)
            return result[0]["Plan"]
        except Exception:
            if attempt == 0:
                continue
            return None


def _walk_seq_scans(node: dict):
    """Yield every Seq Scan node in a plan tree (depth-first)."""
    if node.get("Node Type") == "Seq Scan":
        yield node
    # Recurse into child plans, if any.
    for child in node.get("Plans", []):
        yield from _walk_seq_scans(child)


# Capture the column on the left of an EQUALITY/RANGE comparison in a Filter
# string such as "(status = $1)" / "((customer_id = $2))" / "(created_at >= $1)".
# We deliberately do NOT match LIKE ("~~"): a plain B-tree can't serve a
# leading-wildcard LIKE ('%x%'), so suggesting one there would be wrong (the
# benefit estimate confirms it'd save nothing). Such queries need a different
# fix (trigram/GIN), which is out of scope for this advisor.
_FILTER_COL_RE = re.compile(r"\(*\s*([a-z_][a-z0-9_]*)\s*(?:<=|>=|<>|=|<|>)")


def _filter_columns(filter_str: str) -> list[str]:
    """Extract the candidate filter column name(s) from a Seq Scan Filter."""
    cols = []
    for m in _FILTER_COL_RE.finditer(filter_str or ""):
        col = m.group(1)
        # Skip SQL keywords that can appear before operators.
        if col.lower() not in ("and", "or", "not") and col not in cols:
            cols.append(col)
    return cols


def _leading_index_columns(conn: psycopg.Connection, table: str) -> set[str]:
    """Return the set of columns that are the FIRST column of some index.

    Used to avoid suggesting an index that effectively already exists (an
    equality filter is served by an index whose leading column is that column).
    """
    sql = """
        SELECT a.attname
        FROM pg_index i
        JOIN pg_class c   ON c.oid = i.indrelid
        JOIN pg_attribute a
             ON a.attrelid = c.oid AND a.attnum = i.indkey[0]
        WHERE c.relname = %s;
    """
    with conn.cursor() as cur:
        cur.execute(sql, (table,))
        return {r[0] for r in cur.fetchall()}


def suggest_missing_indexes(conn: psycopg.Connection) -> pd.DataFrame:
    """Find expensive queries doing big seq scans and propose indexes for them.

    Returns a DataFrame (one row per suggestion) with the table, the filter
    column(s), the offending query, its workload cost (calls / total / mean
    time), the planner cost of the seq scan, and a ready ``CREATE INDEX``
    statement. Sorted by total time (biggest workload win first).
    """
    with conn.cursor() as cur:
        cur.execute(_TOP_QUERIES_SQL, (_TOP_QUERIES,))
        rows = cur.fetchall()

    seen: set[tuple] = set()
    suggestions: list[dict] = []

    for queryid, query, calls, total_ms, mean_ms, n_rows in rows:
        plan = _explain_generic_plan(conn, query)
        if plan is None:
            continue
        # Inspect each Seq Scan in this query's plan.
        for scan in _walk_seq_scans(plan):
            cost = float(scan.get("Total Cost", 0.0))
            table = scan.get("Relation Name")
            if cost < _MIN_SEQ_SCAN_COST or not table:
                continue
            filter_cols = _filter_columns(scan.get("Filter", ""))
            if not filter_cols:
                continue
            # Skip if the leading filter column is already the head of an index.
            already = _leading_index_columns(conn, table)
            if filter_cols[0] in already:
                continue

            order_cols = _order_by_columns(query)
            defs = _candidate_defs(filter_cols, order_cols)
            if not defs:
                continue

            # HypoPG-test the candidates (single + composite designs) and take
            # the BEST one — so the suggestion may be a TWO-column index when
            # that beats a single column (e.g. filter + ORDER BY served at once).
            ranking = _rank_candidates(conn, query, table, defs)
            candidates = ranking[~ranking["candidate"].str.startswith("(no index")]
            if candidates.empty:
                continue
            best = candidates.iloc[0]  # ranked by cost ascending → best first
            if best["improvement_pct"] < _MIN_SAVINGS_PCT:
                continue

            cols = list(best["columns"])
            key = (table, tuple(cols))
            if key in seen:
                continue
            seen.add(key)

            baseline_cost = ranking.loc[
                ranking["candidate"].str.startswith("(no index"), "est_cost"].iloc[0]

            suggestions.append({
                "table": table,
                "column": ", ".join(cols),   # display (may be composite)
                "columns": cols,             # the actual column list
                "leading_col": cols[0],      # used for the before/after measure
                "queryid": int(queryid) if queryid is not None else None,
                "calls": int(calls),
                "rows": int(n_rows) if n_rows is not None else 0,
                "total_exec_time_ms": round(float(total_ms), 1),
                "mean_exec_time_ms": round(float(mean_ms), 2),
                "cost_before": round(float(baseline_cost), 1),
                "cost_after": round(float(best["est_cost"]), 1),
                "savings_pct": float(best["improvement_pct"]),
                "query": query if len(query) < 90 else query[:87] + "...",
                "create_sql": best["create_sql"],
                # Kept so the dashboard can re-run the full candidate ranking.
                "full_query": query,
                "filter_cols": filter_cols,
                "order_cols": order_cols,
            })

    df = pd.DataFrame(suggestions)
    if not df.empty:
        df = df.sort_values("total_exec_time_ms", ascending=False).reset_index(drop=True)
    return df


def query_total_cost(conn: psycopg.Connection, query: str) -> float | None:
    """Planner Total Cost of the whole query via EXPLAIN (GENERIC_PLAN).

    Honours any HYPOTHETICAL indexes active on ``conn`` (HypoPG), so calling it
    before vs. after ``_hypopg_create`` gives the cost with/without the index.
    """
    plan = _explain_generic_plan(conn, query)
    return float(plan["Total Cost"]) if plan else None


# ---- HypoPG helpers --------------------------------------------------------
def _hypopg_reset(conn: psycopg.Connection) -> None:
    """Drop all hypothetical indexes on this connection."""
    with conn.cursor() as cur:
        cur.execute("SELECT hypopg_reset();")


def _hypopg_create(conn: psycopg.Connection, create_sql: str) -> None:
    """Create a HYPOTHETICAL index from a CREATE INDEX statement (no build).

    Strips a trailing ';' because hypopg_create_index wants a bare statement.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT hypopg_create_index(%s);", (create_sql.rstrip(";"),))


def estimate_index_benefit(query: str, create_sql: str) -> dict:
    """Cost before/after a candidate index, using HypoPG (no index is built).

    HypoPG creates the index only in the planner's imagination, so we get the
    planner's real with-index cost instantly — no build, no lock, no disk.
    Falls back to the transaction-rollback method if HypoPG isn't installed
    (e.g. when pointed at a non-lab database).
    """
    conn = db.connect()  # autocommit; EXPLAIN doesn't execute the query
    try:
        before = query_total_cost(conn, query)
        try:
            _hypopg_reset(conn)
            _hypopg_create(conn, create_sql)
            after = query_total_cost(conn, query)
        finally:
            _hypopg_reset(conn)
    except psycopg.errors.UndefinedFunction:
        # HypoPG not available — fall back to build-in-a-transaction + rollback.
        conn.close()
        return _estimate_benefit_via_rollback(query, create_sql)
    finally:
        conn.close()

    savings = None
    if before and after and before > 0:
        savings = round(100.0 * (before - after) / before, 1)
    return {"before_cost": before, "after_cost": after, "savings_pct": savings}


def _estimate_benefit_via_rollback(query: str, create_sql: str) -> dict:
    """Fallback estimate: build the index in a transaction, plan, ROLL BACK."""
    conn = db.connect(autocommit=False)
    try:
        before = query_total_cost(conn, query)
        with conn.cursor() as cur:
            cur.execute(create_sql)
        after = query_total_cost(conn, query)
        conn.rollback()
    finally:
        conn.close()
    savings = None
    if before and after and before > 0:
        savings = round(100.0 * (before - after) / before, 1)
    return {"before_cost": before, "after_cost": after, "savings_pct": savings}


def _order_by_columns(query: str) -> list[str]:
    """Extract the first ORDER BY column from a query, if any."""
    m = re.search(r"order\s+by\s+([a-z_][a-z0-9_]*)", query, re.IGNORECASE)
    return [m.group(1)] if m else []


def _index_sql(table: str, cols: list[str]) -> str:
    """A CREATE INDEX statement for one or more columns (composite-capable)."""
    name = ("idx_" + table + "_" + "_".join(cols))[:60]
    return f"CREATE INDEX {name} ON {table} ({', '.join(cols)});"


def _candidate_defs(filter_cols: list[str],
                    order_cols: list[str]) -> list[tuple]:
    """Propose alternative index designs to rank, as ``(label, columns)`` pairs.

    Includes the single leading-filter index, the **composite (filter, order)**
    that serves both the WHERE and the ORDER BY (no sort step), a composite of
    two filter columns when the query filters on two, and the sort-only index —
    so the ranking can show *why* a two-column index often wins.
    """
    defs: list[tuple] = []
    seen: set[tuple] = set()

    def add(cols: list[str]) -> None:
        key = tuple(cols)
        if key and key not in seen:
            seen.add(key)
            defs.append((", ".join(cols), cols))

    if filter_cols:
        lead = filter_cols[0]
        add([lead])                                  # single leading filter col
        for oc in order_cols:                        # composite filter + sort
            if oc != lead:
                add([lead, oc])
        if len(filter_cols) >= 2:                     # composite of two filters
            add([filter_cols[0], filter_cols[1]])
        for oc in order_cols:                         # sort-only (for contrast)
            if oc != lead:
                add([oc])
    return defs


def _node_types(node: dict) -> list[str]:
    """Collect every Node Type in a plan tree (depth-first)."""
    types = [node.get("Node Type", "")]
    for child in node.get("Plans", []):
        types.extend(_node_types(child))
    return types


def _plan_metrics(plan: dict | None) -> dict:
    """Derive cost / scan type / sort / hypo-index-use from ONE plan dict.

    Computing everything from a single EXPLAIN (rather than re-planning for each
    fact) keeps the numbers self-consistent and halves the planner calls.
    ``scan_type`` is the access method (Seq Scan vs Index/Bitmap/Index Only
    Scan); ``has_sort`` says whether an explicit Sort survives — the tell for
    whether a composite (filter + ORDER BY) index removed it.
    """
    if not plan:
        return {"cost": None, "used": False, "scan_type": "?", "has_sort": False}
    types = _node_types(plan)
    blob = json.dumps(plan)
    return {
        "cost": float(plan.get("Total Cost", 0.0)),
        "used": "btree_" in blob and "<" in blob,
        "scan_type": next((t for t in types if "Scan" in t), "?"),
        "has_sort": any("Sort" in t for t in types),
    }


def _rank_candidates(conn: psycopg.Connection, query: str, table: str,
                     defs: list[tuple]) -> pd.DataFrame:
    """HypoPG-test the no-index baseline + each candidate; return a ranked frame.

    All on ONE connection (HypoPG hypothetical indexes are session-local), and
    ONE EXPLAIN per candidate. Normalises every candidate's planner cost to the
    baseline (= 100%).
    """
    rows: list[dict] = []
    _hypopg_reset(conn)
    base = _plan_metrics(_explain_generic_plan(conn, query))
    rows.append({"candidate": "(no index — current)", "columns": [],
                 "create_sql": "", "est_cost": base["cost"], "used": False,
                 "scan_type": base["scan_type"], "has_sort": base["has_sort"]})

    for label, cols in defs:
        sql = _index_sql(table, cols)
        _hypopg_reset(conn)
        _hypopg_create(conn, sql)
        m = _plan_metrics(_explain_generic_plan(conn, query))
        if m["cost"] is None:
            continue
        rows.append({"candidate": label, "columns": cols, "create_sql": sql,
                     "est_cost": m["cost"], "used": m["used"],
                     "scan_type": m["scan_type"], "has_sort": m["has_sort"]})
    _hypopg_reset(conn)

    df = pd.DataFrame(rows)
    base = df.loc[df["candidate"].str.startswith("(no index"), "est_cost"].iloc[0]
    df["pct_of_baseline"] = (df["est_cost"] / base * 100).round(1)
    df["improvement_pct"] = (100 - df["pct_of_baseline"]).round(1)
    df = df.sort_values("est_cost").reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df


def rank_query_indexes(query: str, table: str, filter_cols: list[str],
                       order_cols: list[str]) -> pd.DataFrame:
    """Rank candidate index designs for one query vs the no-index baseline."""
    conn = db.connect()
    try:
        defs = _candidate_defs(filter_cols, order_cols)
        return _rank_candidates(conn, query, table, defs)
    finally:
        conn.close()


def pick_query_for_ranking(suggestions: pd.DataFrame):
    """Choose which suggestion to show a candidate ranking for.

    Prefer the highest-impact query that ALSO has an ORDER BY — those have a
    meaningful single-vs-composite comparison (a composite index can serve both
    the WHERE and the sort). Otherwise just take the top suggestion. Returns the
    chosen row (a Series) or None if there are no suggestions.
    """
    if suggestions is None or suggestions.empty:
        return None
    with_order = suggestions[suggestions["order_cols"].map(bool)]
    if not with_order.empty:
        return with_order.iloc[0]
    return suggestions.iloc[0]


def apply_index(create_sql: str) -> None:
    """Actually create the suggested index (the human-approved action)."""
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(create_sql)


# ===========================================================================
# ML-FLAVOURED PRIORITISATION — three ways to rank the same suggestions.
# ===========================================================================
# These augment (never replace) HypoPG's exact per-index cost estimate. They
# answer the questions the planner can't: which fix is worth the most once you
# count write cost (#2), which serves the biggest workload group (#1), and which
# query is about to get expensive (#3).

# Assumed maintenance cost (ms) an index pays per write on its parent table.
# A deliberately small, tunable constant that makes the read/write trade-off
# concrete and comparable to read time (both end up in milliseconds).
_WRITE_MAINT_MS = 0.02


def _table_write_counts(conn: psycopg.Connection) -> dict[str, int]:
    """Map table name -> cumulative write count (ins+upd+del) from stats."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT relname, n_tup_ins + n_tup_upd + n_tup_del "
            "FROM pg_stat_user_tables;"
        )
        return {r[0]: int(r[1]) for r in cur.fetchall()}


def _forecast_total_ms(conn: psycopg.Connection, queryid: int | None,
                       current_total_ms: float, horizon_min: float = 30.0) -> float:
    """Project a query's cumulative total_exec_time forward from its history.

    Fits a simple linear trend to (time, total_exec_time) points persisted in
    lab_query_stats for this queryid, and extrapolates ``horizon_min`` minutes
    ahead. This is the time-series signal (#3): a query whose cost is climbing
    fast should be indexed sooner. Falls back to the current value when there's
    too little history to fit a trend.
    """
    if queryid is None:
        return current_total_ms
    with conn.cursor() as cur:
        cur.execute(
            "SELECT extract(epoch FROM ts), total_exec_time_ms "
            "FROM lab_query_stats WHERE queryid = %s ORDER BY ts;",
            (queryid,),
        )
        hist = cur.fetchall()
    if len(hist) < 3:
        return current_total_ms  # not enough history to trust a trend

    t = np.array([float(r[0]) for r in hist])
    y = np.array([float(r[1]) for r in hist])
    t = t - t[0]  # seconds since first sample (keeps the fit well-conditioned)
    # Least-squares slope (ms per second). polyfit deg=1 -> [slope, intercept].
    slope, intercept = np.polyfit(t, y, 1)
    projected = intercept + slope * (t[-1] + horizon_min * 60.0)
    # Never project below the current value (cost doesn't un-happen).
    return float(max(current_total_ms, projected))


def score_suggestions(conn: psycopg.Connection, sug: pd.DataFrame) -> pd.DataFrame:
    """Augment suggestions with three ML-flavoured priority scores + ranks.

    Adds, per suggestion:
      net_benefit_ms     (#2) read time saved minus the index's write tax
      cluster            (#1) workload cluster id (KMeans over query features)
      cluster_benefit_ms (#1) total time consumed by that whole cluster
      forecast_total_ms  (#3) projected future total time (trend from history)
    plus a 1-based rank under each method (rank_net / rank_cluster / rank_fcst).
    """
    if sug is None or sug.empty:
        return sug
    df = sug.copy()

    # ---- #2 net-benefit: read gain (ms) minus write tax (ms) ----------
    writes = _table_write_counts(conn)
    df["read_gain_ms"] = (df["total_exec_time_ms"] * df["savings_pct"] / 100.0).round(1)
    df["write_cost_ms"] = df["table"].map(
        lambda t: writes.get(t, 0) * _WRITE_MAINT_MS).round(1)
    df["net_benefit_ms"] = (df["read_gain_ms"] - df["write_cost_ms"]).round(1)

    # ---- #1 workload clustering (KMeans over query behaviour) ---------
    # Features: log-scaled calls / mean-time / rows. Standardised so no single
    # feature dominates (same normalisation rationale as the anomaly detector).
    feats = np.column_stack([
        np.log1p(df["calls"].to_numpy(dtype=float)),
        np.log1p(df["mean_exec_time_ms"].to_numpy(dtype=float)),
        np.log1p(df["rows"].to_numpy(dtype=float)),
    ])
    n = len(df)
    if n >= 2:
        k = min(3, n)
        scaled = StandardScaler().fit_transform(feats)
        labels = KMeans(n_clusters=k, n_init="auto", random_state=42).fit_predict(scaled)
    else:
        labels = np.zeros(n, dtype=int)
    df["cluster"] = labels
    # Cluster-wide benefit: the total query time the whole cluster consumes —
    # an index serving that cluster helps everything in it ("index once, help many").
    cluster_total = df.groupby("cluster")["total_exec_time_ms"].transform("sum")
    df["cluster_benefit_ms"] = cluster_total.round(1)

    # ---- #3 forecast-driven priority ----------------------------------
    df["forecast_total_ms"] = [
        round(_forecast_total_ms(conn, qid, cur_total), 1)
        for qid, cur_total in zip(df["queryid"], df["total_exec_time_ms"])
    ]

    # ---- per-method ranks (1 = highest priority) ----------------------
    df["rank_net"] = df["net_benefit_ms"].rank(ascending=False, method="min").astype(int)
    df["rank_cluster"] = df["cluster_benefit_ms"].rank(
        ascending=False, method="min").astype(int)
    df["rank_fcst"] = df["forecast_total_ms"].rank(
        ascending=False, method="min").astype(int)
    return df


# ---- measured before/after (real execution, not just planner cost) --------
def _sample_literal(conn: psycopg.Connection, table: str, column: str):
    """Grab one real value from a column to build a representative query."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL LIMIT 1;")
        row = cur.fetchone()
    return row[0] if row else None


def measure_query_ms(conn: psycopg.Connection, table: str, column: str) -> dict:
    """Actually RUN a representative equality query and time it (EXPLAIN ANALYZE).

    Returns the real execution time, planner cost, and the scan node type
    (Seq Scan vs Index/Bitmap Scan). Call it before AND after creating the
    index to show the measured — not just estimated — improvement.
    """
    sample = _sample_literal(conn, table, column)
    sql = f"SELECT count(*) FROM {table} WHERE {column} = %s"
    with conn.cursor() as cur:
        cur.execute(f"EXPLAIN (ANALYZE, FORMAT JSON, TIMING ON) {sql}", (sample,))
        plan = cur.fetchone()[0]
    if isinstance(plan, str):
        plan = json.loads(plan)
    root = plan[0]["Plan"]
    # Find the scan node type (root for a count is an Aggregate; look one down).
    node_type = root.get("Node Type", "?")
    child = root.get("Plans", [{}])[0] if root.get("Plans") else {}
    scan_type = child.get("Node Type", node_type)
    return {
        "exec_ms": round(float(plan[0]["Execution Time"]), 2),
        "total_cost": round(float(root.get("Total Cost", 0.0)), 1),
        "scan_type": scan_type,
    }
