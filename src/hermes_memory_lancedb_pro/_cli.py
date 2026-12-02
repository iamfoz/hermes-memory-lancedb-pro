"""Console-script entry points for the installed package."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import __version__
from . import store as _store_module
from . import task_ledger as _tl
from ._sql import is_expired as _is_expired
from ._sql import parse_metadata as _parse_metadata
from .store import (
    SCHEME_PLAIN,
    VECTOR_DIM,
    MemoryStore,
    resolve_db_path,
)

PLUGIN_NAME = "lancedb_pro"
# IMPORTANT: hermes-agent's `_is_memory_provider_dir()` gates user-installed
# plugins with a cheap TEXT SCAN of this __init__.py — it must contain the
# literal string "register_memory_provider" or "MemoryProvider" or the host
# will not recognise the directory as a memory provider at all (no provider,
# no `hermes lancedb_pro` CLI). Both `register` and `register_memory_provider`
# are re-exported so the host's loader finds an entry point either way.
PLUGIN_SHIM_CONTENT = '''\
"""Legacy Hermes discovery shim for hermes-memory-lancedb-pro.

This shim only re-exports the MemoryProvider's `register` /
`register_memory_provider`; the package itself must already be importable
from Hermes' Python. On current Hermes (package-managed environment) that is
not durable — the next update rebuilds the environment without it. Replace
this directory with a plugin install instead:

    mv ~/.hermes/plugins/lancedb_pro ~/.hermes/plugins/lancedb_pro.old
    hermes plugins install iamfoz/hermes-memory-lancedb-pro

Regenerate with: hermes-memory-lancedb-pro install-plugin
"""
from hermes_memory_lancedb_pro.provider import register, register_memory_provider

__all__ = ["register", "register_memory_provider"]
'''

PLUGIN_CLI_CONTENT = '''\
"""Hermes plugin CLI shim for hermes-memory-lancedb-pro.

Exposes register_cli() so hermes-agent can wire the lancedb_pro commands
(init, doctor, export, import, reset, stats, search, purge, compact, reembed,
task)
into `hermes lancedb_pro`.

Regenerate with: hermes-memory-lancedb-pro install-plugin
"""
from hermes_memory_lancedb_pro._cli import register_cli

__all__ = ["register_cli"]
'''

SMOKE_PREFIX = "SMOKE_TEST_"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _entry_text(r) -> str:
    if isinstance(r, tuple):
        r = r[0]
    return r.get("text", "") if isinstance(r, dict) else ""


def _entry_id(r) -> str:
    if isinstance(r, tuple):
        r = r[0]
    return r.get("id", "") if isinstance(r, dict) else ""


def _open_store(args: argparse.Namespace) -> MemoryStore:
    """Open (or create) a MemoryStore at the path given by ``args.path``."""
    db_path = resolve_db_path(getattr(args, "path", None))
    store = MemoryStore(db_path=db_path)
    store._initialise()
    return store


def _open_existing_store(args: argparse.Namespace) -> MemoryStore | None:
    """Open the store at ``args.path`` only if one is already there.

    `_open_store` creates the directory and table, so a mistyped ``--path`` on
    a read-only command used to conjure an empty database and report "0
    memories" (or write an empty "backup"). Returns None, after printing an
    error, when there is no store to read."""
    db_path = resolve_db_path(getattr(args, "path", None))
    if not os.path.isdir(os.path.join(db_path, "memories.lance")):
        _stderr(
            f"error: no memory store at {db_path} (check --path, or run "
            "`init` to create one)"
        )
        return None
    return _open_store(args)


def _confirm(prompt: str = 'Type "yes" to proceed: ') -> bool:
    """Ask for confirmation; False (never a traceback) when stdin is closed."""
    try:
        return input(prompt).strip().lower() == "yes"
    except (EOFError, KeyboardInterrupt):
        print("\nAborted (no input available; pass --yes to skip the prompt).")
        return False


def _report_unreadable(stats: dict[str, Any]) -> None:
    """Say that the store could not be read in full (stderr)."""
    _stderr(
        f"error: the store at {stats.get('db_path', '?')} could not be read "
        f"in full: {stats.get('scan_error')}\n"
        "  The counts are not reliable. To recover whatever is still "
        "readable, run:\n"
        "    hermes lancedb_pro export --salvage -o backup.jsonl"
    )


def _unreadable(store: MemoryStore) -> bool:
    """True (after reporting it) when the store's table cannot be read."""
    health = store.stats()
    if health.get("scan_error"):
        _report_unreadable(health)
        return True
    return False


def _positive_int(value: str) -> int:
    """argparse type: an integer >= 1."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def _stderr(msg: str, quiet: bool = False) -> None:
    """Write *msg* to stderr unless ``--quiet`` was passed."""
    if not quiet:
        print(msg, file=sys.stderr)


# ---------------------------------------------------------------------------
# Export subcommand
# ---------------------------------------------------------------------------


def _format_salvage_report(report: dict[str, Any]) -> str:
    """Render a one-line human summary of a ``MemoryStore.salvage_scan`` report."""
    rows = report.get("rows", 0)
    mode = report.get("mode")
    if mode == "version":
        failed = len(report.get("failed_versions") or [])
        suffix = f" ({failed} newer version(s) unreadable)" if failed else ""
        return (
            f"salvage: recovered {rows} rows from dataset "
            f"version {report.get('version')}{suffix}"
        )
    if mode == "fragment":
        skipped = report.get("skipped_fragments") or []
        return (
            f"salvage: recovered {rows} rows fragment-by-fragment; "
            f"{len(skipped)} fragment(s) unrecoverable"
        )
    note = report.get("note")
    if note:
        return f"salvage: no dataset version scanned cleanly — {note}"
    return f"salvage: recovered {rows} rows"


def _cmd_export(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Export memories to JSONL format.

    Each output line is a JSON object with ``id``, ``text``, ``category``,
    ``scope``, ``importance``, ``timestamp``, ``vector`` (list of floats),
    and ``metadata`` (JSON string).

    With ``--salvage`` a best-effort recovery scan is used instead of the
    normal full scan — it tolerates a corrupted dataset (missing fragment
    files); see ``MemoryStore.salvage_scan``.

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    quiet = getattr(args, "quiet", False)
    out_path = getattr(args, "out", "-")
    # None = export everything. The limit counts rows actually written (after
    # the archived filter), not rows scanned.
    limit = getattr(args, "limit", None)
    if limit is not None and limit < 1:
        _stderr(f"error: --limit must be >= 1, got {limit}")
        return 2
    include_archived = getattr(args, "include_archived", False)
    salvage = getattr(args, "salvage", False)
    store = _store if _store is not None else _open_existing_store(args)
    if store is None:
        return 1

    # Scan BEFORE opening the output file: a scan failure must never truncate
    # an existing file or leave behind a misleading empty export.
    if salvage:
        try:
            rows, report = store.salvage_scan(limit=_store_module.MAX_SCAN_ROWS)
        except Exception as e:
            _stderr(f"export --salvage failed: {e}")
            return 1
        _stderr(_format_salvage_report(report), quiet)
        if len(rows) >= _store_module.MAX_SCAN_ROWS:
            _stderr(
                f"warning: the salvage scan stopped at {len(rows)} rows "
                "(MEMORY_MAX_SCAN_ROWS); the backup may be incomplete"
            )
    else:
        try:
            rows = store._scan_all(limit=None, strict=True)
        except Exception as e:
            _stderr(
                "export failed: the full table scan errored — the store may "
                f"be corrupt ({e}). Re-run with --salvage to recover whatever "
                "is still readable."
            )
            return 1

    # Every vector in one store shares its scheme; recording it lets import
    # tell whether the vectors fit the target store.
    scheme = store.embedding_scheme

    if out_path != "-":
        parent = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(parent, exist_ok=True)
    out_file = sys.stdout if out_path == "-" else open(out_path, "w", encoding="utf-8")  # noqa: SIM115

    try:
        count = 0
        truncated = False
        for row in rows:
            meta_str = row.get("metadata", "{}")
            meta = _parse_metadata(meta_str)
            if not include_archived and meta.get("state") == "archived":
                continue
            if limit is not None and count >= limit:
                truncated = True
                break

            # Normalise the vector to a plain Python list of floats.
            raw_vec = row.get("vector")
            if raw_vec is None:
                vector: list[float] = []
            elif hasattr(raw_vec, "tolist"):
                vector = raw_vec.tolist()
            else:
                vector = list(raw_vec)

            record: dict[str, Any] = {
                "id": row.get("id", ""),
                "text": row.get("text", ""),
                "category": row.get("category", "other"),
                "scope": row.get("scope", "global"),
                "importance": float(row.get("importance", 0.5)),
                "timestamp": int(row.get("timestamp", 0)),
                "vector": vector,
                "embedding_scheme": scheme,
                # Keep metadata as a JSON *string* so the import path can
                # round-trip it without re-serialising the dict.
                "metadata": meta_str if isinstance(meta_str, str) else json.dumps(meta),
            }
            out_file.write(json.dumps(record) + "\n")
            count += 1

        destination = "stdout" if out_path == "-" else out_path
        _stderr(f"wrote {count} memories to {destination}", quiet)
        if truncated:
            # Never gated by --quiet: a backup that looks complete but is not
            # is exactly what must not pass silently.
            _stderr(
                f"warning: output truncated at --limit {limit}; more memories "
                "were left out. Re-run with a higher --limit, or without one "
                "to export everything."
            )
        return 0
    finally:
        if out_path != "-":
            out_file.close()


# ---------------------------------------------------------------------------
# Import subcommand
# ---------------------------------------------------------------------------


def _id_already_imported(store: MemoryStore, source_id: str) -> bool:
    """True if *source_id* is taken in *store*: a row with that id (live or
    archived), or a row an older version imported under a fresh id and
    tagged with ``metadata.source_id``."""
    if store.row_exists(source_id):
        return True
    safe = _store_module._escape_sql(str(source_id))
    rows = (
        store._table.search()
        .where(
            f"(metadata LIKE '%\"source_id\": \"{safe}\"%' OR "
            f"metadata LIKE '%\"source_id\":\"{safe}\"%')"
        )
        .limit(1)
        .to_list()
    )
    return bool(rows)


def _cmd_import(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Import memories from a JSONL file produced by ``export``.

    Rows keep their exported ``id``, so supersede links between rows stay
    valid and importing the same file twice cannot duplicate anything. By
    default the import refuses a row whose ``id`` is already present in the
    target store — live or archived, or imported earlier under a new id
    (``metadata.source_id``, written by versions before 0.16.1). Pass
    ``--allow-existing`` to skip those rows instead. Pass ``--reembed`` to
    re-encode ``text`` with the current embedder instead of the stored vector.
    A row whose vector was made under another embedding scheme than the
    target store's (``embedding_scheme``; exports without it predate task
    prefixes, so "plain") is re-encoded too, so one store never mixes
    schemes.

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    quiet = getattr(args, "quiet", False)
    in_path = getattr(args, "input", "-")
    allow_existing = getattr(args, "allow_existing", False)
    reembed = getattr(args, "reembed", False)

    # Open the input first: a missing file must not leave a freshly created
    # empty database behind.
    try:
        in_file = sys.stdin if in_path == "-" else open(in_path, encoding="utf-8")  # noqa: SIM115
    except OSError as e:
        _stderr(f"error: cannot read {in_path}: {e}")
        return 1

    store = _store if _store is not None else _open_store(args)
    store_scheme = store.embedding_scheme
    scheme_warned = False

    imported = skipped = re_embedded = rejected = 0
    try:
        for lineno, raw_line in enumerate(in_file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                _stderr(f"  warning: line {lineno} is not valid JSON ({exc}); skipping", quiet)
                rejected += 1
                continue
            if not isinstance(record, dict):
                _stderr(f"  warning: line {lineno} is not a JSON object; skipping", quiet)
                rejected += 1
                continue

            source_id = record.get("id", "")

            # Duplicate check
            if source_id and _id_already_imported(store, source_id):
                if allow_existing:
                    skipped += 1
                    continue
                _stderr(
                    f"  error: id {source_id!r} already exists in target store. "
                    "Use --allow-existing to skip duplicates.",
                    quiet=False,
                )
                return 1

            text = record.get("text", "")
            if not isinstance(text, str):
                _stderr(f"  warning: line {lineno} has non-string text; skipping", quiet)
                rejected += 1
                continue
            if not text.strip():
                _stderr(f"  warning: line {lineno} has empty text; skipping", quiet)
                continue

            # Coerce the numeric fields before anything is written, so a bad
            # row is skipped whole instead of aborting the import midway.
            try:
                raw_importance = record.get("importance")
                importance = 0.5 if raw_importance is None else float(raw_importance)
                raw_ts = record.get("timestamp")
                timestamp = None if raw_ts is None else int(float(raw_ts))
            except (TypeError, ValueError, OverflowError) as exc:
                _stderr(
                    f"  warning: line {lineno} has a bad importance/timestamp "
                    f"({exc}); skipping",
                    quiet,
                )
                rejected += 1
                continue

            vector = record.get("vector")
            if not isinstance(vector, list):
                vector = []
            dim_mismatch = len(vector) != VECTOR_DIM
            record_scheme = record.get("embedding_scheme") or SCHEME_PLAIN
            scheme_mismatch = record_scheme != store_scheme

            meta_str = record.get("metadata", "{}")
            if isinstance(meta_str, dict):
                meta_str = json.dumps(meta_str)
            try:
                meta_dict = json.loads(meta_str)
            except (json.JSONDecodeError, TypeError):
                meta_dict = {}
            if not isinstance(meta_dict, dict):
                meta_dict = {}
            final_meta_str = json.dumps(meta_dict)

            if reembed or dim_mismatch or scheme_mismatch:
                if dim_mismatch and not reembed:
                    _stderr(
                        f"  warning: line {lineno} vector dim {len(vector)} != {VECTOR_DIM}; "
                        "re-encoding",
                        quiet,
                    )
                elif scheme_mismatch and not reembed and not scheme_warned:
                    scheme_warned = True
                    _stderr(
                        f"  note: vectors made with the {record_scheme!r} embedding "
                        f"scheme are re-encoded for this {store_scheme!r} store",
                        quiet,
                    )
                vector = store.encode(text, kind="document")
                re_embedded += 1

            category = record.get("category")
            scope = record.get("scope")
            try:
                store.store_raw(
                    text=text,
                    vector=vector,
                    category=category if isinstance(category, str) and category else "other",
                    scope=scope if isinstance(scope, str) and scope else "global",
                    importance=importance,
                    metadata=final_meta_str,
                    timestamp=timestamp,
                    # Keep the exported id: supersedes / superseded_by links in
                    # the metadata refer to it.
                    mem_id=str(source_id) if source_id else None,
                )
            except (ValueError, TypeError) as exc:
                _stderr(f"  warning: line {lineno} was rejected ({exc}); skipping", quiet)
                rejected += 1
                if reembed or dim_mismatch or scheme_mismatch:
                    re_embedded -= 1
                continue
            imported += 1

    finally:
        if in_path != "-":
            in_file.close()

    _stderr(
        f"imported {imported} memories (skipped {skipped} duplicates, "
        f"re-embedded {re_embedded}, rejected {rejected})",
        quiet,
    )
    if rejected:
        _stderr(f"error: {rejected} row(s) could not be imported (see the warnings above)")
        return 1
    return 0


# ---------------------------------------------------------------------------
# Embedding scheme reporting (doctor / stats)
# ---------------------------------------------------------------------------


def _scheme_label(stats: dict[str, Any]) -> str:
    scheme = stats.get("embedding_scheme", SCHEME_PLAIN)
    if scheme == SCHEME_PLAIN and stats.get("embedding_scheme_preferred", scheme) != scheme:
        return f"{scheme} (legacy: no task prefixes)"
    return str(scheme)


def _reembed_advice(stats: dict[str, Any]) -> str | None:
    """The `reembed` recommendation for this store, or None."""
    if stats.get("reembed_interrupted"):
        return (
            "Run `hermes lancedb_pro reembed` — a previous re-encode did not finish, "
            "so the vectors may not match the recorded embedding scheme."
        )
    scheme = stats.get("embedding_scheme")
    preferred = stats.get("embedding_scheme_preferred")
    if scheme and preferred and scheme != preferred:
        return (
            f"Run `hermes lancedb_pro reembed` — this store's vectors use the {scheme!r} "
            f"scheme; {stats.get('embedding_model', 'the model')} retrieves better "
            f"with {preferred!r} (preview with --dry-run)."
        )
    return None


# ---------------------------------------------------------------------------
# Doctor subcommand
# ---------------------------------------------------------------------------

_ORPHAN_EXAMPLE_LIMIT = 5
_OLD_PERIPHERAL_DAYS = 90


def _cmd_doctor(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Print a diagnostic report for the memory store.

    Checks counts, category/tier breakdowns, and several anomaly classes
    (orphan supersede chains, stale peripheral memories, cross_session
    memories with zero access).

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    quiet = bool(getattr(args, "quiet", False))

    def say(*a: Any, **k: Any) -> None:
        # Informational output; --quiet keeps only findings and errors.
        if not quiet:
            print(*a, **k)

    store = _store if _store is not None else _open_existing_store(args)
    if store is None:
        return 1
    stats = store.stats()

    total = stats["total_memories"]
    active = stats["active_memories"]
    archived = stats["archived_memories"]
    archived_ratio = (archived / total * 100) if total else 0.0

    if stats.get("scan_error"):
        # The counts below would read as a healthy empty store.
        print("\n--- Store is unreadable ---")
        print(f"  The table scan failed: {stats['scan_error']}")
        print("  The counts are not reliable. To recover whatever is still")
        print("  readable, run:")
        print("    hermes lancedb_pro export --salvage -o backup.jsonl")
        return 1

    # ---- Header ----
    say("=== Hermes Memory Doctor ===")
    say(f"package_version:   {__version__}")
    say(f"db_path:           {stats['db_path']}")
    say(f"embedding_model:   {stats['embedding_model']}")
    say(f"embedding_device:  {stats.get('embedding_device', 'auto')}")
    say(f"embedding_scheme:  {_scheme_label(stats)}")
    say(f"vector_dimensions: {stats['vector_dimensions']}")
    say(f"total_memories:    {total}")
    say()

    # ---- Counts ----
    say("--- Counts ---")
    say(f"active:   {active}")
    say(f"archived: {archived}")
    say(f"archived_ratio: {archived_ratio:.1f}%")
    if archived_ratio > 30.0:
        say(
            "  → run 'hermes lancedb_pro purge --grace-days 30' to reclaim space "
            "(preview with --dry-run)"
        )
    say()

    # ---- Categories ----
    say("--- Categories ---")
    categories = stats.get("categories", {})
    for cat, cnt in sorted(categories.items(), key=lambda kv: -kv[1]):
        say(f"  {cat}: {cnt}")
    if not categories:
        say("  (none)")
    say()

    # ---- Tiers ----
    say("--- Tiers ---")
    tiers = stats.get("tiers", {})
    for tier, cnt in sorted(tiers.items(), key=lambda kv: -kv[1]):
        say(f"  {tier}: {cnt}")
    if not tiers:
        say("  (none)")
    say()

    # ---- Full scan for anomaly checks ----
    now_ms = int(time.time() * 1000)
    old_peripheral_cutoff = now_ms - (_OLD_PERIPHERAL_DAYS * 86_400_000)

    all_ids: set[str] = set()
    rows_by_id: dict[str, dict] = {}
    orphan_supersedes: list[str] = []   # ids where supersedes target missing
    orphan_superseded_by: list[str] = []  # ids where superseded_by target missing
    old_peripheral_ids: list[str] = []
    cross_session_zero_access: list[str] = []
    archived_older_than_grace: int = 0
    expired_ids: list[str] = []  # active rows whose valid_until has passed

    # First pass — collect all ids
    # A fail-soft scan turns a corrupt dataset (a missing fragment file) into
    # an empty one, and doctor would then report "No anomalies detected".
    # Scan strictly: an unreadable store is the finding.
    try:
        scanned_rows = list(store._scan_all(
            limit=None, strict=True,
            columns=("id", "category", "timestamp", "metadata"),
        ))
    except Exception as e:
        print("\n--- Store is unreadable ---")
        print(f"  The full table scan failed: {e}")
        print("  The counts above are not reliable. To recover whatever is still")
        print("  readable, run:")
        print("    hermes lancedb_pro export --salvage -o backup.jsonl")
        return 1
    for row in scanned_rows:
        rid = row.get("id")
        if rid:
            all_ids.add(rid)
            rows_by_id[rid] = row

    # Second pass — check anomalies
    for rid, row in rows_by_id.items():
        meta = _parse_metadata(row.get("metadata", "{}"))
        state = meta.get("state", "confirmed")
        tier = meta.get("tier", "working")
        access_count = int(meta.get("access_count", 0) or 0)
        ts = int(row.get("timestamp", 0) or 0)
        cross_session = bool(meta.get("cross_session", False))
        invalidated_at = int(meta.get("invalidated_at", 0) or 0)

        # Orphan: supersedes points at a non-existent id
        sup = meta.get("supersedes")
        if sup and sup not in all_ids:
            orphan_supersedes.append(rid)

        # Orphan: superseded_by points at a non-existent id
        sup_by = meta.get("superseded_by")
        if sup_by and sup_by not in all_ids:
            orphan_superseded_by.append(rid)

        if state != "archived":
            # Old peripheral with zero access
            if (
                tier == "peripheral"
                and access_count == 0
                and ts < old_peripheral_cutoff
            ):
                old_peripheral_ids.append(rid)

            # Cross-session with zero access
            if cross_session and access_count == 0:
                cross_session_zero_access.append(rid)

            # Past valid_until — hidden from recall when enforcement is on
            if _is_expired(meta, now_ms):
                expired_ids.append(rid)
        else:
            # Archived older than 30 days (purge recommendation)
            grace_ms = 30 * 86_400_000
            check_ts = invalidated_at if invalidated_at else ts
            if check_ts and (now_ms - check_ts) > grace_ms:
                archived_older_than_grace += 1

    # ---- Anomalies ----
    # Findings are collected first so --quiet can still print them (and
    # nothing else) when there are any.
    found: list[str] = []

    if stats["total_memories"] != active + archived:
        found.append(
            f"Row count mismatch: total_memories {stats['total_memories']} != "
            f"active {active} + archived {archived}"
        )

    if orphan_supersedes:
        found.append(f"Orphan supersedes (supersedes target missing): {len(orphan_supersedes)}")
        found.extend(f"  {eid}" for eid in orphan_supersedes[:_ORPHAN_EXAMPLE_LIMIT])

    if orphan_superseded_by:
        found.append(f"Orphan superseded_by (target missing): {len(orphan_superseded_by)}")
        found.extend(f"  {eid}" for eid in orphan_superseded_by[:_ORPHAN_EXAMPLE_LIMIT])

    if old_peripheral_ids:
        found.append(
            f"Old peripheral memories (>{_OLD_PERIPHERAL_DAYS}d, 0 access): "
            f"{len(old_peripheral_ids)}"
        )

    if cross_session_zero_access:
        found.append(
            f"Cross-session memories with 0 access (possible premature promotion): "
            f"{len(cross_session_zero_access)}"
        )

    say("--- Anomalies ---")
    if found:
        if quiet:
            print("--- Anomalies ---")
        for line in found:
            print(line)
    else:
        say("  No anomalies detected.")
    say()

    # ---- Extraction ----
    extraction_failing = _report_extraction(store.db_path, say)

    # ---- Expiry ----
    # Not an anomaly: time-bound memories ("dentist tomorrow") are meant to
    # expire. Reported so "why isn't X recalled?" has an answer.
    say("--- Expiry ---")
    enforcing = _store_module.ENFORCE_VALID_UNTIL
    say(
        f"valid_until enforcement: {'on' if enforcing else 'off'} "
        "(MEMORY_ENFORCE_VALID_UNTIL)"
    )
    verb = "hidden from recall" if enforcing else "still recalled"
    say(f"expired memories ({verb}): {len(expired_ids)}")
    for eid in expired_ids[:_ORPHAN_EXAMPLE_LIMIT]:
        say(f"  {eid}")
    say()

    # ---- Recommendations ----
    say("--- Recommendations ---")
    any_rec = False

    if archived_older_than_grace > 0:
        any_rec = True
        say(
            f"Run `hermes lancedb_pro purge --grace-days 30` — "
            f"{archived_older_than_grace} archived rows older than 30 days."
        )

    # Recommend compaction only when a dry run finds something to merge.
    # (This used to fire whenever old rows existed, quoting their count as
    # possible duplicates, and kept firing after every compaction.)
    clusters, cluster_rows = _mergeable_clusters(store)
    if clusters > 0:
        any_rec = True
        say(
            f"Run `hermes lancedb_pro compact --dry-run` to preview merging — "
            f"{clusters} cluster(s) of near-duplicate memories ({cluster_rows} rows)."
        )

    reembed_advice = _reembed_advice(stats)
    if reembed_advice:
        any_rec = True
        say(reembed_advice)

    if extraction_failing:
        any_rec = True
        say(
            "Run `hermes lancedb_pro extraction-test` — the extraction model is "
            "failing, so turns are being stored unprocessed."
        )

    if not any_rec:
        say("  No recommendations.")
    say()

    return 0


_EXTRACTION_FAILING_AFTER = 3  # consecutive failed calls


def _when(ms: Any) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(int(ms) / 1000))
    except (TypeError, ValueError, OverflowError, OSError):
        return "unknown"


def _report_extraction(db_path: str, say) -> bool:
    """Print the Extraction section of `doctor`; True when it is failing.

    A failing extraction model is otherwise invisible: turns are still
    stored, just unprocessed, so the store keeps growing and looks healthy."""
    from .llm_client import read_extraction_status

    status = read_extraction_status(db_path)
    say("--- Extraction ---")
    if not status:
        say("no extraction calls recorded (no model configured, or none made yet)")
        say()
        return False
    failures = int(status.get("consecutive_failures") or 0)
    if status.get("model"):
        say(f"model:                {status['model']}")
    if status.get("last_success_at"):
        say(f"last success:         {_when(status['last_success_at'])}")
    else:
        say("last success:         never")
    if status.get("last_failure_at"):
        say(f"last failure:         {_when(status['last_failure_at'])}")
        say(f"  {status.get('last_error', '')}")
    say(f"consecutive failures: {failures}")
    failing = failures >= _EXTRACTION_FAILING_AFTER
    if failing:
        say("  Extraction is FAILING: turns are stored unprocessed, not distilled.")
    say()
    return failing


_EXTRACTION_TEST_TURN = (
    "User: Please remember that our staging database lives on host db-7 and "
    "that I prefer deploys on Tuesday mornings.\n"
    "Assistant: Noted: staging is on db-7, and you prefer Tuesday morning deploys."
)


def _cmd_extraction_test(args: argparse.Namespace) -> int:
    """Make one real extraction call on a sample turn and report the result.

    Reads and writes no memories. Use it to find out why extraction is
    failing, and to prove a fix, before trusting that turns are distilled."""
    from .extraction_prompts import build_extraction_prompt
    from .llm_client import create_llm_client_from_env

    client = create_llm_client_from_env()
    if client is None:
        print("No extraction model is configured, so turns are stored unprocessed.")
        print("Set MEMORY_EXTRACTION_API_KEY, MEMORY_EXTRACTION_BASE_URL and "
              "MEMORY_EXTRACTION_MODEL (or OPENAI_API_KEY / ANTHROPIC_API_KEY).")
        return 1
    print(f"model:      {getattr(client, 'model', '?')}")
    if getattr(client, "base_url", None):
        print(f"endpoint:   {client.base_url}")
    print(f"timeout:    {getattr(client, 'timeout', '?')}s (MEMORY_EXTRACTION_TIMEOUT)")
    if getattr(client, "max_tokens", None):
        print(f"max tokens: {client.max_tokens} (MEMORY_EXTRACTION_MAX_TOKENS)")
    prompt = build_extraction_prompt(_EXTRACTION_TEST_TURN, "User", context="extraction test")
    started = time.time()
    try:
        result = client.complete_json(prompt, label="extraction-test")
    except Exception as e:
        result = None
        error = f"{type(e).__name__}: {e}"
    else:
        get_error = getattr(client, "get_last_error", None)
        error = get_error() if callable(get_error) else None
    elapsed = time.time() - started
    if result is None:
        print(f"FAILED after {elapsed:.1f}s")
        print(f"  {error or 'no reply and no error recorded'}")
        return 1
    memories = result.get("memories") if isinstance(result, dict) else None
    if not isinstance(memories, list):
        print(f"FAILED after {elapsed:.1f}s: the reply is JSON but has no 'memories' list")
        return 1
    print(f"OK in {elapsed:.1f}s: {len(memories)} memory candidate(s) extracted")
    for m in memories[:5]:
        if isinstance(m, dict):
            print(f"  - [{m.get('category', '?')}] {_snippet(str(m.get('abstract') or m.get('content') or ''))}")
    if not memories:
        print("  The model replied but extracted nothing from a turn that states two "
              "facts; check the model is suitable.")
    return 0


def _mergeable_clusters(store: MemoryStore) -> tuple[int, int]:
    """(clusters, rows in them) a default `compact` would merge now; (0, 0)
    when the check cannot run. Read-only."""
    try:
        from .memory_compactor import CompactionConfig, run_compaction

        result = run_compaction(store, CompactionConfig(dry_run=True))
        return result.clusters_found, sum(len(p.member_indices) for p in result.plans)
    except Exception:
        return 0, 0


# ---------------------------------------------------------------------------
# Stats / search / purge / compact subcommands
# ---------------------------------------------------------------------------

_SNIPPET_LEN = 160
_COMPACT_PLAN_PREVIEW = 10


def _cmd_stats(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Print store statistics — the doctor header without the full scan.

    ``--json`` emits the raw ``MemoryStore.stats()`` dict for scripting.

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    store = _store if _store is not None else _open_existing_store(args)
    if store is None:
        return 1
    stats = store.stats()
    rc = 1 if stats.get("scan_error") else 0

    if getattr(args, "json", False):
        payload = {"package_version": __version__, **stats}
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        if rc:
            _report_unreadable(stats)
        return rc

    total = stats.get("total_memories", 0)
    active = stats.get("active_memories", 0)
    archived = stats.get("archived_memories", 0)
    archived_ratio = (archived / total * 100) if total else 0.0
    print(f"package_version:   {__version__}")
    print(f"db_path:           {stats.get('db_path', '')}")
    print(f"embedding_model:   {stats.get('embedding_model', '')}")
    print(f"embedding_device:  {stats.get('embedding_device', 'auto')}")
    print(f"embedding_scheme:  {_scheme_label(stats)}")
    print(f"vector_dimensions: {stats.get('vector_dimensions', '')}")
    print(f"total_memories:    {total}")
    print(f"active:            {active}")
    print(f"archived:          {archived} ({archived_ratio:.1f}%)")
    reembed_advice = _reembed_advice(stats)
    if reembed_advice:
        print(f"  → {reembed_advice}")
    categories = stats.get("categories", {})
    if categories:
        print("categories:")
        for cat, cnt in sorted(categories.items(), key=lambda kv: -kv[1]):
            print(f"  {cat}: {cnt}")
    tiers = stats.get("tiers", {})
    if tiers:
        print("tiers:")
        for tier, cnt in sorted(tiers.items(), key=lambda kv: -kv[1]):
            print(f"  {tier}: {cnt}")
    if rc:
        _report_unreadable(stats)
    return rc


def _row_score(row: dict[str, Any]) -> float | None:
    """Best-effort relevance score for a search row, mode-agnostic.

    Mirrors ``MemoryStore.search`` result conventions: hybrid rows carry
    ``_rrf_score``, BM25 rows ``_score``, vector rows ``_distance``
    (cosine distance — reported as ``1 - distance`` so higher is better,
    matching the ``min_score`` semantics in ``MemoryStore.search``).
    """
    if "_rrf_score" in row:
        # Hybrid: the 0-1 `score` the store derives from the fused rank,
        # the same scale `--min-score` is compared with.
        if row.get("score") is not None:
            return float(row["score"])
        return float(row["_rrf_score"])
    if "_score" in row:
        return float(row["_score"])
    if "_distance" in row:
        return 1.0 - float(row["_distance"])
    return None


def _snippet(text: str) -> str:
    """Collapse newlines and truncate for one-line terminal output."""
    text = (text or "").replace("\n", " ")
    if len(text) > _SNIPPET_LEN:
        return text[: _SNIPPET_LEN - 1] + "…"
    return text


def _cmd_search(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Search memories from the command line — recall debugging.

    Runs the same ``MemoryStore.search`` the provider uses, so what this
    prints is what the agent would be able to recall. ``--json`` emits the
    raw result rows (vectors stripped — they dwarf everything else).

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    store = _store if _store is not None else _open_existing_store(args)
    if store is None:
        return 1
    quiet = getattr(args, "quiet", False)

    rows = store.search(
        getattr(args, "query", "") or "",
        limit=getattr(args, "limit", 10),
        mode=getattr(args, "mode", "hybrid"),
        category=getattr(args, "category", None),
        scope=getattr(args, "scope", None),
        session_id=getattr(args, "session_id", None),
        min_score=getattr(args, "min_score", None),
    )

    if getattr(args, "json", False):
        slim = [{k: v for k, v in row.items() if k != "vector"} for row in rows]
        print(json.dumps(slim, indent=2, default=str))
        _stderr(f"{len(rows)} result(s)", quiet)
        return 0

    if not rows:
        _stderr("no results", quiet)
        return 0
    for row in rows:
        score = _row_score(row)
        score_str = f"{score:.4f}" if score is not None else "   -  "
        print(
            f"{score_str}  {row.get('id', '')}  "
            f"[{row.get('category', '?')}/{row.get('scope', '?')}]  "
            f"{_snippet(row.get('text', ''))}"
        )
    _stderr(f"{len(rows)} result(s)", quiet)
    return 0


def _cmd_purge(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Permanently delete archived (and optionally expired) memories past the
    grace period.

    By default only rows whose metadata ``state`` is ``archived`` AND whose
    ``invalidated_at`` is older than ``--grace-days`` are removed — active
    memories are never touched. ``--include-expired`` also removes active
    rows whose ``valid_until`` passed more than ``--grace-days`` ago (the
    rows recall already hides). ``--dry-run`` reports counts without
    deleting anything; a real run prompts for confirmation unless ``--yes``.

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    grace_days = getattr(args, "grace_days", 30)
    dry_run = bool(getattr(args, "dry_run", False))
    quiet = getattr(args, "quiet", False)
    include_expired = bool(getattr(args, "include_expired", False))
    what = "archived and expired memories" if include_expired else "archived memories"

    # Opened before the prompt so a mistyped --path is reported, not confirmed.
    store = _store if _store is not None else _open_existing_store(args)
    if store is None:
        return 1

    if not dry_run and not getattr(args, "yes", False):
        db_path = resolve_db_path(getattr(args, "path", None))
        print(
            f"This will PERMANENTLY DELETE {what} older than "
            f"{grace_days} days at: {db_path}"
        )
        if not _confirm():
            print("Aborted.")
            return 1

    try:
        archived = store.purge_archived(
            grace_period_days=grace_days, dry_run=dry_run, strict=True
        )
    except Exception as e:
        _report_unreadable({"db_path": store.db_path, "scan_error": e})
        return 1
    prefix = "[dry-run] would purge" if dry_run else "purged"
    _stderr(f"{prefix} {archived} archived memories older than {grace_days} days", quiet)
    if include_expired:
        try:
            expired = store.purge_expired(
                grace_period_days=grace_days, dry_run=dry_run, strict=True
            )
        except Exception as e:
            _report_unreadable({"db_path": store.db_path, "scan_error": e})
            return 1
        _stderr(
            f"{prefix} {expired} memories expired more than {grace_days} days ago",
            quiet,
        )
        if not _store_module.ENFORCE_VALID_UNTIL:
            _stderr(
                "note: MEMORY_ENFORCE_VALID_UNTIL is off, so recall was still "
                "showing these expired rows",
                quiet,
            )
    return 0


def _compact_args_error(args: argparse.Namespace) -> str | None:
    """Message for an out-of-range compact knob, else None."""
    similarity = getattr(args, "similarity", 0.88)
    if not 0 < similarity <= 1:
        # 0 or less puts every row of a scope in one cluster and merges
        # unrelated memories into a single row.
        return f"--similarity must be in (0, 1], got {similarity}"
    if getattr(args, "min_age_days", 7) < 0 or getattr(args, "max_scan", 2000) <= 0:
        return "--min-age-days must be >= 0 and --max-scan must be > 0"
    return None


def _print_compact_plan(result, quiet: bool) -> None:
    _stderr(
        f"[dry-run] scanned {result.scanned} memories, "
        f"{result.clusters_found} mergeable cluster(s)",
        quiet,
    )
    for i, plan in enumerate(result.plans[:_COMPACT_PLAN_PREVIEW], start=1):
        print(
            f"  cluster {i}: {len(plan.member_indices)} rows → "
            f"{_snippet(plan.merged.text)}"
        )
    if len(result.plans) > _COMPACT_PLAN_PREVIEW:
        print(f"  … and {len(result.plans) - _COMPACT_PLAN_PREVIEW} more cluster(s)")


def _compact_confirmed(args: argparse.Namespace, plan_result) -> bool:
    """Show what compaction is about to merge and delete; True to go on."""
    if getattr(args, "yes", False):
        return True
    rows = sum(len(p.member_indices) for p in plan_result.plans)
    print(
        f"This will merge {plan_result.clusters_found} cluster(s) "
        f"({rows} memories) into {plan_result.clusters_found} new row(s) and "
        f"PERMANENTLY DELETE the {rows} originals at: "
        f"{resolve_db_path(getattr(args, 'path', None))}"
    )
    if _confirm():
        return True
    print("Aborted.")
    return False


def _report_compaction(result, quiet: bool) -> int:
    _stderr(
        f"scanned {result.scanned} memories: merged {result.memories_created} of "
        f"{result.clusters_found} cluster(s), -{result.memories_deleted} "
        f"+{result.memories_created}",
        quiet,
    )
    if result.memories_created < result.clusters_found:
        _stderr(
            f"error: {result.clusters_found - result.memories_created} cluster(s) "
            "could not be merged (see the log); their memories are unchanged."
        )
        return 1
    return 0


def _cmd_compact(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Cluster near-duplicate memories and merge each cluster into one row.

    Wraps ``memory_compactor.run_compaction`` — the same pass the provider
    runs automatically on a cooldown — with explicit knobs. ``--dry-run``
    prints the merge plan without changing the store; a real run shows the
    cluster count and asks for confirmation unless ``--yes``, because the
    merged rows replace (hard-delete) their sources.

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    from .memory_compactor import CompactionConfig, run_compaction

    quiet = getattr(args, "quiet", False)
    dry_run = bool(getattr(args, "dry_run", False))

    problem = _compact_args_error(args)
    if problem:
        _stderr(f"error: {problem}")
        return 2

    store = _store if _store is not None else _open_existing_store(args)
    # run_compaction scans fail-soft, so an unreadable table would read as
    # "scanned 0 memories". Check first.
    if store is None or _unreadable(store):
        return 1

    scopes = getattr(args, "scope", None) or None
    cfg = CompactionConfig(
        min_age_days=getattr(args, "min_age_days", 7),
        similarity_threshold=getattr(args, "similarity", 0.88),
        max_memories_to_scan=getattr(args, "max_scan", 2000),
        dry_run=True,
    )
    # Always plan first (no writes): the plan feeds both --dry-run and the
    # confirmation prompt, which must show what is about to be merged.
    result = run_compaction(store, cfg, scopes=scopes)

    if dry_run:
        _print_compact_plan(result, quiet)
        return 0
    if result.clusters_found == 0:
        _stderr(f"scanned {result.scanned} memories: nothing to merge", quiet)
        return 0
    if not _compact_confirmed(args, result):
        return 1
    result = run_compaction(store, dataclasses.replace(cfg, dry_run=False), scopes=scopes)

    return _report_compaction(result, quiet)


def _cmd_reembed(
    args: argparse.Namespace,
    _store: MemoryStore | None = None,
) -> int:
    """Re-encode every stored vector with the model's preferred embedding
    scheme (nomic task prefixes), so a legacy store gets the same retrieval
    quality as a new one. Text and metadata are not changed.

    ``--dry-run`` reports what would change; a real run prompts for
    confirmation unless ``--yes``. See ``MemoryStore.reembed`` for the
    all-or-nothing guarantees.

    ``_store`` is an optional pre-built store, used by tests to bypass the
    second-instantiation path which can fail with some LanceDB versions.
    """
    quiet = getattr(args, "quiet", False)
    batch_size = getattr(args, "batch_size", _store_module.REEMBED_BATCH_SIZE)
    if batch_size < 1:
        _stderr(f"error: --batch-size must be >= 1, got {batch_size}")
        return 2
    store = _store if _store is not None else _open_store(args)

    plan = store.reembed(dry_run=True)
    if plan["status"] == "up_to_date":
        _stderr(f"embedding scheme is already {plan['to']!r}; nothing to re-encode", quiet)
        return 0
    what = (
        f"{plan['rows']} memories at {store.db_path} "
        f"({plan['from']!r} -> {plan['to']!r})"
    )
    if getattr(args, "dry_run", False):
        print(f"[dry-run] would re-encode {what}")
        return 0
    if not getattr(args, "yes", False):
        print(f"This will re-encode the vectors of {what}.")
        print("Text and metadata are not changed. Hermes must be stopped: this refuses to run "
              "while an agent is using the database.")
        if not _confirm():
            print("Aborted.")
            return 1
    return _run_reembed(store, batch_size, plan["rows"], quiet)


def _run_reembed(store: MemoryStore, batch_size: int, rows: int, quiet: bool) -> int:
    step = max(rows // 10, 1)

    def progress(done: int, total: int) -> None:
        # About ten progress lines, whatever the store size.
        if done == total or done // step != (done - batch_size) // step:
            _stderr(f"  encoded {done}/{total}", quiet)

    try:
        result = store.reembed(batch_size=batch_size, progress=progress)
    except Exception as e:
        if store.reembed_interrupted():
            _stderr(f"reembed failed: {e}. Run `reembed` again to finish.")
        else:
            _stderr(f"reembed failed: {e}. No vectors were changed.")
        return 1
    if result["status"] == "incomplete":
        _stderr(
            f"re-encoded {result['reembedded']} memories, but new ones kept "
            "arriving; stop the Hermes agent and run `reembed` again."
        )
        return 1
    _stderr(
        f"re-encoded {result['reembedded']} memories; embedding scheme is now "
        f"{result['to']!r}",
        quiet,
    )
    return 0


def _add_store_admin_parsers(subs) -> None:
    """Wire stats/search/purge/compact/reembed onto a subparsers group.

    Shared by ``main()`` and ``register_cli()`` so the standalone and in-host
    CLIs cannot drift apart flag-by-flag.
    """
    p_stats = subs.add_parser(
        "stats",
        help="Print store statistics (counts, categories, tiers)",
        description="Print memory-store statistics without the doctor's full anomaly scan.",
    )
    p_stats.add_argument("--json", action="store_true",
                         help="Emit the raw stats dict as JSON")
    p_stats.add_argument("--path", default=None, metavar="PATH",
                         help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")

    p_search = subs.add_parser(
        "search",
        help="Search memories (recall debugging)",
        description=(
            "Run the same hybrid/vector/BM25 search the provider uses for recall "
            "and print the matching rows."
        ),
    )
    p_search.add_argument("query", metavar="QUERY", help="Search query text")
    p_search.add_argument("--mode", default="hybrid",
                          choices=["hybrid", "vector", "bm25"],
                          help="Search mode (default: hybrid)")
    p_search.add_argument("--limit", type=int, default=10, metavar="N",
                          help="Maximum results (default: 10)")
    p_search.add_argument("--category", default=None, metavar="CAT",
                          help="Restrict to one category")
    p_search.add_argument("--scope", default=None, metavar="SCOPE",
                          help="Restrict to one scope")
    p_search.add_argument("--session-id", dest="session_id", default=None, metavar="ID",
                          help="Apply session scoping as the provider would")
    p_search.add_argument("--min-score", dest="min_score", type=float, default=None,
                          metavar="X", help="Drop results scoring below X")
    p_search.add_argument("--json", action="store_true",
                          help="Emit result rows as JSON (vectors stripped)")
    p_search.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_search.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")

    p_purge = subs.add_parser(
        "purge",
        help="Permanently delete archived memories past the grace period",
        description=(
            "Hard-delete rows that were archived (superseded/forgotten) more than "
            "--grace-days ago. Other active memories are never touched; with "
            "--include-expired, rows whose valid_until passed more than "
            "--grace-days ago are deleted too."
        ),
    )
    p_purge.add_argument("--grace-days", dest="grace_days", type=int, default=30,
                         metavar="N",
                         help="Only purge rows archived more than N days ago (default: 30)")
    p_purge.add_argument("--dry-run", action="store_true",
                         help="Report what would be purged without deleting")
    p_purge.add_argument("--include-expired", dest="include_expired", action="store_true",
                         help="Also delete memories whose valid_until passed more than "
                              "--grace-days ago (recall already hides them)")
    p_purge.add_argument("-y", "--yes", action="store_true",
                         help="Skip confirmation prompt")
    p_purge.add_argument("--path", default=None, metavar="PATH",
                         help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_purge.add_argument("-q", "--quiet", action="store_true",
                         help="Suppress non-essential output")

    p_compact = subs.add_parser(
        "compact",
        help="Merge clusters of near-duplicate memories",
        description=(
            "Cluster near-duplicate memories by vector similarity and merge each "
            "cluster into a single row (the source rows are deleted). Asks for "
            "confirmation unless --yes. The provider runs "
            "this automatically on a cooldown; this command runs it on demand."
        ),
    )
    p_compact.add_argument("--dry-run", action="store_true",
                           help="Print the merge plan without changing the store")
    p_compact.add_argument("--scope", action="append", default=None, metavar="SCOPE",
                           help="Restrict to a scope (repeatable; default: all scopes)")
    p_compact.add_argument("--min-age-days", dest="min_age_days", type=int, default=7,
                           metavar="N",
                           help="Only consider rows older than N days (default: 7)")
    p_compact.add_argument("--similarity", type=float, default=0.88, metavar="X",
                           help="Cosine similarity threshold for clustering (default: 0.88)")
    p_compact.add_argument("--max-scan", dest="max_scan", type=int, default=2000,
                           metavar="N",
                           help="Maximum eligible memories compared per pass; the whole "
                                "store is always read (default: 2000)")
    p_compact.add_argument("-y", "--yes", action="store_true",
                           help="Skip the confirmation prompt")
    p_compact.add_argument("--path", default=None, metavar="PATH",
                           help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_compact.add_argument("-q", "--quiet", action="store_true",
                           help="Suppress non-essential output")

    subs.add_parser(
        "extraction-test",
        help="Make one real extraction call on a sample turn and report the result",
        description=(
            "Calls the configured extraction model once with a sample turn and "
            "prints the model, the time taken and what it extracted, or the "
            "error. Reads and writes no memories."
        ),
    )

    p_reembed = subs.add_parser(
        "reembed",
        help="Re-encode all vectors with the current embedding scheme",
        description=(
            "Re-encode every memory's vector with the scheme the embedding model "
            "expects (task prefixes for nomic-embed-text). Stores created before "
            "prefixes were used keep working without it, with weaker recall. "
            "All vectors are computed first and written in one commit; text and "
            "metadata are not changed."
        ),
    )
    p_reembed.add_argument("--dry-run", action="store_true",
                           help="Report what would be re-encoded without changing anything")
    p_reembed.add_argument("--batch-size", dest="batch_size", type=int,
                           default=_store_module.REEMBED_BATCH_SIZE, metavar="N",
                           help="Texts per embedder call (default: %(default)s)")
    p_reembed.add_argument("-y", "--yes", action="store_true",
                           help="Skip confirmation prompt")
    p_reembed.add_argument("--path", default=None, metavar="PATH",
                           help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_reembed.add_argument("-q", "--quiet", action="store_true",
                           help="Suppress non-essential output")


# ---------------------------------------------------------------------------
# Plugin CLI — register_cli() wires hermes lancedb_pro <subcommand>
# ---------------------------------------------------------------------------


def _dispatch_plugin_cli(args: argparse.Namespace) -> int:
    """Dispatch hermes lancedb_pro <subcommand> to the correct handler."""
    cmd = getattr(args, "lancedb_pro_command", None)
    if cmd is None:
        print_help = getattr(args, "_lancedb_pro_help", None)
        if print_help is not None:
            print_help()
        return 0
    if cmd == "task":
        return _cmd_task_dispatch(args)
    return {
        "init": _cmd_init,
        "export": _cmd_export,
        "import": _cmd_import,
        "doctor": _cmd_doctor,
        "reset": _cmd_reset,
        "stats": _cmd_stats,
        "search": _cmd_search,
        "purge": _cmd_purge,
        "compact": _cmd_compact,
        "reembed": _cmd_reembed,
        "extraction-test": _cmd_extraction_test,
    }.get(cmd, lambda _: 0)(args)


def register_cli(subparser: argparse.ArgumentParser) -> None:
    """Register lancedb-pro subcommands with the hermes-agent CLI.

    hermes-agent discovers ``cli.py`` via ``discover_plugin_cli_commands()``
    and calls this with a **fresh** ArgumentParser for the provider's own
    namespace.  Commands appear as:

        hermes lancedb_pro init|doctor|export|import|reset|stats|search|purge|compact|task

    Follows the hermes memory plugin CLI spec exactly:
    ``add_subparsers`` on the fresh parser + ``set_defaults(func=dispatcher)``
    at the top level for ``args.func(args)`` dispatch.
    """
    subs = subparser.add_subparsers(dest="lancedb_pro_command")

    p_init = subs.add_parser(
        "init",
        help="Initialise the memory store (seed from MEMORY.md if empty)",
        description=(
            "Open or create the memory database and optionally seed entries from "
            "MEMORY.md when the store is empty."
        ),
    )
    p_init.add_argument("--path", default=None, metavar="PATH",
                        help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_init.add_argument("--memory-md", dest="memory_md", default=None, metavar="PATH",
                        help="Seed file (default: $MEMORY_MD or <hermes home>/memories/MEMORY.md)")
    p_init.add_argument("-y", "--yes", action="store_true",
                        help="Skip confirmation prompt")
    p_init.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress non-essential output")

    p_doctor = subs.add_parser(
        "doctor",
        help="Print a diagnostic report for the memory store",
        description="Scan the store and report counts, anomalies, and recommendations.",
    )
    p_doctor.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_doctor.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")

    p_export = subs.add_parser(
        "export",
        help="Export memories to JSONL",
        description="Stream memory rows to JSONL (one JSON object per line).",
    )
    p_export.add_argument("--out", "-o", default="-", metavar="PATH",
                          help="Output file path (default: stdout)")
    p_export.add_argument("--include-archived", action="store_true",
                          help="Include archived rows (excluded by default)")
    p_export.add_argument("--limit", type=_positive_int, default=None, metavar="N",
                          help="Maximum rows to export, counted after the archived "
                               "filter (default: all)")
    p_export.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_export.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")
    p_export.add_argument("--salvage", action="store_true",
                          help="Best-effort recovery scan for a corrupt store; "
                               "skips unreadable fragments")

    p_import = subs.add_parser(
        "import",
        help="Import memories from JSONL",
        description="Read a JSONL file produced by 'export' and write rows into the store.",
    )
    p_import.add_argument("--in", dest="input", default="-", metavar="PATH",
                          help="Input file path (default: stdin)")
    p_import.add_argument("--reembed", action="store_true",
                          help="Re-encode text with the current embedder instead of stored vectors")
    p_import.add_argument("--allow-existing", action="store_true",
                          help="Skip rows whose id already exists rather than aborting")
    p_import.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_import.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")

    p_reset = subs.add_parser(
        "reset",
        help="Wipe and reinitialise the LanceDB memory database",
        description=(
            "Delete the LanceDB database directory and re-run init, "
            "seeding fresh entries from MEMORY.md."
        ),
    )
    p_reset.add_argument("--path", default=None, metavar="PATH",
                         help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_reset.add_argument("--memory-md", dest="memory_md", default=None, metavar="PATH",
                         help="Seed file (default: $MEMORY_MD or <hermes home>/memories/MEMORY.md)")
    p_reset.add_argument("-y", "--yes", action="store_true",
                         help="Skip confirmation prompt")
    p_reset.add_argument("-q", "--quiet", action="store_true",
                         help="Suppress non-essential output")

    _add_store_admin_parsers(subs)

    p_task = subs.add_parser(
        "task",
        help="Manage durable task ledgers for long-running agent work",
        description=(
            "Task ledgers keep objective, iteration counter, and next_action in "
            "state.json outside the LLM context window.  The runner re-reads "
            "state.json each iteration so context compaction cannot lose progress."
        ),
    )
    _add_task_subparsers(p_task, dest="task_command")
    p_task.set_defaults(func=_cmd_task_dispatch)

    subparser.set_defaults(func=_dispatch_plugin_cli, _lancedb_pro_help=subparser.print_help)


# ---------------------------------------------------------------------------
# install-plugin / uninstall-plugin
# ---------------------------------------------------------------------------


def _resolve_hermes_home(explicit: str | None) -> Path:
    """Pick the hermes home dir, matching hermes-agent's own
    ``hermes_constants.get_hermes_home()``:

        explicit ``--hermes-home`` arg  >  $HERMES_HOME env  >  ~/.hermes

    The default MUST be ``~/.hermes`` (not ``~/.hermes/hermes-agent``):
    that is where the host scans ``plugins/<name>/`` for user-installed
    providers. A mismatch here installs the shim where the host never
    looks, so the plugin is silently undiscovered."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("HERMES_HOME", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".hermes").resolve()


def _host_hermes_home() -> Path | None:
    """The home dir hermes-agent itself will use, via its own
    ``hermes_constants.get_hermes_home()`` — or None when hermes-agent is
    not importable from this environment. Used only to warn on a mismatch."""
    try:
        from hermes_constants import get_hermes_home  # type: ignore
        return Path(get_hermes_home()).expanduser().resolve()
    except Exception:
        return None


def _packaged_plugin_yaml() -> Path:
    """Return the path to the plugin.yaml shipped inside the installed wheel."""
    return Path(__file__).resolve().parent / "plugin.yaml"


def _cleanup_stale_home_roots(current_home: Path, quiet: bool) -> None:
    """Remove lancedb_pro shims left under the OLD wrong default home
    (``~/.hermes/hermes-agent``) by pre-0.11.41 installers. The host scans
    ``~/.hermes/plugins/`` — anything under the old root is dead weight."""
    old_home = (Path.home() / ".hermes" / "hermes-agent").resolve()
    if old_home == current_home.resolve():
        return
    for stale in (
        old_home / "plugins" / PLUGIN_NAME,
        old_home / "plugins" / "memory" / PLUGIN_NAME,
    ):
        if stale.exists():
            try:
                shutil.rmtree(str(stale))
                if not quiet:
                    sys.stdout.write(
                        f"Removed stale install from the old default home: {stale}\n"
                    )
            except Exception as e:
                _stderr(f"Could not remove stale install {stale}: {e}", quiet=False)


def _warn_home_mismatch(installed_home: Path, quiet: bool) -> None:
    """If hermes-agent is importable here and resolves a DIFFERENT home dir
    than where we installed, warn loudly — the plugin would be undiscovered."""
    host_home = _host_hermes_home()
    if host_home is not None and host_home != installed_home.resolve():
        _stderr(
            f"WARNING: hermes-agent resolves its home to\n"
            f"  {host_home}\n"
            f"but the shim was installed under\n"
            f"  {installed_home}\n"
            f"The host will NOT discover the plugin. Re-run with:\n"
            f"  hermes-memory-lancedb-pro install-plugin --hermes-home {host_home}\n"
            f"or set $HERMES_HOME so both agree.",
            quiet=False,
        )


def _cmd_install_plugin(args: argparse.Namespace) -> int:
    """Create ``<hermes_home>/plugins/lancedb_pro/`` with the discovery shim,
    cli.py, and a copy of plugin.yaml so hermes-agent can find this provider.

    hermes-agent discovers user-installed memory providers at
    ``$HERMES_HOME/plugins/<name>/`` (flat — the ``plugins/memory/`` subdir is
    only for providers bundled inside hermes-agent itself). Auto-migrates from
    the ``plugins/memory/lancedb_pro/`` path that 0.11.1–0.11.37 installers
    wrongly used and which the host never scans."""
    hermes_home = _resolve_hermes_home(getattr(args, "hermes_home", None))
    plugin_dir = hermes_home / "plugins" / PLUGIN_NAME
    init_path = plugin_dir / "__init__.py"
    cli_path = plugin_dir / "cli.py"
    yaml_target = plugin_dir / "plugin.yaml"
    yaml_source = _packaged_plugin_yaml()
    quiet = bool(getattr(args, "quiet", False))

    if not yaml_source.exists():
        _stderr(f"plugin.yaml missing from installed package at {yaml_source}", quiet=False)
        return 1

    # --- Auto-migrate the wrong path (plugins/memory/<name>/ → plugins/<name>/) ---
    # 0.11.1–0.11.37 installed under plugins/memory/, which the host's
    # user-plugin scan (plugins/<name>/) never finds — so the plugin would
    # silently fail to load.
    legacy_dir = hermes_home / "plugins" / "memory" / PLUGIN_NAME
    migrated = False
    if legacy_dir.exists() and not plugin_dir.exists():
        if not quiet:
            sys.stdout.write(
                f"Migrating plugin to the path hermes-agent actually scans:\n"
                f"  {legacy_dir} → {plugin_dir}\n"
            )
        try:
            plugin_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(str(legacy_dir), str(plugin_dir))
            shutil.rmtree(str(legacy_dir), ignore_errors=True)
            migrated = True
            if not quiet:
                sys.stdout.write("  Migration complete. Updating files to latest version.\n")
        except Exception as e:
            _stderr(
                f"Migration failed ({e}); installing fresh to {plugin_dir}.",
                quiet=False,
            )
    elif legacy_dir.exists() and not quiet:
        sys.stdout.write(
            f"Note: stale plugin directory found at {legacy_dir}\n"
            f"  hermes-agent does not scan that path — run "
            f"`rm -rf {legacy_dir}` to clean it up.\n"
        )

    # Remove installs left under the old wrong default home (~/.hermes/hermes-agent).
    _cleanup_stale_home_roots(hermes_home, quiet)

    existing_files = [p for p in (init_path, cli_path, yaml_target) if p.exists()]
    # Detect a stale shim — package upgraded but the shim files not
    # regenerated. The shim MUST match the installed package (an outdated
    # __init__.py can fail the host's discovery text-scan), so a stale
    # install is auto-refreshed rather than refused as "already installed".
    stale = False
    if existing_files:
        try:
            stale = (
                not init_path.exists()
                or init_path.read_text(encoding="utf-8") != PLUGIN_SHIM_CONTENT
                or not cli_path.exists()
                or cli_path.read_text(encoding="utf-8") != PLUGIN_CLI_CONTENT
                or not yaml_target.exists()
                or yaml_target.read_bytes() != yaml_source.read_bytes()
            )
        except Exception:
            stale = True
    # A just-migrated directory carries the OLD shim — always refresh it.
    force = bool(getattr(args, "force", False)) or migrated or stale
    if existing_files and not force:
        if not quiet:
            sys.stdout.write(
                f"{PLUGIN_NAME} plugin already installed and up to date at "
                f"{plugin_dir}\n"
            )
        _warn_home_mismatch(hermes_home, quiet)
        return 0

    plugin_dir.mkdir(parents=True, exist_ok=True)
    init_path.write_text(PLUGIN_SHIM_CONTENT, encoding="utf-8")
    cli_path.write_text(PLUGIN_CLI_CONTENT, encoding="utf-8")
    shutil.copyfile(yaml_source, yaml_target)

    if not quiet:
        action = "Reinstalled" if existing_files else "Installed"
        sys.stdout.write(
            f"{action} {PLUGIN_NAME} plugin at {plugin_dir}\n"
            f"  - {init_path.name} (discovery shim)\n"
            f"  - {cli_path.name} (plugin CLI shim)\n"
            f"  - {yaml_target.name} (manifest)\n"
            f"Next: set `memory.provider: lancedb_pro` in config.yaml, restart\n"
            f"the Hermes gateway, then `hermes memory setup` (optional).\n"
        )
    _stderr(
        "NOTE: this legacy shim only works if hermes_memory_lancedb_pro is already in\n"
        "Hermes' Python environment. Current Hermes manages that environment itself\n"
        "and drops hand-installed packages on update. Prefer:\n"
        f"  mv {plugin_dir} {plugin_dir}.old\n"
        "  hermes plugins install iamfoz/hermes-memory-lancedb-pro",
        quiet,
    )
    _warn_home_mismatch(hermes_home, quiet)
    return 0


def _cmd_uninstall_plugin(args: argparse.Namespace) -> int:
    """Remove ``<hermes_home>/plugins/lancedb_pro/``. Only deletes files we
    install (``__init__.py``, ``cli.py``, ``plugin.yaml``) and then the dir if empty
    — refuses to delete a dir containing unknown files.

    Also removes the stale ``<hermes_home>/plugins/memory/lancedb_pro/`` path
    that 0.11.1–0.11.37 installers wrongly used."""
    hermes_home = _resolve_hermes_home(getattr(args, "hermes_home", None))
    plugin_dir = hermes_home / "plugins" / PLUGIN_NAME
    quiet = bool(getattr(args, "quiet", False))

    # Remove the stale plugins/memory/<name>/ path if it still exists.
    legacy_dir = hermes_home / "plugins" / "memory" / PLUGIN_NAME
    if legacy_dir.exists():
        try:
            shutil.rmtree(str(legacy_dir))
            if not quiet:
                sys.stdout.write(f"Removed stale plugin directory {legacy_dir}\n")
        except Exception as e:
            _stderr(f"Could not remove stale plugin dir {legacy_dir}: {e}", quiet=False)

    if not plugin_dir.exists():
        if not quiet:
            sys.stdout.write(f"{PLUGIN_NAME} plugin not installed at {plugin_dir}\n")
        return 0

    managed = {"__init__.py", "cli.py", "plugin.yaml"}
    removed: list[str] = []
    for name in managed:
        target = plugin_dir / name
        if target.exists():
            target.unlink()
            removed.append(name)

    # Remove __pycache__ if present — it's a build artefact we own.
    pycache = plugin_dir / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache, ignore_errors=True)

    remaining = [p.name for p in plugin_dir.iterdir()]
    if remaining:
        if not quiet:
            sys.stdout.write(
                f"Removed {', '.join(removed) or 'no managed files'} from {plugin_dir}\n"
                f"Directory not deleted — contains unmanaged files: {remaining}\n"
            )
        return 0

    plugin_dir.rmdir()
    if not quiet:
        sys.stdout.write(f"Uninstalled {PLUGIN_NAME} plugin from {plugin_dir}\n")
    return 0


# ---------------------------------------------------------------------------
# Init / reset commands (Python equivalents of memory_init.sh / memory_reset.sh)
# ---------------------------------------------------------------------------


def _parse_memory_md(path: str) -> list[dict]:
    """Parse MEMORY.md into seeding entries.  Best-effort heuristic classification."""
    entries = []
    with open(path, encoding="utf-8") as f:
        content = f.read()

    sections = re.split(r"^§\s*$", content, flags=re.MULTILINE)
    for raw_section in sections:
        section = raw_section.strip()
        if not section:
            continue
        if section.startswith("*This is the persistent") or section.startswith("---"):
            continue
        if section.startswith("User:") and "UK English" in section:
            continue
        for para in (p.strip() for p in section.split("\n\n")):
            if len(para) < 20:
                continue
            tl = para.lower()
            if any(k in tl for k in ("prefer", "always", "never", "formatting")):
                category = "preference"
            elif any(k in tl for k in ("decision", "chosen", "selected")):
                category = "decision"
            elif any(k in tl for k in ("deadline", "due", "date")):
                category = "fact"
            elif any(k in tl for k in ("project", "active", "cron", "system")):
                category = "other"
            else:
                category = "fact"
            entries.append({
                "text": para,
                "category": category,
                "scope": "global",
                "importance": 0.7,
            })
    return entries


def _cmd_init(args: argparse.Namespace) -> int:
    """Initialise the memory store and optionally seed from MEMORY.md.

    Equivalent to ``scripts/memory_init.sh`` but runs in-process.
    """
    db_path = resolve_db_path(getattr(args, "path", None))
    memory_md = getattr(args, "memory_md", None) or _default_memory_md()
    quiet = bool(getattr(args, "quiet", False))

    if not getattr(args, "yes", False):
        print(f"This will initialise the memory store at: {db_path}")
        if not _confirm():
            print("Aborted.")
            return 1

    if not quiet:
        print("=== LanceDB Memory Initialisation ===")
        print(f"DB Path:  {db_path}")
        print(f"Memory:   {memory_md}")

    store = MemoryStore(db_path=db_path)
    try:
        store._initialise()
        store.stats()
        existing = store.list_memories(limit=1)
        if not quiet:
            print("  ✓ Connection established")
    except Exception as e:
        # The failure may not be corruption at all (file-descriptor
        # exhaustion, permissions, a LanceDB version mismatch), so never
        # delete: set the directory aside and start a fresh database.
        aside = _set_aside(db_path)
        print(f"  ⚠ Could not open the database ({e}).", file=sys.stderr)
        if aside is None:
            print("  Nothing was changed. Fix the error above and run init again.",
                  file=sys.stderr)
            return 1
        print(f"  The existing database was moved to: {aside}", file=sys.stderr)
        print("  Nothing was deleted. To recover rows from it, run:\n"
              f"    hermes lancedb_pro export --salvage --path {aside} -o backup.jsonl",
              file=sys.stderr)
        store = MemoryStore(db_path=db_path)
        store._initialise()
        existing = store.list_memories(limit=1)
        if not quiet:
            print("  ✓ Fresh database created")

    if existing:
        total = store.stats().get("total_memories", 0)
        if not quiet:
            print(f"  ⚠ Database already has {total} entries")
            print("  Skipping seed. Run `hermes lancedb_pro reset` to start fresh.")
        return 0

    if not os.path.exists(memory_md):
        if not quiet:
            print(f"  ℹ No seed file at {memory_md}")
        return 0

    entries = _parse_memory_md(memory_md)
    if not entries:
        if not quiet:
            print("  ⚠ No entries found in MEMORY.md")
        return 0

    if not quiet:
        print(f"  Seeding {len(entries)} entries from MEMORY.md...")
    ids = store.store_many(entries)
    if not quiet:
        print(f"    {len(ids)}/{len(entries)} entries stored")

    if store.maybe_create_vector_index():
        if not quiet:
            print("  ✓ Vector index created")
    elif not quiet:
        print(f"  ℹ Vector index pending (need 256+ rows, have {len(ids)})")

    stats = store.stats()
    if not quiet:
        print(f"\n  ✓ Seeded {stats['total_memories']} memories")
        print(f"  Categories: {stats['categories']}")
        print("\n=== Memory system ready ===")
    return 0


def _default_memory_md() -> str:
    """Seed file for ``init``: ``$MEMORY_MD``, else the host's built-in
    memory file (``<hermes home>/memories/MEMORY.md``), else the legacy
    ``~/.hermes/memory/MEMORY.md`` when only that one exists."""
    env = os.environ.get("MEMORY_MD", "").strip()
    if env:
        return os.path.expanduser(env)
    host = _resolve_hermes_home(None) / "memories" / "MEMORY.md"
    legacy = Path.home() / ".hermes" / "memory" / "MEMORY.md"
    if not host.exists() and legacy.exists():
        return str(legacy)
    return str(host)


def _set_aside(db_path: str) -> str | None:
    """Rename a database directory to ``<path>.unreadable-<timestamp>``.

    Returns the new path, or None when there was nothing to move or the
    rename failed (the directory is then left exactly as it was)."""
    if not os.path.isdir(db_path):
        return None
    base = f"{db_path.rstrip(os.sep)}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}"
    aside, n = base, 1
    while os.path.exists(aside):
        n += 1
        aside = f"{base}-{n}"
    try:
        os.rename(db_path, aside)
    except OSError:
        return None
    return aside


def _looks_like_memory_db(db_path: str) -> bool:
    """True for an empty directory or one holding a LanceDB table."""
    try:
        names = os.listdir(db_path)
    except OSError:
        return False
    return not names or any(n.endswith(".lance") for n in names)


def _cmd_reset(args: argparse.Namespace) -> int:
    """Wipe the memory database and reinitialise from MEMORY.md.

    Equivalent to ``scripts/memory_reset.sh`` but runs in-process.
    """
    db_path = resolve_db_path(getattr(args, "path", None))
    quiet = bool(getattr(args, "quiet", False))

    if os.path.isdir(db_path) and not _looks_like_memory_db(db_path):
        print(f"error: {db_path} does not look like a memory database "
              "(no LanceDB table inside); refusing to delete it.", file=sys.stderr)
        return 1

    if not getattr(args, "yes", False):
        print(f"This will WIPE ALL MEMORIES at: {db_path}")
        if not _confirm():
            print("Aborted.")
            return 1

    if not quiet:
        print("=== LanceDB Memory Reset ===")

    if os.path.isdir(db_path):
        if not quiet:
            print(f"  Wiping: {db_path}")
        shutil.rmtree(db_path)
        if not quiet:
            print("  ✓ Database cleared")
    elif not quiet:
        print("  (No existing database found)")

    args.yes = True  # user already confirmed; don't prompt again in _cmd_init
    return _cmd_init(args)


# ---------------------------------------------------------------------------
# Task ledger subcommands
# ---------------------------------------------------------------------------
# Exit codes, for scripts and schedulers that drive the task CLI:
#   0  success
#   2  usage or configuration error (argparse uses 2 for bad flags too)
#   4  not found, or refused (the task's state does not allow the change,
#      or the task already exists)
EXIT_USAGE = 2
EXIT_NOT_FOUND = 4
EXIT_REFUSED = 4


def _cmd_task_create(args: argparse.Namespace) -> int:
    """Create a new task ledger."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: --id is required", file=sys.stderr)
        return EXIT_USAGE
    objective = getattr(args, "objective", None) or ""
    iterations = getattr(args, "iterations", None)
    max_wakes = getattr(args, "max_wakes", None)
    if max_wakes is not None and max_wakes < 0:
        print("error: --max-wakes must be 0 or more", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    try:
        state = _tl.create_task(
            task_id, objective, target_iterations=iterations, max_wakes=max_wakes, root=root
        )
        if not quiet:
            state_path = _tl._state_path(task_id, root)
            print(f"Created task {task_id!r}")
            print(f"  State: {state_path}")
            print(f"  Objective: {state['objective']}")
            if state["target_iterations"] is not None:
                print(f"  Target iterations: {state['target_iterations']}")
            if state["max_wakes"] is not None:
                print(f"  Max wakes: {state['max_wakes']}")
        return 0
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE


def _cmd_task_list(args: argparse.Namespace) -> int:
    """List all task ledgers."""
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    tasks = _tl.list_tasks(root)
    if getattr(args, "json", False):
        tasks = sorted((_tl.state_view(t) for t in tasks), key=lambda t: str(t.get("task_id")))
        print(json.dumps(tasks, indent=2, ensure_ascii=False))
        return 0
    if not tasks:
        print("No tasks found.")
        return 0
    for t in tasks:
        status = t.get("status", "?")
        current = t.get("current_iteration", 0)
        target = t.get("target_iterations")
        iter_str = f"{current}/{target}" if target is not None else str(current)
        held = "  [held]" if t.get("gc_hold") else ""
        if t.get("reported"):
            status = f"{status}, reported"
        print(f"  {t.get('task_id', '?'):<40} [{status}]  iter {iter_str}{held}")
    return 0


def _cmd_task_show(args: argparse.Namespace) -> int:
    """Show detailed task state."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    try:
        state = _tl.load_state(task_id, root)
        print(json.dumps(_tl.state_view(state), indent=2))
        return 0
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND


def _cmd_task_resume(args: argparse.Namespace) -> int:
    """Print the ACTIVE TASK CONTROL BLOCK for resuming a task."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    try:
        state = _tl.load_state(task_id, root)
        print(_tl.build_control_block(state))
        results_path = _tl._task_dir(task_id, root) / "results.jsonl"
        if results_path.exists():
            # Tolerant of a blank or half-written line (a crash mid-append):
            # resume must still print the control block and a count.
            from .task_skill import _count_results

            total, passed, failed = _count_results(_tl._task_dir(task_id, root))
            print(f"Results so far: {total} (pass={passed}, fail={failed})")
        return 0
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND


def _cmd_task_complete(args: argparse.Namespace) -> int:
    """Mark a task as complete."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    summary = getattr(args, "summary", "") or ""
    quiet = bool(getattr(args, "quiet", False))
    try:
        _tl.complete_task(task_id, summary=summary, root=root)
        if not quiet:
            print(f"Task {task_id!r} marked complete.")
        return 0
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND


def _cmd_task_pin(args: argparse.Namespace) -> int:
    """Pin the active task control block as a memory so it is always recalled.

    Stores the current control block text as a memory with category='active_task'.
    Active-task memories are always prepended to the recall block regardless of
    relevance score, so the task state survives context compaction.
    """
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    try:
        state = _tl.load_state(task_id, root)
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND

    control_block = _tl.build_control_block(state)
    # Absolute: the gateway that refreshes the pin runs in another directory.
    state_path = os.path.abspath(_tl._state_path(task_id, root))
    store = _open_store(args)
    # Re-pinning replaces the earlier pin: duplicates would each be injected
    # into the system prompt.
    replaced = _remove_task_pins(store, task_id)
    meta = {"task_id": task_id, "state_path": state_path, "priority": "must_include"}
    mem_id = store.store(
        text=control_block,
        category="active_task",
        scope="global",
        importance=1.0,
        metadata_extra=meta,
    )
    if not quiet:
        print(f"Pinned task {task_id!r} as memory {mem_id}")
        print("  Category: active_task (always recalled first)")
        if replaced:
            print(f"  Replaced {replaced} earlier pin(s) for this task.")
    return 0


def _remove_task_pins(store: MemoryStore, task_id: str) -> int:
    """Delete every live `active_task` pin for *task_id*; returns the count."""
    removed = 0
    rows = store.list_memories(limit=5000, category="active_task", include_archived=False)
    for row in rows:
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        if meta.get("task_id") == task_id and store.forget(row["id"]):
            removed += 1
    return removed


def _cmd_task_unpin(args: argparse.Namespace) -> int:
    """Remove a task's pin so it is no longer injected into the system prompt.

    The ledger itself is untouched; pin it again with ``task pin``."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    _tl._validate_task_id(task_id)
    quiet = bool(getattr(args, "quiet", False))
    removed = _remove_task_pins(_open_store(args), task_id)
    if not removed:
        print(f"error: task {task_id!r} is not pinned", file=sys.stderr)
        return EXIT_NOT_FOUND
    if not quiet:
        print(f"Unpinned task {task_id!r} ({removed} pin(s) removed).")
    return 0


def _cmd_task_advance(args: argparse.Namespace) -> int:
    """Record one completed iteration and advance the task counter.

    Increments ``current_iteration``, appends a result to ``results.jsonl``,
    and updates ``next_action`` in ``state.json``.  Because the memory plugin
    reloads ``state.json`` on every recall, the model will see the updated
    iteration count and next_action on the very next turn — no re-pin needed.
    """
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    result = getattr(args, "result", "pass") or "pass"
    next_action = getattr(args, "next_action", None) or None
    summary = getattr(args, "summary", None) or None
    quiet = bool(getattr(args, "quiet", False))
    try:
        state = _tl.advance_iteration(
            task_id,
            result=result,
            next_action=next_action,
            summary=summary,
            root=root,
        )
        if not quiet:
            current = state["current_iteration"]
            target = state.get("target_iterations")
            iter_str = f"{current}/{target}" if target is not None else str(current)
            print(f"Task {task_id!r}: iteration advanced to {iter_str}")
            print(f"  Next action: {state['next_action']}")
        return 0
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND


def _cmd_task_gc(args: argparse.Namespace) -> int:
    """Garbage-collect completed task ledgers past the retention window."""
    from . import task_gc as _tgc

    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    dry_run = bool(getattr(args, "dry_run", False))
    quiet = bool(getattr(args, "quiet", False))

    def _arg_or_env_int(val: int | None, env_name: str, default: int) -> int:
        if val is not None:
            return val
        raw = os.environ.get(env_name, "").strip()
        try:
            return int(raw) if raw else default
        except ValueError:
            return default

    cfg = _tgc.TaskGCConfig(
        dry_run=dry_run,
        mode=(getattr(args, "mode", None)
              or os.environ.get("MEMORY_TASK_GC_MODE", "archive").strip().lower()
              or "archive"),
        retention_days=_arg_or_env_int(
            getattr(args, "retention_days", None), "MEMORY_TASK_RETENTION_DAYS", 30),
        archive_grace_days=_arg_or_env_int(
            getattr(args, "archive_grace_days", None),
            "MEMORY_TASK_ARCHIVE_GRACE_DAYS", 90),
    )

    if cfg.mode not in ("archive", "delete"):
        print(f"error: task GC mode must be 'archive' or 'delete', not {cfg.mode!r} "
              "(check MEMORY_TASK_GC_MODE)", file=sys.stderr)
        return EXIT_USAGE

    result = _tgc.run_task_gc(root=root, config=cfg)

    if not quiet:
        hdr = f"Task GC — {cfg.mode} mode"
        if dry_run:
            hdr += " — DRY RUN (no changes made)"
        print(hdr)
        print(f"  Scanned:           {result.scanned}")
        if result.archived:
            print(f"  Archived ({len(result.archived)}): {', '.join(result.archived)}")
        if result.deleted:
            print(f"  Deleted ({len(result.deleted)}): {', '.join(result.deleted)}")
        if result.purged_archive:
            print(f"  Purged from archive ({len(result.purged_archive)}): "
                  f"{', '.join(result.purged_archive)}")
        if result.held:
            print(f"  Held, skipped ({len(result.held)}): {', '.join(result.held)}")
        if result.abandoned_running:
            print(f"  Abandoned running, left in place "
                  f"({len(result.abandoned_running)}): "
                  f"{', '.join(result.abandoned_running)}")
        print(f"  Skipped — still running: {result.skipped_running}")
        print(f"  Skipped — too recent:    {result.skipped_recent}")
        if result.skipped_busy:
            print(f"  Skipped — in use:        {result.skipped_busy}")
        if result.skipped_unparseable:
            print(f"  Skipped — unreadable:    {result.skipped_unparseable}")
        for err in result.errors:
            print(f"  error: {err}", file=sys.stderr)

    gc_ids = [*result.archived, *result.deleted]
    if gc_ids and not dry_run:
        try:
            from .provider import _soft_delete_task_pin
            store = _open_store(args)
            for tid in gc_ids:
                _soft_delete_task_pin(store, tid)
            if not quiet:
                print(f"  Cleaned up active_task pins for {len(gc_ids)} task(s).")
        except Exception as e:
            print(f"  warning: pin cleanup skipped ({e})", file=sys.stderr)
    return 0


def _cmd_task_hold(args: argparse.Namespace) -> int:
    """Set or clear the GC-hold flag on a task (hold / unhold)."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    hold = getattr(args, "task_command", "hold") != "unhold"
    try:
        _tl.set_task_hold(task_id, hold, root=root)
        if not quiet:
            if hold:
                print(f"Task {task_id!r} held — exempt from garbage collection.")
            else:
                print(f"Task {task_id!r} released — eligible for garbage collection.")
        return 0
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND


def _cmd_task_park(args: argparse.Namespace) -> int:
    """Park a task (wait / block) or return it to running (unwait)."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    verb = getattr(args, "task_command", None)
    try:
        if verb == "wait":
            state = _tl.wait_task(
                task_id,
                args.reason,
                ref=getattr(args, "ref", None),
                clears_when=getattr(args, "clears_when", None),
                root=root,
            )
        elif verb == "block":
            state = _tl.block_task(task_id, args.reason, root=root)
        else:
            state = _tl.unwait_task(task_id, root=root)
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND
    except _tl.TaskStateError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_REFUSED
    if not quiet:
        waiting_on = state.get("waiting_on") or {}
        reason = f" — {waiting_on['reason']}" if waiting_on.get("reason") else ""
        print(f"Task {task_id!r} is now {state['status']}{reason}.")
    return 0


def _cmd_task_wake(args: argparse.Namespace) -> int:
    """Record one unattended wake of a task (wake_count += 1)."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    try:
        state = _tl.wake_task(task_id, root=root)
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND
    if not quiet:
        count, limit = state["wake_count"], state.get("max_wakes")
        print(f"Task {task_id!r}: wake {count}" + (f" of {limit}" if limit is not None else ""))
        if limit is not None and count >= limit:
            print("  max_wakes reached — do not wake this task again.")
    return 0


def _cmd_task_reported(args: argparse.Namespace) -> int:
    """Mark a completed task's results as reported to the user."""
    task_id = getattr(args, "task_id", None)
    if not task_id:
        print("error: task_id is required", file=sys.stderr)
        return EXIT_USAGE
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    try:
        _tl.mark_reported(task_id, root=root)
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND
    except _tl.TaskStateError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_REFUSED
    if not quiet:
        print(f"Task {task_id!r} marked reported — its pin no longer asks to present results.")
    return 0


def _cmd_task_to_skill(args: argparse.Namespace) -> int:
    """Scaffold a draft skill from a task, or list candidate tasks."""
    from . import task_skill as _tsk

    task_id = getattr(args, "task_id", None)
    root_str = getattr(args, "task_root", None)
    root = Path(root_str).expanduser().absolute() if root_str else None
    quiet = bool(getattr(args, "quiet", False))
    search = getattr(args, "search", None)
    list_mode = bool(getattr(args, "list", False)) or search is not None or not task_id

    if list_mode:
        candidates = _tsk.list_skill_candidates(root, search=search)
        if not candidates:
            if search:
                print(f"No completed tasks match {search!r}.")
            else:
                print("No completed tasks available to turn into a skill.")
            return 0
        if not quiet:
            suffix = f" matching {search!r}" if search else ""
            print(f"Completed tasks that could become a skill{suffix}:")
        for i, c in enumerate(candidates, 1):
            loc = "" if c["location"] == "live" else "  (archived)"
            held = "  [held]" if c["held"] else ""
            when = (c["completed_at"] or "")[:10]
            objective = c["objective"] or "(no objective)"
            print(f"  {i}. {c['task_id']}  —  {objective}  ({when}){loc}{held}")
        return 0

    out_str = getattr(args, "out", None)
    out_dir = Path(out_str).expanduser() if out_str else None
    force = bool(getattr(args, "force", False))
    try:
        dest = _tsk.scaffold_skill_from_task(
            task_id, root=root, out_dir=out_dir, force=force
        )
    except FileNotFoundError:
        print(f"error: task {task_id!r} not found", file=sys.stderr)
        return EXIT_NOT_FOUND
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE
    if not quiet:
        print(f"Scaffolded a draft skill from task {task_id!r}:")
        print(f"  {dest / 'SKILL.md'}")
        print(f"  {dest / 'AGENTS.md'}")
        print("  DRAFT — review and rewrite the Protocol section before use.")
    return 0


def _cmd_task_dispatch(args: argparse.Namespace) -> int:
    """Dispatch task sub-subcommands."""
    sub = getattr(args, "task_command", None)
    if sub is None:
        print(
            "Usage: ... task <create|list|show|resume|advance|complete|pin|unpin|"
            "gc|hold|unhold|wait|block|unwait|wake|reported|to-skill>",
            file=sys.stderr,
        )
        return EXIT_USAGE
    handler = {
        "create": _cmd_task_create,
        "list": _cmd_task_list,
        "show": _cmd_task_show,
        "resume": _cmd_task_resume,
        "advance": _cmd_task_advance,
        "complete": _cmd_task_complete,
        "pin": _cmd_task_pin,
        "unpin": _cmd_task_unpin,
        "gc": _cmd_task_gc,
        "hold": _cmd_task_hold,
        "unhold": _cmd_task_hold,
        "wait": _cmd_task_park,
        "block": _cmd_task_park,
        "unwait": _cmd_task_park,
        "wake": _cmd_task_wake,
        "reported": _cmd_task_reported,
        "to-skill": _cmd_task_to_skill,
    }.get(sub)
    if handler is None:
        print(f"error: unknown task command {sub!r}", file=sys.stderr)
        return EXIT_USAGE
    # Safety net so no error path falls back to a traceback (exit 1).
    try:
        return handler(args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_NOT_FOUND
    except (FileExistsError, _tl.TaskStateError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, _tl.TaskLockError) as e:
        # An invalid task id, or a lock this user cannot open (the message
        # names its path, owner and mode). Both are for the caller to put right.
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE


def _add_task_subparsers(parent: argparse.ArgumentParser, dest: str = "task_command") -> None:
    """Wire task sub-subcommands onto *parent*. Shared by main() and register_cli()."""
    tsubs = parent.add_subparsers(dest=dest)

    p_create = tsubs.add_parser("create", help="Create a new task ledger")
    p_create.add_argument("--id", dest="task_id", required=True, metavar="TASK_ID",
                          help="Unique task identifier")
    p_create.add_argument("--objective", default="", metavar="TEXT",
                          help="One-line task objective")
    p_create.add_argument("--iterations", type=int, default=None, metavar="N",
                          help="Target iteration count (optional)")
    p_create.add_argument("--max-wakes", dest="max_wakes", type=int, default=None,
                          metavar="N", help="Budget of unattended wakes (optional)")
    p_create.add_argument("--task-root", default=None, metavar="PATH",
                          help="Task root dir (default: $HERMES_TASK_ROOT, else "
                               "<hermes home>/workspace/tasks)")
    p_create.add_argument("-q", "--quiet", action="store_true")

    p_list = tsubs.add_parser("list", help="List all task ledgers")
    p_list.add_argument("--json", action="store_true",
                        help="Print a JSON array of every task's state, sorted by task_id")
    p_list.add_argument("--task-root", default=None, metavar="PATH")

    p_show = tsubs.add_parser("show", help="Show task state as JSON")
    p_show.add_argument("task_id", metavar="TASK_ID")
    p_show.add_argument("--task-root", default=None, metavar="PATH")

    p_resume = tsubs.add_parser("resume", help="Print the task control block for re-orienting")
    p_resume.add_argument("task_id", metavar="TASK_ID")
    p_resume.add_argument("--task-root", default=None, metavar="PATH")

    p_advance = tsubs.add_parser(
        "advance",
        help="Record a completed iteration and increment the counter",
    )
    p_advance.add_argument("task_id", metavar="TASK_ID")
    p_advance.add_argument("--result", default="pass", choices=["pass", "fail"],
                           help="Iteration result (default: pass)")
    p_advance.add_argument("--next-action", dest="next_action", default=None, metavar="TEXT",
                           help="Override the auto-generated next_action string")
    p_advance.add_argument("--summary", default=None, metavar="TEXT",
                           help="Short summary of what happened in this iteration")
    p_advance.add_argument("--task-root", default=None, metavar="PATH")
    p_advance.add_argument("-q", "--quiet", action="store_true")

    p_complete = tsubs.add_parser("complete", help="Mark a task as complete")
    p_complete.add_argument("task_id", metavar="TASK_ID")
    p_complete.add_argument("--summary", default="", metavar="TEXT",
                            help="Short completion summary")
    p_complete.add_argument("--task-root", default=None, metavar="PATH")
    p_complete.add_argument("-q", "--quiet", action="store_true")

    p_pin = tsubs.add_parser(
        "pin",
        help="Store task control block as an always-recalled active_task memory",
    )
    p_pin.add_argument("task_id", metavar="TASK_ID")
    p_pin.add_argument("--path", default=None, metavar="PATH",
                       help="Memory DB dir (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_pin.add_argument("--task-root", default=None, metavar="PATH")
    p_pin.add_argument("-q", "--quiet", action="store_true")

    p_unpin = tsubs.add_parser(
        "unpin", help="Remove a task's pin (the ledger is kept)"
    )
    p_unpin.add_argument("task_id", metavar="TASK_ID")
    p_unpin.add_argument("--path", default=None, metavar="PATH",
                         help="Memory DB dir (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_unpin.add_argument("-q", "--quiet", action="store_true")

    p_gc = tsubs.add_parser(
        "gc", help="Garbage-collect completed task ledgers past the retention window"
    )
    p_gc.add_argument("--dry-run", action="store_true",
                      help="Report what would be collected without changing anything")
    p_gc.add_argument("--mode", default=None, choices=["archive", "delete"],
                      help="archive (default) keeps an audit trail; delete removes outright")
    p_gc.add_argument("--retention-days", dest="retention_days", type=int, default=None,
                      metavar="N", help="Completed tasks older than N days are collected")
    p_gc.add_argument("--archive-grace-days", dest="archive_grace_days", type=int,
                      default=None, metavar="N",
                      help="Hard-delete archived dirs older than retention+N; 0 disables")
    p_gc.add_argument("--task-root", default=None, metavar="PATH")
    p_gc.add_argument("--path", default=None, metavar="PATH",
                      help="Memory DB dir, for active_task pin cleanup")
    p_gc.add_argument("-q", "--quiet", action="store_true")

    p_hold = tsubs.add_parser("hold", help="Exempt a task from garbage collection")
    p_hold.add_argument("task_id", metavar="TASK_ID")
    p_hold.add_argument("--task-root", default=None, metavar="PATH")
    p_hold.add_argument("-q", "--quiet", action="store_true")

    p_unhold = tsubs.add_parser("unhold", help="Release a GC hold on a task")
    p_unhold.add_argument("task_id", metavar="TASK_ID")
    p_unhold.add_argument("--task-root", default=None, metavar="PATH")
    p_unhold.add_argument("-q", "--quiet", action="store_true")

    p_wait = tsubs.add_parser(
        "wait", help="Park a task as waiting on something outside the model"
    )
    p_wait.add_argument("task_id", metavar="TASK_ID")
    p_wait.add_argument("--reason", required=True, metavar="TEXT",
                        help="What the task is waiting on")
    p_wait.add_argument("--ref", default=None, metavar="REF",
                        help="Reference for the thing waited on (PR, job id, URL, ...)")
    p_wait.add_argument("--clears-when", dest="clears_when", default=None, metavar="TEXT",
                        help="Condition under which the wait clears")
    p_wait.add_argument("--task-root", default=None, metavar="PATH")
    p_wait.add_argument("-q", "--quiet", action="store_true")

    p_block = tsubs.add_parser(
        "block", help="Park a task as blocked until a person intervenes"
    )
    p_block.add_argument("task_id", metavar="TASK_ID")
    p_block.add_argument("--reason", required=True, metavar="TEXT",
                         help="Why the task is blocked")
    p_block.add_argument("--task-root", default=None, metavar="PATH")
    p_block.add_argument("-q", "--quiet", action="store_true")

    p_unwait = tsubs.add_parser(
        "unwait", help="Return a waiting or blocked task to running"
    )
    p_unwait.add_argument("task_id", metavar="TASK_ID")
    p_unwait.add_argument("--task-root", default=None, metavar="PATH")
    p_unwait.add_argument("-q", "--quiet", action="store_true")

    p_wake = tsubs.add_parser(
        "wake", help="Record one unattended wake of a task (wake_count += 1)"
    )
    p_wake.add_argument("task_id", metavar="TASK_ID")
    p_wake.add_argument("--task-root", default=None, metavar="PATH")
    p_wake.add_argument("-q", "--quiet", action="store_true")

    p_reported = tsubs.add_parser(
        "reported", help="Mark a completed task's results as reported to the user"
    )
    p_reported.add_argument("task_id", metavar="TASK_ID")
    p_reported.add_argument("--task-root", default=None, metavar="PATH")
    p_reported.add_argument("-q", "--quiet", action="store_true")

    p_skill = tsubs.add_parser(
        "to-skill",
        help="Scaffold a reusable skill from a task, or list candidate tasks",
    )
    p_skill.add_argument("task_id", metavar="TASK_ID", nargs="?", default=None,
                         help="Task to scaffold; omit to list candidate tasks")
    p_skill.add_argument("--list", action="store_true",
                         help="List completed tasks (live + archived) as candidates")
    p_skill.add_argument("--search", default=None, metavar="KEYWORDS",
                         help="List only candidate tasks matching these keywords")
    p_skill.add_argument("--out", default=None, metavar="DIR",
                         help="Output dir (default: ~/.hermes/skills/<task-id>/)")
    p_skill.add_argument("--force", action="store_true",
                         help="Overwrite an existing non-empty output dir")
    p_skill.add_argument("--task-root", default=None, metavar="PATH")
    p_skill.add_argument("-q", "--quiet", action="store_true")


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------


def main() -> int:
    """Entry point for the ``hermes-memory-lancedb-pro`` CLI."""
    parser = argparse.ArgumentParser(
        prog="hermes-memory-lancedb-pro",
        description="Hermes LanceDB memory CLI — manage the lancedb_pro plugin and memory store.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )

    subparsers = parser.add_subparsers(dest="subcommand", title="subcommands")

    # ---- init ----
    p_init = subparsers.add_parser(
        "init",
        help="Initialise the memory store (seed from MEMORY.md if empty)",
        description=(
            "Open or create the memory database and optionally seed entries from "
            "MEMORY.md when the store is empty."
        ),
    )
    p_init.add_argument("--path", default=None, metavar="PATH",
                        help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_init.add_argument("--memory-md", dest="memory_md", default=None, metavar="PATH",
                        help="Seed file (default: $MEMORY_MD or <hermes home>/memories/MEMORY.md)")
    p_init.add_argument("-y", "--yes", action="store_true",
                        help="Skip confirmation prompt")
    p_init.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress non-essential output")

    # ---- reset ----
    p_reset = subparsers.add_parser(
        "reset",
        help="Wipe the memory database and reinitialise from MEMORY.md",
        description=(
            "Delete the existing LanceDB database directory and run init, "
            "seeding fresh entries from MEMORY.md."
        ),
    )
    p_reset.add_argument("--path", default=None, metavar="PATH",
                         help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_reset.add_argument("--memory-md", dest="memory_md", default=None, metavar="PATH",
                         help="Seed file (default: $MEMORY_MD or <hermes home>/memories/MEMORY.md)")
    p_reset.add_argument("-y", "--yes", action="store_true",
                         help="Skip confirmation prompt")
    p_reset.add_argument("-q", "--quiet", action="store_true",
                         help="Suppress non-essential output")

    # ---- task ----
    p_task = subparsers.add_parser(
        "task",
        help="Manage durable task ledgers for long-running agent work",
        description=(
            "Task ledgers keep objective, iteration counter, and next_action in "
            "state.json outside the LLM context window so context compaction "
            "cannot lose progress."
        ),
    )
    _add_task_subparsers(p_task, dest="task_command")
    p_task.set_defaults(func=_cmd_task_dispatch)

    # ---- doctor ----
    p_doctor = subparsers.add_parser(
        "doctor",
        help="Print a diagnostic report for the memory store",
        description="Scan the store and report counts, anomalies, and recommendations.",
    )
    p_doctor.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_doctor.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")

    # ---- export ----
    p_export = subparsers.add_parser(
        "export",
        help="Export memories to JSONL",
        description="Stream memory rows to JSONL (one JSON object per line).",
    )
    p_export.add_argument("--out", "-o", default="-", metavar="PATH",
                          help="Output file path (default: stdout)")
    p_export.add_argument("--include-archived", action="store_true",
                          help="Include archived rows (excluded by default)")
    p_export.add_argument("--limit", type=_positive_int, default=None, metavar="N",
                          help="Maximum rows to export, counted after the archived "
                               "filter (default: all)")
    p_export.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_export.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")
    p_export.add_argument("--salvage", action="store_true",
                          help="Best-effort recovery scan for a corrupt store; "
                               "skips unreadable fragments")

    # ---- import ----
    p_import = subparsers.add_parser(
        "import",
        help="Import memories from JSONL",
        description="Read a JSONL file produced by 'export' and write rows into the store.",
    )
    p_import.add_argument("--in", dest="input", default="-", metavar="PATH",
                          help="Input file path (default: stdin)")
    p_import.add_argument("--reembed", action="store_true",
                          help="Re-encode text with the current embedder instead of stored vectors")
    p_import.add_argument("--allow-existing", action="store_true",
                          help="Skip rows whose id already exists rather than aborting")
    p_import.add_argument("--path", default=None, metavar="PATH",
                          help="DB directory (default: $MEMORY_DB_DIR, else <hermes home>/memory-lancedb)")
    p_import.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress non-essential output")

    # ---- stats / search / purge / compact ----
    _add_store_admin_parsers(subparsers)

    # ---- install-plugin ----
    p_install = subparsers.add_parser(
        "install-plugin",
        help="Install the Hermes plugin shim",
        description=(
            "Create <hermes_home>/plugins/lancedb_pro/ with the discovery "
            "__init__.py, cli.py, and a copy of plugin.yaml so hermes-agent can "
            "find this provider. Then set memory.provider: lancedb_pro in "
            "config.yaml."
        ),
    )
    p_install.add_argument(
        "--hermes-home",
        default=None,
        metavar="PATH",
        help="Hermes home dir (default: $HERMES_HOME or ~/.hermes)",
    )
    p_install.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing installation",
    )
    p_install.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
                           help=argparse.SUPPRESS)

    # ---- uninstall-plugin ----
    p_uninstall = subparsers.add_parser(
        "uninstall-plugin",
        help="Remove the Hermes plugin shim",
        description=(
            "Remove <hermes_home>/plugins/lancedb_pro/. Only files this "
            "command installed (__init__.py, cli.py, plugin.yaml) are removed; "
            "the dir is left in place if it contains anything else."
        ),
    )
    p_uninstall.add_argument(
        "--hermes-home",
        default=None,
        metavar="PATH",
        help="Hermes home dir (default: $HERMES_HOME or ~/.hermes)",
    )
    p_uninstall.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
                             help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.subcommand is None:
        parser.print_help()
        return 0

    dispatch = {
        "task": _cmd_task_dispatch,
        "init": _cmd_init,
        "reset": _cmd_reset,
        "doctor": _cmd_doctor,
        "export": _cmd_export,
        "import": _cmd_import,
        "stats": _cmd_stats,
        "search": _cmd_search,
        "purge": _cmd_purge,
        "compact": _cmd_compact,
        "reembed": _cmd_reembed,
        "extraction-test": _cmd_extraction_test,
        "install-plugin": _cmd_install_plugin,
        "uninstall-plugin": _cmd_uninstall_plugin,
    }
    return dispatch[args.subcommand](args)


# ---------------------------------------------------------------------------
# Smoke-test entry point (kept for backwards compat)
# ---------------------------------------------------------------------------


def smoke_main() -> int:
    """Run a condensed version of ``scripts/memory_smoke_test.py`` (store,
    all three search modes, supersede via update, has_id) driven from the
    installed package so users don't have to clone the source. Use
    ``--ephemeral`` to point at a tmp dir that is wiped on exit."""
    parser = argparse.ArgumentParser(prog="hermes-memory-smoke")
    parser.add_argument("--path", help="Custom DB directory")
    parser.add_argument("--ephemeral", action="store_true", help="Use a tmp dir")
    args = parser.parse_args()

    tmpdir = None
    db_path = args.path
    if args.ephemeral:
        tmpdir = tempfile.mkdtemp(prefix="hermes-smoke-")
        db_path = tmpdir

    try:
        return _run(db_path)
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _run(db_path) -> int:
    store = MemoryStore(db_path=db_path) if db_path else MemoryStore()
    store._initialise()

    passed = failed = 0

    def ok(msg: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  PASS: {msg}")

    def fail(msg: str) -> None:
        nonlocal failed
        failed += 1
        print(f"  FAIL: {msg}")

    created: list[str] = []

    def cleanup() -> None:
        # Vector search has no relevance floor: it returns the nearest rows
        # whatever they are. Only ever forget rows this test wrote — by id,
        # or carrying the smoke prefix — never a bare search hit.
        for mem in created:
            # Raw delete by exact id: forget() follows the supersede chain
            # and would leave the archived original behind.
            with contextlib.suppress(Exception):
                store._table.delete(f"id = '{_store_module._escape_sql(mem)}'")
        for mode in ("vector", "bm25"):
            try:
                existing = store.search(SMOKE_PREFIX, limit=50, mode=mode)
            except Exception:
                existing = []
            for r in existing:
                if _entry_text(r).startswith(SMOKE_PREFIX):
                    store.forget(mem_id=_entry_id(r))

    cleanup()  # leftovers from an interrupted earlier run
    try:
        return _run_checks(store, created, ok, fail, lambda: (passed, failed))
    finally:
        cleanup()


def _run_checks(store, created, ok, fail, counts) -> int:
    print("=== TEST: Store ===")
    mem_id = store.store(
        text=f"{SMOKE_PREFIX}PRIMARY: end-to-end check.",
        category="fact",
        scope="global",
        importance=0.3,
    )
    if mem_id:
        created.append(mem_id)
    if mem_id and len(mem_id) == 36:
        ok(f"store() → {mem_id}")
    else:
        fail(f"store() returned bad id: {mem_id}")
        return 1

    for mode in ("vector", "bm25", "hybrid"):
        results = store.search(f"{SMOKE_PREFIX}PRIMARY", limit=5, mode=mode)
        if any(_entry_text(r).startswith(SMOKE_PREFIX) for r in results):
            ok(f"search(mode={mode!r}) found entry")
        else:
            fail(f"search(mode={mode!r}) missed entry ({len(results)} results)")

    updated = store.update(mem_id, text=f"{SMOKE_PREFIX}UPDATED: superseded.", tier="core")
    if isinstance(updated, str):
        created.append(updated)
    if updated:
        ok("update() supersede succeeded")
    else:
        fail("update() returned False for an existing id")

    if not store.has_id(mem_id):
        ok("has_id() correctly excludes archived original")
    else:
        fail("has_id() returned True for archived id")

    passed, failed = counts()
    print(f"\nResults: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
