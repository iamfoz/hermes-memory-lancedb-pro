"""Durable task-state management for long-running agent tasks.

Task state lives outside the LLM context window, under ``<task root>/<task_id>/``
where the task root is profile-isolated (see ``_resolve_task_root``): it follows
``HERMES_HOME`` when set, falling back to ``~/.hermes``.  The runner re-reads
``state.json`` at the start of every iteration and updates it atomically after
each step so context compaction, model resets, and session restarts cannot
silently lose task progress.

Layout::

    <task root>/<task_id>/         # <task root> = $HERMES_HOME/workspace/tasks
        state.json      — objective, status, iteration counter, next_action
        results.jsonl   — per-iteration pass/fail log
        events.jsonl    — reset detections, retries, blockers
        log.md          — human-readable notes

Typical runner loop::

    state = load_state(task_id)
    prompt = build_control_block(state) + "\\n" + my_question
    response = call_model(prompt)
    if looks_like_reset(response):
        append_jsonl(task_id, "events.jsonl", {"event": "reset_detected"})
        # reconstruct and retry
    else:
        state = advance_iteration(task_id, result="pass", next_action="...")
"""

from __future__ import annotations

import json
import os
import pwd
import re
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

try:  # POSIX only; without it (Windows) state writes are atomic but unlocked.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Task root directory
# ---------------------------------------------------------------------------
# Resolution order, highest priority first:
#   1. HERMES_TASK_ROOT  — explicit override of the task ledger location.
#   2. HERMES_HOME       — the per-profile home hermes-agent exports for each
#                          `hermes -p <name>` profile. Anchoring under it keeps
#                          each profile's task ledger isolated, matching the
#                          profile isolation the rest of the plugin already
#                          honours via the `hermes_home` initialize() kwarg.
#   3. ~/.hermes         — legacy single-profile default.
# The env vars are read at import time; a profile sets them before launch, and
# a `task` CLI subprocess spawned by the agent inherits them.


def _resolve_task_root(hermes_home: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the task root (see the order above), as an absolute path.

    *hermes_home* is the profile home the host passed to the provider; it
    takes the place of ``$HERMES_HOME`` so a process serving several profiles
    works on the right ledger. A relative root is made absolute: a pin stores
    the ``state.json`` path, and the gateway reads it from another directory.
    """
    task_root_env = os.environ.get("HERMES_TASK_ROOT", "").strip()
    if task_root_env:
        return Path(task_root_env).expanduser().absolute()
    home = str(hermes_home).strip() if hermes_home else ""
    home = home or os.environ.get("HERMES_HOME", "").strip()
    if home:
        return Path(home).expanduser().absolute() / "workspace" / "tasks"
    return Path.home() / ".hermes" / "workspace" / "tasks"


TASK_ROOT: Path = _resolve_task_root()

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_INVARIANTS: list[str] = [
    "Do not greet the user.",
    "Do not restart the conversation.",
    "Do not answer the original opening message.",
    "Before each iteration, reload state.json.",
    "After each iteration, update state.json atomically.",
    "If context is unclear, reload state.json and continue from next_action.",
]

# Short responses matching any of these patterns while a task is active
# are treated as a model-reset event.
_RESET_PATTERNS: tuple[str, ...] = (
    "hello",
    "hi there",
    "how can i help",
    "what can i help",
    "what would you like",
    "how may i assist",
    "👋",
    "good morning",
    "good afternoon",
    "good evening",
)

# At least one of these tokens must appear in a short response for it to
# be treated as legitimate task output.
_TASK_KEYWORDS: frozenset[str] = frozenset({
    "iteration",
    "state",
    "result",
    "task",
    "running",
    "complete",
    "fail",
    "objective",
    "action",
    "pass",
    "error",
})


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _task_dir(task_id: str, root: Path | None = None) -> Path:
    return (root or TASK_ROOT) / task_id


def _state_path(task_id: str, root: Path | None = None) -> Path:
    return _task_dir(task_id, root) / "state.json"


# Subdirectory of the task root holding garbage-collected (archived) ledgers.
ARCHIVE_DIRNAME = "archive"

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_task_id(task_id: str) -> str:
    """Reject task ids that could escape the task root.

    A task id becomes a directory name, so anything containing a path
    separator — or ``.`` / ``..`` — would let a write, or a GC ``shutil``
    call, operate outside the task root. Allows alphanumerics, dot,
    underscore and hyphen. Returns *task_id* unchanged when valid.
    """
    if not task_id or task_id in (".", "..") or not _TASK_ID_RE.match(task_id):
        raise ValueError(f"invalid task_id: {task_id!r}")
    if task_id == ARCHIVE_DIRNAME:
        # `<task root>/archive/` is where garbage collection keeps archived
        # ledgers; a task of that name would be mistaken for it.
        raise ValueError(f"invalid task_id: {task_id!r} is reserved")
    return task_id


class TaskStateError(RuntimeError):
    """A requested change the task's current state does not allow.

    For example: waiting on a completed task, or ``unwait`` on a task that is
    neither ``waiting`` nor ``blocked``. The CLI reports it as *refused*.
    """


class TaskCorruptError(TaskStateError):
    """A task's ``state.json`` cannot be read as a JSON object."""


# Statuses a task can be parked in until something outside the model clears it.
PARKED_STATUSES: frozenset[str] = frozenset({"waiting", "blocked"})
_DONE_STATUSES: frozenset[str] = frozenset({"complete", "completed"})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Write *data* to *path* atomically via a temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**data, "updated_at": _now_iso()}
    with NamedTemporaryFile(
        "w", delete=False, dir=str(path.parent), suffix=".tmp", encoding="utf-8"
    ) as tmp:
        json.dump(payload, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def create_task(
    task_id: str,
    objective: str,
    *,
    target_iterations: int | None = None,
    max_wakes: int | None = None,
    next_action: str = "Begin first iteration.",
    invariants: list[str] | None = None,
    extra: dict[str, Any] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Create a new task ledger directory and ``state.json``.

    *max_wakes* is an optional budget for unattended wakes (``wake_task``);
    the ledger records it, the scheduler that wakes the task enforces it.

    Raises ``FileExistsError`` if a task with this *task_id* already exists.
    Returns the initial state dict.
    """
    _validate_task_id(task_id)
    sp = _state_path(task_id, root)
    state: dict[str, Any] = {
        "task_id": task_id,
        "status": "running",
        "objective": objective,
        "created_at": _now_iso(),
        "current_iteration": 0,
        "target_iterations": target_iterations,
        "last_successful_iteration": None,
        "next_action": next_action,
        "invariants": invariants if invariants is not None else list(_DEFAULT_INVARIANTS),
        "recent_summary": "",
        "blockers": [],
        "waiting_on": None,
        "wake_count": 0,
        "max_wakes": max_wakes,
        "reported": False,
        "files": {
            "results": "results.jsonl",
            "events": "events.jsonl",
            "log": "log.md",
        },
        **(extra or {}),
    }
    with task_lock(task_id, root, create=True):
        if sp.exists():
            raise FileExistsError(f"Task {task_id!r} already exists at {sp}")
        _write_state(task_id, state, root)
    return state


# Fields added after a task format was first released. Ledgers written by an
# older version lack them; ``state_view`` fills the defaults in so callers (and
# ``task show``) always see every field.
_FIELD_DEFAULTS: dict[str, Any] = {
    "waiting_on": None,
    "wake_count": 0,
    "max_wakes": None,
    "reported": False,
}


def state_view(state: dict[str, Any]) -> dict[str, Any]:
    """Return *state* with defaults for any later-added field it lacks.

    Missing fields are appended after the stored ones; *state* is not mutated.
    """
    return {**state, **{k: v for k, v in _FIELD_DEFAULTS.items() if k not in state}}


def load_state(task_id: str, root: Path | None = None) -> dict[str, Any]:
    """Load and return task state.

    Raises ``FileNotFoundError`` if the task does not exist, ``ValueError``
    for an invalid *task_id*, and ``TaskCorruptError`` when ``state.json``
    is not a JSON object.
    """
    _validate_task_id(task_id)
    sp = _state_path(task_id, root)
    with sp.open("r", encoding="utf-8") as f:
        try:
            state = json.load(f)
        except json.JSONDecodeError as e:
            raise TaskCorruptError(f"task {task_id!r}: state.json is not valid JSON ({e})") from e
    if not isinstance(state, dict):
        raise TaskCorruptError(f"task {task_id!r}: state.json is not a JSON object")
    return state


LOCK_FILENAME = ".lock"


def _lock_owner_name(uid: int) -> str:
    """Owner name for a uid; the uid itself when no name maps (01 §7)."""
    try:
        return pwd.getpwuid(uid).pw_name
    except (KeyError, ImportError):
        return str(uid)


class TaskLockError(OSError):
    """A per-task ``.lock`` cannot be opened (01 §7: a configuration error).

    Subclasses ``OSError`` so a caller that does not catch it still fails
    cleanly (never exit 5, never a traceback); the message carries the path,
    the owner's name and the mode, as the contract requires.
    """


@contextmanager
def task_lock(
    task_id: str,
    root: Path | None = None,
    *,
    create: bool = False,
    blocking: bool = True,
) -> Iterator[None]:
    """Hold an exclusive ``fcntl.flock`` on ``<task dir>/.lock``.

    Every state write in this module runs inside it, from the read of
    ``state.json`` through the atomic replace (and the matching JSONL
    append), so concurrent writers — the agent's CLI calls, a scheduler,
    another process — cannot lose each other's updates. External code that
    does its own read-modify-write of ``state.json`` should hold it too.

    The lock is per open file, so it is NOT re-entrant: do not call a
    locking function (``save_state``, ``advance_iteration``, ...) while
    holding it. Raises ``FileNotFoundError`` when the task directory does not
    exist, unless *create* is true, so locking never creates a ledger. With
    ``blocking=False`` raises ``BlockingIOError`` when another holder has it.

    The ``.lock`` is created mode 0660 whatever the umask (01 §7); a lock the
    caller owns at another mode is corrected, and a failed correction is never
    an error. A lock that cannot be opened raises ``TaskLockError`` (an
    ``OSError``) naming the path, owner and mode.
    """
    _validate_task_id(task_id)
    task_dir = _task_dir(task_id, root)
    if create:
        task_dir.mkdir(parents=True, exist_ok=True)
    elif not task_dir.is_dir():
        raise FileNotFoundError(f"Task {task_id!r} not found at {task_dir}")
    lock_path = task_dir / LOCK_FILENAME
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o660)
    except OSError as exc:
        owner, octal = "?", "?"
        try:
            st = os.stat(lock_path)
            owner = _lock_owner_name(st.st_uid)
            octal = format(st.st_mode & 0o777, "04o")
        except OSError:
            pass
        raise TaskLockError(
            f"cannot open lock {lock_path}: {exc.strerror or exc}; "
            f"owner {owner}, mode {octal}") from exc
    try:
        # The owner corrects an older mode; a failure here is never an error.
        with suppress(OSError):
            st = os.fstat(fd)
            if st.st_uid == os.getuid() and (st.st_mode & 0o777) != 0o660:
                os.fchmod(fd, 0o660)
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the flock


def _write_state(task_id: str, state: dict[str, Any], root: Path | None) -> None:
    """Write ``state.json``; the caller holds ``task_lock``.

    Refuses when the task directory is gone (garbage-collected while the
    caller waited for the lock): writing would recreate a partial ledger.
    """
    if not _task_dir(task_id, root).is_dir():
        raise FileNotFoundError(f"Task {task_id!r} no longer exists")
    atomic_write_json(_state_path(task_id, root), state)


def save_state(
    task_id: str, state: dict[str, Any], root: Path | None = None
) -> None:
    """Atomically overwrite ``state.json`` with *state*, under ``task_lock``."""
    with task_lock(task_id, root, create=True):
        _write_state(task_id, state, root)


def advance_iteration(
    task_id: str,
    *,
    result: str = "pass",
    next_action: str | None = None,
    summary: str | None = None,
    blockers: list[str] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Increment *current_iteration*, log the result, and save state atomically.

    *next_action* defaults to a generic "Run iteration N+1." string derived
    from the new counter value, or "All iterations complete." once
    *target_iterations* is reached.

    Only a ``"pass"`` result moves ``last_successful_iteration``, to the new
    counter value (the iteration just finished, counted from 1). Any other
    result leaves it where it was, so it always names the last iteration
    that actually succeeded.
    """
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        if state.get("status") in _DONE_STATUSES:
            # Advancing would replace "Task complete." with "Run iteration
            # N+1." and tell the model to carry on with a finished task.
            raise TaskStateError(f"task {task_id!r} is complete; it cannot be advanced")
        current = int(state.get("current_iteration") or 0)
        state["current_iteration"] = current + 1
        if result == "pass":
            state["last_successful_iteration"] = current + 1

        if next_action is not None:
            state["next_action"] = next_action
        else:
            target = state.get("target_iterations")
            n = state["current_iteration"]
            if target is not None:
                state["next_action"] = (
                    f"Run iteration {n + 1}." if n < target else "All iterations complete."
                )
            else:
                state["next_action"] = f"Run iteration {n + 1}."

        if summary is not None:
            state["recent_summary"] = summary
        if blockers is not None:
            state["blockers"] = blockers

        append_jsonl(
            task_id, "results.jsonl", {"iteration": current, "result": result}, root=root
        )
        _write_state(task_id, state, root)
    return state


def complete_task(
    task_id: str,
    summary: str = "",
    root: Path | None = None,
) -> dict[str, Any]:
    """Mark task as complete and write a completion event."""
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        already_complete = state.get("status") in _DONE_STATUSES
        state["status"] = "complete"
        # Completing twice keeps the first completion time: garbage
        # collection measures retention from it.
        if not (already_complete and state.get("completed_at")):
            state["completed_at"] = _now_iso()
        state["waiting_on"] = None  # a finished task waits on nothing
        state["next_action"] = "Task complete."
        if summary:
            state["recent_summary"] = summary
        _write_state(task_id, state, root)
        append_jsonl(task_id, "events.jsonl", {"event": "complete"}, root=root)
    return state


def _park_task(
    task_id: str,
    status: str,
    waiting_on: dict[str, Any],
    root: Path | None,
) -> dict[str, Any]:
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        if state.get("status") in _DONE_STATUSES:
            raise TaskStateError(
                f"task {task_id!r} is {state.get('status')}; cannot mark it {status}"
            )
        state["status"] = status
        state["waiting_on"] = waiting_on
        _write_state(task_id, state, root)
        append_jsonl(task_id, "events.jsonl", {"event": status, **waiting_on}, root=root)
    return state


def wait_task(
    task_id: str,
    reason: str,
    *,
    ref: str | None = None,
    clears_when: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Park a task as ``waiting`` on something outside the model.

    Records ``waiting_on = {reason, ref, since, clears_when}`` (``since`` is
    now, ISO 8601). Raises ``TaskStateError`` for a completed task.
    """
    return _park_task(
        task_id,
        "waiting",
        {"reason": reason, "ref": ref, "since": _now_iso(), "clears_when": clears_when},
        root,
    )


def block_task(
    task_id: str, reason: str, *, root: Path | None = None
) -> dict[str, Any]:
    """Park a task as ``blocked``: it cannot proceed until a person intervenes.

    The reason is kept in ``waiting_on`` (``ref`` and ``clears_when`` are
    ``None``). Raises ``TaskStateError`` for a completed task.
    """
    return _park_task(
        task_id,
        "blocked",
        {"reason": reason, "ref": None, "since": _now_iso(), "clears_when": None},
        root,
    )


def unwait_task(task_id: str, root: Path | None = None) -> dict[str, Any]:
    """Return a ``waiting`` or ``blocked`` task to ``running`` and clear
    ``waiting_on``. Raises ``TaskStateError`` for any other status."""
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        previous = state.get("status")
        if previous not in PARKED_STATUSES:
            raise TaskStateError(
                f"task {task_id!r} is {previous}, not waiting or blocked"
            )
        state["status"] = "running"
        state["waiting_on"] = None
        _write_state(task_id, state, root)
        append_jsonl(task_id, "events.jsonl", {"event": "unwait", "from": previous}, root=root)
    return state


def wake_task(task_id: str, root: Path | None = None) -> dict[str, Any]:
    """Record one unattended wake: add 1 to ``wake_count`` (from 0).

    Sets ``last_woken_at`` and logs a ``wake`` event. Does not change the
    status and does not enforce ``max_wakes`` — compare the two to decide
    whether to wake again.
    """
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        state["wake_count"] = int(state.get("wake_count") or 0) + 1
        state["last_woken_at"] = _now_iso()
        _write_state(task_id, state, root)
        append_jsonl(
            task_id, "events.jsonl",
            {"event": "wake", "wake_count": state["wake_count"],
             "max_wakes": state.get("max_wakes")},
            root=root,
        )
    return state


def mark_reported(task_id: str, root: Path | None = None) -> dict[str, Any]:
    """Record that a completed task's results have been reported to the user.

    Sets ``reported = True`` and ``reported_at``. A pinned completed task
    then stops asking the model to present its results. Raises
    ``TaskStateError`` unless the task is complete — marking an unfinished
    task would hide results that do not exist yet.
    """
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        if state.get("status") not in _DONE_STATUSES:
            raise TaskStateError(
                f"task {task_id!r} is {state.get('status')}, not complete; "
                "only a completed task can be marked reported"
            )
        state["reported"] = True
        state["reported_at"] = _now_iso()
        _write_state(task_id, state, root)
        append_jsonl(task_id, "events.jsonl", {"event": "reported"}, root=root)
    return state


def set_task_hold(
    task_id: str, hold: bool, root: Path | None = None
) -> dict[str, Any]:
    """Set or clear the GC-hold flag on a task.

    A held task (``gc_hold`` true) is exempt from all garbage collection —
    never archived, deleted, or reported as abandoned, regardless of age or
    status. Returns the updated state.
    """
    with task_lock(task_id, root):
        state = load_state(task_id, root)
        state["gc_hold"] = bool(hold)
        _write_state(task_id, state, root)
    return state


def append_jsonl(
    task_id: str,
    filename: str,
    event: dict[str, Any],
    root: Path | None = None,
) -> None:
    """Append *event* as a timestamped JSONL line to *filename* in the task dir."""
    path = _task_dir(task_id, root) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": _now_iso(), **event}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_control_block(state: dict[str, Any]) -> str:
    """Return the ACTIVE TASK CONTROL BLOCK string to prepend to each prompt.

    Including this in every iteration prompt means context compaction cannot
    silently lose the task objective or stopping condition.
    """
    task_id = state.get("task_id", "unknown")
    status = state.get("status", "unknown")
    objective = state.get("objective", "(none)")
    current = state.get("current_iteration", 0)
    target = state.get("target_iterations")
    last_ok = state.get("last_successful_iteration")
    next_action = state.get("next_action", "(none)")
    summary = (state.get("recent_summary") or "").strip()
    blockers: list[str] = state.get("blockers") or []
    invariants: list[str] = state.get("invariants") or []

    iter_info = f"{current}" + (f" of {target}" if target is not None else "")

    lines: list[str] = [
        "ACTIVE TASK CONTROL BLOCK",
        "",
        f"Task ID:          {task_id}",
        f"Status:           {status}",
        f"Objective:        {objective}",
        f"Current iter:     {iter_info}",
        f"Last OK iter:     {last_ok}",
        f"Next action:      {next_action}",
    ]
    if summary:
        lines += ["", f"Recent summary: {summary}"]
    waiting_on = state.get("waiting_on")
    if status in PARKED_STATUSES and isinstance(waiting_on, dict):
        lines += ["", f"Waiting on:       {waiting_on.get('reason') or '(no reason given)'}"]
        if waiting_on.get("ref"):
            lines.append(f"  Ref:            {waiting_on['ref']}")
        if waiting_on.get("since"):
            lines.append(f"  Since:          {waiting_on['since']}")
        if waiting_on.get("clears_when"):
            lines.append(f"  Clears when:    {waiting_on['clears_when']}")
    if blockers:
        lines += ["", "Blockers:"] + [f"  - {b}" for b in blockers]
    if invariants:
        lines += ["", "Rules:"] + [f"  - {inv}" for inv in invariants]
    lines.append("")
    return "\n".join(lines)


def looks_like_reset(response: str, active_task: bool = True) -> bool:
    """Return True when *response* looks like a greeting/model-reset rather than task output.

    Only meaningful when *active_task* is True.  Short responses that match a
    greeting pattern *or* contain no task-relevant tokens are flagged.  Responses
    longer than 500 characters are never flagged — they clearly contain content.
    """
    if not active_task:
        return False
    text = response.strip().lower()
    if len(text) > 500:
        return False
    return any(p in text for p in _RESET_PATTERNS) or (
        len(text) < 200 and not any(kw in text for kw in _TASK_KEYWORDS)
    )


def list_tasks(root: Path | None = None) -> list[dict[str, Any]]:
    """Return task state dicts for all tasks under *root* (default: TASK_ROOT)."""
    base = root or TASK_ROOT
    if not base.is_dir():
        return []
    tasks = []
    for task_dir in sorted(base.iterdir()):
        sp = task_dir / "state.json"
        if sp.is_file():
            try:
                with sp.open("r", encoding="utf-8") as f:
                    state = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            if not isinstance(state, dict):
                continue  # unreadable ledger: skip it, do not break the listing
            state.setdefault("task_id", task_dir.name)
            tasks.append(state)
    return tasks
