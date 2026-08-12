"""
Java-`synchronized`-like decorator for instance methods, backed by
`filelock.FileLock` so it also provides mutual exclusion across
separate processes (e.g. pytest-xdist workers), not just threads.

Design goal: this is the ONLY file that needs to know `FileLock`
exists. Classes using @synchronized require zero cooperation -- no
base class, no `get_lock` method, nothing to implement -- with one
narrow exception: Scope.INSTANCE requires a `lock_key()`
method (see below).

Usage
-----

    from synchronized import synchronized, Scope

    class UserStorage:
        @synchronized("users_storage")          # Scope.NAME (explicit)
        def lock_user(self): ...

        @synchronized("users_storage")          # same lock as above
        def unlock_user(self, username): ...

    class AuthenticableApiClient(BaseApiClient):
        @synchronized("auth_token_refresh")     # Scope.NAME (explicit)
        def refresh_token_if_needed(self): ...

    class A:
        @synchronized                           # Scope.METHOD (default)
        def foo_bar(self): ...                  # locked as "<module>.A.foo_bar"

    class B:
        @synchronized                           # Scope.METHOD (default)
        def foo_bar(self): ...                  # locked as "<module>.B.foo_bar", no collision with A

    class DbConnection:
        def lock_key(self):
            return self.connection_string       # stable across processes

        @synchronized(scope=Scope.INSTANCE)
        def do_something(self): ...             # locked per (module, class, method, lock_key())


Choosing a scope
----------------

- Scope.NAME (pass an explicit string):
    Use when multiple *different* methods -- possibly on different
    classes -- must exclude each other (e.g. lock_user/unlock_user
    sharing one critical section), OR when a method is defined ONCE on
    a shared base class and must serialize across ALL subclasses
    regardless of which concrete subclass is used (e.g.
    refresh_token_if_needed shared by MicroserviceA/B/CClient because
    they all hit the same auth endpoint). Explicit names are baked in
    at definition time, so inheritance doesn't change which lock is
    used.

- Scope.METHOD (default, no lock_name given):
    Use for methods that are defined AND overridden per-subclass, where
    "this class's version of this method" is a genuinely distinct
    resource. Lock is shared across all instances of the same runtime
    class, but distinct per class (keyed by module + qualname +
    method name). This is wrong for methods inherited unchanged from a
    shared base class -- see Scope.NAME above for that case.

- Scope.INSTANCE:
    Narrower than METHOD: locks per instance rather than shared across
    all instances of a class. Only meaningful when a single class can
    represent multiple distinct real-world resources (e.g. one
    DbConnection class used with different connection strings). Needs
    a stable cross-process identity for `self` -- define `lock_key(self)
    -> str` returning something that identifies the underlying
    resource (e.g. a URL or connection string). Falls back to id(self)
    A missing `lock_key` is rejected because an in-memory identity such
    as id(self) cannot provide cross-process synchronization.


Configuration
-------------

Lock files are written under a configurable directory, resolved in
this order:

    1. An explicit call to `configure(lock_dir=...)` (e.g. from
       conftest.py, itself reading pytest.ini).
    2. The `SYNCHRONIZED_LOCK_DIR` environment variable.
    3. The platform temporary directory under synchronized-locks.

Example conftest.py wiring:

    # conftest.py
    from synchronized import configure

    def pytest_addoption(parser):
        parser.addini("synchronized_lock_dir", default="/tmp/locks",
                       help="Directory for @synchronized lock files")

    def pytest_configure(config):
        configure(config.getini("synchronized_lock_dir"))


Lock file naming
----------------

Logical lock names (e.g. "mypkg.clients.MicroserviceAClient.refresh_token_if_needed")
are hashed into the actual lock filenames on disk. This sidesteps
platform filename restrictions entirely (Windows forbids `: * ? " < >
| \\ /` in filenames and caps path length far below what a fully
qualified module+class+method name could reach) without needing a
sanitization allowlist that could still collide or truncate. A short
prefix of the sanitized logical name is kept in the filename purely
for human debuggability (e.g. spotting stale lock files); it plays no
role in uniqueness, which is guaranteed by the hash alone.
"""

import hashlib
import inspect
import os
import re
import tempfile
import threading
from enum import Enum
from functools import wraps
from typing import Callable, ParamSpec, TypeVar, overload

from filelock import BaseFileLock, FileLock

P = ParamSpec("P")
R = TypeVar("R")
StrPath = str | os.PathLike[str]


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

_DEFAULT_LOCK_DIR = os.path.join(tempfile.gettempdir(), "synchronized-locks")
_lock_dir = os.environ.get("SYNCHRONIZED_LOCK_DIR", _DEFAULT_LOCK_DIR)


def configure(lock_dir: StrPath) -> None:
    """
    Override the directory used for lock files. Call once, early
    (e.g. in conftest.py's pytest_configure), before any @synchronized
    method is invoked. Takes precedence over the SYNCHRONIZED_LOCK_DIR
    env var.
    """
    normalized = os.fspath(lock_dir)
    if not normalized:
        raise ValueError("lock_dir must not be empty")

    os.makedirs(normalized, exist_ok=True)
    global _lock_dir
    with _locks_guard:
        _lock_dir = normalized


# --------------------------------------------------------------------------
# Lock name sanitization
# --------------------------------------------------------------------------

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_.-]")
_READABLE_PREFIX_LEN = 60


def _safe_filename(name: str) -> str:
    """
    Turn an arbitrary logical lock name into a filesystem-safe filename
    on every platform (notably Windows, which forbids `: * ? " < > | \\
    /` and has tighter path-length limits than a fully qualified
    module.class.method name could reliably stay under).

    Uniqueness is guaranteed entirely by the hash suffix. The sanitized/
    truncated prefix is included only so lock files remain somewhat
    identifiable on disk; two different names that happen to sanitize
    to the same prefix will still get different files, because their
    hashes differ.
    """
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    readable = _UNSAFE_CHARS.sub("_", name)[:_READABLE_PREFIX_LEN]
    return f"{readable}.{digest}.lock"


# --------------------------------------------------------------------------
# Lock cache
#
# IMPORTANT: FileLock objects must be cached and reused per name, never
# recreated per call. filelock's reentrancy tracking (allowing the same
# thread to re-acquire a lock it already holds) only works within a
# single FileLock *instance* -- two different FileLock objects pointing
# at the same path are two independent OS-level locks as far as the
# underlying flock/msvcrt call is concerned, and a thread could
# deadlock against itself if a synchronized method calls another
# synchronized method guarded by the same lock name.
# --------------------------------------------------------------------------

_locks: dict[tuple[str, str], BaseFileLock] = {}
_locks_guard = threading.Lock()


def _get_lock(name: str) -> BaseFileLock:
    with _locks_guard:
        lock_dir = _lock_dir
        cache_key = (lock_dir, name)
        lock = _locks.get(cache_key)
        if lock is None:
            os.makedirs(lock_dir, exist_ok=True)
            lock = FileLock(os.path.join(lock_dir, _safe_filename(name)))
            _locks[cache_key] = lock
        return lock


# --------------------------------------------------------------------------
# Scopes
# --------------------------------------------------------------------------

class Scope(Enum):
    """Lock-name resolution strategy for @synchronized."""

    #: Shared across all instances of the same runtime class, distinct
    #: per class. Correct default for methods defined and overridden
    #: per-subclass. Wrong for methods inherited unchanged from a
    #: shared base class -- use an explicit lock_name instead (which
    #: implies NAME scope) for those.
    METHOD = "method"

    #: Scoped to a stable resource identity returned by lock_key().
    #: Use only when one class can represent multiple distinct
    #: real-world resources.
    INSTANCE = "instance"

    #: Implicit when an explicit string lock_name is passed to
    #: @synchronized(...). Decouples the lock entirely from method/
    #: class identity -- use when unrelated methods (possibly on
    #: different classes) must share one critical section.
    NAME = "name"


# --------------------------------------------------------------------------
# Decorator
# --------------------------------------------------------------------------

@overload
def synchronized(
    lock_name: Callable[P, R],
    scope: Scope = Scope.METHOD,
) -> Callable[P, R]: ...


@overload
def synchronized(
    lock_name: str | None = None,
    scope: Scope = Scope.METHOD,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def synchronized(
    lock_name: str | Callable[P, R] | None = None,
    scope: Scope = Scope.METHOD,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Decorator for instance methods that serializes calls using a
    module-managed FileLock.

        @synchronized                       -> Scope.METHOD, auto name
        @synchronized("some_name")          -> Scope.NAME, explicit name
        @synchronized(scope=Scope.INSTANCE) -> Scope.INSTANCE, auto per-instance name

    An explicit name selects Scope.NAME. Combining an explicit name
    with Scope.INSTANCE, or selecting Scope.NAME without a name, is
    rejected as ambiguous configuration.
    """
    if not isinstance(scope, Scope):
        raise TypeError(
            f"synchronized(scope=...) must be a Scope member, got {scope!r}. "
            f"Valid values: {[s.name for s in Scope]}"
        )

    # Support @synchronized without parentheses.
    if callable(lock_name):
        return _decorate(lock_name, None, scope)

    if lock_name is not None and not isinstance(lock_name, str):
        raise TypeError(f"lock_name must be a string or None, got {lock_name!r}")
    if lock_name is not None and scope is Scope.INSTANCE:
        raise ValueError("an explicit lock_name cannot be combined with Scope.INSTANCE")
    if lock_name is None and scope is Scope.NAME:
        raise ValueError("Scope.NAME requires an explicit lock_name")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        return _decorate(func, lock_name, scope)

    return decorator


def _decorate(
    func: Callable[P, R],
    lock_name: str | None,
    scope: Scope,
) -> Callable[P, R]:
    if inspect.iscoroutinefunction(func):
        raise TypeError(
            "@synchronized does not support async functions; locking a coroutine "
            "requires an async-aware lock"
        )

    # Precompute how to resolve the lock name, so the hot path (calling
    # the wrapped method) doesn't have to branch on lock_name/scope on
    # every single call -- it just calls `resolve_name(self)`.
    if lock_name is not None:
        def resolve_name(self) -> str:
            return lock_name

    elif scope is Scope.INSTANCE:
        def resolve_name(self) -> str:
            lock_key_fn = getattr(self, "lock_key", None)
            if not callable(lock_key_fn):
                raise TypeError("Scope.INSTANCE requires a callable lock_key() method")
            lock_key = lock_key_fn()
            if not isinstance(lock_key, str) or not lock_key:
                raise TypeError("lock_key() must return a non-empty string")
            return f"{func.__module__}.{type(self).__qualname__}.{func.__name__}.{lock_key}"

    else:  # Scope.METHOD
        def resolve_name(self) -> str:
            return f"{func.__module__}.{type(self).__qualname__}.{func.__name__}"

    @wraps(func)
    def wrapper(self, *args: P.args, **kwargs: P.kwargs) -> R:
        with _get_lock(resolve_name(self)):
            return func(self, *args, **kwargs)

    return wrapper
