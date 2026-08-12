import os
import subprocess
import sys
import threading
import time

import pytest

from synchronized import Scope, configure, synchronized
from synchronized import _core


def setup_function():
    with _core._locks_guard:
        _core._locks.clear()


def test_explicit_name_is_shared_between_methods(tmp_path):
    configure(tmp_path)
    active = 0
    maximum = 0
    guard = threading.Lock()

    class Worker:
        @synchronized("shared")
        def first(self):
            enter()

        @synchronized("shared")
        def second(self):
            enter()

    def enter():
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.02)
        with guard:
            active -= 1

    worker = Worker()
    threads = [threading.Thread(target=worker.first), threading.Thread(target=worker.second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert maximum == 1


def test_different_names_can_run_concurrently(tmp_path):
    configure(tmp_path)
    barrier = threading.Barrier(2, timeout=1)
    completed = []

    class Worker:
        @synchronized("first")
        def first(self):
            barrier.wait()
            completed.append("first")

        @synchronized("second")
        def second(self):
            barrier.wait()
            completed.append("second")

    worker = Worker()
    threads = [threading.Thread(target=worker.first), threading.Thread(target=worker.second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(completed) == ["first", "second"]


def test_method_scope_is_shared_across_instances(tmp_path):
    configure(tmp_path)

    class Worker:
        @synchronized
        def update(self):
            return "updated"

    assert Worker().update() == "updated"
    assert Worker().update() == "updated"
    assert len(_core._locks) == 1


def test_instance_scope_uses_lock_key(tmp_path):
    configure(tmp_path)

    class Resource:
        def __init__(self, key):
            self.key = key

        def lock_key(self):
            return self.key

        @synchronized(scope=Scope.INSTANCE)
        def update(self):
            return "updated"

    assert Resource("same").update() == "updated"
    assert Resource("same").update() == "updated"
    assert len(_core._locks) == 1

    assert Resource("different").update() == "updated"
    assert len(_core._locks) == 2


def test_instance_scope_requires_stable_key(tmp_path):
    configure(tmp_path)

    class MissingKey:
        @synchronized(scope=Scope.INSTANCE)
        def update(self):
            return "updated"

    class EmptyKey:
        def lock_key(self):
            return ""

        @synchronized(scope=Scope.INSTANCE)
        def update(self):
            return "updated"

    with pytest.raises(TypeError, match=r"lock_key\(\)"):
        MissingKey().update()
    with pytest.raises(TypeError, match="non-empty string"):
        EmptyKey().update()


def test_same_named_lock_is_reentrant(tmp_path):
    configure(tmp_path)

    class Worker:
        @synchronized("shared")
        def outer(self):
            return self.inner()

        @synchronized("shared")
        def inner(self):
            return 42

    assert Worker().outer() == 42


def test_exception_releases_lock(tmp_path):
    configure(tmp_path)

    class Worker:
        @synchronized("shared")
        def fail(self):
            raise RuntimeError("expected")

        @synchronized("shared")
        def succeed(self):
            return 42

    worker = Worker()
    with pytest.raises(RuntimeError, match="expected"):
        worker.fail()
    assert worker.succeed() == 42


def test_configure_changes_directory_for_existing_name(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    class Worker:
        @synchronized("shared")
        def update(self):
            return "updated"

    configure(first_dir)
    Worker().update()
    configure(second_dir)
    Worker().update()

    assert len(list(first_dir.glob("*.lock"))) == 1
    assert len(list(second_dir.glob("*.lock"))) == 1


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: synchronized(123), TypeError),
        (lambda: synchronized(scope="method"), TypeError),
        (lambda: synchronized(scope=Scope.NAME), ValueError),
        (lambda: synchronized("name", scope=Scope.INSTANCE), ValueError),
    ],
)
def test_invalid_decorator_arguments_are_rejected(factory, error):
    with pytest.raises(error):
        factory()


def test_async_functions_are_rejected():
    with pytest.raises(TypeError, match="does not support async"):

        @synchronized
        async def update(self):
            return None


def test_safe_filename_is_portable_and_distinct():
    first = _core._safe_filename('a/b:c*?"<>|')
    second = _core._safe_filename('a\\b:c*?"<>|')

    assert not set('/\\:*?"<>|') & set(first)
    assert first.endswith(".lock")
    assert first != second


def test_explicit_name_serializes_separate_processes(tmp_path):
    events = tmp_path / "events"
    script = """
import sys
import time
from synchronized import synchronized

class Worker:
    @synchronized("subprocess-test")
    def run(self):
        with open(sys.argv[1], "a", encoding="utf-8") as stream:
            stream.write("start\\n")
            stream.flush()
        time.sleep(0.15)
        with open(sys.argv[1], "a", encoding="utf-8") as stream:
            stream.write("end\\n")
            stream.flush()

Worker().run()
"""
    environment = os.environ | {"SYNCHRONIZED_LOCK_DIR": str(tmp_path / "locks")}
    processes = [
        subprocess.Popen([sys.executable, "-c", script, str(events)], env=environment)
        for _ in range(2)
    ]

    for process in processes:
        assert process.wait(timeout=5) == 0

    assert events.read_text(encoding="utf-8").splitlines() == [
        "start",
        "end",
        "start",
        "end",
    ]
