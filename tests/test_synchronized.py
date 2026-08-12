import threading
import time

import synchronized as module
from synchronized import Scope, configure, synchronized


def setup_function():
    module._locks.clear()


def test_explicit_name_is_shared_between_methods(tmp_path):
    configure(str(tmp_path))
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


def test_instance_scope_uses_lock_key(tmp_path):
    configure(str(tmp_path))

    class Resource:
        def __init__(self, key):
            self.key = key

        def lock_key(self):
            return self.key

        @synchronized(scope=Scope.INSTANCE)
        def update(self):
            return "updated"

    assert Resource("same").update() == "updated"
    assert len(module._locks) == 1
    assert Resource("same").update() == "updated"
    assert len(module._locks) == 1


def test_same_named_lock_is_reentrant(tmp_path):
    configure(str(tmp_path))

    class Worker:
        @synchronized("shared")
        def outer(self):
            return self.inner()

        @synchronized("shared")
        def inner(self):
            return 42

    assert Worker().outer() == 42


def test_safe_filename_is_portable_and_distinct():
    first = module._safe_filename('a/b:c*?"<>|')
    second = module._safe_filename('a\\b:c*?"<>|')

    assert not set('/\\:*?"<>|') & set(first)
    assert first.endswith(".lock")
    assert first != second
