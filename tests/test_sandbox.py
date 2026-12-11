"""The container must be the sandbox docs/design.md says it is."""
import os
import socket

import pytest


def test_not_root():
    assert os.getuid() != 0


def test_no_network():
    with pytest.raises(OSError):
        socket.create_connection(("1.1.1.1", 53), timeout=2)


def test_root_read_only():
    with pytest.raises(OSError):
        open("/usr/x", "w")


def test_hexaforth_read_only():
    assert os.path.exists("/hexaforth/vm.c")
    with pytest.raises(OSError):
        open("/hexaforth/x", "w")
