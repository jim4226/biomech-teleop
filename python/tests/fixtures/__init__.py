"""Deterministic fixtures and hard network denial for data-contract tests."""

from __future__ import annotations

import socket
import urllib.request
from unittest import mock


class NoNetworkMixin:
    """Fail a test immediately if production code attempts network access."""

    def setUp(self):
        super().setUp()
        message = "PhysioNet contract tests must never access the network"
        self._network_patchers = [
            mock.patch.object(socket, "socket", side_effect=AssertionError(message)),
            mock.patch.object(
                socket, "create_connection", side_effect=AssertionError(message)
            ),
            mock.patch.object(
                urllib.request, "urlopen", side_effect=AssertionError(message)
            ),
        ]
        for patcher in self._network_patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
