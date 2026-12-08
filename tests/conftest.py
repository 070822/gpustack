"""
Ensure the local gpustack package is imported before any installed ones.
"""

import logging
import os
import sys

# Prepend the repository root to sys.path so that the local gpustack module is used
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# The app registers a custom TRACE level at startup (gpustack.logging.setup_logging);
# tests don't run that, so ``logger.trace(...)`` calls on the ActiveRecord write path
# (e.g. delete_cache_by_key) would raise AttributeError. Register just the method here
# — it is a no-op at the default level, so it adds no log noise or other side effects.
from gpustack.logging import TRACE_LEVEL, trace  # noqa: E402

logging.addLevelName(TRACE_LEVEL, "TRACE")
if not hasattr(logging.Logger, "trace"):
    logging.Logger.trace = trace


from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_gpu_allocation_holders():
    """Clusters have no GPU allocation holders unless a test says otherwise.

    Resolving a cluster service account's context reads the holders of its
    cluster; most tests run on stub sessions or databases without that table.
    Tests of shared clusters patch ``load_gpu_allocation_holders`` themselves.
    """

    async def no_holders(cluster_id, session=None):
        return set()

    # Not `monkeypatch`: requesting it here would create it before every
    # test's own fixtures, and it would then undo their patches after those
    # fixtures had already restored the originals.
    with patch("gpustack.api.tenant.load_gpu_allocation_holders", no_holders):
        yield
