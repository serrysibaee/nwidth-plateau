import os

import pytest

# Small task settings shared by the tests.
TINY = {"n_x": 64, "pool": 256, "n_val": 32, "n_test": 32}


@pytest.fixture(autouse=True, scope="session")
def nw_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("nw_root")
    os.environ["NW_ROOT"] = str(root)
    return root
