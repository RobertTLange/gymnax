"""Importing gymnax leaves JAX's backend unstarted."""

import pathlib
import subprocess
import sys

import gymnax

IMPORT_THEN_ASK_FOR_TWO_CPU_DEVICES = """
import gymnax
import jax

jax.config.update("jax_num_cpu_devices", 2)
print(len(jax.devices("cpu")))
"""

# CI runs the tests from outside the checkout, and uv does not install
# gymnax (no build-system), so it is importable here only because pytest
# put the checkout on sys.path. The child process starts in the directory
# this gymnax was imported from, which `python -c` puts on its path.
DIRECTORY_HOLDING_GYMNAX = pathlib.Path(gymnax.__file__).resolve().parents[1]


def test_import_leaves_jax_start_up_options_settable():
    """A JAX array built at import starts JAX, after which start-up options
    such as jax_num_cpu_devices raise instead of taking effect."""
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_THEN_ASK_FOR_TWO_CPU_DEVICES],
        capture_output=True,
        text=True,
        check=False,
        cwd=DIRECTORY_HOLDING_GYMNAX,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == "2"
