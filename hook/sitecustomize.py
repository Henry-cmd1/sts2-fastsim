"""Loaded by Python at start-up when this folder is on PYTHONPATH; see fastsim_pool.py."""
import os

if os.environ.get("FASTSIM") == "1":
    import fastsim_pool

    fastsim_pool.install()
