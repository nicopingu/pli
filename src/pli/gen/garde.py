"""Old name of pli.gen.guard, kept one version (PLI 7.7) for catalogs and scripts that still name it."""
import os, runpy, sys

if __name__ == "__main__":
    if __package__:
        runpy.run_module("pli.gen.guard", run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "guard.py"), run_name="__main__")
else:
    from pli.gen.guard import *  # noqa: F401,F403
