"""Old name of pli.gen.child_image, kept one version (PLI 7.7) for catalogs and scripts that still name it."""
import os, runpy, sys

if __name__ == "__main__":
    if __package__:
        runpy.run_module("pli.gen.child_image", run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "child_image.py"), run_name="__main__")
else:
    from pli.gen.child_image import *  # noqa: F401,F403
