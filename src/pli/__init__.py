"""PLI: fast, exact LLM decoding on Apple Silicon behind an OpenAI-compatible endpoint."""

# First, before any module reads its settings: environment variables set under their old names reach the new names.
from pli.additions import env_names as _env_names

_env_names.apply()

# 05/12/2026: 7.8.1 became 0.7.81; 0.8.0 (06/12/2026) is the first public release under this numbering. Nothing after the closing quote:
# the pose scripts read the version with sed.
__version__ = "0.8.0"

# The Python package and the installed distribution are both called pli.
DISTRIBUTION = "pli"
NAME = "PLI"
