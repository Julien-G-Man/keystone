import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Remove cached copies so tests import this workspace's package.
for module_name in tuple(sys.modules):
    if module_name == "keystone" or module_name.startswith("keystone."):
        del sys.modules[module_name]
