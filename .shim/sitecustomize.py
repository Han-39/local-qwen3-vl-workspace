"""Work around Windows sandbox ACLs for Python temp dirs created with mode 0700."""
import os
import tempfile

_original_mkdir = os.mkdir
_original_makedirs = os.makedirs

def _mkdir(path, mode=0o777, *args, **kwargs):
    if mode == 0o700:
        mode = 0o777
    return _original_mkdir(path, mode, *args, **kwargs)

os.mkdir = _mkdir
