"""Compatibility shim for ``torch.load`` of numpy feature files.

The released feature packages (``*.pt``) contain pickled ``numpy.ndarray``
objects.  Arrays written by numpy >= 2.x reference ``numpy._core.*`` modules,
which do not exist in numpy 1.x, so ``torch.load`` fails on the pinned
``numpy==1.23.5`` environment.  Aliasing ``numpy._core`` -> ``numpy.core`` fixes
that.

The previous inline copies of this patch were unconditional and therefore
*overwrote* the real ``numpy._core`` package on numpy >= 2.x, which breaks every
later ``numpy._core.*`` import in the process, e.g.::

    >>> import tools.dataset                      # installs the shim
    >>> from tools.retrieval import ...           # imports scipy.sparse
    ModuleNotFoundError: No module named 'numpy._core.strings'

Importing this module is a no-op when ``numpy._core`` already exists.
"""

import sys


def install_numpy_core_alias():
    """Alias ``numpy._core`` to ``numpy.core`` only when it is missing."""
    try:
        import numpy._core  # noqa: F401  (numpy >= 2: nothing to do)
        return False
    except ImportError:
        pass

    try:
        import numpy.core as numpy_core
        import numpy.core.fromnumeric as numpy_fromnumeric
        import numpy.core.multiarray as numpy_multiarray
        import numpy.core.numeric as numpy_numeric
    except Exception as exc:  # pragma: no cover - depends on the numpy build
        print(">>> [WARN] numpy._core compatibility patch failed:", exc)
        return False

    sys.modules["numpy._core"] = numpy_core
    sys.modules["numpy._core.fromnumeric"] = numpy_fromnumeric
    sys.modules["numpy._core.multiarray"] = numpy_multiarray
    sys.modules["numpy._core.numeric"] = numpy_numeric
    return True


install_numpy_core_alias()
