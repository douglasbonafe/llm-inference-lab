"""Allow ``python -m inference_lab``."""

import sys

from .bench import main

if __name__ == "__main__":
    sys.exit(main())
