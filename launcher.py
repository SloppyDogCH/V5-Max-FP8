"""Preserve the caller's current directory for relative plan paths."""
from v5max.__main__ import main
import subprocess
import sys
if __name__=="__main__":
    try:
        main()
    except (OSError,RuntimeError,ValueError,subprocess.CalledProcessError) as e:
        print(f"V5 Max: {e}",file=sys.stderr)
        raise SystemExit(1)
