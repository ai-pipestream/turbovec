#!/usr/bin/env bash
# Runs a test program on Linux: `run_test.sh PROGRAM [ARGS...]`. Cargo's
# runner for the Rust tests, and what starts pytest.
#
# As root (Forgejo's job containers), the program runs as an unprivileged
# user: a test that needs a directory to refuse it cannot pass as root.
#
# Its temporary files go to memory, in a directory of its own that is removed
# afterwards. The persistence tests sync files thousands of times; on a slow
# disk that is half an hour of waiting and tests nothing more.
set -euo pipefail

TMPDIR=$(mktemp -d -p /dev/shm turbovec-test.XXXXXX)
export TMPDIR
trap 'rm -rf "$TMPDIR"' EXIT

drop=()
if [ "$(id -u)" -eq 0 ]; then
  chown 65534:65534 "$TMPDIR"
  # Root's home refuses that user, and some Python packages look there.
  export HOME=$TMPDIR
  drop=(setpriv --reuid 65534 --regid 65534 --clear-groups)
fi
"${drop[@]}" "$@"
