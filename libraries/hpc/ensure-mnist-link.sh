#!/bin/bash

set -euo pipefail  # Shared by reviewed HPC workers.
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 PERSISTENT_MNIST_ROOT [LINK_PATH]" >&2
  exit 2
fi
target="$(readlink -f "$1")"
link_path="${2:-/tmp/mnist}"
[[ -d "$target/MNIST" ]] || {
  echo "MNIST cache missing under $target" >&2
  exit 2
}
if [[ -L "$link_path" ]]; then
  # Compute-node /tmp survives between jobs. Replace only a stale symlink;
  # never remove a real file or directory occupying the requested path.
  if [[ "$(readlink -f "$link_path")" == "$target" ]]; then
    exit 0
  fi
  # Publish a replacement in one rename. Unlinking first lets a late worker
  # remove the correct link while another worker is already reading MNIST.
  temporary="$(mktemp -d "$link_path.XXXXXXXX")"
  cleanup_replacement() {
    if [[ -L "$temporary/link" ]]; then
      unlink "$temporary/link"
    fi
    rmdir "$temporary"
  }
  trap cleanup_replacement EXIT
  ln -s "$target" "$temporary/link"
  if [[ -L "$link_path" ]]; then
    if [[ "$OSTYPE" == darwin* ]]; then
      mv -fh "$temporary/link" "$link_path"
    else
      mv -fT "$temporary/link" "$link_path"
    fi
  fi
elif [[ -e "$link_path" && ! -L "$link_path" ]]; then
  echo "MNIST link path exists and is not a symlink: $link_path" >&2
  exit 2
else
  # Another worker may just have created the link. Never follow it and
  # accidentally create a second, self-referential link inside the shared cache.
  ln -sn "$target" "$link_path" 2>/dev/null || true
fi
[[ -L "$link_path" && "$(readlink -f "$link_path")" == "$target" ]] || {
  echo "concurrent MNIST link creation produced an unexpected path: $link_path" >&2
  exit 2
}
