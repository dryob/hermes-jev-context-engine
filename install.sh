#!/usr/bin/env bash
# Idempotent install: symlink the engine into Hermes' context_engine plugin dir.
#
# Usage:
#   ./install.sh                  # install
#   ./install.sh --uninstall      # remove
#
# Re-running install.sh is safe — the symlink is recreated in place.

set -euo pipefail

ENGINE_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jev"
HERMES_PLUGINS_DIR="${HERMES_HOME:-$HOME/.hermes}/hermes-agent/plugins/context_engine"
LINK_PATH="$HERMES_PLUGINS_DIR/jev"

uninstall() {
    if [ -L "$LINK_PATH" ]; then
        rm "$LINK_PATH"
        echo "removed $LINK_PATH"
    elif [ -e "$LINK_PATH" ]; then
        echo "refusing to remove $LINK_PATH — not a symlink" >&2
        exit 1
    else
        echo "no symlink at $LINK_PATH; nothing to do"
    fi
}

install() {
    if [ ! -d "$ENGINE_SRC" ]; then
        echo "engine source not found at $ENGINE_SRC" >&2
        exit 1
    fi
    if [ ! -f "$ENGINE_SRC/__init__.py" ]; then
        echo "engine source missing __init__.py at $ENGINE_SRC" >&2
        exit 1
    fi
    mkdir -p "$HERMES_PLUGINS_DIR"
    # If a non-symlink directory already exists at the target (e.g. a stale
    # install), refuse rather than overwriting it.
    if [ -e "$LINK_PATH" ] && [ ! -L "$LINK_PATH" ]; then
        echo "refusing to overwrite $LINK_PATH — not a symlink" >&2
        exit 1
    fi
    ln -sfn "$ENGINE_SRC" "$LINK_PATH"
    echo "linked $LINK_PATH -> $ENGINE_SRC"
}

case "${1:-install}" in
    install) install ;;
    --uninstall|uninstall) uninstall ;;
    *) echo "usage: $0 [install|--uninstall]" >&2; exit 1 ;;
esac
