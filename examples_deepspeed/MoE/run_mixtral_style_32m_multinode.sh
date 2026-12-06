#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/mixtral_style_multinode.sh" mixtral-style-32m "$@"
