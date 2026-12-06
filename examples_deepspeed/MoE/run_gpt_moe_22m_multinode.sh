#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/mixtral_style_multinode.sh" gpt-moe-22m "$@"
