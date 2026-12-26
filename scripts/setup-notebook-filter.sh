#!/usr/bin/env sh
set -eu

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "错误：需要先在 PATH 中安装并配置 uv。" >&2
  exit 1
fi

UV_BIN=$(command -v uv)
"$UV_BIN" sync --locked

git config --local filter.nbstripout.clean "\"$UV_BIN\" run --no-sync nbstripout"
git config --local filter.nbstripout.smudge "cat"
git config --local filter.nbstripout.required true

echo "Notebook Git 清理过滤器已配置：提交时移除输出，本地文件保留运行结果。"
