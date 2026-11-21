#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .venv-web/bin/python ]; then
  exec .venv-web/bin/python -m streamlit run app.py "$@"
elif [ -x .venv/bin/python ]; then
  exec .venv/bin/python -m streamlit run app.py "$@"
else
  exec python -m streamlit run app.py "$@"
fi
