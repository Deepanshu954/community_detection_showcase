#!/bin/bash
# Installs what is missing and starts the app. "./launch.sh --recompute" calculates all results again.
set -e
cd "$(dirname "$0")"

python3 -c "import streamlit, networkx, community, plotly, pyvis, sklearn" 2>/dev/null || pip install -r requirements.txt

if [ "$1" = "--recompute" ] || [ ! -f data/precomputed/summary.json ]; then
    python3 precompute.py
fi

python3 -m streamlit run app/main.py
