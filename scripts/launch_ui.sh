#!/bin/bash
# Launch Streamlit demo UI
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
STREAMLIT=/home/fortwolf/projects/img_proj/.venv/bin/streamlit
cd /home/fortwolf/projects/img_proj
echo "Launching Streamlit UI..."
$STREAMLIT run app/main.py --server.port 8501 --server.headless false
