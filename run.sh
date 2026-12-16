#!/bin/bash
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
