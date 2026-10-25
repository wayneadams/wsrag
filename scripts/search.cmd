@echo off
set "RAG_CONFIG=C:\Users\Administrator\rag-state\config.yaml"
"C:\Users\Administrator\workspace\rag-src\.venv\Scripts\python.exe" -m wsrag.cli search %*
