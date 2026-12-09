@echo off
if not defined RAG_CONFIG set "RAG_CONFIG=%USERPROFILE%\rag-state\config.yaml"
"%~dp0..\.venv\Scripts\python.exe" -m wsrag.cli search %*
