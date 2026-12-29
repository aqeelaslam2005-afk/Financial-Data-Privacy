@echo off
REM Runs the full proof-of-setup pipeline from the project root.
REM Usage (from the project root, with .venv activated): experiments\run_all.bat
python src\generate_data.py || exit /b 1
python src\partition_data.py || exit /b 1
python src\verify_partitions.py || exit /b 1
python src\baseline_model.py || exit /b 1
python src\test_db.py || exit /b 1
wsl -d Ubuntu --cd "%CD%" -- bash -lc "source ~/fdp-venv/bin/activate && flwr run quickstart-sklearn local-simulation --stream" || exit /b 1
echo All steps finished.
