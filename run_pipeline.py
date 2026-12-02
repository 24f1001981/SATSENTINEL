"""End-to-end pipeline runner.
  python run_pipeline.py            re-creates the comparison tables from the saved predictions (about 3-4 minutes, no GPU, no torch)
  python run_pipeline.py --serve    same, then starts the dashboard at http://127.0.0.1:8000
  python run_pipeline.py --retrain  ALSO retrains SATSENTINEL (needs torch; about 20 min for 3 seeds) and redoes tuning + the final experiment
The NASA baseline comes from the original code run in Colab (nasa_original/); it is not re-run here."""
import subprocess, sys

def run(*cmd):
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)

if "--retrain" in sys.argv:
    run("scripts/02_train_satsentinel.py"); run("scripts/03_tune_and_test.py"); run("scripts/06_final_recall_experiment.py")
run("scripts/04_compare_head_to_head.py")      # NASA original vs SATSENTINEL, same 61 test channels, paired bootstrap
run("scripts/07_final_conclusion.py")           # final conclusion table
print("\nDone. Results are in results/ (FINAL_CONCLUSION.md / .csv).")
if "--serve" in sys.argv:
    subprocess.run([sys.executable, "-m", "uvicorn", "backend.main:app", "--port", "8000"])
