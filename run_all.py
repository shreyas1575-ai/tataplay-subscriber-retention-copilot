"""run_all.py -- run the whole Copilot pipeline in order (works the same on Windows, macOS and Linux).

Usage (inside the activated virtual environment):  python run_all.py"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = ["generate_data.py", "src/part_a.py", "src/part_b.py", "src/part_c.py", "src/part_d_client_demo.py",
         "src/part_d_classify.py", "src/part_d_extract.py", "src/part_d_rag.py", "src/copilot.py", "src/validate.py"]

if __name__ == "__main__":
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for step in STEPS:
        print(f"\n>>> python {step}", flush=True)
        if subprocess.run([sys.executable, os.path.join(ROOT, step)], cwd=ROOT, env=env).returncode != 0:
            sys.exit(f"FAILED at {step}")
    print("\nAll steps finished.")
