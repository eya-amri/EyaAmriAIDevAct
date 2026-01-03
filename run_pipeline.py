import subprocess

scripts = [
    "src/download_dataset.py",
    "src/filter_dataset.py",
    "src/compute_metrics.py",
    "src/statistical_analysis.py",
    "src/visualization.py",
]

for i, script in enumerate(scripts, 1):
    print(f"[{i}/{len(scripts)}] Running {script}...")
    subprocess.run(["python", script], check=True)
    print(f"Finished {script}.\n")
