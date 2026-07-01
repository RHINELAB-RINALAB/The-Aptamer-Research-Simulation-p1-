from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "outputs"

PY = sys.executable  # dùng đúng python của env đang activate

def run_step(name: str, script_name: str):
    script_path = SCRIPTS / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    print(f"\n===== RUN: {name} -> {script_path.relative_to(ROOT)} =====")
    subprocess.run([PY, str(script_path)], cwd=str(ROOT), check=True)

def main():
    # tạo thư mục output trước để tránh lỗi "non-existent directory"
    (OUT / "target").mkdir(parents=True, exist_ok=True)
    (OUT / "global").mkdir(parents=True, exist_ok=True)
    (OUT / "design").mkdir(parents=True, exist_ok=True)

    # chạy theo thứ tự pipeline
    run_step("target-specific", "step_target.py")
    run_step("global-model", "step_global.py")
    run_step("design-mutation-scan", "step_design.py")
    run_step("select-candidates", "select_candidates.py")
    run_step("final-select", "final_select.py")
    run_step("final-select-from-mutants", "final_select_from_mutants.py")

    print("\n✅ DONE. Check outputs/ and generated CSV/FASTA files.")

if __name__ == "__main__":
    main()