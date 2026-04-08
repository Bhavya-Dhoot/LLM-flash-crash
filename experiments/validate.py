"""Full pipeline validation: run all module self-tests in sequence."""
import subprocess, sys, pathlib

PROJECT = pathlib.Path(r"e:\Finance Agentic AI work\fin_paper")
MODULES = ["lob", "agents", "hawkes", "stress", "metrics"]

print("=" * 60)
print("  FULL PIPELINE VALIDATION")
print("=" * 60)

results = {}
for mod in MODULES:
    path = PROJECT / "src" / f"{mod}.py"
    r = subprocess.run(
        [sys.executable, str(path)],
        capture_output=True, text=True,
        cwd=str(PROJECT),
    )
    passed = "ALL TESTS PASSED" in r.stdout
    results[mod] = passed
    status = "PASS" if passed else "FAIL"
    print(f"  {mod:12s}  [{status}]  RC={r.returncode}")
    if not passed:
        # Print last 5 lines of output
        lines = (r.stdout + r.stderr).strip().split("\n")
        for line in lines[-5:]:
            print(f"    > {line}")

print("=" * 60)
all_pass = all(results.values())
print(f"  {'ALL MODULES PASSED' if all_pass else 'SOME MODULES FAILED'}")
print("=" * 60)
sys.exit(0 if all_pass else 1)
