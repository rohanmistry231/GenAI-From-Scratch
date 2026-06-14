"""
Walk algorithms/, find all example.py, run each with subprocess, print PASS/FAIL.
"""

import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGORITHMS_DIR = os.path.join(PROJECT_ROOT, "algorithms")


def discover_examples():
    examples = []
    for root, dirs, files in os.walk(ALGORITHMS_DIR):
        for f in files:
            if f == "example.py":
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, PROJECT_ROOT)
                examples.append((rel_path, full_path))
    return sorted(examples, key=lambda x: x[0])


def run_example(rel_path: str, full_path: str) -> tuple:
    print(f"  Running: {rel_path} ... ", end="", flush=True)
    try:
        result = subprocess.run(
            [sys.executable, full_path],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=PROJECT_ROOT,
        )
        if result.returncode == 0:
            print("PASS")
            return True, result.stdout
        else:
            print("FAIL")
            print(f"    stderr: {result.stderr.strip()[:500]}")
            return False, result.stderr
    except subprocess.TimeoutExpired:
        print("FAIL (timeout)")
        return False, "Timeout after 120s"
    except Exception as e:
        print(f"FAIL ({type(e).__name__})")
        return False, str(e)


def main():
    examples = discover_examples()

    if not examples:
        print("No example.py files found.")
        return

    print(f"Found {len(examples)} example(s) to run.\n")

    passed = 0
    failed = 0
    results = []

    for rel_path, full_path in examples:
        success, output = run_example(rel_path, full_path)
        if success:
            passed += 1
        else:
            failed += 1
        results.append((rel_path, success))

        print()

    print("=" * 50)
    print(f"Summary: {passed} passed, {failed} failed out of {len(examples)} total")
    for path, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {path}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
