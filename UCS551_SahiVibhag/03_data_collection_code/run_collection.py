import subprocess
import sys
from pathlib import Path

ROOT = Path("UCS551_SahiVibhag")
RAW = ROOT / "01_raw_dataset"
SCRAPER = ROOT / "03_data_collection_code" / "pib_scraper.py"
LOG = RAW / "scrape.log"


def run_step(cmd, logf):
    line = "RUN: " + " ".join(cmd) + "\n"
    logf.write(line)
    logf.flush()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    return proc.wait()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as logf:
        steps = [
            [sys.executable, str(SCRAPER), "--out-dir", str(RAW), "--lang", "hi", "--mode", "details", "--delay", "1.5", "--cap-train", "105", "--cap-val", "28", "--cap-test", "28"],
            [sys.executable, str(SCRAPER), "--out-dir", str(RAW), "--lang", "pa", "--mode", "links", "--years", "2024,2025,2026", "--months", "1,4,7,10", "--delay", "1.5"],
            [sys.executable, str(SCRAPER), "--out-dir", str(RAW), "--lang", "pa", "--mode", "details", "--delay", "1.5", "--cap-train", "25", "--cap-val", "10", "--cap-test", "10"],
        ]
        for s in steps:
            rc = run_step(s, logf)
            logf.write(f"EXIT={rc}\n")
            logf.flush()
            if rc != 0:
                break


if __name__ == "__main__":
    main()
