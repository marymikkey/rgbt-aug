import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_one_picture_per_algorithm(fake_llvip, tmp_path):
    llvip, _ = fake_llvip
    out = tmp_path / "img"
    r = subprocess.run([sys.executable, "-m", "scripts.examples", "--llvip", str(llvip),
                        "--pair", "010001", "--split", "train", "--scale", "1", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(list(out.glob("*.png"))) == 22
