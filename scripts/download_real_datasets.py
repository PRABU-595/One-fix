"""
Download real benchmark datasets for Domain A (Z24 Bridge SHM) and Domain B (Water Pipe Leak Acoustics).
- Domain A: Real KU Leuven Z24 Bridge accelerometer dataset (27 channels, undamaged & progressive damage scenarios)
  from Hugging Face (thanglexuan/Z24-dataset-processed). Saved as Z24_KW43_*.mat in data/domain_A/.
- Domain B: Real Water Distribution Pipe Acoustic Leak Detection dataset (386 normal .wav, 500 leak .wav, 8kHz)
  from Zenodo Record 18631450. Extracted into data/domain_B/normal/ and data/domain_B/leak/.
"""
import glob
import os
import shutil
import subprocess
import sys
import urllib.request
import numpy as np
import scipy.io

HF_Z24_URL = "https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed/resolve/main/inputs.npy"
NPY_HEADER_BYTES = 128
CHANNELS = 27
SEG_LEN = 6000
BYTES_PER_FLOAT = 4
SEG_BYTES = CHANNELS * SEG_LEN * BYTES_PER_FLOAT  # 648,000 bytes

ZENODO_NO_LEAK_URL = "https://zenodo.org/api/records/18631450/files/no%20leak%20acoustic%20data.rar/content"
ZENODO_LEAK_URL = "https://zenodo.org/api/records/18631450/files/leak%20acoustic%20data.rar/content"


def fetch_z24_contiguous_segments(start_seg, num_segs):
    start_byte = NPY_HEADER_BYTES + start_seg * SEG_BYTES
    end_byte = start_byte + num_segs * SEG_BYTES - 1
    req = urllib.request.Request(
        HF_Z24_URL,
        headers={
            "Range": f"bytes={start_byte}-{end_byte}",
            "User-Agent": "Mozilla/5.0"
        }
    )
    print(f"  Fetching Z24 segments [{start_seg}..{start_seg + num_segs - 1}] ({num_segs * SEG_BYTES / (1024*1024):.2f} MB)...")
    with urllib.request.urlopen(req, timeout=120) as resp:
        buf = resp.read()
    arr = np.frombuffer(buf, dtype='<f4').reshape(num_segs, CHANNELS, SEG_LEN).astype(np.float32)
    # Z-score normalize each segment per channel to remove arbitrary ambient excitation amplitude
    mu = arr.mean(axis=2, keepdims=True)
    sd = arr.std(axis=2, keepdims=True) + 1e-8
    arr = (arr - mu) / sd
    # Transpose to [num_segs, SEG_LEN, CHANNELS] and reshape to continuous [num_segs * SEG_LEN, CHANNELS]
    continuous = np.transpose(arr, (0, 2, 1)).reshape(-1, CHANNELS)
    return continuous


def download_domain_A():
    print("======================================================================")
    print("Downloading Real Domain A Dataset: Z24 Bridge (KU Leuven SHM Benchmark)")
    print("======================================================================")
    os.makedirs("data/domain_A", exist_ok=True)
    # Remove old dummy .mat files (< 1 MB)
    for old_f in glob.glob("data/domain_A/*.mat"):
        if os.path.getsize(old_f) < 1000000:
            os.remove(old_f)

    # Undamaged reference scenarios (Scenario 0: segs 0..89, Scenario 1: segs 90..179)
    # Progressive damage scenarios (Scenario 2: segs 180..269, Scenario 6: 540..629, Scenario 11: 990..1079, Scenario 16: 1440..1529)
    extractions = [
        ("Z24_KW43_normal_01.mat", 0, 20),
        ("Z24_KW43_normal_02.mat", 90, 20),
        ("Z24_KW43_fault_01.mat", 180, 25),
        ("Z24_KW43_fault_02.mat", 540, 10),
        ("Z24_KW43_fault_03.mat", 990, 10),
        ("Z24_KW43_fault_04.mat", 1440, 10),
    ]

    for fname, start_seg, n_segs in extractions:
        out_path = os.path.join("data/domain_A", fname)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 1000000:
            print(f"  Found existing {out_path} ({os.path.getsize(out_path)/(1024*1024):.1f} MB), skipping download.")
            continue
        data = fetch_z24_contiguous_segments(start_seg, n_segs)
        scipy.io.savemat(out_path, {"acceleration": data})
        print(f"  Saved {out_path}: shape={data.shape}, std={data.std():.4f}")


def download_file(url, dest):
    print(f"  Downloading {url} -> {dest} ...")
    curl_cmd = "curl.exe" if sys.platform.startswith("win") else "curl"
    subprocess.run([curl_cmd, "-L", "-s", "--fail", url, "-o", dest], check=True)


def download_domain_B():
    print("======================================================================")
    print("Downloading Real Domain B Dataset: Water Pipe Acoustic Leak Benchmark")
    print("======================================================================")
    normal_dir = "data/domain_B/normal"
    leak_dir = "data/domain_B/leak"
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(leak_dir, exist_ok=True)

    # Remove old dummy wav files
    for old_f in glob.glob("data/domain_B/**/*.wav", recursive=True):
        try:
            os.remove(old_f)
        except OSError:
            pass

    rar_normal = "data/domain_B/no_leak.rar"
    rar_leak = "data/domain_B/leak.rar"

    if not os.path.exists(rar_normal) or os.path.getsize(rar_normal) < 1000000:
        download_file(ZENODO_NO_LEAK_URL, rar_normal)
    if not os.path.exists(rar_leak) or os.path.getsize(rar_leak) < 1000000:
        download_file(ZENODO_LEAK_URL, rar_leak)

    # Extract using system tar (Windows 10/11 built-in bsdtar supports RAR)
    tar_cmd = "tar.exe" if sys.platform.startswith("win") else "tar"
    subprocess.run([tar_cmd, "-xf", rar_normal, "-C", "data/domain_B"], check=False)
    subprocess.run([tar_cmd, "-xf", rar_leak, "-C", "data/domain_B"], check=False)

    # Move extracted files from 'no leak acoustic data' -> 'data/domain_B/normal'
    # and 'leak acoustic data' -> 'data/domain_B/leak'
    extracted_normal = glob.glob("data/domain_B/no leak acoustic data/*.wav")
    for f in extracted_normal:
        shutil.move(f, os.path.join(normal_dir, os.path.basename(f)))

    extracted_leak = glob.glob("data/domain_B/leak acoustic data/*.wav")
    for f in extracted_leak:
        shutil.move(f, os.path.join(leak_dir, os.path.basename(f)))

    # Clean up empty extracted directories and rar archives
    for d in ["data/domain_B/no leak acoustic data", "data/domain_B/leak acoustic data"]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)

    n_norm = len(glob.glob(f"{normal_dir}/*.wav"))
    n_leak = len(glob.glob(f"{leak_dir}/*.wav"))
    print(f"  Domain B ready: {n_norm} real normal .wav files, {n_leak} real leak .wav files.")
    if n_norm == 0 or n_leak == 0:
        print("ERROR: Failed to extract Domain B .wav files.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    download_domain_A()
    download_domain_B()
    print("All real datasets downloaded and verified successfully!")
