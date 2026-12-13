"""
Robust downloader for SKAB repository.
Downloads https://github.com/waico/SKAB/archive/refs/heads/master.zip (5.16 MB)
and extracts directly to data/domain_C/SKAB, avoiding git RPC buffer timeouts.
"""
import io
import os
import shutil
import urllib.request
import zipfile


def download_and_extract_skab():
    target_dir = os.path.join('data', 'domain_C', 'SKAB')
    if os.path.exists(target_dir) and any(os.scandir(target_dir)):
        print(f"SKAB directory already present at: {target_dir}")
        return

    # Clean any incomplete directory
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)

    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
    zip_url = 'https://github.com/waico/SKAB/archive/refs/heads/master.zip'
    print(f"Downloading SKAB archive directly from GitHub ({zip_url})...")

    headers = {'User-Agent': 'Mozilla/5.0'}
    req = urllib.request.Request(zip_url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        zip_data = resp.read()

    print(f"Downloaded {len(zip_data) / (1024 * 1024):.2f} MB. Extracting...")
    extract_temp = os.path.join('data', 'domain_C', 'temp_extract')
    if os.path.exists(extract_temp):
        shutil.rmtree(extract_temp, ignore_errors=True)

    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        zf.extractall(extract_temp)

    # Find extracted folder (usually SKAB-master)
    extracted_entries = [os.path.join(extract_temp, d) for d in os.listdir(extract_temp)]
    root_folder = extracted_entries[0] if extracted_entries else extract_temp

    shutil.move(root_folder, target_dir)
    if os.path.exists(extract_temp):
        shutil.rmtree(extract_temp, ignore_errors=True)

    print(f"SKAB dataset successfully installed to {target_dir}!")


if __name__ == '__main__':
    download_and_extract_skab()
