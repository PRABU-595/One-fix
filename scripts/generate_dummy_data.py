"""
Generates minimal sample/mock data for Domains A, B, and C for smoke testing
the pipeline before or alongside downloading the full multi-gigabyte datasets.
"""
import os
import wave
import struct
import math
import numpy as np
import scipy.io


def generate_mock_domain_A():
    os.makedirs('data/domain_A', exist_ok=True)
    # Generate mock Z24 KW43 mat files
    time_steps = 16384  # 4 windows of 4096
    channels = 4
    
    # 2 normal files
    for i in range(1, 3):
        data = np.random.randn(time_steps, channels).astype(np.float32) * 0.1
        path = f'data/domain_A/Z24_KW43_normal_{i:02d}.mat'
        scipy.io.savemat(path, {'acceleration': data})
        print(f"Generated mock Domain A file: {path}")

    # 2 fault files
    for i in range(1, 3):
        data = np.random.randn(time_steps, channels).astype(np.float32) * 0.3
        path = f'data/domain_A/Z24_KW43_fault_{i:02d}.mat'
        scipy.io.savemat(path, {'acceleration': data})
        print(f"Generated mock Domain A file: {path}")


def generate_mock_domain_B():
    os.makedirs('data/domain_B/normal', exist_ok=True)
    os.makedirs('data/domain_B/leak', exist_ok=True)
    
    sr = 44100
    duration = 3.0  # 3 seconds
    total_samples = int(sr * duration)
    
    def create_wav(filepath, freq, noise_level):
        with wave.open(filepath, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            frames = bytearray()
            for s in range(total_samples):
                val = math.sin(2 * math.pi * freq * (s / sr)) * 10000
                noise = (np.random.rand() - 0.5) * noise_level * 10000
                sample = int(np.clip(val + noise, -32767, 32767))
                frames.extend(struct.pack('<h', sample))
            wf.writeframes(frames)
        print(f"Generated mock Domain B file: {filepath}")

    for i in range(1, 4):
        create_wav(f'data/domain_B/normal/normal_rec_{i:02d}.wav', freq=440.0, noise_level=0.1)
        create_wav(f'data/domain_B/leak/leak_rec_{i:02d}.wav', freq=880.0, noise_level=0.5)


def generate_mock_domain_C():
    # SKAB is normally cloned from git, but if git is not available or offline:
    os.makedirs('data/domain_C/SKAB/data/anomaly-free', exist_ok=True)
    os.makedirs('data/domain_C/SKAB/data/valve1', exist_ok=True)
    
    header = "datetime;Accelerometer1RMS;Accelerometer2RMS;Current;Pressure;Temperature;Thermocouple;Voltage;Volume Flow RateRMS;anomaly;changepoint\n"
    
    # Anomaly free
    af_path = 'data/domain_C/SKAB/data/anomaly-free/anomaly-free.csv'
    if not os.path.exists(af_path):
        with open(af_path, 'w', encoding='utf-8') as f:
            f.write(header)
            for i in range(200):
                row = f"2020-01-01 00:{i//60:02d}:{i%60:02d};" + ";".join([f"{np.random.randn():.4f}" for _ in range(8)]) + ";0.0;0.0\n"
                f.write(row)
        print(f"Generated mock Domain C anomaly-free: {af_path}")

    # Valve 1 experiment
    exp_path = 'data/domain_C/SKAB/data/valve1/1.csv'
    if not os.path.exists(exp_path):
        with open(exp_path, 'w', encoding='utf-8') as f:
            f.write(header)
            for i in range(200):
                anom = 1.0 if i >= 100 else 0.0
                row = f"2020-01-01 01:{i//60:02d}:{i%60:02d};" + ";".join([f"{np.random.randn() + anom:.4f}" for _ in range(8)]) + f";{anom};0.0\n"
                f.write(row)
        print(f"Generated mock Domain C experiment: {exp_path}")


def main():
    print("Generating mock/smoke test datasets for Domains A, B, and C...")
    generate_mock_domain_A()
    generate_mock_domain_B()
    generate_mock_domain_C()
    print("Sample datasets successfully generated in data/!")


if __name__ == '__main__':
    main()
