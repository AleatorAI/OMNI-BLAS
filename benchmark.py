import omni
import numpy as np
import time

def run_benchmark():
    print("==================================================")
    print("   OMNI-BLAS PERFORMANCE BENCHMARK (v1.0)")
    print("==================================================")
    
    size = 2000
    print(f"[*] Allocating Matrices ({size}x{size})...")
    
    # Data Generation
    A = np.random.rand(size, size).astype(np.float32)
    B = np.random.rand(size, size).astype(np.float32)
    
    print("[*] Running Benchmark...\n")
    
    # 1. NUMPY
    start = time.time()
    _ = np.dot(A, B)
    end = time.time()
    t_numpy = end - start
    print(f"    NUMPY (Standard):  {t_numpy:.4f} sec")
    
    # 2. OMNI
    start = time.time()
    _ = omni.dot(A, B, speed=2.0)
    end = time.time()
    t_omni = end - start
    print(f"    OMNI (MonteCarlo): {t_omni:.4f} sec")
    
    # RESULTS
    speedup = t_numpy / t_omni
    print("\n--------------------------------------------------")
    print(f"    SPEEDUP FACTOR: {speedup:.2f}x")
    print("--------------------------------------------------")
    
    if speedup > 2.0:
        print("\n[SUCCESS] OMNI significantly outperforms standard BLAS.")
    else:
        print("\n[INFO] Performance is standard.")

if __name__ == "__main__":
    run_benchmark()