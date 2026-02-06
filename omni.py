"""
OMNI-BLAS: Probabilistic Matrix Multiplication Library
Copyright (c) 2026 OMNI Labs. All rights reserved.

This library provides a high-performance, approximate matrix multiplication kernel
utilizing Monte Carlo Outer-Product sampling optimized for CPU caches.
"""

import ctypes
import numpy as np
import os
import sys

# --- LIBRARY LOADING ---
_file_path = os.path.dirname(os.path.abspath(__file__))

if os.name == 'nt': # Windows
    _lib_name = "omni_core.dll"
else: # Linux/Mac
    _lib_name = "omni_core.so"

_lib_full_path = os.path.join(_file_path, _lib_name)

if not os.path.exists(_lib_full_path):
    raise FileNotFoundError(f"OMNI Core binary not found at: {_lib_full_path}. Did you download the release?")

try:
    _omni_lib = ctypes.CDLL(_lib_full_path)
except OSError as e:
    raise ImportError(f"Failed to load OMNI Core: {e}. Ensure OpenMP runtime is installed.")

# --- CTYPES DEFINITIONS ---
_omni_lib.omni_matmul_montecarlo.argtypes = [
    ctypes.POINTER(ctypes.c_float), # A
    ctypes.POINTER(ctypes.c_float), # B
    ctypes.POINTER(ctypes.c_float), # C
    ctypes.c_int, # N
    ctypes.c_int, # M
    ctypes.c_int, # P
    ctypes.c_float # sample_rate
]

# --- PUBLIC API ---

def dot(A: np.ndarray, B: np.ndarray, speed: float = 1.0) -> np.ndarray:
    """
    Performs fast, approximate matrix multiplication using OMNI-BLAS.
    
    Args:
        A (np.ndarray): Input matrix (float32).
        B (np.ndarray): Input matrix (float32).
        speed (float): Speed/Accuracy trade-off. 
                       1.0 = Standard approximation (10% sampling).
                       2.0 = Turbo mode (5% sampling, 2x faster).
                       
    Returns:
        np.ndarray: The result of A @ B (approximate).
    """
    # Input validation
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"Shape mismatch: {A.shape} and {B.shape} not aligned.")
    
    # Ensure contiguous float32 memory layout for C interop
    if A.dtype != np.float32 or not A.flags['C_CONTIGUOUS']:
        A = np.ascontiguousarray(A, dtype=np.float32)
    
    if B.dtype != np.float32 or not B.flags['C_CONTIGUOUS']:
        B = np.ascontiguousarray(B, dtype=np.float32)
    
    N, M = A.shape
    P = B.shape[1]
    
    # Allocate Output
    C = np.zeros((N, P), dtype=np.float32)
    
    # Raw Pointers
    ptr_A = A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    ptr_B = B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    ptr_C = C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    # Calculate sampling rate based on requested speed
    # Base rate is 0.1 (10%) for speed=1.0
    sample_rate = 0.1 / max(0.1, speed)
    
    # Execute Kernel
    _omni_lib.omni_matmul_montecarlo(ptr_A, ptr_B, ptr_C, N, M, P, sample_rate)
    
    return C