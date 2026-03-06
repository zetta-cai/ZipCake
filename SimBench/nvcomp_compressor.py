# SPDX-License-Identifier: Apache-2.0
"""
nvCOMP Compressor Implementation for BF16 KV Cache.

Uses NVIDIA nvCOMP library to compress the exponent portion of BF16 data,
similar to dfloat11 but using nvCOMP's ANS/LZ4/Snappy algorithms.

Compression strategy (same as dfloat11):
- Decompose BF16 into exponent (8 bits) and sign+mantissa (8 bits)
- Compress exponent using nvCOMP (ANS, LZ4, etc.)
- Keep sign+mantissa uncompressed

References:
- https://docs.nvidia.com/cuda/nvcomp/py_api.html
- https://docs.nvidia.com/cuda/nvcomp/decompression_engine_faq.html
"""

import math
import os
import struct
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from lmcache.logging import init_logger
from lmcache.v1.storage_backend.compression.compressor_interface import (
    CompressedData,
    CompressorInterface,
)

logger = init_logger(__name__)

# Check if nvCOMP is available
_NVCOMP_AVAILABLE = False
_nvcomp = None

try:
    import nvidia.nvcomp as nvcomp
    _nvcomp = nvcomp
    _NVCOMP_AVAILABLE = True
    logger.info("nvCOMP is available")
except ImportError:
    logger.warning("nvCOMP not available. Install with: pip install nvidia-nvcomp")

# CUDA kernels for BF16 decomposition/composition
_CUDA_KERNELS_LOADED = False
_decompose_kernel = None
_compose_kernel = None

_CUPY_AVAILABLE = False
_cp = None

try:
    import cupy as cp
    _cp = cp
    _CUPY_AVAILABLE = True

    # Compile CUDA kernels
    _BF16_KERNEL_CODE = r'''
    extern "C" {

    // Decompose BF16 into exponent and sign+mantissa
    __global__ void decompose_bf16(
        const unsigned char* __restrict__ input,
        unsigned char* __restrict__ exponent,
        unsigned char* __restrict__ sign_mantissa,
        const int num_elements
    ) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements) return;

        int byte_idx = idx * 2;
        unsigned char byte0 = input[byte_idx];
        unsigned char byte1 = input[byte_idx + 1];

        // exponent: (byte1[6:0] << 1) | (byte0[7])
        unsigned char exp = ((byte1 & 0x7F) << 1) | ((byte0 >> 7) & 0x01);
        // sign_mantissa: (byte1[7]) | (byte0[6:0])
        unsigned char sm = (byte1 & 0x80) | (byte0 & 0x7F);

        exponent[idx] = exp;
        sign_mantissa[idx] = sm;
    }

    // Compose BF16 from exponent and sign+mantissa
    __global__ void compose_bf16(
        const unsigned char* __restrict__ exponent,
        const unsigned char* __restrict__ sign_mantissa,
        unsigned char* __restrict__ output,
        const int num_elements
    ) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements) return;

        unsigned char exp = exponent[idx];
        unsigned char sm = sign_mantissa[idx];

        // byte0 = (exponent[0] << 7) | mantissa[6:0]
        // byte1 = sign | exponent[7:1]
        unsigned char byte0 = ((exp & 0x01) << 7) | (sm & 0x7F);
        unsigned char byte1 = (sm & 0x80) | ((exp >> 1) & 0x7F);

        int byte_idx = idx * 2;
        output[byte_idx] = byte0;
        output[byte_idx + 1] = byte1;
    }

    }  // extern "C"
    '''

    _kernel_module = cp.RawModule(code=_BF16_KERNEL_CODE)
    _decompose_kernel = _kernel_module.get_function("decompose_bf16")
    _compose_kernel = _kernel_module.get_function("compose_bf16")
    _CUDA_KERNELS_LOADED = True
    logger.debug("BF16 CUDA kernels loaded successfully")

except Exception as e:
    logger.warning(f"Failed to load CUDA kernels, using fallback: {e}")


def nvcomp_array_to_torch(nvcomp_arr, device: torch.device) -> torch.Tensor:
    """
    Convert nvCOMP array to PyTorch tensor.

    Attempts zero-copy via DLPack, falls back to CuPy or CPU copy.

    Args:
        nvcomp_arr: nvCOMP array on GPU
        device: Target torch device

    Returns:
        PyTorch tensor
    """
    # Method 1: Try DLPack (standard, without stream arg first)
    # logger.info(f"Converting nvcomp array via DLPack. Type: {type(nvcomp_arr)}")
    try:
        if hasattr(nvcomp_arr, "__dlpack__"):
             # For GDeflate specifically, we might see issues.
             # Let's be very careful.
            try:
                dlpack_capsule = nvcomp_arr.__dlpack__()
                # logger.info("Got dlpack capsule (no args)")
            except TypeError:
                dlpack_capsule = nvcomp_arr.__dlpack__(stream=1) # 1 is legacy stream usually or non-blocking
                # logger.info("Got dlpack capsule (stream=1)")

            return torch.from_dlpack(dlpack_capsule)
    except Exception as e:
        # logger.warning(f"DLPack failed: {e}")
        pass

    # Method 2: Use CuPy as bridge if available
    if _CUPY_AVAILABLE:
        try:
            # nvcomp -> CuPy (via DLPack or buffer protocol)
            cupy_arr = _cp.asarray(nvcomp_arr)
            return torch.as_tensor(cupy_arr, device=device)
        except Exception:
            pass
    
    # Method 3: Fallback - copy via CPU (slow but reliable)
    try:
        arr_cpu = _np.array(nvcomp_arr.cpu(), copy=True)
        return torch.from_numpy(arr_cpu).to(dtype=torch.uint8, device=device)
    except Exception:
        pass

    raise RuntimeError("Could not convert nvCOMP array to torch tensor")

    # Method 3: Fallback - copy via CPU (slow but reliable)
    arr_cpu = np.array(nvcomp_arr.cpu(), copy=True)
    return torch.from_numpy(arr_cpu).to(dtype=torch.uint8, device=device)


def torch_to_nvcomp_array(tensor: torch.Tensor):
    """
    Convert PyTorch tensor to nvCOMP array with zero-copy.

    nvCOMP's as_array() supports PyTorch tensors directly.

    Args:
        tensor: PyTorch tensor on GPU

    Returns:
        nvCOMP array (zero-copy)
    """
    # nvcomp.as_array() directly supports torch tensors
    return _nvcomp.as_array(tensor)


class PinnedBufferManager:
    """
    Pre-allocated pinned memory buffers for fast GPU<->CPU transfers.

    Key features:
    - Pre-allocate large buffers once, reuse for all transfers
    - Pinned (page-locked) memory enables async DMA transfers
    - Avoids allocation overhead on every compress/decompress call
    
    Usage:
    - Call preallocate() at backend initialization with expected chunk size
    - Use get_cpu_buffer()/get_gpu_buffer() during operations
    """

    def __init__(self, default_size: int = 64 * 1024 * 1024):  # 64 MB default
        """
        Initialize with pre-allocated buffers.

        Args:
            default_size: Default buffer size in bytes (64 MB)
        """
        self._default_size = default_size
        self._cpu_buffer: Optional[torch.Tensor] = None
        self._gpu_buffer: Optional[torch.Tensor] = None
        self._device: Optional[torch.device] = None
        self._preallocated = False

    def preallocate(
        self, 
        cpu_size: int, 
        gpu_size: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Pre-allocate buffers at initialization time.
        
        This should be called once at backend/compressor initialization
        to avoid allocation overhead during compression/decompression.
        
        Args:
            cpu_size: Size of pinned CPU buffer in bytes
            gpu_size: Size of GPU buffer in bytes (defaults to cpu_size)
            device: GPU device for GPU buffer
        """
        if gpu_size is None:
            gpu_size = cpu_size
            
        # Pre-allocate CPU pinned buffer
        self._cpu_buffer = torch.empty(cpu_size, dtype=torch.uint8, pin_memory=True)
        self._default_size = cpu_size
        
        # Pre-allocate GPU buffer if device specified
        if device is not None:
            self._gpu_buffer = torch.empty(gpu_size, dtype=torch.uint8, device=device)
            self._device = device
            
        self._preallocated = True
        logger.info(
            f"PinnedBufferManager pre-allocated: CPU={cpu_size/1e6:.1f}MB, "
            f"GPU={gpu_size/1e6:.1f}MB" if device else f"CPU={cpu_size/1e6:.1f}MB"
        )

    def get_cpu_buffer(self, size: int) -> torch.Tensor:
        """Get pinned CPU buffer, reallocate if needed."""
        if self._cpu_buffer is None or self._cpu_buffer.numel() < size:
            # Allocate larger buffer (round up to next power of 2)
            alloc_size = max(self._default_size, 1 << (size - 1).bit_length())
            self._cpu_buffer = torch.empty(alloc_size, dtype=torch.uint8, pin_memory=True)
            if not self._preallocated:
                logger.debug(f"PinnedBufferManager allocated CPU buffer: {alloc_size/1e6:.1f}MB")
        return self._cpu_buffer[:size]

    def get_gpu_buffer(self, size: int, device: torch.device) -> torch.Tensor:
        """Get GPU buffer, reallocate if needed."""
        if (
            self._gpu_buffer is None
            or self._gpu_buffer.numel() < size
            or self._gpu_buffer.device != device
        ):
            alloc_size = max(self._default_size, 1 << (size - 1).bit_length())
            self._gpu_buffer = torch.empty(alloc_size, dtype=torch.uint8, device=device)
            self._device = device
            if not self._preallocated:
                logger.debug(f"PinnedBufferManager allocated GPU buffer: {alloc_size/1e6:.1f}MB")
        return self._gpu_buffer[:size]

    def allocate_pinned(self, size: int) -> torch.Tensor:
        """
        Allocate a new pinned CPU buffer (not from the pool).
        
        Use this when you need to own the buffer (e.g., for storage).
        The returned tensor is pinned memory for fast GPU transfers.
        
        Args:
            size: Size in bytes
            
        Returns:
            New pinned CPU tensor
        """
        return torch.empty(size, dtype=torch.uint8, pin_memory=True)
    
    def is_preallocated(self) -> bool:
        """Check if buffers have been pre-allocated."""
        return self._preallocated
    
    def get_buffer_sizes(self) -> tuple:
        """Get current buffer sizes (cpu_size, gpu_size)."""
        cpu_size = self._cpu_buffer.numel() if self._cpu_buffer is not None else 0
        gpu_size = self._gpu_buffer.numel() if self._gpu_buffer is not None else 0
        return cpu_size, gpu_size


# Global buffer manager - singleton for reuse
_buffer_mgr = PinnedBufferManager()


def decompose_bf16_cuda(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decompose BF16 tensor using CUDA kernel (GPU).

    Args:
        tensor: BF16 tensor on GPU

    Returns:
        (exponent, sign_mantissa) as uint8 tensors on GPU
    """
    import cupy as cp

    if tensor.dtype != torch.bfloat16:
        tensor = tensor.to(torch.bfloat16)

    tensor = tensor.contiguous()
    num_elements = tensor.numel()

    # View as bytes
    input_bytes = tensor.view(torch.uint8)

    # Allocate output tensors
    exponent = torch.empty(num_elements, dtype=torch.uint8, device=tensor.device)
    sign_mantissa = torch.empty(num_elements, dtype=torch.uint8, device=tensor.device)

    # Launch kernel
    threads_per_block = 256
    blocks_per_grid = (num_elements + threads_per_block - 1) // threads_per_block

    with cp.cuda.Device(tensor.device.index):
        _decompose_kernel(
            grid=(blocks_per_grid,),
            block=(threads_per_block,),
            args=[
                input_bytes.data_ptr(),
                exponent.data_ptr(),
                sign_mantissa.data_ptr(),
                num_elements,
            ],
        )

    return exponent, sign_mantissa


def compose_bf16_cuda(
    exponent: torch.Tensor,
    sign_mantissa: torch.Tensor,
    original_shape: torch.Size,
) -> torch.Tensor:
    """
    Compose BF16 tensor using CUDA kernel (GPU).

    Args:
        exponent: uint8 tensor on GPU
        sign_mantissa: uint8 tensor on GPU
        original_shape: Original tensor shape

    Returns:
        BF16 tensor on GPU
    """
    import cupy as cp

    num_elements = exponent.numel()
    device = exponent.device

    # Allocate output tensor (2 bytes per element)
    output_bytes = torch.empty(num_elements * 2, dtype=torch.uint8, device=device)

    # Launch kernel
    threads_per_block = 256
    blocks_per_grid = (num_elements + threads_per_block - 1) // threads_per_block

    with cp.cuda.Device(device.index):
        _compose_kernel(
            grid=(blocks_per_grid,),
            block=(threads_per_block,),
            args=[
                exponent.data_ptr(),
                sign_mantissa.data_ptr(),
                output_bytes.data_ptr(),
                num_elements,
            ],
        )

    return output_bytes.view(torch.bfloat16).view(original_shape)



def decompose_bf16(
    tensor: torch.Tensor,
    use_cuda: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decompose BF16 tensor into exponent and sign+mantissa.

    BF16 format (16 bits):
    - Sign: 1 bit (bit 15)
    - Exponent: 8 bits (bits 14-7)
    - Mantissa: 7 bits (bits 6-0)

    Args:
        tensor: BF16 tensor (CPU or GPU)
        use_cuda: Use CUDA kernel if available and tensor is on GPU

    Returns:
        (exponent, sign_mantissa) as uint8 tensors
    """
    if use_cuda and _CUDA_KERNELS_LOADED and tensor.device.type == "cuda":
        return decompose_bf16_cuda(tensor)
    else:
        # throw error 
        raise RuntimeError("CPU decomposition not implemented. CUDA kernels required.")


def compose_bf16(
    exponent: torch.Tensor,
    sign_mantissa: torch.Tensor,
    original_shape: torch.Size,
    use_cuda: bool = True,
) -> torch.Tensor:
    """
    Compose BF16 tensor from exponent and sign+mantissa.

    Args:
        exponent: uint8 tensor
        sign_mantissa: uint8 tensor
        original_shape: Original tensor shape
        use_cuda: Use CUDA kernel if available and tensors are on GPU

    Returns:
        BF16 tensor
    """
    if use_cuda and _CUDA_KERNELS_LOADED and exponent.device.type == "cuda":
        return compose_bf16_cuda(exponent, sign_mantissa, original_shape)
    else:
        # throw error
        raise RuntimeError("CPU composition not implemented. CUDA kernels required.")

@dataclass
class NVCompBF16Payload:
    """
    Payload for nvCOMP compressed BF16 data.

    Stores data as a single contiguous torch tensor (pinned CPU memory) for fast 
    GPU transfers. The tensor contains [compressed_exponent | sign_mantissa].
    Only converts to bytes during serialization.
    
    Using contiguous storage enables single PCIe transfer instead of two.
    """

    # Contiguous buffer containing [compressed_exponent | sign_mantissa]
    # Can be torch.Tensor (pinned CPU) or bytes (serialized)
    data_buffer: torch.Tensor | bytes

    # nvCOMP codec name used
    codec_name: str

    # Original number of elements
    num_elements: int

    # Sizes for accessing parts of the buffer
    compressed_size: int
    sm_size: int

    # Legacy fields for backward compatibility (deprecated, use data_buffer instead)
    compressed_exponent: Optional[torch.Tensor | bytes] = None
    sign_mantissa: Optional[torch.Tensor | bytes] = None

    def is_tensor(self) -> bool:
        """Check if payload contains tensors (vs bytes)."""
        return isinstance(self.data_buffer, torch.Tensor)

    def get_compressed_exponent(self) -> torch.Tensor | bytes:
        """Get compressed exponent data (slice of contiguous buffer)."""
        if self.compressed_exponent is not None:
            return self.compressed_exponent
        if self.is_tensor():
            return self.data_buffer[:self.compressed_size]
        else:
            return self.data_buffer[:self.compressed_size]

    def get_sign_mantissa(self) -> torch.Tensor | bytes:
        """Get sign+mantissa data (slice of contiguous buffer)."""
        if self.sign_mantissa is not None:
            return self.sign_mantissa
        if self.is_tensor():
            return self.data_buffer[self.compressed_size:self.compressed_size + self.sm_size]
        else:
            return self.data_buffer[self.compressed_size:self.compressed_size + self.sm_size]

    def to_bytes(self) -> "NVCompBF16Payload":
        """Convert tensor payload to bytes for serialization."""
        if not self.is_tensor():
            return self

        return NVCompBF16Payload(
            data_buffer=self.data_buffer.numpy().tobytes(),
            codec_name=self.codec_name,
            num_elements=self.num_elements,
            compressed_size=self.compressed_size,
            sm_size=self.sm_size,
        )

    def to_tensor(self) -> "NVCompBF16Payload":
        """Convert bytes payload to pinned tensor for fast GPU transfer."""
        if self.is_tensor():
            return self

        total_size = self.compressed_size + self.sm_size
        pinned_buffer = _buffer_mgr.allocate_pinned(total_size)

        # Direct copy to pinned memory
        pinned_buffer.numpy()[:] = np.frombuffer(self.data_buffer, dtype=np.uint8)

        return NVCompBF16Payload(
            data_buffer=pinned_buffer,
            codec_name=self.codec_name,
            num_elements=self.num_elements,
            compressed_size=self.compressed_size,
            sm_size=self.sm_size,
        )


class NVCompCompressor(CompressorInterface):
    """
    Compressor using NVIDIA nvCOMP library for BF16 exponent compression.

    Similar to dfloat11, this compressor:
    - Decomposes BF16 into exponent (8 bits) and sign+mantissa (8 bits)
    - Compresses exponent using nvCOMP (ANS, LZ4, Snappy, etc.)
    - Keeps sign+mantissa uncompressed

    Supported algorithms:
    - "ans" / "cascaded": ANS entropy encoding (best for structured data)
    - "lz4": Fast LZ4 compression
    - "snappy": Google Snappy compression
    - "gdeflate": GPU-accelerated Deflate
    - "zstd": Zstandard compression

    For Blackwell GPUs, LZ4/Snappy/Deflate can use hardware Decompression Engine
    for up to 600 GB/s throughput.
    """

    MAGIC = b"NVBF"  # NVcomp BFloat16
    VERSION = 1

    # Supported algorithms and their nvCOMP codec names
    ALGORITHM_MAP = {
        "ans": "ANS",
        "cascaded": "Cascaded",
        "lz4": "LZ4",
        "snappy": "Snappy",
        "gdeflate": "GDeflate",
        "zstd": "Zstd",
        "deflate": "Deflate",
        "bitcomp": "Bitcomp",
    }

    def __init__(
        self,
        algorithm: str = "ans",
        chunk_size: int = 65536,
        data_dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Initialize the nvCOMP compressor.

        Args:
            algorithm: Compression algorithm for exponent. Options:
                - "ans": ANS entropy encoding (good for exponent data)
                - "lz4": Fast LZ4 compression (supports HW decompression)
                - "snappy": Google Snappy (supports HW decompression)
                - "cascaded": RLE + Delta + ANS
                - "gdeflate": GPU Deflate
                - "zstd": Zstandard
            chunk_size: Chunk size for nvCOMP batched operations
        """
        if not _NVCOMP_AVAILABLE:
            raise RuntimeError(
                "nvCOMP is not available. Install with: pip install nvidia-nvcomp"
            )

        algorithm = algorithm.lower()
        if algorithm not in self.ALGORITHM_MAP:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Supported: {list(self.ALGORITHM_MAP.keys())}"
            )

        self._algorithm = algorithm
        self._codec_name = self.ALGORITHM_MAP[algorithm]
        self._chunk_size = chunk_size
        self._dtype = data_dtype
        # ans + f2
        if self._algorithm == "ans" and (self._dtype == torch.bfloat16 or self._dtype == torch.float16):
            options = {"data_type": "<f2"}
            self._codec = _nvcomp.Codec(algorithm=self._codec_name, **options)
        # Cache codec object to avoid recreation overhead
        else:
            self._codec = _nvcomp.Codec(algorithm=self._codec_name)

    @property
    def algorithm_name(self) -> str:
        return f"nvcomp_{self._algorithm}"

    @property
    def codec(self):
        """Get cached codec instance."""
        return self._codec

    def compress(
        self,
        tensor: torch.Tensor,
        **kwargs,
    ) -> CompressedData:
        """
        Compress a BF16 tensor by compressing only the exponent portion.

        Flow:
        1. Decompose BF16 into exponent + sign_mantissa (GPU kernel)
        2. Compress exponent using nvCOMP (GPU)
        3. Concatenate compressed data on GPU
        4. Single async transfer to contiguous pinned CPU buffer

        Args:
            tensor: The tensor to compress (on GPU)
            **kwargs: Optional parameters

        Returns:
            CompressedData with tensor payload (contiguous pinned CPU memory)
        """
        original_shape = tensor.shape
        original_dtype = tensor.dtype
        uncompressed_size = tensor.numel() * tensor.element_size()

        # Ensure BF16 on GPU
        if tensor.dtype != torch.bfloat16:
            tensor = tensor.to(torch.bfloat16)
        if tensor.device.type != "cuda":
            tensor = tensor.cuda()

        device = tensor.device
        num_elements = tensor.numel()

        # Step 1: Decompose BF16 on GPU
        exponent, sign_mantissa = decompose_bf16(tensor, use_cuda=True)

        # Step 2: Compress exponent using nvCOMP on GPU
        # Pass tensor directly to codec.encode() - nvCOMP handles conversion
        compressed_array = self.codec.encode(exponent.contiguous())

        # IMPORTANT: Use compressed_array.size for actual compressed size,
        # NOT the buffer size from DLPack conversion!
        compressed_size = compressed_array.size
        sm_size = sign_mantissa.numel()
        total_size = compressed_size + sm_size

        # Get compressed data as tensor (the buffer may be larger than actual data)
        compressed_buffer = nvcomp_array_to_torch(compressed_array, device)
        # Only take the actual compressed bytes
        compressed_gpu = compressed_buffer.view(torch.uint8)[:compressed_size].contiguous()

        # Step 3: Concatenate on GPU for single transfer
        # Create contiguous GPU buffer: [compressed_exponent | sign_mantissa]
        gpu_combined = torch.empty(total_size, dtype=torch.uint8, device=device)
        gpu_combined[:compressed_size].copy_(compressed_gpu, non_blocking=True)
        gpu_combined[compressed_size:].copy_(sign_mantissa, non_blocking=True)

        use_pinned_pool = bool(kwargs.get("use_pinned_pool", False))

        # Step 4: Single async GPU -> pinned CPU transfer
        # Using contiguous pinned buffer for single PCIe transfer
        if use_pinned_pool:
            pinned_buffer = _buffer_mgr.get_cpu_buffer(total_size)
        else:
            pinned_buffer = _buffer_mgr.allocate_pinned(total_size)
        pinned_buffer.copy_(gpu_combined, non_blocking=True)
        
        # Sync to ensure data is ready before returning
        torch.cuda.synchronize(device)

        # Create payload with contiguous buffer
        payload = NVCompBF16Payload(
            data_buffer=pinned_buffer,
            codec_name=self._codec_name,
            num_elements=num_elements,
            compressed_size=compressed_size,
            sm_size=sm_size,
        )

        return CompressedData(
            original_shape=original_shape,
            original_dtype=original_dtype,
            algorithm=self.algorithm_name,
            payload=payload,
            compressed_size=total_size,
            uncompressed_size=uncompressed_size,
        )

    def decompress(
        self,
        compressed: CompressedData,
        device: str = "cuda:0",
    ) -> torch.Tensor:
        """
        Decompress data back to BF16 tensor.

        Flow:
        1. Single async transfer: contiguous pinned CPU -> GPU
        2. Decompress exponent using nvCOMP on GPU (overlapped with transfer)
        3. Reconstruct BF16 using CUDA kernel (GPU)

        Args:
            compressed: The compressed data
            device: Target GPU device

        Returns:
            Decompressed BF16 tensor on the specified device
        """
        if not compressed.algorithm.startswith("nvcomp_"):
            raise ValueError(
                f"Expected nvcomp algorithm, got '{compressed.algorithm}'"
            )

        payload = compressed.payload
        if not isinstance(payload, NVCompBF16Payload):
            raise ValueError("Payload must be a NVCompBF16Payload")

        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("GPU device required for nvCOMP decompression")

        compressed_size = payload.compressed_size
        sm_size = payload.sm_size
        total_size = compressed_size + sm_size

        with torch.cuda.device(target):
            # Step 1: Get contiguous pinned buffer
            if payload.is_tensor():
                # Already contiguous pinned tensor - use directly
                pinned_buffer = payload.data_buffer
            else:
                # Convert bytes to pinned tensor (single copy)
                pinned_buffer = _buffer_mgr.get_cpu_buffer(total_size)
                pinned_buffer.numpy()[:] = np.frombuffer(
                    payload.data_buffer, dtype=np.uint8
                )

            # Step 2: Single async transfer to GPU
            # Allocate GPU buffer and transfer entire contiguous data at once
            gpu_buffer = _buffer_mgr.get_gpu_buffer(total_size, target)
            gpu_buffer.copy_(pinned_buffer[:total_size], non_blocking=True)
            
            # Get views into GPU buffer (no copy, just pointer arithmetic)
            compressed_gpu = gpu_buffer[:compressed_size]
            sign_mantissa_gpu = gpu_buffer[compressed_size:total_size]

            # Step 3: Decompress exponent on GPU
            # Note: CUDA operations are queued, so this overlaps with transfer if possible
            # Use cached codec if same algorithm, otherwise create new one
            if payload.codec_name == self._codec_name:
                codec = self.codec
            else:
                codec = _nvcomp.Codec(algorithm=payload.codec_name)
            
            # nvcomp needs the data to be ready, so sync here
            # This is the minimum necessary sync point
            torch.cuda.synchronize(target)
            
            decompressed_array = codec.decode(_nvcomp.as_array(compressed_gpu))

            # Zero-copy nvCOMP -> torch
            exponent = nvcomp_array_to_torch(decompressed_array, target)

            # Step 4: Reconstruct BF16 using CUDA kernel
            result = compose_bf16(
                exponent, sign_mantissa_gpu, compressed.original_shape, use_cuda=True
            )

        if compressed.original_dtype != torch.bfloat16:
            result = result.to(compressed.original_dtype)

        return result

    def serialize(self, compressed: CompressedData) -> bytes:
        """
        Serialize compressed data to bytes for storage.

        Uses pre-allocated bytearray to avoid O(n²) bytes concatenation.
        Format v2: stores contiguous data buffer [compressed_exponent | sign_mantissa]
        """
        payload = compressed.payload
        if not isinstance(payload, NVCompBF16Payload):
            raise ValueError("Payload must be a NVCompBF16Payload")

        compressed_size = payload.compressed_size
        sm_size = payload.sm_size
        total_data_size = compressed_size + sm_size

        # Get data as numpy array (zero-copy view if tensor)
        if payload.is_tensor():
            data_np = payload.data_buffer[:total_data_size].numpy()
        else:
            data_np = np.frombuffer(payload.data_buffer[:total_data_size], dtype=np.uint8)

        # Calculate total size and pre-allocate
        algo_bytes = compressed.algorithm.encode("utf-8")
        codec_bytes = payload.codec_name.encode("utf-8")
        shape = compressed.original_shape

        header_size = (
            4  # magic
            + 4  # version
            + 4 + len(algo_bytes)  # algorithm
            + 4 + len(codec_bytes)  # codec
            + 4 + 4 * len(shape)  # shape
            + 1  # dtype
            + 4  # num_elements
            + 4  # compressed_size
            + 4  # sm_size
        )
        total_size = header_size + total_data_size

        # Pre-allocate bytearray
        result = bytearray(total_size)
        view = memoryview(result)
        offset = 0

        # Header
        view[offset:offset + 4] = self.MAGIC
        offset += 4
        struct.pack_into("<I", result, offset, 2)  # version 2 for contiguous format
        offset += 4

        # Algorithm name
        struct.pack_into("<I", result, offset, len(algo_bytes))
        offset += 4
        view[offset:offset + len(algo_bytes)] = algo_bytes
        offset += len(algo_bytes)

        # Codec name
        struct.pack_into("<I", result, offset, len(codec_bytes))
        offset += 4
        view[offset:offset + len(codec_bytes)] = codec_bytes
        offset += len(codec_bytes)

        # Shape
        struct.pack_into("<I", result, offset, len(shape))
        offset += 4
        for dim in shape:
            struct.pack_into("<I", result, offset, dim)
            offset += 4

        # dtype
        dtype_map = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}
        struct.pack_into("<B", result, offset, dtype_map.get(compressed.original_dtype, 0))
        offset += 1

        # num_elements
        struct.pack_into("<I", result, offset, payload.num_elements)
        offset += 4

        # Sizes (for decoding the contiguous buffer)
        struct.pack_into("<I", result, offset, compressed_size)
        offset += 4
        struct.pack_into("<I", result, offset, sm_size)
        offset += 4

        # Contiguous data buffer [compressed_exponent | sign_mantissa]
        # Use memoryview for efficient copy from numpy array
        view[offset:offset + total_data_size] = data_np.tobytes()

        return bytes(result)

    def serialize_to_tensor(self, compressed: CompressedData) -> torch.Tensor:
        """
        Serialize to a pinned CPU tensor for direct disk I/O.

        This avoids the bytes conversion entirely - the tensor can be
        directly written to disk via mmap or torch.save.

        Returns:
            Pinned CPU tensor containing serialized data
        """
        payload = compressed.payload
        if not isinstance(payload, NVCompBF16Payload):
            raise ValueError("Payload must be a NVCompBF16Payload")

        compressed_size = payload.compressed_size
        sm_size = payload.sm_size
        total_data_size = compressed_size + sm_size

        # Get data tensor (already pinned if from compress())
        if payload.is_tensor():
            data_tensor = payload.data_buffer[:total_data_size]
        else:
            # Convert bytes to tensor
            data_tensor = torch.frombuffer(
                bytearray(payload.data_buffer[:total_data_size]), dtype=torch.uint8
            )

        # Build header as tensor
        algo_bytes = compressed.algorithm.encode("utf-8")
        codec_bytes = payload.codec_name.encode("utf-8")
        shape = compressed.original_shape
        dtype_map = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}

        header = struct.pack(
            f"<4sII{len(algo_bytes)}sI{len(codec_bytes)}sI{'I' * len(shape)}BIII",
            self.MAGIC,
            2,  # version 2
            len(algo_bytes),
            algo_bytes,
            len(codec_bytes),
            codec_bytes,
            len(shape),
            *shape,
            dtype_map.get(compressed.original_dtype, 0),
            payload.num_elements,
            compressed_size,
            sm_size,
        )

        header_tensor = torch.frombuffer(
            bytearray(header), dtype=torch.uint8
        )

        # Concatenate header and data
        return torch.cat([header_tensor, data_tensor])

    def deserialize(self, data: bytes) -> CompressedData:
        """
        Deserialize bytes to compressed data.

        Supports both v1 (separate buffers) and v2 (contiguous buffer) formats.
        Also supports memoryview input for zero-copy mmap reads.
        Returns payload with bytes - conversion to pinned tensor uses reusable
        buffer in decompress() for optimal performance.
        """
        # Use memoryview for zero-copy slicing
        view = memoryview(data) if not isinstance(data, memoryview) else data
        offset = 0

        # Check magic
        magic = bytes(view[offset:offset + 4])
        if magic != self.MAGIC:
            raise ValueError(f"Invalid magic: {magic}")
        offset += 4

        # Version
        version = struct.unpack_from("<I", view, offset)[0]
        offset += 4

        # Algorithm name
        algo_len = struct.unpack_from("<I", view, offset)[0]
        offset += 4
        algorithm = bytes(view[offset:offset + algo_len]).decode("utf-8")
        offset += algo_len

        # Codec name
        codec_len = struct.unpack_from("<I", view, offset)[0]
        offset += 4
        codec_name = bytes(view[offset:offset + codec_len]).decode("utf-8")
        offset += codec_len

        # Shape
        ndim = struct.unpack_from("<I", view, offset)[0]
        offset += 4
        shape = struct.unpack_from(f"<{ndim}I", view, offset)
        offset += 4 * ndim
        shape = torch.Size(shape)

        # dtype
        dtype_code = struct.unpack_from("<B", view, offset)[0]
        offset += 1
        dtype_map = {0: torch.bfloat16, 1: torch.float16, 2: torch.float32}
        original_dtype = dtype_map.get(dtype_code, torch.bfloat16)

        # num_elements
        num_elements = struct.unpack_from("<I", view, offset)[0]
        offset += 4

        if version == 2:
            # v2 format: contiguous buffer [compressed_exponent | sign_mantissa]
            compressed_size = struct.unpack_from("<I", view, offset)[0]
            offset += 4
            sm_size = struct.unpack_from("<I", view, offset)[0]
            offset += 4
            total_size = compressed_size + sm_size

            # Use reusable pinned buffer for fast copy
            # get_cpu_buffer returns a view of the pooled pinned buffer
            pinned_buffer = _buffer_mgr.get_cpu_buffer(total_size)
            
            # Direct assignment using numpy view (zero-copy where possible)
            # This is faster than frombuffer + assignment
            src_slice = view[offset:offset + total_size]
            pinned_np = pinned_buffer.numpy()
            # Cast memoryview to numpy array and copy
            np.copyto(pinned_np, np.frombuffer(src_slice, dtype=np.uint8))

            payload = NVCompBF16Payload(
                data_buffer=pinned_buffer,
                codec_name=codec_name,
                num_elements=num_elements,
                compressed_size=compressed_size,
                sm_size=sm_size,
            )
        elif version == 1:
            # v1 format: separate compressed_exponent and sign_mantissa
            comp_exp_len = struct.unpack_from("<I", view, offset)[0]
            offset += 4
            compressed_data = view[offset:offset + comp_exp_len]
            offset += comp_exp_len

            sm_len = struct.unpack_from("<I", view, offset)[0]
            offset += 4
            sign_mantissa_data = view[offset:offset + sm_len]

            # Use reusable pinned buffer for fast copy
            total_size = comp_exp_len + sm_len
            pinned_buffer = _buffer_mgr.get_cpu_buffer(total_size)
            pinned_buffer[:comp_exp_len].numpy()[:] = np.frombuffer(compressed_data, dtype=np.uint8)
            pinned_buffer[comp_exp_len:total_size].numpy()[:] = np.frombuffer(sign_mantissa_data, dtype=np.uint8)

            payload = NVCompBF16Payload(
                data_buffer=pinned_buffer,
                codec_name=codec_name,
                num_elements=num_elements,
                compressed_size=comp_exp_len,
                sm_size=sm_len,
            )
        else:
            raise ValueError(f"Unsupported version: {version}")

        total_compressed_size = payload.compressed_size + payload.sm_size
        uncompressed_size = num_elements * 2  # BF16 = 2 bytes

        return CompressedData(
            original_shape=shape,
            original_dtype=original_dtype,
            algorithm=algorithm,
            payload=payload,
            compressed_size=total_compressed_size,
            uncompressed_size=uncompressed_size,
        )

    def is_available(self) -> bool:
        """Check if nvCOMP is available."""
        return _NVCOMP_AVAILABLE

    def get_recommended_chunk_size(self) -> Optional[int]:
        """
        Get recommended chunk size for optimal performance.

        For hardware DE (Blackwell), max chunk size is 4 MiB.
        """
        return self._chunk_size

    def write_to_file(self, compressed: CompressedData, filepath: str) -> int:
        """
        Write compressed data directly to file without creating bytes object.

        This is faster than serialize() + write() because it avoids
        creating an intermediate bytes object in memory.

        Args:
            compressed: Compressed data to write
            filepath: Path to output file

        Returns:
            Number of bytes written
        """
        payload = compressed.payload
        if not isinstance(payload, NVCompBF16Payload):
            raise ValueError("Payload must be a NVCompBF16Payload")

        compressed_size = payload.compressed_size
        sm_size = payload.sm_size
        total_data_size = compressed_size + sm_size

        # Get numpy view (zero-copy if tensor)
        if payload.is_tensor():
            data_np = payload.data_buffer[:total_data_size].numpy()
        else:
            data_np = np.frombuffer(payload.data_buffer[:total_data_size], dtype=np.uint8)

        # Build header
        algo_bytes = compressed.algorithm.encode("utf-8")
        codec_bytes = payload.codec_name.encode("utf-8")
        shape = compressed.original_shape
        dtype_map = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}

        with open(filepath, "wb") as f:
            # Write header (v2 format)
            f.write(self.MAGIC)
            f.write(struct.pack("<I", 2))  # version 2
            f.write(struct.pack("<I", len(algo_bytes)))
            f.write(algo_bytes)
            f.write(struct.pack("<I", len(codec_bytes)))
            f.write(codec_bytes)
            f.write(struct.pack("<I", len(shape)))
            for dim in shape:
                f.write(struct.pack("<I", dim))
            f.write(struct.pack("<B", dtype_map.get(compressed.original_dtype, 0)))
            f.write(struct.pack("<I", payload.num_elements))

            # Write sizes
            f.write(struct.pack("<I", compressed_size))
            f.write(struct.pack("<I", sm_size))

            # Write contiguous data buffer
            data_np.tofile(f)

            return f.tell()

    def deserialize_from_file(self, filepath: str, data_size: int) -> CompressedData:
        """
        Read and deserialize compressed data directly from file.
        
        Optimized path using f.readinto() for direct file-to-pinned-memory transfer.
        
        Args:
            filepath: Path to input file
            data_size: Size of data to read (excluding format byte if any)
            
        Returns:
            CompressedData with pinned tensor payload
        """
        with open(filepath, "rb") as f:
            # Read minimal header (fixed size prefix)
            # Magic(4) + Version(4) = 8 bytes
            prefix = f.read(8)
            magic = prefix[:4]
            if magic != self.MAGIC:
                raise ValueError(f"Invalid magic: {magic}")
            version = struct.unpack_from("<I", prefix, 4)[0]
            
            if version != 2:
                # Fall back to mmap-based read for v1
                f.seek(0)
                import mmap
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    result = self.deserialize(memoryview(mm[:data_size]))
                finally:
                    mm.close()
                return result
            
            # v2 format: read variable-length header
            # algo_len(4) + algo + codec_len(4) + codec + ndim(4) + shape + dtype(1) + num_elements(4) + compressed_size(4) + sm_size(4)
            algo_len = struct.unpack("<I", f.read(4))[0]
            algorithm = f.read(algo_len).decode("utf-8")
            
            codec_len = struct.unpack("<I", f.read(4))[0]
            codec_name = f.read(codec_len).decode("utf-8")
            
            ndim = struct.unpack("<I", f.read(4))[0]
            shape = struct.unpack(f"<{ndim}I", f.read(4 * ndim))
            shape = torch.Size(shape)
            
            dtype_code = struct.unpack("<B", f.read(1))[0]
            dtype_map = {0: torch.bfloat16, 1: torch.float16, 2: torch.float32}
            original_dtype = dtype_map.get(dtype_code, torch.bfloat16)
            
            num_elements = struct.unpack("<I", f.read(4))[0]
            compressed_size = struct.unpack("<I", f.read(4))[0]
            sm_size = struct.unpack("<I", f.read(4))[0]
            total_size = compressed_size + sm_size
            
            # Allocate pinned buffer and read data directly
            pinned_buffer = _buffer_mgr.get_cpu_buffer(total_size)
            bytes_read = f.readinto(pinned_buffer.numpy())
            
            if bytes_read != total_size:
                raise ValueError(f"Read {bytes_read} bytes, expected {total_size}")
        
        # Create payload with pinned buffer
        payload = NVCompBF16Payload(
            data_buffer=pinned_buffer,
            codec_name=codec_name,
            num_elements=num_elements,
            compressed_size=compressed_size,
            sm_size=sm_size,
        )
        
        return CompressedData(
            original_shape=shape,
            original_dtype=original_dtype,
            algorithm=algorithm,
            payload=payload,
            compressed_size=total_size,
            uncompressed_size=num_elements * 2,
        )

    def read_from_file(self, filepath: str) -> CompressedData:
        """
        Read compressed data directly from file into pinned memory.

        Supports both v1 and v2 file formats.

        Args:
            filepath: Path to input file

        Returns:
            CompressedData with pinned tensor payload
        """
        import mmap

        with open(filepath, "rb") as f:
            # Memory map the file for zero-copy access
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            view = memoryview(mm)
            offset = 0

            # Read header
            magic = bytes(view[offset:offset + 4])
            if magic != self.MAGIC:
                raise ValueError(f"Invalid magic: {magic}")
            offset += 4

            version = struct.unpack_from("<I", mm, offset)[0]
            offset += 4

            algo_len = struct.unpack_from("<I", mm, offset)[0]
            offset += 4
            algorithm = mm[offset:offset + algo_len].decode("utf-8")
            offset += algo_len

            codec_len = struct.unpack_from("<I", mm, offset)[0]
            offset += 4
            codec_name = mm[offset:offset + codec_len].decode("utf-8")
            offset += codec_len

            ndim = struct.unpack_from("<I", mm, offset)[0]
            offset += 4
            shape = struct.unpack_from(f"<{ndim}I", mm, offset)
            offset += 4 * ndim
            shape = torch.Size(shape)

            dtype_code = struct.unpack_from("<B", mm, offset)[0]
            offset += 1
            dtype_map = {0: torch.bfloat16, 1: torch.float16, 2: torch.float32}
            original_dtype = dtype_map.get(dtype_code, torch.bfloat16)

            num_elements = struct.unpack_from("<I", mm, offset)[0]
            offset += 4

            if version == 2:
                # v2 format: contiguous buffer
                compressed_size = struct.unpack_from("<I", mm, offset)[0]
                offset += 4
                sm_size = struct.unpack_from("<I", mm, offset)[0]
                offset += 4
                total_size = compressed_size + sm_size

                # Allocate pinned buffer and copy data directly
                pinned_buffer = _buffer_mgr.allocate_pinned(total_size)
                pinned_buffer.numpy()[:] = np.frombuffer(
                    mm[offset:offset + total_size], dtype=np.uint8
                )
            elif version == 1:
                # v1 format: separate buffers
                comp_len = struct.unpack_from("<I", mm, offset)[0]
                offset += 4
                comp_data = mm[offset:offset + comp_len]
                offset += comp_len

                sm_len = struct.unpack_from("<I", mm, offset)[0]
                offset += 4
                sm_data = mm[offset:offset + sm_len]

                compressed_size = comp_len
                sm_size = sm_len
                total_size = comp_len + sm_len

                # Allocate pinned buffer and copy data
                pinned_buffer = _buffer_mgr.allocate_pinned(total_size)
                pinned_buffer[:comp_len].numpy()[:] = np.frombuffer(comp_data, dtype=np.uint8)
                pinned_buffer[comp_len:total_size].numpy()[:] = np.frombuffer(sm_data, dtype=np.uint8)
            else:
                mm.close()
                raise ValueError(f"Unsupported version: {version}")

            # Release mmap references before closing
            del view
            mm.close()

        # Create payload with contiguous pinned buffer
        payload = NVCompBF16Payload(
            data_buffer=pinned_buffer,
            codec_name=codec_name,
            num_elements=num_elements,
            compressed_size=compressed_size,
            sm_size=sm_size,
        )

        return CompressedData(
            original_shape=shape,
            original_dtype=original_dtype,
            algorithm=algorithm,
            payload=payload,
            compressed_size=total_size,
            uncompressed_size=num_elements * 2,
        )

    def get_raw_tensors(
        self, compressed: CompressedData
    ) -> tuple[torch.Tensor, dict]:
        """
        Get raw compressed tensor for direct transfer (no serialization).

        This is the fastest way to store/transfer compressed data when you
        can handle tensor format directly (e.g., torch.save, shared memory).

        Returns:
            (data_buffer, metadata)
            - data_buffer: contiguous tensor [compressed_exponent | sign_mantissa]
            - metadata contains shape, dtype, codec_name, compressed_size, sm_size, etc.
        """
        payload = compressed.payload
        if not isinstance(payload, NVCompBF16Payload):
            raise ValueError("Payload must be a NVCompBF16Payload")

        total_size = payload.compressed_size + payload.sm_size

        if payload.is_tensor():
            data_buffer = payload.data_buffer[:total_size]
        else:
            data_buffer = torch.frombuffer(
                bytearray(payload.data_buffer[:total_size]), dtype=torch.uint8
            )

        metadata = {
            "shape": list(compressed.original_shape),
            "dtype": str(compressed.original_dtype),
            "codec_name": payload.codec_name,
            "num_elements": payload.num_elements,
            "algorithm": compressed.algorithm,
            "compressed_size": payload.compressed_size,
            "sm_size": payload.sm_size,
        }

        return data_buffer, metadata

    def from_raw_tensors(
        self,
        data_buffer: torch.Tensor,
        metadata: dict,
    ) -> CompressedData:
        """
        Create CompressedData from raw tensor (reverse of get_raw_tensors).

        Args:
            data_buffer: Contiguous tensor containing [compressed_exponent | sign_mantissa]
            metadata: Dict with shape, dtype, codec_name, num_elements, algorithm,
                     compressed_size, sm_size
        """
        dtype_map = {
            "torch.bfloat16": torch.bfloat16,
            "torch.float16": torch.float16,
            "torch.float32": torch.float32,
        }

        compressed_size = metadata.get("compressed_size", 0)
        sm_size = metadata.get("sm_size", 0)

        # If compressed_size/sm_size not in metadata, infer from buffer size
        if compressed_size == 0 and sm_size == 0:
            # Legacy fallback: assume half and half (not ideal)
            total = data_buffer.numel()
            compressed_size = total // 2
            sm_size = total - compressed_size

        payload = NVCompBF16Payload(
            data_buffer=data_buffer,
            codec_name=metadata["codec_name"],
            num_elements=metadata["num_elements"],
            compressed_size=compressed_size,
            sm_size=sm_size,
        )

        return CompressedData(
            original_shape=torch.Size(metadata["shape"]),
            original_dtype=dtype_map.get(metadata["dtype"], torch.bfloat16),
            algorithm=metadata["algorithm"],
            payload=payload,
            compressed_size=compressed_size + sm_size,
            uncompressed_size=metadata["num_elements"] * 2,
        )


def is_nvcomp_available() -> bool:
    """Check if nvCOMP library is available."""
    return _NVCOMP_AVAILABLE


# ============================================================================
# Zero-Copy Disk I/O Functions
# ============================================================================

def write_compressed_to_file_fast(
    compressed: CompressedData,
    filepath: str,
    compressor: Optional[NVCompCompressor] = None,
) -> int:
    """
    Write compressed data to file with minimal overhead (no serialize).
    
    Uses direct numpy file I/O from pinned memory, which is much faster
    than Python bytes serialization.
    
    File format:
    - Header (JSON metadata as bytes, length-prefixed)
    - Data buffer (raw tensor bytes)
    
    Args:
        compressed: CompressedData to write
        filepath: Output file path
        compressor: Optional compressor instance (for get_raw_tensors)
        
    Returns:
        Number of bytes written
    """
    import json
    
    if compressor is None:
        payload = compressed.payload
        if isinstance(payload, NVCompBF16Payload):
            # Extract data directly without compressor
            total_size = payload.compressed_size + payload.sm_size
            if payload.is_tensor():
                data_buffer = payload.data_buffer[:total_size]
            else:
                data_buffer = torch.frombuffer(
                    bytearray(payload.data_buffer[:total_size]), dtype=torch.uint8
                )
            metadata = {
                "shape": list(compressed.original_shape),
                "dtype": str(compressed.original_dtype),
                "codec_name": payload.codec_name,
                "num_elements": payload.num_elements,
                "algorithm": compressed.algorithm,
                "compressed_size": payload.compressed_size,
                "sm_size": payload.sm_size,
            }
        else:
            raise ValueError("Need compressor or NVCompBF16Payload")
    else:
        data_buffer, metadata = compressor.get_raw_tensors(compressed)
    
    # Serialize metadata (very small, ~100 bytes)
    metadata_bytes = json.dumps(metadata).encode('utf-8')
    metadata_len = len(metadata_bytes)
    
    # Get numpy view of tensor (zero-copy if pinned)
    if data_buffer.is_pinned():
        data_np = data_buffer.numpy()
    else:
        data_np = data_buffer.numpy()
    
    with open(filepath, 'wb') as f:
        # Write metadata length (4 bytes)
        f.write(struct.pack('<I', metadata_len))
        # Write metadata
        f.write(metadata_bytes)
        # Write tensor data directly (fast numpy tofile)
        data_np.tofile(f)
        
        return f.tell()


def read_compressed_from_file_fast(
    filepath: str,
    compressor: Optional[NVCompCompressor] = None,
    use_pinned: bool = True,
) -> CompressedData:
    """
    Read compressed data from file with minimal overhead (no deserialize).
    
    Reads directly into pinned memory for fast GPU transfer.
    
    Args:
        filepath: Input file path
        compressor: Optional compressor instance (for from_raw_tensors)
        use_pinned: Whether to use pinned memory (recommended for GPU)
        
    Returns:
        CompressedData with pinned tensor payload
    """
    import json
    import mmap
    
    with open(filepath, 'rb') as f:
        # Read metadata length
        metadata_len = struct.unpack('<I', f.read(4))[0]
        
        # Read metadata
        metadata_bytes = f.read(metadata_len)
        metadata = json.loads(metadata_bytes.decode('utf-8'))
        
        # Calculate data size
        data_size = metadata['compressed_size'] + metadata['sm_size']
        
        # Allocate pinned buffer and read directly
        if use_pinned:
            data_buffer = _buffer_mgr.allocate_pinned(data_size)
            # Read directly into pinned memory (fast)
            f.readinto(data_buffer.numpy())
        else:
            # Regular tensor
            data_np = np.fromfile(f, dtype=np.uint8, count=data_size)
            data_buffer = torch.from_numpy(data_np)
    
    # Reconstruct CompressedData
    if compressor is not None:
        return compressor.from_raw_tensors(data_buffer, metadata)
    else:
        # Direct reconstruction
        dtype_map = {
            "torch.bfloat16": torch.bfloat16,
            "torch.float16": torch.float16,
            "torch.float32": torch.float32,
        }
        
        payload = NVCompBF16Payload(
            data_buffer=data_buffer,
            codec_name=metadata["codec_name"],
            num_elements=metadata["num_elements"],
            compressed_size=metadata["compressed_size"],
            sm_size=metadata["sm_size"],
        )
        
        return CompressedData(
            original_shape=torch.Size(metadata["shape"]),
            original_dtype=dtype_map.get(metadata["dtype"], torch.bfloat16),
            algorithm=metadata["algorithm"],
            payload=payload,
            compressed_size=metadata["compressed_size"] + metadata["sm_size"],
            uncompressed_size=metadata["num_elements"] * 2,
        )
