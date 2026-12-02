import os
from setuptools import setup, find_packages
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def get_cuda_arch_flags():
    flags = ["-O3", "--use_fast_math", "-std=c++17", "-Xptxas=-v"]
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"{major}{minor}"
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    else:
        flags.append("-gencode=arch=compute_80,code=sm_80")
    return flags


this_dir = os.path.dirname(os.path.abspath(__file__))

setup(
    name="ans_fa2",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="ans_fa2._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/ans_codec.cu",
                "csrc/fused_ans_fa2.cu",
                "csrc/fused_ans_fa2_v3.cu",
                "csrc/decode_native_kernels.cu",
                "csrc/asym3b_kernels.cu",
            ],
            include_dirs=[os.path.join(this_dir, "csrc")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": get_cuda_arch_flags(),
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
