"""Build the four-value diagnostic separately, after building native/decode."""
import os
from pathlib import Path
import shutil
import subprocess


def build():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    native = root/"native/decode"
    out = here/"build/values"
    out.mkdir(exist_ok=True, parents=True)
    src = (native/"attention.cu").read_text()
    start = "// Align chunks by absolute position."
    launch = "vector_mix<Full><<<mix_grid,Threads,0,stream>>>(nullptr,pos,s,group);"
    if src.count(start) != 1 or src.count(launch) != 1:
        raise RuntimeError("review the native kernel before rebuilding this probe")
    src = src.replace(start, '#include "four_values.cuh"\n'+start)
    src = src.replace(launch, "value_launch<Full>(mix_grid,pos,s,group,stream);")
    src += """
extern "C" void bench_value_mode(int mode) { value_mode=mode; visit_idx=0; }
extern "C" int bench_value_times(void* host) {
    return cudaMemcpyFromSymbol(host,value_marks,sizeof(value_marks))==cudaSuccess ? 0 : -1;
}
"""
    (out/"values.cu").write_text(src)
    target = out/"native/decode"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root/"trepannink", out/"trepannink", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(root/"native/sampler", out/"native/sampler", dirs_exist_ok=True)
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    subprocess.run([cuda/"bin/nvcc", "-O3", "-std=c++17", "-arch=sm_121", "--shared",
                    "-Xcompiler=-fPIC,-pthread", "-Xptxas=-v", f"-I{here}", f"-I{native}",
                    "-o", target/"libtrepannink.so", here/"four_swap.cu", out/"values.cu",
                    native/"moe.o", native/"residual.o", root/"native/head/inkhead.o",
                    root/"native/inktrace.o", "-lcublas", f"-Xlinker=-rpath,{cuda}/lib64"], check=True)


if __name__ == "__main__":
    build()
