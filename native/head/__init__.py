"""Optional single-position CUDA head. PyTorch owns storage on this path."""
import ctypes as C
from pathlib import Path


class Head:
    def __init__(self):
        lib = C.CDLL(str(Path(__file__).with_name("libinkhead.so")))
        self.fn = lib.ink_head
        self.fn.argtypes = [C.c_void_p] * 5
        self.fn.restype = C.c_int
        self.select = lib.ink_greedy
        self.select.argtypes = [C.c_void_p] * 3
        self.select.restype = C.c_int

    def greedy(self, scores):
        import torch
        if (scores.shape != (1, 200058) or not scores.is_cuda or scores.dtype != torch.float32
                or not scores.is_contiguous()):
            raise ValueError("expected one contiguous FP32 score vector")
        with torch.cuda.device(scores.device):
            token = torch.empty(1, dtype=torch.int32, device=scores.device)
            result = self.select(scores.data_ptr(), token.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if result:
                raise RuntimeError(f"ink_greedy enqueue failed ({result})")
            return token

    def __call__(self, hidden, weight):
        import torch
        if (hidden.shape != (1, 2304) or weight.shape != (200058, 2304)
                or not hidden.is_cuda or hidden.device != weight.device
                or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
                or not hidden.is_contiguous() or not weight.is_contiguous()
                or hidden.data_ptr() % 16 or weight.data_ptr() % 16):
            raise ValueError("expected one aligned BF16 state and a contiguous GB10 head")
        with torch.cuda.device(hidden.device):
            stream = torch.cuda.current_stream()
            scores = torch.empty((1, 200058), dtype=torch.float32, device=hidden.device)
            token = torch.empty(1, dtype=torch.int32, device=hidden.device)
            result = self.fn(hidden.data_ptr(), weight.data_ptr(), scores.data_ptr(),
                             token.data_ptr(), stream.cuda_stream)
            if result:
                raise RuntimeError(f"ink_head enqueue failed ({result})")
            return scores, token
