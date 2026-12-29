"""Write converted tensors incrementally, without holding another full model in RAM."""
import json
import os
from pathlib import Path
import struct

import torch


class StreamingTensors:
    HEADER_BYTES = 4 * 1024 * 1024 - 8
    DTYPES = {torch.bfloat16: 'BF16', torch.float32: 'F32', torch.float16: 'F16',
              torch.float8_e4m3fn: 'F8_E4M3', torch.uint8: 'U8', torch.int8: 'I8',
              torch.int32: 'I32', torch.int64: 'I64', torch.bool: 'BOOL'}

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.part = self.path.with_name(self.path.name + '.part')
        self.stream = self.part.open('wb')
        self.stream.seek(8 + self.HEADER_BYTES)
        self.header = {}
        self.offset = 0

    def __len__(self):
        return len(self.header)

    def __setitem__(self, key, tensor):
        if key in self.header:
            raise ValueError(f'Duplicate converted tensor: {key}')
        tensor = tensor.detach().to('cpu').contiguous()
        payload = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
        size = len(payload)
        self.header[key] = {'dtype': self.DTYPES[tensor.dtype], 'shape': list(tensor.shape),
                            'data_offsets': [self.offset, self.offset + size]}
        for start in range(0, size, 16 * 1024 * 1024):
            self.stream.write(payload[start:start + 16 * 1024 * 1024])
        self.offset += size

    def finish(self, metadata):
        header = json.dumps({'__metadata__': metadata, **self.header}, separators=(',', ':')).encode('utf-8')
        if len(header) > self.HEADER_BYTES:
            raise ValueError('Converted metadata exceeds reserved header size')
        self.stream.seek(0)
        self.stream.write(struct.pack('<Q', self.HEADER_BYTES))
        self.stream.write(header)
        self.stream.write(b' ' * (self.HEADER_BYTES - len(header)))
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        os.replace(self.part, self.path)
