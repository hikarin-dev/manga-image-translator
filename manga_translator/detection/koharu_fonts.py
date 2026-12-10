'''
YuzuMarker.FontDetection as Koharu reads it: which broad style of font (a
"kernel": antique, mincho, gothic, rounded, handwriting, ...) set a crop of
lettering. The network is a torchvision ResNet-50 naming one of 6,150 CJK
fonts; its probabilities are summed by the kernel table published beside the
weights. Placement letters a translation in its source's style by these.

Follows upstream's koharu-ml/src/yuzumarker_font_detection/ (see
shiori-koharu/UPSTREAM.md). The crops come from the page's detection
(shiori_koharu.Found.crops) and the readings go back to Page.detected.
'''

import asyncio
import json
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision.models import resnet50

from ..utils import ModelWrapper
from ..utils.executors import run_cpu, run_gpu

_HF_BASE = 'https://huggingface.co/mayocream/yuzumarker-fontdetection/resolve/c58f09e7151904f5b6d3f1e6c5678558a16d5ea9/'

# config.FONT_COUNT: the first outputs, one a font; the 12 after them are the
# direction and regression outputs, which nothing here reads.
FONTS = 6150
OUTPUTS = FONTS + 12
# demo.py's transforms.Resize((512, 512)), which stretches a crop to a square.
SIZE = 512
# Upstream passes 8 crops at once; a pass gives each crop the same outputs at
# any batch size, since batch normalization reads its running statistics.
BATCH = 32
# The crops one CPU pool thread resizes in a turn.
RESIZED = 16


class KoharuFonts(ModelWrapper):
    _MODEL_SUB_DIR = 'detection'
    _MODEL_MAPPING = {
        'weights': {
            'url': _HF_BASE + 'model.safetensors',
            'hash': '3a9bb6e52cb715d1d7accf9df195cd6f94ed5a4d539118d54a2530250ce7b100',
            'file': 'yuzumarker-fontdetection.safetensors',
        },
        'kernels': {
            'url': _HF_BASE + 'kernels.json',
            'hash': '5f2659670fd7151ad7767d9165076313ea87a68cdd7bb0662a748eb076cc7f3a',
            'file': 'yuzumarker-kernels.json',
        },
    }
    # With the layout network, whose page its crops come from.
    _GPU_LANE = 1
    # Resizing runs on the CPU pool, the network on the GPU lane.
    _SELF_ORCHESTRATED = True

    async def _load(self, device: str):
        with open(self._get_file_path('yuzumarker-kernels.json'), 'r', encoding='utf-8') as fp:
            kernels = json.load(fp)
        if len(kernels) != FONTS:
            raise RuntimeError(f'the kernel table has {len(kernels)} fonts, but the network names {FONTS}')
        self.kernels = sorted(set(kernels))
        self.device = torch.device(device)
        # As upstream: BF16 where the device computes in it, F32 elsewhere.
        self.dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.model = resnet50(num_classes=OUTPUTS)
        self.model.load_state_dict(load_file(self._get_file_path('yuzumarker-fontdetection.safetensors')), strict=True)
        self.model.eval().to(self.device, self.dtype)
        # Each font's kernel as a column to sum its probability into.
        table = torch.zeros(FONTS, len(self.kernels))
        table[torch.arange(FONTS), torch.tensor([self.kernels.index(kernel) for kernel in kernels])] = 1.0
        self.table = table.to(self.device)

    async def _unload(self):
        del self.model, self.table

    async def _infer(self, crops: List[Tuple[int, int, bytes]]) -> List[Dict[str, float]]:
        '''Each RGB crop's kernels and their probabilities, in the crops' order.'''
        if not crops:
            return []
        # A page has some 40 to 90 crops, each about as long to resize as to read: in shares
        # across the CPU pool, where Pillow's resize runs without the GIL.
        shares = [crops[start:start + RESIZED] for start in range(0, len(crops), RESIZED)]
        pixels = np.concatenate(await asyncio.gather(*[run_cpu(self._resize, share) for share in shares]))
        return await run_gpu(self._read, pixels, lane=self._GPU_LANE)

    def _resize(self, crops: List[Tuple[int, int, bytes]]) -> np.ndarray:
        '''CPU: each crop stretched to the network's square with Pillow's bilinear filter, which
        torchvision's Resize calls on a PIL image.'''
        out = np.empty((len(crops), SIZE, SIZE, 3), np.uint8)
        for at, (width, height, data) in enumerate(crops):
            image = Image.frombuffer('RGB', (width, height), data, 'raw', 'RGB', 0, 1)
            out[at] = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR))
        return out

    def _read(self, pixels: np.ndarray) -> List[Dict[str, float]]:
        '''GPU lane: demo.py's recognize_font softmax over the font logits, summed by kernel.'''
        sums = []
        with torch.inference_mode():
            for start in range(0, len(pixels), BATCH):
                # ToTensor: channels first, scaled to 0-1.
                batch = torch.from_numpy(pixels[start:start + BATCH]).to(self.device)
                batch = batch.permute(0, 3, 1, 2).to(self.dtype).div_(255.0)
                fonts = self.model(batch)[:, :FONTS].float().softmax(1)
                sums.append(fonts @ self.table)
            sums = torch.cat(sums).cpu().tolist()
        return [dict(zip(self.kernels, row)) for row in sums]
