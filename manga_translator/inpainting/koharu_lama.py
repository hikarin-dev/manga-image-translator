'''
A page's clean-up as Koharu does it: its fill tiers rebuild what they can of
each block (flat paper, a smooth tone), and LaMa redraws the rest in windows at
the page's own scale, a megapixel at most, never across a panel's edge. All of
that is upstream's Rust (shiori-koharu/, see its UPSTREAM.md); what is here is
LaMa's network on one window, which it calls back for.

The weights are the manga fine-tune of Big-LaMa this server already used
(lama_large_512px.ckpt holds the same 989 tensors as upstream's
mayocream/lama-manga), in the generator inpainting_lama_mpe.py defines.
'''

import time
from typing import List, Optional

import numpy as np
import torch

from .inpainting_lama_mpe import LamaLargeInpainter, load_lama_mpe
from ..utils import ModelWrapper
from ..utils.executors import call_gpu, run_cpu
from ..utils.profiling import add_substage


class KoharuLama(ModelWrapper):
    _MODEL_SUB_DIR = LamaLargeInpainter._MODEL_SUB_DIR
    _MODEL_MAPPING = LamaLargeInpainter._MODEL_MAPPING
    # A lane of its own. A window's pass is some 1,400 small kernels whose launches, not their
    # work, take its time (about 80 ms at any size here, of which 17 ms is the GPU's), so it
    # overlaps the layout network's and the OCR decode's passes when it's on neither's thread.
    _GPU_LANE = 2
    # The fill tiers and windows run on the CPU pool, each window's network pass on the GPU lane.
    _SELF_ORCHESTRATED = True

    async def _load(self, device: str):
        self.model = load_lama_mpe(self._get_file_path('lama_large_512px.ckpt'), device='cpu', use_mpe=False, large_arch=True)
        self.device = torch.device(device)
        self.generator = self.model.generator.eval().to(self.device)

    async def _unload(self):
        del self.model, self.generator

    async def _infer(self, page, only: Optional[List[str]] = None) -> dict:
        '''Cleans the blocks of `page`, a shiori_koharu.Page whose blocks detection wrote, or of
        them only those `only` names, the others keeping their lettering. Returns how many blocks
        were cleaned, and how many by each fill tier and by the network.'''
        return await run_cpu(page.inpaint, self._window, only)

    def _window(self, width: int, height: int, image: bytes, mask: bytes) -> bytes:
        '''CPU pool, called by the page's clean-up for each window: upstream's `Lama::pad_forward`
        (IOPaint's `_pad_forward`). RGB and its mask in, RGB out, the same size.'''
        t0 = time.perf_counter()
        image = np.frombuffer(image, np.uint8).reshape(height, width, 3)
        mask = np.frombuffer(mask, np.uint8).reshape(height, width)
        # Padded to a multiple of 8, mirrored with the edge repeated.
        down, across = -height % 8, -width % 8
        padded = np.pad(image, ((0, down), (0, across), (0, 0)), mode='symmetric')
        hole = np.pad(mask, ((0, down), (0, across)), mode='symmetric')
        drawn = call_gpu(self._forward, padded, hole, lane=self._GPU_LANE)[:height, :width]
        # Blended over the window by the mask as it came, and truncated, as upstream's tensors are.
        alpha = mask.astype(np.float32)[..., None] / 255.0
        blended = (drawn.astype(np.float32) * alpha + image.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
        add_substage('inp_window', time.perf_counter() - t0)
        return blended.tobytes()

    def _forward(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        '''GPU lane: the generator on a padded window, in F32. Upstream holds the weights in
        BF16 where the device computes in it, which saves memory on the pages it once redrew
        whole; a window is 800 pixels a side at most, and its pass is no faster in BF16 (see
        _GPU_LANE), so it runs in the precision the weights were trained in.'''
        with torch.inference_mode():
            pixels = torch.from_numpy(image).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            hole = (torch.from_numpy(mask).to(self.device) > 0).float()[None, None]
            predicted = self.generator(pixels, hole)
            output = predicted * hole + (1.0 - hole) * pixels
            output = output.clamp_(0.0, 1.0).mul_(255.0).to(torch.uint8)
            return output[0].permute(1, 2, 0).cpu().numpy()
