'''
Koharu Layout HighRes: a page's text, onomatopoeia, speech bubbles and panels,
each with an instance mask, from one network. Koharu's own work on the page's
pixels turns them into its layout (glyph masks, duplicates merged, reading
order, each text's balloon and its room in it, measured typography): that is
upstream's Rust, vendored in shiori-koharu/ (see its UPSTREAM.md), and
koharu_page.py hands it these detections.

The network is the torch port in koharu_layout_model.py.
'''

import json
from typing import List, Optional

import numpy as np
import torch
from safetensors.torch import load_file

from . import koharu_layout_model as network
from ..utils import ModelWrapper
from ..utils.executors import run_gpu

_HF_BASE = 'https://huggingface.co/mayocream/koharu-layout-highres/resolve/68077eb09401a46e548190ff2786bd405113ea8b/'


class KoharuLayout(ModelWrapper):
    _MODEL_SUB_DIR = 'detection'
    _MODEL_MAPPING = {
        'weights': {
            'url': _HF_BASE + 'model.safetensors',
            'hash': '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255',
            'file': 'koharu-layout-highres.safetensors',
        },
        'config': {
            'url': _HF_BASE + 'config.json',
            'hash': 'ef4697d18fcdab4e9237e1e6890ea6e7efe4efa063f0088e3600e43fb72a7c29',
            'file': 'koharu-layout-highres.json',
        },
    }
    # Beside the detector and inpainter it replaces, off the OCR decode's lane.
    _GPU_LANE = 1
    # The network runs on the GPU lane and the layout on the CPU pool.
    _SELF_ORCHESTRATED = True

    async def _load(self, device: str):
        with open(self._get_file_path('koharu-layout-highres.json'), 'r', encoding='utf-8') as fp:
            config = json.load(fp)
        self.resolution = config['resolution']
        self.num_select = config['num_select']
        self.class_names = [config['classes'][str(index)] for index in range(len(config['classes']))]
        import shiori_koharu
        # The checkpoint's recommended thresholds, but upstream's for
        # onomatopoeia and bubbles.
        self.thresholds = dict(config['recommended_thresholds'],
                               onomatopoeia=shiori_koharu.ONOMATOPOEIA_THRESHOLD,
                               bubble=shiori_koharu.BUBBLE_THRESHOLD)

        self.model = network.LayoutModel()
        self.model.load_state_dict(load_file(self._get_file_path('koharu-layout-highres.safetensors')), strict=True)
        self.device = torch.device(device)
        # As upstream: BF16 where the device computes in it, F32 elsewhere.
        self.dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.model.eval().to(self.device, self.dtype)

    async def _unload(self):
        del self.model

    async def _infer(self, image: np.ndarray, onomatopoeia: bool = True,
                     text_threshold: Optional[float] = None) -> List[dict]:
        '''
        What the network finds on an RGB uint8 page: one detection each (see
        koharu_layout_model.postprocess). `text_threshold` is the model's own
        when left out; without `onomatopoeia`, sound effects are not found, so
        they get no lettering.
        '''
        thresholds = dict(self.thresholds)
        if text_threshold is not None:
            thresholds['text'] = text_threshold
        if not onomatopoeia:
            # The model keeps scores above a threshold, and none is above 1.
            thresholds['onomatopoeia'] = 1.0
        return await run_gpu(self._detect, image, [thresholds[name] for name in self.class_names],
                             lane=self._GPU_LANE)

    def _detect(self, image: np.ndarray, thresholds: List[float]) -> List[dict]:
        '''GPU lane: the network and its post-processing, one detection a query kept.'''
        with torch.inference_mode():
            output = self.model(network.preprocess(image, self.device, self.resolution))
            return network.postprocess(output, image.shape[1], image.shape[0], thresholds,
                                       self.class_names, self.num_select, self.resolution)
