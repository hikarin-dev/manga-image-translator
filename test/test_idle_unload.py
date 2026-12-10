"""The idle unload (--models-ttl) must hand the memory back, not only drop the models: a dropped
model can sit in a reference cycle (Hayai's CUDA graphs point back at their model), and PyTorch
keeps freed VRAM cached, so the worker held a job's whole footprint while idle."""
import asyncio
import time
from types import SimpleNamespace

import manga_translator.manga_translator as pipeline


def test_idle_unload_releases_memory_once_after_dropping_the_models():
    events = []

    async def unload(tool, model):
        events.append(('unload', tool))

    async def release():
        events.append(('release',))

    stale = time.time() - 600
    translator = SimpleNamespace(models_ttl=300, _pipeline_warm=True, _unload_model=unload, _release_memory=release,
                                 _model_usage_timestamps={('ocr', 'hayai'): stale, ('detection', 'default'): stale,
                                                          ('inpainting', 'lama_large'): time.time()})

    async def run():
        job = asyncio.create_task(pipeline.MangaTranslator._detector_cleanup_job(translator))
        await asyncio.sleep(2.5)     # the first tick unloads and releases; later ticks have nothing to do
        job.cancel()

    asyncio.run(run())
    assert events == [('unload', 'ocr'), ('unload', 'detection'), ('release',)]
    assert list(translator._model_usage_timestamps) == [('inpainting', 'lama_large')]
    assert translator._pipeline_warm is False
