"""Stub: transformers not needed for ncnn Vulkan setup."""

class AutoFeatureExtractor:
    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()

class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()
