from dataclasses import dataclass, replace
from typing import Protocol

import pytesseract
from PIL import Image, ImageOps


class OcrEngine(Protocol):
    def read(self, image: Image.Image) -> str: ...


@dataclass(frozen=True)
class OcrConfig:
    psm: int = 3
    scale: float = 1.0
    grayscale: bool = False
    threshold: int | None = None
    lang: str = "eng"


OCR_PRESETS: dict[str, OcrConfig] = {
    "baseline": OcrConfig(),
    "psm4": OcrConfig(psm=4),
    "psm6": OcrConfig(psm=6),
    "psm6_gray": OcrConfig(psm=6, grayscale=True),
    "psm6_binarized": OcrConfig(psm=6, grayscale=True, threshold=160),
    "psm6_upscaled": OcrConfig(psm=6, grayscale=True, scale=1.5),
    "psm6_binarized_upscaled": OcrConfig(psm=6, grayscale=True, threshold=160, scale=1.5),
}


class TesseractOcr:
    def __init__(self, config: OcrConfig | None = None) -> None:
        self.config = config or OcrConfig()

    @classmethod
    def from_preset(cls, name: str, lang: str = "eng") -> "TesseractOcr":
        try:
            config = OCR_PRESETS[name]
        except KeyError:
            known = ", ".join(OCR_PRESETS)
            raise ValueError(f"Unknown OCR preset {name!r}; available: {known}") from None
        return cls(replace(config, lang=lang))

    def preprocess(self, image: Image.Image) -> Image.Image:
        config = self.config
        image = ImageOps.exif_transpose(image)
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        if config.scale != 1.0:
            size = (round(image.width * config.scale), round(image.height * config.scale))
            image = image.resize(size, Image.Resampling.LANCZOS)
        if config.grayscale or config.threshold is not None:
            image = ImageOps.autocontrast(image.convert("L"))
        if config.threshold is not None:
            threshold = config.threshold
            image = image.point(lambda value: 255 if value >= threshold else 0)
        return image

    def read(self, image: Image.Image) -> str:
        text: str = pytesseract.image_to_string(
            self.preprocess(image),
            lang=self.config.lang,
            config=f"--psm {self.config.psm}",
        )
        return text.strip()
