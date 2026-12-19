"""Runtime selection for the traditional recognition pipeline.

GPU mode uses OpenCL CV and DirectML OCR. Hybrid keeps small-ROI CV and
geometry on CPU, uses OpenCL for full-area enemy-HP candidate preparation,
and DirectML for OCR. Required GPU capabilities are checked before startup.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class RecognitionBackend:
    name: str
    ocr_backend: str
    device: str

    @property
    def is_gpu(self) -> bool:
        return self.name == "gpu"

    @property
    def requires_gpu_ocr(self) -> bool:
        return self.name in {"gpu", "hybrid"}

    @property
    def enemy_hp_backend(self) -> str:
        return self.name

    @classmethod
    def create(cls, name: str = "cpu") -> "RecognitionBackend":
        if name not in {"cpu", "gpu", "hybrid"}:
            raise ValueError(f"不支持的识别运行模式：{name}")
        if name == "cpu":
            cv2.ocl.setUseOpenCL(False)
            return cls("cpu", "cpu", "CPU")

        cv2.ocl.setUseOpenCL(True)
        device = cv2.ocl.Device.getDefault()
        if (not device.available() or not (device.type() & cv2.ocl.Device_TYPE_GPU)
                or not cv2.ocl.useOpenCL()):
            raise RuntimeError("GPU识别模式需要可用的 OpenCL GPU（未检测到）")
        device_name = f"{device.vendorName()} {device.name()}"
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("GPU识别模式需要 DirectML OCR provider")
        return cls(name, "directml", device_name)

    def mat(self, image):
        """Upload a frame to the selected CV device."""
        if not self.is_gpu or isinstance(image, cv2.UMat):
            return image
        return cv2.UMat(image)

    def cvt_color(self, image, code, *, keep_device=False):
        result = cv2.cvtColor(self.mat(image), code)
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def in_range(self, image, lower, upper, *, keep_device=False):
        result = cv2.inRange(self.mat(image), lower, upper)
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def threshold(self, image, threshold, max_value, operation,
                  *, keep_device=False):
        _, result = cv2.threshold(self.mat(image), threshold, max_value, operation)
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def compare(self, image, value, operation):
        result = cv2.compare(self.mat(image), value, operation)
        return result.get() if self.is_gpu else result

    def bitwise_or(self, first, second, *, keep_device=False):
        result = cv2.bitwise_or(self.mat(first), self.mat(second))
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def morphology(self, image, operation, kernel, *, keep_device=False):
        result = cv2.morphologyEx(self.mat(image), operation, self.mat(kernel))
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def gaussian_blur(self, image, kernel_size, sigma, *, keep_device=False):
        result = cv2.GaussianBlur(self.mat(image), kernel_size, sigma)
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def match_template(self, image, template, method):
        result = cv2.matchTemplate(self.mat(image), self.mat(template), method)
        return result.get() if self.is_gpu else result

    def match_template_mask(self, image, template, method, threshold):
        """Return template scores and a threshold mask from the selected backend."""
        scores = cv2.matchTemplate(self.mat(image), self.mat(template), method)
        mask = self.compare(scores, threshold, cv2.CMP_GE)
        if self.is_gpu:
            return scores.get(), mask
        return scores, mask

    def normalized_histogram(self, image, channels, bins, ranges):
        histogram = cv2.calcHist([self.mat(image)], channels, None, bins, ranges)
        histogram = cv2.normalize(histogram, histogram, 0, 1, cv2.NORM_MINMAX)
        return histogram.get() if self.is_gpu else histogram

    def resize(self, image, size=None, interpolation=cv2.INTER_LINEAR,
               *, fx=1.0, fy=1.0, keep_device=False):
        result = cv2.resize(self.mat(image), size, fx=fx, fy=fy,
                            interpolation=interpolation)
        if self.is_gpu and keep_device:
            return result
        return result.get() if self.is_gpu else result

    def warp_affine(self, image, matrix, size, flags=cv2.INTER_LINEAR):
        result = cv2.warpAffine(self.mat(image), matrix, size, flags=flags)
        return result.get() if self.is_gpu else result

    def connected_components(self, image, connectivity=8):
        # OpenCV's UMat support for connectedComponentsWithStats is not a
        # reliable device implementation. Make the host boundary explicit;
        # callers must not mistake this labeling stage for GPU execution.
        host = image.get() if isinstance(image, cv2.UMat) else image
        return cv2.connectedComponentsWithStats(host, connectivity)

    def hough_circles(self, image, method, dp, min_distance, **kwargs):
        # HoughCircles has no verified OpenCL implementation. Keep the CPU
        # boundary explicit. Current GPU callers already receive a host array
        # from gaussian_blur; the conversion below is defensive for UMat input.
        # Passing UMat directly only changes the output container and can make
        # callers fail when indexing the returned UMat.
        host = image.get() if isinstance(image, cv2.UMat) else image
        return cv2.HoughCircles(host, method, dp, min_distance, **kwargs)

__all__ = ["RecognitionBackend"]
