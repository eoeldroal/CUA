from __future__ import annotations

from typing import Any, Optional

from verl.tools.image_zoom_in_tool import ImageZoomInTool
from verl.tools.schemas import ToolResponse


class ARMThinkerTrainingCompatibleImageZoomInTool(ImageZoomInTool):
    """Bridge ARM-Thinker tool sessions to the training-time image_zoom_in_tool.

    ARM-Thinker creates tool instances with a response_store-based contract, while the
    OSWorld training tool expects `create(image=...)`. This adapter keeps the model-facing
    schema unchanged and resolves the backing image internally before delegating to the
    training-time tool implementation.
    """

    @staticmethod
    def _resolve_image_from_response_store(response_store: dict[str, Any] | None) -> str:
        imgs_map = {}
        if isinstance(response_store, dict):
            candidate = response_store.get("imgs_map", {})
            if isinstance(candidate, dict):
                imgs_map = candidate

        if not imgs_map:
            raise ValueError("ARM-Thinker response_store did not provide any images.")

        # Match training semantics first: the Deepeyes training pipeline always binds the
        # tool session to the original input image.
        if "original_image" in imgs_map:
            return str(imgs_map["original_image"])

        # Fallback to the most recent observation only if the original image key is absent.
        observation_items: list[tuple[int, str]] = []
        for key, value in imgs_map.items():
            if key.startswith("observation_"):
                try:
                    observation_items.append((int(key.split("_", 1)[1]), str(value)))
                except (IndexError, ValueError):
                    continue
        if observation_items:
            observation_items.sort(key=lambda item: item[0])
            return observation_items[-1][1]

        first_key = next(iter(imgs_map))
        return str(imgs_map[first_key])

    async def create(
        self,
        instance_id: Optional[str] = None,
        response_store: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> tuple[str, ToolResponse]:
        create_kwargs = dict(kwargs.get("create_kwargs", {}) or {})
        if "image" not in create_kwargs:
            store = create_kwargs.get("response_store", response_store)
            create_kwargs = {"image": self._resolve_image_from_response_store(store)}
        return await super().create(instance_id=instance_id, create_kwargs=create_kwargs)
