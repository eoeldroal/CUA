import logging
import os
from math import ceil, floor
from typing import Any, Optional
from uuid import uuid4

from qwen_vl_utils import fetch_image

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ImageZoomInTool(BaseTool):
    """Benchmark-local zoom tool using absolute pixel coordinates on original_image."""

    MIN_DIMENSION = 28

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict = {}

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    def _validate_bbox(self, left: float, top: float, right: float, bottom: float) -> bool:
        try:
            if not (left < right and top < bottom):
                return False
            width = right - left
            height = bottom - top
            if min(width, height) == 0:
                return False
            if max(width, height) / min(width, height) > 100:
                return False
            return True
        except Exception:
            return False

    def _maybe_resize_bbox(
        self, bbox_2d: list[float], image_width: int, image_height: int
    ) -> Optional[list[int]]:
        left, top, right, bottom = bbox_2d
        left = max(0.0, float(left))
        top = max(0.0, float(top))
        right = min(float(image_width), float(right))
        bottom = min(float(image_height), float(bottom))

        if not self._validate_bbox(left, top, right, bottom):
            return None

        width = right - left
        height = bottom - top
        current_bbox: list[float] = [left, top, right, bottom]

        if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0
            min_dim = min(width, height)
            if min_dim == 0:
                return None

            ratio = self.MIN_DIMENSION / min_dim
            target_width = width * ratio
            target_height = height * ratio

            if target_width > image_width:
                scale = image_width / target_width
                target_width = image_width
                target_height *= scale
            if target_height > image_height:
                scale = image_height / target_height
                target_height = image_height
                target_width *= scale

            new_left = center_x - target_width / 2.0
            new_top = center_y - target_height / 2.0
            if new_left < 0:
                new_left = 0
            if new_top < 0:
                new_top = 0
            if new_left + target_width > image_width:
                new_left = image_width - target_width
            if new_top + target_height > image_height:
                new_top = image_height - target_height

            current_bbox = [
                floor(new_left),
                floor(new_top),
                ceil(new_left + target_width),
                ceil(new_top + target_height),
            ]

        final_left, final_top, final_right, final_bottom = current_bbox
        if not self._validate_bbox(final_left, final_top, final_right, final_bottom):
            return None

        final_width = floor(final_right) - floor(final_left)
        final_height = floor(final_bottom) - floor(final_top)
        if final_width < self.MIN_DIMENSION or final_height < self.MIN_DIMENSION:
            return None
        return [floor(final_left), floor(final_top), ceil(final_right), ceil(final_bottom)]

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())

        create_kwargs = kwargs.get("create_kwargs", {})
        if create_kwargs:
            kwargs.update(create_kwargs)

        image = kwargs.get("image")
        if image is None:
            raise ValueError("Missing required 'image' parameter in kwargs")

        img = fetch_image({"image": image})
        self._instance_dict[instance_id] = {"image": img}
        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        bbox_2d = parameters.get("bbox_2d")
        label = parameters.get("label", "")
        if not bbox_2d or len(bbox_2d) != 4:
            return (
                ToolResponse(text="Error: bbox_2d parameter is missing or not a list of 4 numbers."),
                -0.05,
                {"success": False},
            )

        image = self._instance_dict[instance_id]["image"]
        image_width, image_height = image.size

        try:
            resized_bbox = self._maybe_resize_bbox(
                bbox_2d, image_width=image_width, image_height=image_height
            )
            if resized_bbox is None:
                error_msg = (
                    f"Error: The specified bounding box {bbox_2d} is invalid or results in a crop smaller than "
                    f"the minimum size of {self.MIN_DIMENSION}x{self.MIN_DIMENSION}."
                )
                return ToolResponse(text=error_msg), -0.05, {"success": False}
            cropped_image = image.crop(resized_bbox)
        except Exception as e:
            logger.error(f"Error processing image zoom-in: {e}")
            return ToolResponse(text=f"Error processing image zoom-in: {e}"), -0.05, {"success": False}

        response_text = f"Zoomed in on the image to the region {bbox_2d}."
        if label:
            response_text = f"Zoomed in on the image to the region {bbox_2d} with label {label}."

        return ToolResponse(image=[cropped_image], text=response_text), 0.0, {"success": True}

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
