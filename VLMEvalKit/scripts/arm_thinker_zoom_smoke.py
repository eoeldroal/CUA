import argparse
import json
import sys

sys.path.insert(0, "/NHNHOME/OSWorld/VLMEvalKit")

from vlmeval.api.arm_thinker import ARM_thinker


DEFAULT_IMAGE = (
    "/NHNHOME/OSWorld/WebOSWorld/webgym_rl/teacher_fewshot/"
    "prozilla_task_B_22_minimal/images/a003_u002_00.png"
)
DEFAULT_AGENT_REPO = "/NHNHOME/OSWorld/external/ARM-Thinker"
DEFAULT_TOOL_CONFIG = "/NHNHOME/OSWorld/VLMEvalKit/image_zoom_in_tool_benchmark.yaml"
DEFAULT_MODEL = "/NHNHOME/OSWorld/checkpoints/Qwen3-VL-2B-Thinking"
DEFAULT_API_BASE = "http://127.0.0.1:30000/v1/chat/completions"
DEFAULT_DATASET = "ARM_THINKER_ZOOM_SMOKE"
DEFAULT_QUERY = (
    "You must call image_zoom_in_tool at least once before giving the final answer. "
    "The provided image is original_image. Every bbox_2d must use absolute pixel "
    "coordinates on original_image. Inspect the screenshot and answer with one short "
    "sentence describing what the page is mainly about."
)
DEFAULT_EXTRA_PT = (
    "\n\n**Important Requirement:**\n"
    "The given image is `original_image`. You must output your reasoning inside "
    "`<think>...</think>`. After reasoning, either output the final answer within "
    "`<answer>...</answer>` or call a tool within `<tool_call>...</tool_call>`. "
    "You must call a tool at least once in this smoke test, and only one tool per turn. "
    "Every `bbox_2d` must use absolute pixel coordinates on `original_image`."
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--agent-repo-root", default=DEFAULT_AGENT_REPO)
    parser.add_argument("--tool-config-path", default=DEFAULT_TOOL_CONFIG)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-round", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=300)
    return parser


def main():
    args = build_parser().parse_args()

    model = ARM_thinker(
        mode="agent",
        agent_repo_root=args.agent_repo_root,
        model=args.model,
        api_base=args.api_base,
        key=args.api_key,
        retry=1,
        timeout=args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_round=args.max_round,
        max_tool_response_length=4096,
        tool_config_path=args.tool_config_path,
        use_role_tool=False,
        system_template_type="CommonSystemTemplate",
        extra_pt=DEFAULT_EXTRA_PT,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        verbose=True,
    )

    message = [
        {"type": "image", "value": args.image},
        {"type": "text", "value": args.query},
    ]
    result = model.generate(message, dataset=args.dataset)
    print("\n=== SMOKE RESULT ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
