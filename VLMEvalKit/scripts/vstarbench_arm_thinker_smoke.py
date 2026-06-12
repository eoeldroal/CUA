import argparse
import json
import sys

sys.path.insert(0, "/NHNHOME/OSWorld/VLMEvalKit")

from vlmeval.api.arm_thinker import ARM_thinker
from vlmeval.dataset.image_mcq import ImageMCQDataset
from vlmeval.utils.matching_util import can_infer


DEFAULT_AGENT_REPO = "/NHNHOME/OSWorld/external/ARM-Thinker"
DEFAULT_TOOL_CONFIG = "/NHNHOME/OSWorld/VLMEvalKit/image_zoom_in_tool_benchmark.yaml"
DEFAULT_MODEL = "/NHNHOME/OSWorld/checkpoints/Qwen3-VL-2B-Thinking"
DEFAULT_API_BASE = "http://127.0.0.1:30000/v1/chat/completions"
DEFAULT_DATASET = "VStarBench"
DEFAULT_EXTRA_PT = (
    "\n\n**Important Requirement:**\n"
    "The given image is `original_image`. You must output your reasoning inside "
    "`<think>...</think>`. After reasoning, either output the final answer within "
    "`<answer>...</answer>` or call a tool within `<tool_call>...</tool_call>`. "
    "Only one tool call is allowed per turn. Every `bbox_2d` must use absolute "
    "pixel coordinates on `original_image`."
)
FORCE_TOOL_PROMPT = (
    "\nYou must call `image_zoom_in_tool` at least once before giving the final answer. "
    "The provided image is `original_image`."
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=2)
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
    parser.add_argument("--force-tool-call", action="store_true")
    return parser


def build_model(args):
    return ARM_thinker(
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


def main():
    args = build_parser().parse_args()
    dataset = ImageMCQDataset(args.dataset)
    model = build_model(args)
    results = []

    end = min(args.start + args.count, len(dataset.data))
    for idx in range(args.start, end):
        row = dataset.data.iloc[idx]
        msgs = dataset.build_prompt(row)
        image_path = msgs[0]["value"]
        query = msgs[-1]["value"]
        if args.force_tool_call:
            query += FORCE_TOOL_PROMPT

        result = model.generate(
            [
                {"type": "image", "value": image_path},
                {"type": "text", "value": query},
            ],
            dataset=args.dataset,
        )
        prediction = result["prediction"]
        choices = {
            cand: row[cand]
            for cand in ["A", "B", "C", "D", "E"]
            if cand in row and str(row[cand]) != "nan"
        }
        inferred = can_infer(prediction, choices)
        results.append(
            {
                "index": int(row["index"]) if hasattr(row["index"], "item") else row["index"],
                "question": row["question"],
                "answer": row["answer"],
                "choices": choices,
                "image": image_path,
                "tool_call_count": result.get("extra_records", {}).get("tool_call_count"),
                "inferred_option": inferred,
                "prediction": prediction,
            }
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
