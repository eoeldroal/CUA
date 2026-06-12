import pytest

from verl.workers.rollout.sglang_rollout.async_sglang_server import (
    _extract_prompt_logprobs_sglang,
    _extract_skd_delta_prompt_logprobs_sglang,
    _resolve_teacher_request_contract,
)
from verl.experimental.agent_loop.teacher_prompt import TeacherLogprobRequestContract, TeacherLogprobRequestMetadata


def _top_row(start_token_id: int) -> list[tuple[float, int, str]]:
    return [
        (-float(start_token_id), start_token_id, f"tok-{start_token_id}"),
        (-float(start_token_id + 1), start_token_id + 1, f"tok-{start_token_id + 1}"),
    ]


def test_extract_prompt_logprobs_full_mode_keeps_sequence_length_contract():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (None, 10, "tok-10"),
            (-0.1, 11, "tok-11"),
            (-0.2, 12, "tok-12"),
            (-0.3, 13, "tok-13"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(21),
            _top_row(31),
            _top_row(41),
        ],
    }

    _extract_prompt_logprobs_sglang(
        meta_info=meta_info,
        num_prompt_logprobs=2,
        sequence_length=4,
        result_dict=result,
    )

    assert result["prompt_ids"] == [
        [21, 22],
        [31, 32],
        [41, 42],
        [0, 0],
    ]
    assert result["prompt_logprobs"] == [
        [-21.0, -22.0],
        [-31.0, -32.0],
        [-41.0, -42.0],
        [0.0, 0.0],
    ]


def test_extract_prompt_logprobs_delta_mode_returns_suffix_without_dummy_row():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (-0.2, 12, "tok-12"),
            (-0.3, 13, "tok-13"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(31),
            _top_row(41),
        ],
    }

    _extract_skd_delta_prompt_logprobs_sglang(
        meta_info=meta_info,
        num_prompt_logprobs=2,
        sequence_length=4,
        result_dict=result,
        prompt_logprobs_start_len=1,
    )

    assert result["prompt_ids"] == [
        [31, 32],
        [41, 42],
    ]
    assert result["prompt_logprobs"] == [
        [-31.0, -32.0],
        [-41.0, -42.0],
    ]


def test_extract_prompt_logprobs_delta_mode_validates_suffix_length():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (-0.2, 12, "tok-12"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(31),
        ],
    }

    with pytest.raises(ValueError, match="violated the exact-position contract"):
        _extract_skd_delta_prompt_logprobs_sglang(
            meta_info=meta_info,
            num_prompt_logprobs=2,
            sequence_length=4,
            result_dict=result,
            prompt_logprobs_start_len=1,
        )


def test_extract_delta_mode_accepts_expanded_start_with_explicit_expected_rows():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (None, 11, "tok-11"),
            (-0.2, 12, "tok-12"),
            (-0.3, 13, "tok-13"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(31),
            _top_row(41),
        ],
    }

    _extract_skd_delta_prompt_logprobs_sglang(
        meta_info=meta_info,
        num_prompt_logprobs=2,
        sequence_length=4,
        result_dict=result,
        prompt_logprobs_start_len=960,
        expected_logprob_rows=2,
        expected_mm_prefix_surplus=958,
    )

    assert result["prompt_ids"] == [[31, 32], [41, 42]]
    assert result["prompt_logprobs"] == [[-31.0, -32.0], [-41.0, -42.0]]


def test_extract_delta_mode_accepts_prompt_tokens_with_multimodal_surplus():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (None, 11, "tok-11"),
            (-0.2, 12, "tok-12"),
            (-0.3, 13, "tok-13"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(31),
            _top_row(41),
        ],
        # Expanded prompt token count seen by SGLang:
        # compact_prompt_tokens(start_len + expected_total_rows) = 960 + 3 = 963
        # expanded_prompt_tokens = compact_prompt_tokens + expected_mm_prefix_surplus
        "prompt_tokens": 1921,
    }

    _extract_skd_delta_prompt_logprobs_sglang(
        meta_info=meta_info,
        num_prompt_logprobs=2,
        sequence_length=5,
        result_dict=result,
        prompt_logprobs_start_len=960,
        expected_logprob_rows=2,
        expected_mm_prefix_surplus=958,
    )

    assert result["prompt_ids"] == [[31, 32], [41, 42]]
    assert result["prompt_logprobs"] == [[-31.0, -32.0], [-41.0, -42.0]]


def test_extract_delta_mode_accepts_prompt_tokens_equal_to_compact_sequence_length():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (None, 11, "tok-11"),
            (-0.2, 12, "tok-12"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(31),
        ],
        # Some runtime requests report prompt_tokens in the same coordinate space
        # as prompt_logprobs_start_len, i.e. compact full sequence length.
        "prompt_tokens": 4716,
    }

    _extract_skd_delta_prompt_logprobs_sglang(
        meta_info=meta_info,
        num_prompt_logprobs=2,
        sequence_length=4716,
        result_dict=result,
        prompt_logprobs_start_len=4714,
        expected_logprob_rows=1,
        expected_mm_prefix_surplus=1700,
    )

    assert result["prompt_ids"] == [[31, 32]]
    assert result["prompt_logprobs"] == [[-31.0, -32.0]]


def test_extract_delta_mode_runtime_regression_large_prod_case():
    expected_rows = 1455
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [(None, 11, "tok-11")] + [(-0.2, 12 + idx, f"tok-{12 + idx}") for idx in range(expected_rows)],
        "input_top_logprobs": [None] + [_top_row(31 + idx * 10) for idx in range(expected_rows)],
        "prompt_tokens": 4716,
    }

    _extract_skd_delta_prompt_logprobs_sglang(
        meta_info=meta_info,
        num_prompt_logprobs=2,
        sequence_length=3016,
        result_dict=result,
        prompt_logprobs_start_len=3260,
        expected_logprob_rows=1455,
        expected_mm_prefix_surplus=1700,
    )

    assert len(result["prompt_ids"]) == expected_rows
    assert len(result["prompt_logprobs"]) == expected_rows
    assert result["prompt_ids"][0] == [31, 32]


def test_extract_delta_mode_rejects_unexpected_extra_prefix_rows():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (None, 9, "tok-9"),
            (-0.1, 10, "tok-10"),
            (-0.2, 11, "tok-11"),
            (-0.3, 12, "tok-12"),
            (-0.4, 13, "tok-13"),
        ],
        "input_top_logprobs": [
            None,
            _top_row(11),
            _top_row(21),
            _top_row(31),
            _top_row(41),
        ],
    }

    with pytest.raises(ValueError, match="violated the exact-position contract"):
        _extract_skd_delta_prompt_logprobs_sglang(
            meta_info=meta_info,
            num_prompt_logprobs=2,
            sequence_length=4,
            result_dict=result,
            prompt_logprobs_start_len=960,
            expected_logprob_rows=2,
        )


def test_extract_delta_mode_rejects_missing_leading_placeholder():
    result: dict[str, list] = {}
    meta_info = {
        "input_token_logprobs": [
            (-0.1, 10, "tok-10"),
            (-0.2, 11, "tok-11"),
            (-0.3, 12, "tok-12"),
        ],
        "input_top_logprobs": [
            _top_row(11),
            _top_row(21),
            _top_row(31),
        ],
        "prompt_tokens": 963,
    }

    with pytest.raises(ValueError, match="expected a leading None placeholder"):
        _extract_skd_delta_prompt_logprobs_sglang(
            meta_info=meta_info,
            num_prompt_logprobs=2,
            sequence_length=4,
            result_dict=result,
            prompt_logprobs_start_len=960,
            expected_logprob_rows=2,
        )


def test_resolve_teacher_request_contract_roundtrips_dataproto_metadata():
    contract = TeacherLogprobRequestContract(
        sequence_ids=[1, 2, 3, 4, 5],
        logprob_start_len=9,
        expected_logprob_rows=2,
        expected_mm_prefix_surplus=7,
        logical_prompt_length=10,
        server_prompt_length=3,
        response_length=2,
    )

    restored, start_len, expected_rows, surplus = _resolve_teacher_request_contract(
        contract.to_dataproto(),
        prompt_ids=[1, 2, 3, 4, 5],
        prompt_logprobs_start_len=None,
        prompt_logprobs_expected_len=None,
        expected_mm_prefix_surplus=None,
    )

    assert restored is not None
    assert start_len == 9
    assert expected_rows == 2
    assert surplus == 7
    assert restored.logical_prompt_length == 10
    assert restored.sequence_length == 5


def test_resolve_teacher_request_contract_rejects_sequence_length_divergence():
    contract = TeacherLogprobRequestContract(
        sequence_ids=[1, 2, 3, 4, 5],
        logprob_start_len=9,
        expected_logprob_rows=2,
        expected_mm_prefix_surplus=7,
        logical_prompt_length=10,
        server_prompt_length=3,
        response_length=2,
    )

    with pytest.raises(ValueError, match="sequence length diverged"):
        _resolve_teacher_request_contract(
            contract.to_dataproto(),
            prompt_ids=[1, 2, 3, 9],
            prompt_logprobs_start_len=9,
            prompt_logprobs_expected_len=2,
            expected_mm_prefix_surplus=7,
        )
