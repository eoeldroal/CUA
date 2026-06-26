좋아. 구현 계획은 **기존 fully_async 구조를 유지하고 HPT만 얇게 끼우는 방향**이 맞습니다. 새 trainer/SFT engine을 만들지 않고, 현재 `RolloutSample -> MessageQueue -> assemble_batch -> actor update` 흐름을 그대로 씁니다.

이 문서는 `WebOSWorld/reference/async_hpt_implementation_spec (1).md`의 알고리즘 명세를 반복하는 문서가 아니라, 현재 veRL 코드베이스에 맞춘 구현 계획과 실제 진행 상태를 추적하는 문서입니다. 알고리즘 배경과 수식은 reference spec과 HPT 논문을 우선 보고, 여기서는 코드 계약, 수정 위치, 단계별 구현 상태를 source of truth로 둡니다.

**기본 원칙**

HPT는 feature flag로 넣습니다. 예를 들면 `async_hpt.enabled=false`가 기본이고, 켜졌을 때만 fully async path가 바뀌게 합니다. 기존 RL run이 깨지면 안 됩니다.

핵심 단위는 계속 `RolloutSample`입니다. active path에서는 `gen_batch_size=1`, `rollout.n=8`이라 `RolloutSample` 하나가 “한 prompt의 n개 rollout group”에 해당합니다. 이 단위를 유지하는 게 코드베이스 기조에 가장 잘 맞습니다.

HPT는 기존 fully async pipeline의 queue 앞뒤에 얇은 역할을 하나씩 추가하는 형태로 둡니다.

```text
async_hpt.enabled=false:
  Rollouter -> MessageQueue -> assemble_batch_from_rollout_samples -> Trainer / actor update

async_hpt.enabled=true:
  Rollouter -> HptRolloutGate -> MessageQueue -> HptBatchAssembler -> Trainer / actor update
```

`HptRolloutGate`는 queue put 전에 RL/SFT route를 확정합니다. `HptBatchAssembler`는 queue get 후 route가 확정된 `RolloutSample`들을 actor가 소비할 수 있는 mixed `DataProto` batch로 변환합니다. `MessageQueue`는 HPT를 알 필요가 없고, 계속 pickled `RolloutSample`만 보관하는 단순 FIFO로 유지합니다.

**veRL 계약과 구현 철학**

이 구현에서 가장 중요한 제약은 HPT 알고리즘 자체보다 veRL의 batch contract입니다. HPT가 들어가더라도 actor가 보는 최종 입력은 기존 PPO/GRPO와 같은 `DataProto`여야 합니다. 이 계약은 편의상 맞추는 권장 사항이 아니라, actor forward/loss/worker dispatch가 전제로 삼는 hard invariant입니다. HPT 경로는 이 invariant를 완화하지 않고, 위반 시 silent fallback이 아니라 fail closed해야 합니다.

1. 시퀀스의 canonical 표현은 token id tensor입니다. `τ* = image + token fixed sequence`라는 개념은 맞지만, 구현상 이미지를 Python 객체로 token sequence 안에 끼워 넣지 않습니다. 최종적으로는 `prompt_ids`, `response_ids`, `response_mask`와 별도 `multi_modal_data`/`multi_modal_inputs`로 내려와야 합니다.
2. 이미지/스크린샷은 processor가 만든 image placeholder token ids와 `multi_modal_inputs`가 서로 맞아야 합니다. 따라서 `τ*` materializer는 기존 rollout materializer와 같은 방식으로 multimodal row를 만들어야 합니다.
3. `DataProto.batch`는 `TensorDict`이고 모든 tensor는 같은 batch dim을 가져야 합니다. `DataProto.non_tensor_batch`는 key마다 `np.ndarray`이고 길이가 batch size와 같아야 합니다.
4. RL row와 SFT row를 `DataProto.concat()`하려면 tensor key와 non-tensor key가 사실상 같아야 합니다. SFT에 의미 없는 값은 dummy/default로 채워 schema를 통일합니다. 다만 `rm_scores`는 기존 GRPO advantage를 재사용하기 위한 pseudo reward field이므로 SFT에서 단순 0 dummy로 두지 않습니다.
5. HPT custom aggregation은 DP/microbatch scaling을 기존 `agg_loss()`와 같은 원칙으로 맞춰야 합니다. local microbatch 평균이 아니라 actor update 전체의 `B_eff` 기준으로 scale해야 합니다.
6. padding row는 HPT-aware여야 합니다. 기존 padding은 `response_mask`, `rm_scores`, `rollout_log_probs`만 0으로 만들 수 있으므로, HPT field의 weight/denominator 처리도 함께 0 또는 neutral 값으로 맞춰야 합니다.

`DataProto` hard invariant는 구현 전반에서 명시적으로 검증합니다.

```python
DataProto invariant:
  - batch is TensorDict or None
  - every tensor in batch has identical dim0
  - non_tensor_batch values are np.ndarray
  - every non_tensor_batch value has len == batch_size
  - tensor keys and non-tensor keys do not overlap before to_tensordict()
  - rows remain aligned across batch and non_tensor_batch after repeat/select/concat
  - RL/SFT mixed concat sees the same effective schema
  - actor-loss routing fields live in batch tensors, not only in metadata
  - every loss-visible tensor field is explicitly selected before to_padded_tensor()/loss dispatch
  - multi_modal_inputs is per-row object metadata whose image payload matches placeholder token ids
```

따라서 HPT 구현은 `DataProto`를 "마지막에 대충 맞추는 포맷"으로 취급하면 안 됩니다. `τ*` materializer, schema normalizer, padding helper, loss field selection은 모두 이 invariant를 먼저 만족시키는 단계로 설계합니다. 특히 `hpt_is_sft`, `hpt_seq_weight`, `hpt_length_divisor`, `hpt_loss_denominator`처럼 actor loss에 직접 쓰이는 값은 `non_tensor_batch`나 `RolloutSample` metadata에만 있으면 안 되고, `DataProto.batch` tensor field로 존재해야 합니다. 또한 `ppo_loss()`가 `data.select(...).to_padded_tensor()`로 field를 좁히므로, 이런 HPT field는 `losses.py`의 select 목록에도 명시적으로 포함되어야 합니다.

**1단계: HPT config 계약 추가**

현재 상태: **HPT v1 골격 구현과 real smoke 검증은 50-row mixed run까지 진행**되었습니다. `τ*` payload/store와 `AgentLoopOutput` adapter, rollouter-side `HptRolloutGate`, trainer-side `HptBatchAssembler`, GRPO advantage 재사용 검증, HPT actor loss wrapper, branch-aware old-logprob/correction/staleness, unified prompt-level HPT parquet, smoke `τ*` 변환, offline HPT replay, 최소 monitoring, tiny real HPT smoke launcher가 들어갔습니다. 첫 tiny real run에서는 trainer-side SFT materialization까지 도달했고, Qwen reasoning/tool-call chat template split 오류와 processor-expanded multimodal tokenization 불일치를 fail-closed로 발견했습니다. 이 오류는 `HptTauToAgentLoopOutputAdapter`의 safe assistant target split, full-template reconstruction validation, processor 기반 multimodal tokenization 경로로 수정했습니다. 이후 50-row smoke에서는 18개 SFT route, 32개 missing-tau RL fallback, HPT loss metric visibility, actor backward/update, checkpoint save까지 확인했습니다. 현재 남은 핵심 확인은 sample budget clean stop, overlong `τ*` response budget guard, RL branch가 실제 non-zero advantage를 갖는 mixed-success prompt smoke입니다.

새 config block을 둡니다.

```yaml
async_hpt:
  enabled: false
  gamma: 0.0
  beta: 1.0
  alpha: 1.0
  loss_aggregation: prompt_equal
  rl_old_logprob_source: rollout
  tau_dataset_path: null
  success_score_key: web_osgym_env_reward_score
  success_threshold: 0.0
  k_max: null
  fail_on_missing_tau: false
```

`loss_aggregation`은 HPT policy loss 전용 설정입니다. 기존 `actor_rollout_ref.actor.loss_agg_mode`에 `prompt_equal`을 추가하지 않습니다. 그 필드는 veRL의 generic actor/critic/entropy/KL aggregation 계약이고, 현재 `agg_loss()`는 `loss_mat`과 `loss_mask`만으로 token/sequence 평균을 계산합니다. HPT의 prompt-equal 집계는 `hpt_seq_weight`, `hpt_length_divisor`, `hpt_loss_denominator`, RL group size, SFT singleton 여부가 필요하므로 generic `loss_agg_mode`의 한 선택지로 자연스럽게 들어가지 않습니다.

따라서 HPT enabled일 때는 config validation을 엄격히 둡니다.

```text
async_hpt.enabled == true:
  algorithm.adv_estimator == grpo
  algorithm.norm_adv_by_std_in_grpo == false
  actor_rollout_ref.actor.policy_loss.loss_mode is a supported base policy objective
  async_hpt.loss_aggregation == prompt_equal
  async_hpt.rl_old_logprob_source == rollout
  async_hpt.tau_dataset_path is not null
  actor_rollout_ref.rollout.calculate_log_probs == true
  algorithm.rollout_correction.bypass_mode == false
  algorithm.rollout_correction.rollout_is == null
  algorithm.rollout_correction.rollout_rs == null
```

여기서 `algorithm.adv_estimator=grpo`와 `actor_rollout_ref.actor.policy_loss.loss_mode=vanilla`는 서로 다른 층위입니다. `grpo`는 reward를 group-relative advantage로 바꾸는 estimator이고, `vanilla`는 veRL에 원래 등록되어 있는 PPO-style clipped policy objective입니다. 따라서 HPT v1의 RL branch는 "GRPO advantage + vanilla policy objective" 조합으로 시작합니다. `actor_rollout_ref.actor.policy_loss.loss_mode=grpo` 같은 설정은 잘못된 층위이므로 validation에서 막습니다.

`actor_rollout_ref.actor.policy_loss.loss_mode`는 HPT 전용 값으로 바꾸지 않습니다. 이 필드는 계속 `vanilla`, `cispo`, `gspo` 같은 base actor policy objective를 고르는 자리입니다. HPT는 그 위에서 RL/SFT mixed batch, SFT detach-reference, branch-aware correction exclusion, prompt-equal aggregation을 처리하는 wrapper입니다. v1 구현은 HPT token-objective adapter가 준비된 `vanilla`만 허용하고, CISPO/GSPO는 해당 adapter가 생긴 뒤 fail-closed whitelist에 추가합니다.

`actor_rollout_ref.actor.loss_agg_mode`는 기존 veRL 호환 필드로 남겨 두되, HPT wrapper가 policy loss scalar를 만들 때는 사용하지 않습니다. 이건 조용히 무시하는 게 아니라, HPT loss가 별도 aggregation contract를 가진다는 명시적 분리입니다. entropy/KL/critic 같은 기존 경로에 `prompt_equal` 의미가 전파되지 않게 하기 위한 선택입니다.

`strict_single_theta_gen`은 v1 config로 노출하지 않습니다. HPT trajectory scheduler는 prompt-level `RolloutSample` 계약을 유지하되, 내부에서는 trajectory-level scheduling과 accumulator로 group 내부 attempt를 관리합니다. `partial_rollout=True` recovery를 사용할 때 `min_global_steps`/`max_global_steps` span은 진단 지표로 관찰하지만, HPT v1의 사용자-facing knob로 두지 않습니다. group 내부 version span이 실제 품질 문제를 만들면 그때 내부 invariant나 drop policy로 승격합니다.

`fail_on_missing_tau=false`가 기본입니다. SFT route가 선택되었는데 `prompt_uid`에 대응하는 `τ*`가 없으면 콘솔과 metric에 기록하고, 이미 생성된 RL rollout group으로 fallback합니다. 이 경우 `hpt/missing_tau_count`를 증가시키고 해당 sample은 SFT가 아니라 RL route로 queue에 넣습니다. 조용히 성공한 것처럼 처리하지는 않지만, 초안 실행에서 τ* coverage가 완벽하지 않다는 이유만으로 전체 run을 중단하지도 않습니다.

**구현 완료 사항**

아래는 실제 코드에 반영되었습니다.

- [hpt_config.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_config.py:12): `AsyncHptConfig` Pydantic 모델과 `validate_async_hpt_config()` 추가
- [fully_async_main.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_main.py:207): fully async entrypoint에서 Ray component 초기화 전에 HPT config validation 호출
- [fully_async_ppo_trainer.yaml](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/config/fully_async_ppo_trainer.yaml:28): `async_hpt` 기본 block 추가, 기본값은 `enabled: False`
- [fully_async_ppo_megatron_trainer.yaml](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/config/fully_async_ppo_megatron_trainer.yaml:28): megatron fully async config에도 동일 block 추가
- [test_async_hpt_config.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_config.py:1): HPT v1 config validation 테스트 추가. 단순 validation 함수뿐 아니라 `fully_async_main.main.__wrapped__()`를 호출해 invalid HPT config가 `auto_set_device`/`run_ppo` 이전에 fail-fast 되는지, valid config가 `FullyAsyncTaskRunner`로 `run_ppo`까지 전달되는지도 검증합니다.

현재 validation은 `async_hpt.enabled=false`에서는 no-op입니다. `async_hpt.enabled=true`에서는 다음 조합을 fail-closed로 막습니다.

- `tau_dataset_path` 누락
- `algorithm.adv_estimator != grpo`
- `algorithm.norm_adv_by_std_in_grpo != false`
- `actor_rollout_ref.actor.policy_loss.loss_mode=grpo`처럼 advantage estimator와 policy objective 층위를 혼동한 설정
- v1 whitelist 밖의 base policy objective. 현재는 `vanilla`만 허용
- `actor_rollout_ref.rollout.calculate_log_probs != true`
- `algorithm.rollout_correction.bypass_mode != false`
- `algorithm.rollout_correction.rollout_is != null`
- `algorithm.rollout_correction.rollout_rs != null`
- `async_hpt.loss_aggregation != prompt_equal`
- `async_hpt.rl_old_logprob_source != rollout`

검증한 명령은 다음입니다.

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest tests/experimental/fully_async_policy/test_async_hpt_config.py -q
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m py_compile \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  verl/experimental/fully_async_policy/hpt_config.py \
  verl/experimental/fully_async_policy/fully_async_main.py
bash -n WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh
```

주의: 이 단계는 gate, `τ*` materializer, `DataProto` schema normalizer, actor-loss wrapper를 아직 구현하지 않습니다. 현재 구현된 것은 HPT를 켰을 때 잘못된 실행 조합을 초기에 차단하는 config 계약입니다.

**2단계: `τ*` 데이터 로더와 AgentLoopOutput adapter**

가장 먼저 필요한 건 gold trajectory dataset입니다. 이건 단순 answer token이 아니라 우리가 정리한 fixed multimodal trajectory입니다. 다만 저장 포맷은 최대한 작게 둡니다.

초기 1~7단계 구현은 `tau_dataset_path`가 `prompt_uid`, `messages` column을 가진 별도 `τ*` parquet를 가리키는 형태로 안정화했습니다. 이 방식은 빠르게 adapter/gate/assembler 계약을 고정하는 데는 충분했지만, RL prompt parquet와 `τ*` parquet가 따로 움직이므로 `prompt_uid` coverage를 운영자가 계속 맞춰야 했습니다. 이후 unified dataset 단계에서는 이를 **하나의 prompt-level HPT parquet**로 정리하고, `tau_messages` JSON string column을 optional supervision source로 사용합니다.

8단계 목표 parquet의 source of truth는 prompt 1개당 한 row입니다.

```python
{
  "prompt_uid": "...",
  "prompt": [...],              # RL rollout initial prompt, existing RLHFDataset input
  "tau_messages": [             # optional/nullable tau* transcript
    {"role": "system", "content": "..."},
    {"role": "user", "content": ...},
    {"role": "assistant", "content": ...},
    {"role": "tool", "content": ...},
    ...
  ],
}
```

`system` prompt도 `tau_messages` 안에 저장하고, per-row `format`, tokenized cache, 별도 `tau_id`는 v1에서 생략합니다. `prompt_uid`는 RL 입력 parquet의 HPT lookup key와 정확히 같아야 합니다. 8단계 이후에는 RL 입력 parquet와 `τ*` parquet를 따로 맞추는 대신, 같은 row의 `prompt_uid`와 `tau_messages`가 그 관계를 표현합니다. `tau_messages`는 optional/nullable입니다. 값이 없으면 해당 prompt는 `τ*` coverage가 없는 것으로 보고, SFT route가 선택되더라도 기존 합의처럼 콘솔 warning/metric을 남긴 뒤 generated RL rollout group으로 fallback합니다. 나중에 한 prompt에 여러 teacher demo를 쓰고 싶을 때만 `demo_id` 같은 보조 key를 추가합니다. 기존 veRL 학습용 `uid`와 혼동하지 않기 위해, HPT v1에서는 prompt-level source id를 계속 별도 `prompt_uid` column으로 둡니다.

여기서 “image + token fixed sequence”는 저장 개념이지 actor 입력 형식이 아닙니다. actor 입력에서는 image placeholder token ids와 `multi_modal_inputs`가 processor 기준으로 정합해야 합니다. 따라서 HPT v1은 `DataProto`를 밑바닥부터 새로 만드는 materializer를 크게 만들지 않습니다. 대신 `τ* messages`를 기존 rollout이 끝난 뒤의 중간 산출물인 `AgentLoopOutput`과 같은 계약으로 바꾸고, 기존 `AgentLoopOutputMaterializerMixin` 경로가 padding, `multi_modal_inputs`, `position_ids`, 최종 `DataProto` 생성을 맡게 합니다.

adapter의 핵심 변환은 단순합니다.

```text
messages
  -> role-aware tokenization
  -> prompt_ids / response_ids split
  -> response_mask
  -> multi_modal_data
  -> AgentLoopOutput
  -> existing AgentLoopOutputMaterializerMixin
  -> multi_modal_inputs / position_ids
  -> DataProto row
```

split 규칙은 rollout convention과 맞춥니다. 첫 supervised assistant message 이전까지는 `prompt_ids`입니다. 첫 assistant target부터 마지막 trajectory token까지는 `response_ids`입니다. `response_ids` 안에서 assistant/action token은 `response_mask=1`, tool result/user observation/system-like context/padding token은 `response_mask=0`입니다. 즉 observation image/text는 조건부 context이고, loss target은 assistant가 생성해야 하는 action/token 구간뿐입니다.

이미지는 parquet에 processor output으로 저장하지 않고 image ref 또는 message content 안의 image entry로 저장합니다. adapter는 이미지 payload를 `AgentLoopOutput.multi_modal_data`에 보존하고, 기존 materializer가 processor를 호출해 `multi_modal_inputs`, `image_grid_thw`, `pixel_values`, `position_ids`를 재생성합니다. 이미지 수, placeholder token 수, `image_grid_thw`/`pixel_values`, `position_ids`, `response_mask` 길이가 서로 맞지 않으면 학습 가능한 SFT row가 아니라 materialization failure로 봅니다.

SFT payload는 queue에 무거운 tensor를 싣지 않고 최소 정보만 싣습니다.

```python
HptSftPayload(
  prompt_uid=...,
  messages=...,
)
```

그리고 trainer-side assembly에서 `messages`를 먼저 `AgentLoopOutput`으로 바꾼 뒤 기존 materializer를 통해 `DataProto`로 materialize합니다. 이렇게 하면 rollouter가 거대한 multimodal tensor를 queue에 직접 싣지 않아도 되고, 저장 데이터도 직관적인 trajectory transcript로 유지됩니다. 또한 padding, `input_ids`, `attention_mask`, `multi_modal_inputs`, `position_ids` 계산은 기존 fully async rollout materialization 경로와 최대한 동일하게 유지됩니다.

이 단계의 구현 범위는 `τ*` dataset record validation, duplicate `prompt_uid` 차단, `HptSftPayload` 정의, 그리고 `HptSftPayload -> AgentLoopOutput` adapter까지입니다. RL/SFT mixed concat을 위한 dummy `rollout_log_probs`, SFT pseudo `rm_scores`, `hpt_*` tensor field, padding neutralization은 다음 단계의 `HptBatchAssembler`와 schema normalizer 책임입니다.

adapter가 만드는 `AgentLoopOutput`은 아래 invariant를 만족해야 합니다.

```text
AgentLoopOutput invariant:
  - prompt_ids는 첫 supervised assistant target 이전 context token
  - response_ids는 첫 supervised assistant target부터 마지막 trajectory token
  - len(response_ids) == len(response_mask)
  - assistant token은 response_mask=1
  - user/tool/system/observation token은 response_mask=0
  - response_mask.sum() > 0
  - response_logprobs is None
  - reward_score is None
  - multi_modal_data는 tau_messages 안의 이미지/비디오 payload를 보존
```

`reward_score=None`으로 두는 이유는 이 adapter가 SFT pseudo reward를 결정하지 않기 때문입니다. SFT의 `rm_scores.sum() == beta` 처리는 기존 GRPO advantage 경로와 mixed schema를 동시에 아는 `HptBatchAssembler`에서 수행합니다. 이렇게 해야 `τ*` adapter는 "저장 trajectory를 rollout output 계약으로 바꾸는 일"만 맡고, 학습 가중치와 loss-visible field는 assembler가 한 곳에서 관리합니다.

**구현 완료 사항**

아래는 실제 코드에 반영되었습니다.

- [hpt_payload.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_payload.py:16): `HptSftPayload` Pydantic 모델 추가. `prompt_uid` 공백/빈 값, 허용되지 않는 role, content 누락, assistant target 부재를 fail-closed로 막습니다.
- [hpt_payload.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_payload.py:52): `HptTauStore` 추가. 현재 구현은 parquet에서 `prompt_uid`와 `tau_messages`를 읽고, `tau_messages`가 JSON string이면 decode합니다. null/empty tau는 missing tau로 제외하고, 중복 `prompt_uid`는 ambiguous `τ*`로 보고 즉시 에러를 냅니다.
- [hpt_payload.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_payload.py:148): `HptTauToAgentLoopOutputAdapter` 추가. `messages`를 role-aware tokenization으로 `prompt_ids`, `response_ids`, `response_mask`, `multi_modal_data`를 가진 `AgentLoopOutput`으로 바꿉니다. Qwen reasoning/tool-call template처럼 `add_generation_prompt=True`가 빈 `<think></think>` scaffold를 넣어 완전 prefix가 깨지는 경우에는 safe common-prefix split만 허용하고, 최종적으로 `prompt_ids + response_ids`가 모델 chat template의 full tokenization과 정확히 같은지 검증합니다.
- [test_async_hpt_tau_adapter.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py:1): adapter와 store의 실질 동작 테스트 추가. 단순 존재 확인이 아니라, parquet schema/중복 차단, JSON string `tau_messages`, assistant/tool 경계 기반 mask, Qwen reasoning/tool-call split, unsafe split fail-closed, multimodal payload 보존, 기존 `AgentLoopWorker.materialize_raw_outputs_sync()` 경로를 통한 `DataProto` materialization, `DataProto.check_consistency()`, `DataProto.concat()`까지 검증합니다.

현재 adapter는 `DataProto`를 직접 만들지 않습니다. 실제로는 아래 경계까지만 책임집니다.

```text
HptSftPayload(messages)
  -> HptTauToAgentLoopOutputAdapter
  -> AgentLoopOutput(response_mask/multi_modal_data 포함)
  -> existing AgentLoopWorker materializer
  -> DataProto
```

따라서 SFT의 dummy `rollout_log_probs`, pseudo `rm_scores`, `hpt_is_sft`, `hpt_seq_weight`, padding neutralization은 아직 만들지 않습니다. 이 값들은 RL/SFT mixed schema와 beta/alpha를 동시에 알아야 하므로 다음 단계의 `HptBatchAssembler` 책임으로 남겨 둡니다. `response_logprobs=None`, `reward_score=None`을 유지하는 것도 이 경계 설정 때문입니다.

검증한 명령은 다음입니다.

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py -q
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest tests/experimental/fully_async_policy/test_async_hpt_config.py -q
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m py_compile \
  verl/experimental/fully_async_policy/hpt_payload.py \
  tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py \
  verl/experimental/fully_async_policy/hpt_config.py \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  verl/experimental/fully_async_policy/fully_async_main.py
bash -n WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh
```

최근 결과는 `test_async_hpt_tau_adapter.py` 16개 통과이고, 전체 HPT CPU-side 테스트 묶음은 71개 통과입니다. tau adapter 테스트는 `AgentLoopWorker`의 기존 synchronous materialization 메서드와 `DataProto` consistency/concat 계약을 실제로 호출합니다. 그래서 2단계가 "새로운 τ* transcript를 기존 fully async rollout materialization 계약으로 넘길 수 있는가"를 직접 확인합니다. 추가로 smoke unified parquet의 covered tau row 두 개를 실제 Qwen3.5 processor를 통과시키는 `HptTauStore -> HptSftPayload -> HptBatchAssembler -> AgentLoopWorker.materialize_raw_outputs_sync()` 경로로 검증했고, 두 row 모두 `prompt_ids`, `response_ids`, `response_mask`, image payload, processor-expanded `multi_modal_inputs` 정합성을 통과했습니다.

**3단계: rollouter에 gate 삽입**

삽입 위치는 [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:611)의 `_process_single_sample_streaming()` 직후가 적절합니다.

여기서는 `HptRolloutGate`를 호출합니다. 이 클래스의 책임은 route decision까지만입니다.

```text
HptRolloutGate:
  - generation 전 원본 prompt_uid 보존
  - rollout 결과에서 success_score_key 추출
  - P = mean(score > success_threshold) 계산
  - gamma와 비교해 RL/SFT route 확정
  - SFT route면 tau_store[prompt_uid]에서 messages 조회
  - RolloutSample.full_batch와 RolloutSample.hpt_route 갱신
```

`HptRolloutGate`는 `DataProto` schema normalize, advantage 계산, actor loss 계산을 하지 않습니다. 이 경계가 중요합니다. gate는 “어떤 payload를 queue에 넣을지”만 결정하고, 학습 가능한 batch로 만드는 일은 trainer-side assembler가 맡습니다.

`uid`와 `prompt_uid`는 역할을 국소적으로 분리합니다. 기존 `uid` overwrite는 제거하지 않습니다. veRL의 PPO/GRPO 경로에서 `uid`는 advantage grouping, prefix grouping, balance에서 쓰는 runtime training group id입니다. fully async rollouter가 generation 이후 output row의 `uid`를 `uid_{sample_id}`로 덮는 것도 이 의미를 유지하기 위한 처리입니다.

반면 `prompt_uid`는 HPT 전용 source id입니다. τ* lookup에만 쓰며, advantage grouping이나 balance에는 쓰지 않습니다. 따라서 `prompt_uid`는 generation 결과에 붙는 `uid`에서 읽으면 안 됩니다. generation 전에 `rollout_sample.full_batch.non_tensor_batch["prompt_uid"]`에서 읽어 `hpt_route["prompt_uid"]`로 보존합니다. 입력 RL parquet와 τ* parquet는 모두 같은 `prompt_uid`를 명시해야 하며, 없거나 중복되면 `index` fallback 없이 fail closed합니다.

현재 흐름:

```python
ret = await generate_sequences_single(...)
rollout_sample.full_batch = ret
put_sample(rollout_sample)
```

HPT enabled일 때만 다음으로 바꿉니다.

```python
prompt_uid = extract_prompt_uid_before_generation(rollout_sample.full_batch)
ret = await generate_sequences_single(...)
group_uid = f"uid_{rollout_sample.sample_id}"
assign_training_group_uid(ret, group_uid)
scores = extract_group_scores(ret)
P = mean(score > threshold)

if P <= gamma:
    messages = tau_store.get(prompt_uid)
    if messages is None:
        log_missing_tau(prompt_uid)
        rollout_sample.full_batch = ret
        rollout_sample.hpt_route = {is_sft: False, missing_tau: True, prompt_uid: prompt_uid, group_uid: group_uid, ...}
    else:
        rollout_sample.full_batch = HptSftPayload(prompt_uid=prompt_uid, messages=messages)
        rollout_sample.hpt_route = {is_sft: True, prompt_uid: prompt_uid, group_uid: group_uid, ...}
else:
    rollout_sample.full_batch = ret
    rollout_sample.hpt_route = {is_sft: False, prompt_uid: prompt_uid, group_uid: group_uid, ...}

put_sample(rollout_sample)
```

`scores`는 rollout 결과의 per-row `reward_extra_info` 또는 exported extra field에서 `success_score_key`를 읽어 만듭니다. 이때 `ret`는 이미 materialized된 `DataProto`일 수도 있고, trainer-side materialization을 기다리는 `DeferredAgentLoopOutputs`일 수도 있으므로 `extract_group_scores()`는 두 형태를 모두 지원해야 합니다. active path에서는 `RolloutSample` 하나가 한 prompt의 `n=8` rollout group이므로, `P`는 그 8개 row에 대해 계산합니다. score가 없거나 row 수가 `n`과 맞지 않으면 gate 판단을 임의로 하지 말고 fail closed합니다.

여기서 중요한 점은 `MessageQueue`는 그대로 둔다는 겁니다. queue는 route를 몰라도 됩니다. HPT 의미는 `RolloutSample.hpt_route`와 trainer assembly가 처리합니다.

**구현 완료 사항**

아래는 실제 코드에 반영되었습니다.

- [hpt_gate.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_gate.py:15): `HptRouteMetadata` Pydantic 모델 추가. route decision의 `prompt_uid`, `group_uid`, SFT 여부, missing tau fallback, success 통계를 명시적으로 보관합니다.
- [hpt_gate.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_gate.py:38): `build_hpt_rollout_gate()` 추가. `async_hpt.enabled=false`에서는 no-op이고, enabled일 때 `tau_dataset_path`에서 `HptTauStore`를 로드해 rollouter-side gate를 만듭니다.
- [hpt_gate.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_gate.py:50): `HptRolloutGate` 추가. `DataProto`와 `DeferredAgentLoopOutputs` 양쪽에서 `success_score_key`를 추출하고, `P = mean(score > threshold)`를 계산해 RL/SFT route를 확정합니다.
- [hpt_gate.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_gate.py:167): `assign_training_group_uid()` 추가. 기존 fully async의 `uid_{sample_id}` runtime group id 부여를 `DataProto`/`DeferredAgentLoopOutputs` 양쪽에 공통 적용합니다.
- [hpt_gate.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_gate.py:183): generated RL payload에도 `prompt_uid`를 보존하거나, 이미 있으면 source `prompt_uid`와 일치하는지 검증합니다. 이 값은 lookup source id이고 `uid`는 GRPO runtime group id라는 분리를 코드에서 보장합니다.
- [detach_utils.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/detach_utils.py:50): `RolloutSample.hpt_route` optional field 추가. regular RL path에서는 `None`으로 남습니다.
- [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:226): rollouter 초기화 시 HPT gate를 feature-gated로 구성합니다.
- [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:613): generation 전 source batch를 보존하고, generation 후 queue put 전에 `HptRolloutGate.route_rollout_sample()`을 호출합니다. HPT disabled path는 기존처럼 generated payload에 runtime `uid`만 부여합니다.
- [test_async_hpt_gate.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_gate.py:1): 3단계 TDD 테스트 추가. `DataProto`/`DeferredAgentLoopOutputs` score 추출, RL route, SFT route, missing tau fallback, `fail_on_missing_tau`, missing/mixed `prompt_uid`, score count mismatch, missing score, generated `prompt_uid` conflict, `build_hpt_rollout_gate()` config path를 검증합니다. WebGym reward에 가까운 `0.0`, fractional score, `1.0` 조합과 `score == success_threshold` 경계도 파라미터화해 `score > threshold`와 `P <= gamma` 라우팅 계약을 고정합니다.

검증한 명령은 다음입니다.

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py \
  tests/experimental/fully_async_policy/test_async_hpt_gate.py -q
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m py_compile \
  verl/experimental/fully_async_policy/hpt_config.py \
  verl/experimental/fully_async_policy/hpt_payload.py \
  verl/experimental/fully_async_policy/hpt_gate.py \
  verl/experimental/fully_async_policy/detach_utils.py \
  verl/experimental/fully_async_policy/fully_async_rollouter.py \
  verl/experimental/fully_async_policy/fully_async_main.py \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py \
  tests/experimental/fully_async_policy/test_async_hpt_gate.py
bash -n WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh
```

결과는 세 테스트 파일 통합 실행 41개 통과, `py_compile`과 `bash -n` exit 0입니다. 단, 3단계는 route decision과 queue payload 교체까지만 구현합니다. SFT route가 실제 learner batch로 들어가는 처리는 4단계 `HptBatchAssembler`에서 담당합니다.

**4단계: assembly에서 RL/SFT schema 통일**

수정 위치는 [detach_utils.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/detach_utils.py:388)의 `assemble_batch_from_rollout_samples()`입니다.

여기서는 `HptBatchAssembler`를 호출합니다. 이 클래스는 route를 다시 판단하지 않습니다. queue에 들어온 `RolloutSample.hpt_route`를 신뢰하되, 그 metadata와 payload가 서로 맞는지는 엄격히 검증합니다.

```text
HptBatchAssembler:
  - RolloutSample.hpt_route 검증
  - RL route면 기존 DataProto 또는 DeferredAgentLoopOutputs materialize
  - SFT route면 HptSftPayload(messages) -> AgentLoopOutput으로 변환
  - AgentLoopOutput을 기존 materializer로 DataProto row materialize
  - RL/SFT 공통 schema normalize
  - hpt_* tensor field 부여
  - padding row neutralization 준비
```

여기서 표현 층위를 명확히 분리합니다.

```text
Queue payload:
  RL route:
    RolloutSample.full_batch = DataProto | DeferredAgentLoopOutputs

  SFT route:
    RolloutSample.full_batch = HptSftPayload(prompt_uid, messages)

Assembler internal materialization:
  RL route:
    DataProto or DeferredAgentLoopOutputs
      -> existing RL materialization path
      -> DataProto

  SFT route:
    HptSftPayload(messages)
      -> HptTauToAgentLoopOutputAdapter
      -> AgentLoopOutput
      -> existing AgentLoopOutputMaterializerMixin path
      -> DataProto

Actor input:
  RL/SFT rows are both DataProto rows with the same effective schema.
```

따라서 “SFT를 AgentLoopOutput 경로로 통일한다”는 말은 queue에 `AgentLoopOutput`을 직접 넣는다는 뜻이 아닙니다. queue에는 사람이 읽을 수 있는 source transcript인 `HptSftPayload`를 싣고, trainer-side assembler가 tokenizer/processor/chat template 책임을 가진 materialization 단계에서 `AgentLoopOutput`으로 바꿉니다. 이렇게 해야 `HptRolloutGate`는 route decision만 담당하고, assistant/tool boundary, multimodal payload, `response_mask`, `position_ids` 같은 actor-input 계약은 assembler/materializer 쪽에서 한 번에 관리됩니다.

구체적으로 네 가지를 합니다.

1. RL `DataProto`는 기존처럼 materialize
2. SFT payload는 `HptTauToAgentLoopOutputAdapter`로 `AgentLoopOutput`을 만든 뒤 기존 materializer로 `DataProto` 생성
3. RL/SFT `DataProto` 모두에 공통 HPT tensor/non-tensor field 부여
4. `DataProto.concat()` 전에 schema normalizer를 통과시켜 RL/SFT key mismatch를 제거

필수 field는 이 정도입니다.

```python
hpt_is_sft           # tensor [bs], RL=0, SFT=1
hpt_seq_weight       # tensor [bs], RL=alpha/n, SFT=1.0, padding=0
hpt_length_divisor   # tensor [bs], RL=L_max, SFT=#supervised_tokens, padding=1
hpt_loss_denominator # tensor [bs] 또는 scalar tensor, actor update 전체 B_eff
```

그리고 `uid`는 중요합니다. 여기서 `uid`는 원본 prompt id가 아니라 기존 veRL이 소비하는 runtime training group id입니다. RL group은 `HptRolloutGate`가 부여한 같은 `group_uid`를 유지하고, SFT는 `sft_{group_uid}`처럼 RL group과 충돌하지 않는 singleton `uid`를 줍니다. 그래야 RL advantage grouping과 SFT accounting이 섞이지 않습니다. 원본 τ* lookup key인 `prompt_uid`는 `hpt_route`와 optional debug non-tensor field로만 유지하고, GRPO grouping에는 쓰지 않습니다.

`HptBatchAssembler` 내부에는 `normalize_hpt_training_batch(batch, route)` 같은 작은 helper를 둡니다.

```python
normalize_hpt_training_batch:
  - missing tensor keys 채우기
  - missing non_tensor keys 채우기
  - SFT rollout_log_probs dummy 생성
  - SFT rm_scores pseudo reward 생성: rm_scores.sum() == beta
  - SFT reward extra defaults 생성
  - SFT min_global_steps/max_global_steps 생성
  - processing_times/tool_calls_times defaults 생성
  - hpt_* tensor fields 생성
  - padding row의 hpt_seq_weight=0 보장
```

이 helper의 목적은 HPT 알고리즘 처리가 아니라 veRL batch contract를 만족시키는 것입니다. 특히 현재 fully async assembly는 non-tensor key mismatch를 에러로 처리하므로, RL/SFT mixed batch에서는 normalizer가 필수입니다.

normalizer는 permissive converter가 아니라 invariant checker입니다. 기본값을 채울 수 있는 필드만 채우고, 의미를 복원할 수 없는 불일치는 즉시 에러로 처리합니다. 예를 들어 `rollout_log_probs`, timing 필드처럼 SFT에서 neutral dummy가 허용되는 값은 생성할 수 있습니다. 반면 `rm_scores`는 SFT advantage를 만들기 위한 pseudo reward이므로 단순 0 dummy로 두면 안 됩니다. active config에서는 `algorithm.use_kl_in_reward=False`이고 `adv_estimator=grpo`이므로, SFT singleton row의 `rm_scores.sum() == beta`가 되면 기존 GRPO advantage 계산을 통해 사실상 `advantage = beta * response_mask`가 됩니다.

반대로 `input_ids`/`attention_mask`/`position_ids`/`response_mask`/`multi_modal_inputs`의 row alignment나 multimodal 정합성 오류는 dummy로 덮으면 안 됩니다. 이 필드들은 actor forward와 supervised target boundary를 직접 결정하므로, 틀리면 materialization failure로 처리합니다.

4단계 구현 결과는 아래와 같습니다.

- [hpt_assembler.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_assembler.py)는 `HptBatchAssembler`를 추가합니다.
- [detach_utils.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/detach_utils.py:418)는 `async_hpt.enabled=true`일 때만 `HptBatchAssembler`를 호출합니다. HPT off 경로는 기존 deferred/DataProto materialization을 유지합니다.
- RL route는 `DataProto` 또는 `DeferredAgentLoopOutputs`를 기존 materializer 경로로 처리합니다.
- SFT route는 `HptSftPayload -> HptTauToAgentLoopOutputAdapter -> AgentLoopOutput -> AgentLoopWorker.materialize_raw_outputs_sync()` 경로로 처리합니다.
- SFT row에는 `rollout_log_probs=0`, `rm_scores.sum()==beta`, `uid=sft_{group_uid}`, `min_global_steps=max_global_steps=0`을 부여합니다.
- RL row에는 `rollout_log_probs`, `rm_scores`, `uid`, `prompt_uid`, `min_global_steps`, `max_global_steps`가 없거나 route metadata와 충돌하면 fail closed합니다.
- RL/SFT 공통으로 `hpt_is_sft`, `hpt_seq_weight`, `hpt_length_divisor`, `hpt_loss_denominator`를 `DataProto.batch` tensor field로 추가합니다.
- 디버깅과 fallback 가시성을 위해 `hpt_group_uid`, `hpt_route_is_sft`, `hpt_missing_tau`, `hpt_success_probability`를 `DataProto.non_tensor_batch` metadata로 보존합니다.
- `DataProto.concat()` 전 non-tensor schema를 union-normalize하고, tensor schema mismatch는 dummy로 덮지 않고 에러로 처리합니다.
- padding row는 기존 `response_mask`, `rm_scores`, `rollout_log_probs` neutralization에 더해 `hpt_seq_weight=0`, `hpt_is_sft=false`, `hpt_length_divisor=1`을 보장합니다.

4단계 테스트는 [test_async_hpt_assembler.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_assembler.py)에 추가했습니다. RED 단계에서는 기존 assembly가 `HptSftPayload`를 `DataProto`처럼 처리하려다 실패하고, SFT route에 DataProto가 들어오거나 RL route에 `rollout_log_probs`가 없어도 조용히 통과하는 것을 확인했습니다. GREEN 이후 검증한 케이스는 SFT-only materialization, RL/SFT mixed schema, prompt-equal denominator, SFT route payload type mismatch, SFT prompt_uid mismatch, RL missing rollout_log_probs, padding neutralization입니다.

추가로 [test_async_hpt_integration.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_integration.py)는 실제 async 흐름에 가깝게 `prepare_single_generation_data -> FullyAsyncRollouter._process_single_sample_streaming -> cloudpickle queue payload -> FullyAsyncTrainer._get_samples_from_queue -> HptBatchAssembler -> DataProto` 경로를 검증합니다. 여기서는 RL success, SFT route, missing tau fallback, `DeferredAgentLoopOutputs` RL payload와 SFT payload의 mixed concat을 함께 확인합니다.

실행한 검증 명령은 아래입니다.

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py \
  tests/experimental/fully_async_policy/test_async_hpt_gate.py \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py \
  tests/experimental/fully_async_policy/test_async_hpt_integration.py -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m py_compile \
  verl/experimental/fully_async_policy/hpt_assembler.py \
  verl/experimental/fully_async_policy/detach_utils.py \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py \
  tests/experimental/fully_async_policy/test_async_hpt_integration.py

bash -n WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh
```

결과는 assembler 테스트 6개 통과, integration 테스트 2개 통과, HPT 1-4단계 테스트 통합 49개 통과, `py_compile`과 `bash -n` exit 0입니다.

**5단계: trainer advantage 경로 재사용**

기본 방향은 기존 GRPO advantage 경로를 최대한 그대로 쓰는 것입니다. HPT를 위해 `_fit_compute_advantage()`를 크게 갈라 새 custom path를 만들기보다, SFT row를 기존 GRPO가 이해할 수 있는 singleton group으로 표현합니다.

구체적으로 SFT row는 아래 조건을 만족해야 합니다.

```text
SFT row:
  uid = sft_{group_uid}          # RL group과 충돌하지 않는 singleton group
  response_mask = assistant target token만 1
  rm_scores.sum() = beta         # pseudo reward
```

현재 GRPO advantage 구현은 singleton group에 대해 mean=0, std=1로 처리합니다. 따라서 SFT singleton row의 reward sum이 `beta`이면 기존 GRPO 계산 결과는 사실상 `advantage = beta * response_mask`가 됩니다. RL row는 기존처럼 같은 `group_uid`를 공유하는 `n`개 rollout group으로 들어가므로 group mean 기반 GRPO advantage를 그대로 받습니다.

이 방식에서는 SFT row를 GRPO 함수에서 완전히 제외하지 않습니다. 대신 RL과 섞이지 않는 singleton `uid`를 부여해 기존 GRPO contract 안에서 SFT를 표현합니다. padding row는 기존 padding처럼 `response_mask=0`, `rm_scores=0`이고, 추가로 `hpt_seq_weight=0`을 보장해 loss numerator와 denominator에 들어가지 않게 합니다.

따라서 이 단계의 구현 변경은 `_fit_compute_advantage()`를 우회하는 큰 helper가 아니라, `HptBatchAssembler`가 SFT `uid`와 `rm_scores`를 올바르게 만들었는지 검증하는 쪽으로 제한합니다. 단, 나중에 `algorithm.use_kl_in_reward=True`, GRPO 외 advantage estimator, 또는 SFT beta를 reward가 아닌 별도 field로 처리하는 설정을 지원하려면 이때는 HPT 전용 advantage helper가 필요합니다.

5단계 구현 결과는 아래와 같습니다.

- production advantage code는 새로 갈라 만들지 않았습니다. 기존 [ray_trainer.py](/NHNHOME/OSWorld/verl/trainer/ppo/ray_trainer.py)의 `compute_advantage()`와 GRPO advantage 구현을 그대로 재사용합니다.
- [hpt_assembler.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_assembler.py)는 SFT row를 `uid=sft_{group_uid}` singleton group으로 만들고, supervised 마지막 token에 `beta` pseudo reward를 넣어 `rm_scores.sum()==beta`가 되게 합니다.
- [test_async_hpt_advantage.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_advantage.py:1)는 실제 `compute_advantage(..., adv_estimator=GRPO)`를 호출해 RL group advantage와 SFT singleton advantage가 한 batch 안에서 동시에 맞는지 검증합니다.
- [test_async_hpt_assembler.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_assembler.py:1)에는 assembler가 만든 SFT singleton이 기존 `extract_reward()`와 `compute_advantage()` 경로에 들어갔을 때 `advantage=beta * response_mask`가 되는 통합 케이스를 추가했습니다.

**6단계: actor loss에 HPT wrapper 추가**

이게 핵심입니다. SFT의 `ref = logp.detach()`는 bash나 batch preprocessing으로 못 만듭니다. actor forward 내부의 `log_prob`가 있어야 합니다.

HPT는 `actor_rollout_ref.actor.policy_loss.loss_mode`의 새 알고리즘으로 넣지 않습니다. 이 필드는 기존처럼 base policy objective를 고르는 자리입니다.

```yaml
async_hpt.enabled=true
actor_rollout_ref.actor.policy_loss.loss_mode=vanilla   # v1 base
```

따라서 구현 형태는 "새 loss mode 등록"이 아니라 `ppo_loss()` 주변의 HPT wrapper입니다. HPT field가 없는 기존 batch는 현재 경로를 그대로 타고, HPT field가 있는 mixed batch만 wrapper 경로를 탑니다.

```text
base_loss_mode = actor_rollout_ref.actor.policy_loss.loss_mode

if not hpt_is_enabled_for_batch:
  use existing policy loss dispatch unchanged
else:
  use HPT wrapper:
    - build branch-aware effective_old_log_prob
    - compute base token objective through a supported adapter
    - aggregate with async_hpt.loss_aggregation=prompt_equal
```

v1에서는 `vanilla` PPO-clip token objective adapter만 먼저 지원합니다. CISPO/GSPO도 config 층위로는 같은 `policy_loss.loss_mode` 자리에 남겨야 하지만, HPT prompt-equal aggregation에 들어가려면 scalar loss 함수가 아니라 token/sequence-level objective를 꺼낼 수 있어야 합니다. 따라서 CISPO/GSPO는 HPT wrapper adapter가 생긴 뒤 fail-closed whitelist에 추가합니다. 이를 HPT 전용 loss mode로 뭉개면 HPT와 base actor loss의 축이 섞이고, 나중에 `HPT + CISPO`, `HPT + GSPO` 조합을 표현하기 어려워집니다.

loss 내부에서:

```python
effective_old_log_prob = where(hpt_is_sft, log_prob.detach(), old_log_probs)
ratio = exp(log_prob - effective_old_log_prob)
```

그러면 RL row는 선택된 base loss의 ratio 의미를 유지하고, SFT row는 forward ratio가 정확히 1이지만 gradient는 `log_prob`로 흐릅니다. `ratio=1.0`을 상수로 하드코딩하면 gradient가 사라지므로 반드시 `log_prob - log_prob.detach()` 형태를 보존해야 합니다.

또 하나의 핵심은 rollout correction/rejection입니다. 비동기 RL의 correction helper는 `current_or_old_log_prob - rollout_log_probs`로 off-policy gap을 재고, 필요하면 `response_mask`를 깎거나 `rollout_is_weights`를 붙입니다. 이 계산은 RL row에는 의미가 있지만 SFT row에는 의미가 없습니다. SFT `τ*`는 rollout policy가 생성한 샘플이 아니며 `rollout_log_probs`는 dummy이기 때문입니다.

따라서 HPT mode에서는 SFT row를 correction/rejection에서 제외합니다.

```text
RL row:
  rollout correction/rejection 적용 가능
  old_log_probs = rollout_log_probs 또는 기존 decoupled old anchor
  loss ratio = exp(log_prob - old_log_probs)

SFT row:
  rollout correction/rejection 적용하지 않음
  correction weight = 1 또는 neutral
  response_mask 유지
  loss ratio = exp(log_prob - log_prob.detach()) = 1
```

또한 여기서 기존 `agg_loss()`를 쓰지 않고 HPT 전용 aggregation을 합니다. 이 동작은 `actor_rollout_ref.actor.loss_agg_mode`의 새 값이 아니라 `async_hpt.loss_aggregation=prompt_equal`로만 활성화합니다.

```python
token_loss = ppo_clip(...)
seq_loss = sum(token_loss * response_mask) / hpt_length_divisor
loss = local_sum(hpt_seq_weight * seq_loss) / global_B_eff * dp_size
```

만약 `async_hpt.enabled=true`인데 `async_hpt.loss_aggregation`이 `prompt_equal`이 아니거나, 선택된 base loss mode에 HPT token objective adapter가 없으면 fail closed합니다. 반대로 `async_hpt.enabled=false`에서는 기존 `actor_rollout_ref.actor.loss_agg_mode` 의미를 그대로 유지합니다.

6단계 구현 결과는 아래와 같습니다.

- [core_algos.py](/NHNHOME/OSWorld/verl/trainer/ppo/core_algos.py:1278)에 `compute_policy_loss_vanilla_token_losses()`를 추가했습니다. 기존 vanilla PPO clipped objective를 token-level loss로 노출해, HPT wrapper가 같은 token objective를 다른 aggregation contract로 재사용할 수 있게 합니다.
- [losses.py](/NHNHOME/OSWorld/verl/workers/utils/losses.py:35)는 `hpt_is_sft`, `hpt_seq_weight`, `hpt_length_divisor`, `hpt_loss_denominator`를 HPT loss-visible field로 명시적으로 select합니다. 일부 field만 있으면 partial HPT batch로 보고 fail closed합니다.
- [losses.py](/NHNHOME/OSWorld/verl/workers/utils/losses.py:54)의 HPT wrapper는 `effective_old_log_prob = where(hpt_is_sft, log_prob.detach(), old_log_probs)`를 만들고, SFT dummy `old_log_probs`가 loss reference로 쓰이지 못하게 합니다.
- HPT wrapper는 v1에서 base `policy_loss.loss_mode=vanilla`만 허용합니다. HPT batch인데 `cispo`/`gspo` 같은 adapter가 아직 없는 mode가 들어오면 즉시 `ValueError`를 냅니다.
- prompt-equal aggregation은 `sum(hpt_seq_weight * seq_loss) / hpt_loss_denominator * dp_size` 형태로 계산합니다. 여기서 `seq_loss`는 token objective를 `response_mask`로 합산한 뒤 `hpt_length_divisor`로 나눈 값입니다.
- `hpt/b_eff`와 `hpt/sft_nll` metric을 actor loss 경로에서 기록합니다. `hpt/sft_nll`은 optimization loss와 별도로 SFT token NLL을 읽기 위한 모니터링 값입니다.

이건 generic actor loss 진입부를 건드리지만, HPT field가 없는 batch에서는 기존 loss dispatch를 그대로 호출하므로 기존 경로 영향은 작게 유지할 수 있습니다.

주의할 점은 기존 `apply_bypass_mode()`를 그대로 쓰면 `old_log_probs = rollout_log_probs`가 전체 batch에 강제되고, 동시에 base `policy_loss.loss_mode`도 `bypass_mode`로 바뀔 수 있다는 것입니다. HPT에서는 SFT row의 `rollout_log_probs`가 dummy이므로 이 전처리 경로를 쓰지 않습니다. HPT wrapper 내부에서 `hpt_is_sft` row만 반드시 `log_prob.detach()`로 덮어써야 합니다. 즉 SFT ref는 preprocessing 단계에서 만들 수 없고 actor forward 이후에만 만들 수 있습니다.

또한 기존 `compute_policy_loss_bypass_mode()`는 actor loss 내부에서 rollout correction/rejection을 계산할 수 있습니다. 이 경로를 재사용한다면 correction helper 호출 자체가 HPT-aware여야 합니다. SFT row를 helper 입력에서 제외하거나, helper 내부에서 `hpt_is_sft` row의 correction weight를 1로 두고 rejection mask를 원래 `response_mask`로 되돌려야 합니다. 단순히 loss ratio에서만 detach를 적용하면, SFT row가 그 전에 dummy `rollout_log_probs` 때문에 reject될 수 있습니다.

`losses.py`의 `ppo_loss()`도 HPT mode를 알아야 합니다. 현재는 `response_mask`, `old_log_probs`, `advantages`만 select하므로 아래 field를 추가로 select하고 policy loss 함수에 넘겨야 합니다.

```python
hpt_is_sft
hpt_seq_weight
hpt_length_divisor
hpt_loss_denominator
```

SFT NLL 모니터링도 여기에서 계산하는 것이 가장 자연스럽습니다. 다만 optimization loss는 detach-ref 구조 때문에 값 자체가 학습 진행도를 직접 의미하지 않으므로, 별도 metric으로 `-log_prob` masked mean을 기록합니다.

6단계 테스트는 [test_async_hpt_loss.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_loss.py:1)에 추가했습니다. 테스트는 실제 `DataProto.to_tensordict()`, `tensordict_utils.assign_non_tensor()`, `ppo_loss()`를 호출합니다. SFT row의 dummy `old_log_probs=-100`이 무시되고 `log_prob.detach()`가 reference가 되는지, gradient가 `log_prob`로 흐르는지, RL/SFT mixed prompt-equal weight가 기대 loss와 gradient를 만드는지, unsupported base loss가 fail closed되는지 검증합니다.

**7단계: branch-aware rollout correction/staleness 처리**

bash threshold만으로는 부족합니다. HPT에서는 RL과 SFT 정책이 다릅니다. 여기서 두 개념을 분리합니다.

```text
version staleness:
  current_param_version - theta_gen_version 같은 버전 차이

off-policy correction:
  logprob ratio로 측정한 policy mismatch
  예: exp(current_or_old_log_prob - rollout_log_probs)
```

둘 다 RL row에는 의미가 있지만, SFT row에는 그대로 적용하면 안 됩니다. SFT `τ*`는 고정된 supervised trajectory이고 rollout policy가 생성한 샘플이 아니므로 `theta_gen_version`이나 `rollout_log_probs`를 기준으로 필터링하지 않습니다.

trainer가 queue에서 sample을 꺼낼 때:

- RL sample: `current_param_version - theta_gen_version > k_max`면 폐기
- SFT sample: 폐기하지 않음
- 단, `τ*` materialization 자체가 깨졌으면 fail closed
- RL row: rollout correction/rejection 적용 가능
- SFT row: rollout correction/rejection 제외, correction weight neutral, `response_mask` 유지

이 로직은 queue actor보다 trainer collection 또는 `HptBatchAssembler` 진입부 쪽에 두는 게 낫습니다. `MessageQueue`는 단순 FIFO로 유지합니다. 단, 여기서 trainer-side가 RL/SFT route를 다시 판단한다는 뜻은 아닙니다. route decision은 이미 `HptRolloutGate`가 끝냈고, trainer-side는 route metadata의 staleness와 payload 정합성만 검증합니다.

단, staleness 판정에 쓰는 `theta_gen_version`은 branch별로 해석이 다릅니다. RL은 rollout 생성 시점의 `max_global_steps` 또는 route metadata를 사용하고, SFT는 materialized fixed supervision이므로 learner policy version과 직접 비교하지 않습니다. `partial_rollout=True` recovery에서는 한 response가 여러 generation segment를 이어붙일 수 있으므로 `min_global_steps != max_global_steps` span이 생길 수 있습니다. 현재는 이 span을 모니터링 지표로 두고, 기존 staleness/drop 정책은 유지합니다. 이 span이 실제 품질 문제를 만들면 그때 내부 drop policy를 추가합니다.

7단계 구현 결과는 아래와 같습니다.

- [hpt_training.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_training.py:12)를 추가했습니다. 여기에는 HPT batch 판별, rollout-time logprob anchor 적용, branch-aware staleness filtering helper가 있습니다.
- [ray_trainer.py](/NHNHOME/OSWorld/verl/experimental/separation/ray_trainer.py:678)의 `_fit_compute_log_prob()`는 HPT batch이고 `async_hpt.rl_old_logprob_source=rollout`이면 old-policy forward를 호출하지 않고 `old_log_probs = rollout_log_probs.clone()`으로 채웁니다. SFT row의 최종 reference는 이 값이 아니라 6단계 loss wrapper의 `log_prob.detach()`가 됩니다.
- [rollout_corr_helper.py](/NHNHOME/OSWorld/verl/trainer/ppo/rollout_corr_helper.py:1006)는 `hpt_is_sft`가 있는 batch를 HPT-aware correction path로 보냅니다. RL row만 rejection/correction 대상이 되고, SFT row는 원래 `response_mask`를 유지하며 `rollout_is_weights=1`로 neutral 처리됩니다.
- [detach_utils.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/detach_utils.py:388)의 `assemble_batch_from_rollout_samples()`는 HPT enabled일 때 `async_hpt.k_max`가 설정되어 있으면 RL sample만 staleness 기준으로 drop합니다. SFT sample은 version staleness에서 exempt되고, route metadata가 없거나 RL payload에 `max_global_steps`가 없으면 fail closed합니다.
- [fully_async_trainer.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_trainer.py)는 trainer의 `current_param_version`을 assembly에 전달해 HPT staleness filter가 실제 learner version을 기준으로 동작하게 합니다.

7단계 테스트는 [test_async_hpt_training.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_training.py:1)에 추가했습니다. 테스트는 `SeparateRayPPOTrainer._fit_compute_log_prob()`가 old-policy forward 없이 rollout logprob anchor를 쓰는지, 실제 `compute_rollout_correction_and_add_to_batch()`가 SFT row를 rejection에서 제외하는지, `filter_hpt_stale_rollout_samples()`가 stale RL만 drop하고 SFT를 유지하는지 검증합니다.

**8단계: unified prompt-level HPT parquet 지원**

현재 HPT launcher와 구현은 논리적으로 두 입력을 기대합니다.

```text
RL prompt parquet:
  prompt_uid + prompt + 기존 RLHFDataset columns

tau* parquet:
  prompt_uid + messages
```

8단계에서는 이를 하나의 parquet로 합칩니다. 단, row를 두 종류로 섞지 않습니다. row grain은 계속 prompt 1개입니다.

```text
unified HPT parquet row:
  prompt_uid       # required, unique source id
  prompt           # required, RL rollout initial prompt
  tau_messages     # optional/nullable, tau* transcript
  data_source
  ability
  reward_model
  agent_name
  extra_info
```

이 방식이 중요한 이유는 RL dataloader가 parquet row를 prompt sample로 해석하기 때문입니다. 같은 parquet 안에 tau-only row를 별도 row type으로 섞으면, RLHFDataset이 tau row를 rollout prompt로 읽을 수 있습니다. 따라서 `tau_messages`는 별도 row가 아니라 같은 prompt row의 optional column이어야 합니다.

`tau_messages` fallback 계약은 아래처럼 둡니다.

```text
tau_messages present and valid:
  HptTauStore[prompt_uid] = HptSftPayload(prompt_uid, tau_messages)

tau_messages missing/null/empty:
  HptTauStore에는 등록하지 않음
  HptRolloutGate가 SFT route를 선택해도 tau_store.get(prompt_uid) is None
  fail_on_missing_tau=false이면 warning/metric 후 generated RL route로 fallback
  fail_on_missing_tau=true이면 fail closed
```

즉 optional `tau_messages`는 조용히 SFT로 처리되는 값이 아닙니다. 없으면 명시적인 missing tau로 취급하고, 기존 `hpt/missing_tau_count`와 콘솔 로그를 통해 보이게 합니다.

추가 구현 지점은 아래입니다.

1. `AsyncHptConfig`에 `tau_messages_key: str = "tau_messages"`를 추가합니다. 기존 `tau_dataset_path`는 유지하되, unified parquet에서는 이 값이 RL train parquet와 같은 파일을 가리킬 수 있습니다.
2. `HptTauStore.from_parquet(path, messages_key)`가 `messages_key` column을 읽도록 확장합니다. 기존 `messages` column도 backward-compatible fallback으로 허용할지, 아니면 8단계부터 `tau_messages`만 허용할지는 테스트에서 명확히 고정합니다. 현재 방향은 launcher와 문서 일관성을 위해 `tau_messages`를 기본으로 하고, legacy `messages`는 명시적으로 override할 때만 허용하는 것입니다.
3. `tau_messages`가 null, `None`, empty list이면 해당 row를 store에 등록하지 않습니다. 중복 `prompt_uid`는 계속 fail closed입니다. 단, 같은 `prompt_uid`가 여러 row에 있고 한쪽만 null인 식의 ambiguous row도 fail closed가 맞습니다.
4. RL parquet에는 top-level `prompt_uid`가 필수입니다. `RLHFDataset.__getitem__()`은 extra column을 그대로 보존하므로, collate 후 `DataProto.non_tensor_batch["prompt_uid"]`로 gate까지 전달됩니다. 이 경로를 통합 테스트로 고정합니다.
5. HPT launcher를 `WEBGYM_HPT_DATASET_DIR` 중심으로 정리합니다. 기본은 아래처럼 한 directory/한 train parquet를 바라보게 합니다.

```bash
WEBGYM_HPT_DATASET_DIR="${WEBGYM_HPT_DATASET_DIR:-${VERL_ROOT}/data/webgym_hpt}"

"data.train_files=['${WEBGYM_HPT_DATASET_DIR}/train.parquet']"
"data.val_files=['${WEBGYM_HPT_DATASET_DIR}/val.parquet']"
"async_hpt.tau_dataset_path=${WEBGYM_HPT_DATASET_DIR}/train.parquet"
async_hpt.tau_messages_key=tau_messages
```

현재 1차 `τ*` 적용을 위한 임시 실행 파일은 이 큰 계약을 유지하되, 실제 기본값은 아래처럼 좁혀 둡니다. 이는 최종 launcher 정리가 아니라 `tau_star` 457개 row를 빠르게 물려보는 임시 profile입니다.

```text
WEBGYM_HPT_DATASET_DIR default:
  data/webgym_hpt_tau_star_457

train file:
  data/webgym_hpt_tau_star_457/train.parquet

val file:
  train-only 운영을 위해 같은 train.parquet을 임시로 가리킴
```

6. dataset builder 쪽에는 HPT용 출력 profile을 추가합니다. 기존 `data/webgym_rl/train.parquet`를 직접 덮어쓰기보다, `data/webgym_hpt/train.parquet`처럼 별도 output directory를 두어 일반 RL launcher와 HPT launcher가 실수로 같은 dataset contract를 공유하지 않게 합니다.
7. 테스트는 단순 column existence가 아니라 실제 경로를 탑니다. unified parquet를 fixture로 만들고, `RLHFDataset -> collate_fn -> prepare_single_generation_data -> HptRolloutGate -> HptTauStore`가 같은 `prompt_uid`를 공유하는지 확인합니다. `tau_messages=None`인 prompt가 SFT route에서 missing tau fallback으로 RL route가 되는지도 확인합니다.

이 단계가 끝나면 launcher 기본 데이터 계약은 아래처럼 단순해집니다.

```text
HPT run input:
  one prompt-level parquet with prompt_uid and optional tau_messages

HPT runtime behavior:
  prompt_uid exists for every row
  tau_messages coverage can be partial
  missing tau coverage is visible but does not abort by default
```

구현 완료 사항:

- `AsyncHptConfig`에 `tau_messages_key`를 추가했고 기본값은 `tau_messages`입니다.
- `HptTauStore.from_parquet(path, messages_key=...)`가 unified prompt-level parquet의 `tau_messages` column을 읽습니다. legacy `messages` column은 `messages_key="messages"`로 명시했을 때만 허용합니다.
- `tau_messages`가 null/None/empty list이면 store에 등록하지 않습니다. 같은 `prompt_uid`가 여러 row에 나오면 tau coverage 여부와 관계없이 ambiguous row로 보고 fail closed합니다.
- `build_hpt_rollout_gate()`는 `async_hpt.tau_messages_key`를 store loader에 전달합니다.
- HPT launcher는 `WEBGYM_HPT_DATASET_DIR`의 `train.parquet`/`val.parquet`을 RL dataloader 입력으로 쓰고, 같은 `train.parquet`을 `async_hpt.tau_dataset_path`로 사용합니다.
- WebGym dataset builder에 `target="hpt"`와 `hpt_save_dir`를 추가했습니다. HPT output row는 기존 RL prompt row에 `prompt_uid`와 optional `tau_messages`를 더한 prompt-level parquet입니다.
- 테스트는 `HptTauStore`, `build_hpt_rollout_gate`, `RLHFDataset -> collate_fn -> DataProto`, WebGym HPT dataset builder 경로를 포함합니다.

**9단계: monitoring 추가**

기존 metrics 흐름에 아래만 추가합니다. 단, 역할을 겹치게 만들지 않습니다. trainer-side monitoring은 assembled HPT `DataProto`의 route composition만 계산하고, actor loss 품질 지표는 loss 경로가 이미 내보내는 값을 사용합니다.

- `hpt/offline_data_ratio`
- `hpt/p_success_zero_ratio`
- `hpt/num_sft`
- `hpt/num_rl_groups`
- `hpt/missing_tau_count`
- `hpt/rl_stale_dropped`
- `hpt/sft_nll`
- `hpt/b_eff`
- `hpt/sft_loss_component`
- `hpt/rl_loss_component`
- `hpt/sft_response_token_count`

구현 완료 사항:

- `collect_hpt_batch_monitoring_metrics()`를 추가해 `hpt_group_uid` 기준 prompt/group grain으로 `hpt/offline_data_ratio`, `hpt/p_success_zero_ratio`, `hpt/num_sft`, `hpt/num_rl_groups`, `hpt/missing_tau_count`를 계산합니다. RL group은 여러 rollout row를 가질 수 있고 SFT는 singleton row이므로 row grain 비율을 쓰지 않습니다.
- `FullyAsyncTrainer._collect_metrics_from_samples()`에서 위 route composition metrics를 기존 metrics dict에 추가합니다.
- branch-aware staleness filter가 `DataProto.meta_info`에 넣은 `hpt/rl_stale_dropped`만 trainer metrics로 surface합니다.
- `hpt/sft_nll`, `hpt/b_eff`, `hpt/sft_loss_component`, `hpt/rl_loss_component`, `hpt/sft_response_token_count`는 `losses.py`의 HPT actor loss wrapper가 기록합니다. trainer-side monitoring에서 중복 계산하지 않습니다.
- padding row는 `hpt_seq_weight=0`이면 monitoring denominator에서 제외합니다. padding metadata가 원본 row를 반복해도 offline ratio나 zero-success ratio를 왜곡하지 않아야 합니다.

SFT NLL은 actor loss 값 자체가 아니라 별도로 읽어야 합니다. HPT SFT loss는 detach 구조 때문에 aggregate loss만 보면 학습 상태를 읽기 어렵습니다.

**10단계: smoke `τ*` 기반 unified HPT parquet 생성**

현재 상태부터 정리합니다. Qwen3.7-Max teacher로 만든 smoke trajectory 산출물은 아래에 있습니다.

```text
candidate JSONL:
  /NHNHOME/OSWorld/.tmp/qwen37_tau_smoke_rl_parquet_20260613/tau_trajectories.jsonl

review:
  /NHNHOME/OSWorld/.tmp/qwen37_tau_smoke_rl_parquet_20260613/review.md
```

이 산출물은 SFT `τ*` transcript의 논리 포맷으로는 타당합니다.

- 두 task 모두 reward `1.0`으로 종료했습니다.
- `tau_messages`는 `system -> user -> tool(image) -> assistant(reasoning_content + tool_calls) -> ...` 순서를 가집니다.
- 모든 assistant turn에 `reasoning_content`가 보존되어 있습니다.
- `tool_calls.function.arguments`는 raw JSON string이 아니라 dict로 normalize되어 있습니다.
- tool observation image path는 실제 파일로 존재합니다.
- `HptSftPayload` validation과 `HptTauToAgentLoopOutputAdapter` materialization 검증은 통과했습니다.

하지만 이 candidate JSONL을 그대로 final HPT parquet에 넣을 수는 없습니다. `tau_messages` 내부에서 `content`가 어떤 turn에서는 string이고, 어떤 turn에서는 image list이며, `tool_calls.function.arguments`도 action마다 shape가 다릅니다. 이 구조는 transcript로는 맞지만 pyarrow nested column으로 바로 저장하면 아래처럼 깨질 수 있습니다.

```text
ArrowInvalid:
  cannot mix list and non-list, non-null values
  Conversion failed for column tau_messages
```

따라서 10단계의 저장 계약은 명확히 **JSON string 저장 방식**으로 고정합니다.

```text
parquet tau_messages column:
  covered prompt:
    JSON string of list[message]

  missing tau coverage:
    null / None
```

이 방식은 `tau_messages`의 role transcript 의미를 바꾸지 않으면서 parquet schema 문제를 피합니다. 또한 사람이 parquet preview를 볼 때도 JSON string을 그대로 확인할 수 있고, `HptTauStore`가 로딩 시점에 `json.loads()` 후 기존 `HptSftPayload` validation을 수행하면 됩니다.

10단계에서 해야 할 일은 아래입니다.

1. `HptTauStore.from_parquet()`가 `tau_messages` 값으로 list/dict뿐 아니라 JSON string도 허용하게 합니다.
   - JSON string이면 `json.loads()`로 복원합니다.
   - 복원 결과가 list가 아니면 fail closed합니다.
   - malformed JSON은 missing tau가 아니라 invalid tau로 보고 fail closed합니다.
   - `None`, NaN, empty list, empty string은 missing tau로 처리합니다.
   - 중복 `prompt_uid`는 tau coverage 여부와 관계없이 계속 fail closed합니다.

2. smoke JSONL과 기존 RL parquet을 합쳐 작은 HPT parquet을 만듭니다.

```text
input:
  source RL parquet:
    /NHNHOME/OSWorld/data/webgym_rl/train.parquet

  candidate tau JSONL:
    /NHNHOME/OSWorld/.tmp/qwen37_tau_smoke_rl_parquet_20260613/tau_trajectories.jsonl

output:
  data/webgym_hpt_smoke/train.parquet
  data/webgym_hpt_smoke/val.parquet
```

변환 규칙:

```text
for accepted candidate:
  find source RL row by task_id
  copy original RL row unchanged
  set prompt_uid
  set tau_messages = json.dumps(candidate.tau_messages, ensure_ascii=False)

for missing-tau fallback row:
  copy one source RL row unchanged
  set prompt_uid
  set tau_messages = None
```

여기서 row grain은 계속 prompt 1개입니다. 별도 tau-only row를 만들지 않습니다. `data.train_files`와 `async_hpt.tau_dataset_path`는 같은 `train.parquet`을 보게 됩니다.

3. 변환된 parquet을 CPU-side로 먼저 검증합니다.

```text
HptTauStore.from_parquet(train.parquet, messages_key="tau_messages")
RLHFDataset -> collate_fn preserves prompt_uid and tau_messages
HptSftPayload validates every decoded non-null tau_messages
HptTauToAgentLoopOutputAdapter materializes decoded tau_messages
DataProto.check_consistency passes after SFT materialization
```

4. 실제 RL run 전에 offline HPT replay를 수행합니다.

검증 목표:

```text
covered prompt + low success scores:
  HptRolloutGate routes to SFT
  RolloutSample.full_batch becomes HptSftPayload
  HptBatchAssembler materializes SFT DataProto
  hpt_is_sft, rollout_log_probs dummy, rm_scores beta, hpt_seq_weight are present

missing tau prompt + low success scores:
  HptRolloutGate logs/metrics missing tau
  route falls back to generated RL payload

mixed batch:
  RL row and SFT row concat under the same DataProto schema
  prompt_uid and uid remain separated
  HPT monitoring metrics read route composition at prompt/group grain
```

5. Offline replay가 통과한 뒤에만 tiny real HPT run을 수행합니다.

첫 run은 학습 성능 검증이 아니라 HPT 경로 검증입니다. 초기 1-step smoke에서는 시간을 줄이기 위해 turn budget을 5로 낮췄고, 이후 expanded smoke에서는 실제 trajectory 여유와 HPT metric visibility를 확인하기 위해 30으로 늘렸습니다.

```text
initial 1-step smoke:
WEBGYM_HPT_DATASET_DIR=data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing
async_hpt.gamma=1.0
actor_rollout_ref.rollout.multi_turn.max_user_turns=5
actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5
trainer.total_epochs=1
trainer.val_before_train=False
trainer.test_freq=-1
trainer.save_freq=-1
trainer.logger=['console']

expanded mixed smoke:
WEBGYM_HPT_DATASET_DIR=data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing
async_hpt.gamma=1.0
actor_rollout_ref.rollout.multi_turn.max_user_turns=30
actor_rollout_ref.rollout.multi_turn.max_assistant_turns=30
rollout.total_rollout_steps=50
trainer.total_training_steps=50
actor_rollout_ref.actor.optim.total_training_steps=50
```

주의할 점은 `gamma=1.0`이어도 현재 fully async 구조에서는 gate가 generation 이후 score를 보고 SFT route를 선택한다는 점입니다. 따라서 tiny real HPT run은 여전히 Surfgym/WebOSGym rollout과 rollout model server가 필요합니다. 이 때문에 real run은 가장 마지막 확인 단계로 두고, parquet 변환과 HPT offline replay를 먼저 통과시킵니다. 일반 HPT/RL launcher의 60-turn 설정은 그대로 둡니다.

15단계 구현 완료 사항:

- `HptTauStore.from_parquet()`가 `tau_messages` JSON string을 `json.loads()`로 복원합니다. 빈 문자열은 missing tau로 처리하고, malformed JSON이나 list가 아닌 JSON은 invalid tau로 보고 fail closed합니다.
- 실제 smoke 산출물은 재사용 모듈을 만들지 않고 일회성 Python 실행으로 변환했습니다. 변환 코드는 장기 유지 대상이 아니므로 파일로 남기지 않았습니다.
- 초기에는 기존 `webgym_rl`/`webgym_hpt`와 구별되는 3-row smoke dataset을 만들었습니다. 이 artifact는 이후 50-row mixed smoke dataset에 흡수되어 working tree에서는 제거했습니다. 현재 유지하는 smoke dataset은 아래 하나입니다.

```text
data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/
  train.parquet
  val.parquet
```

- 최신 smoke dataset은 50개 train row로 구성됩니다. 18개 row는 strict accepted `tau_messages`를 갖고, 32개 row는 missing-tau fallback 검증용으로 `tau_messages=null`입니다. 대표 rows:

```text
covered tau row:
  prompt_uid = tau_smoke_spreadsheet_bold_header_1_2
  task_id = spreadsheet_bold_header_1_2
  tau_messages = JSON string

covered tau row:
  prompt_uid = tau_smoke_spreadsheet_calculate_product_prices_1_2
  task_id = spreadsheet_calculate_product_prices_1_2
  tau_messages = JSON string

missing tau fallback row:
  prompt_uid = qwen37_tau_missing:spreadsheet_annual_change_rate_1_2
  task_id = spreadsheet_annual_change_rate_1_2
  tau_messages = null
```

- pandas readback, `HptTauStore.from_parquet()`, `HptSftPayload`, `HptTauToAgentLoopOutputAdapter` 검증을 수행했습니다. Covered rows는 store에 등록되고, missing rows는 등록되지 않습니다. Adapter 기준 supervised mask token과 image payload도 생성됩니다.

16단계 구현 완료 사항:

- [test_async_hpt_integration.py](/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_async_hpt_integration.py:1)에 실제 50-row smoke parquet 기반 offline replay 테스트를 추가했습니다.
- 테스트는 synthetic prompt fixture가 아니라 `data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet`을 `RLHFDataset`과 `collate_fn`으로 읽고, 그중 deterministic subset을 골라 `prepare_single_generation_data()`를 통해 active fully async path와 같은 prompt repeat 형태의 `RolloutSample`을 만듭니다.
- rollout model/server는 띄우지 않고, generation 결과만 realistic `DataProto`로 대체합니다. 이 fake generated payload에는 `response_mask`, `rollout_log_probs`, `rm_scores`, `extra_info[success]`, `min_global_steps`, `max_global_steps`가 들어갑니다.
- `HptRolloutGate`는 covered prompt 두 개를 SFT로 라우팅하고, `tau_messages=null`인 missing rows 두 개는 missing tau warning/metric과 함께 RL fallback으로 라우팅합니다.
- trainer-side `_get_samples_from_queue()`가 기존 queue payload를 읽고 `HptBatchAssembler`를 통해 SFT `HptSftPayload`와 generated RL fallback `DataProto`를 같은 mixed `DataProto`로 조립하는지 확인합니다.
- 최종 검증은 `DataProto.check_consistency()`, `hpt_is_sft`, `hpt_seq_weight`, `hpt_loss_denominator`, SFT dummy `rollout_log_probs`, SFT pseudo `rm_scores`, missing tau metadata, `prompt_uid`/runtime `uid` 분리를 포함합니다.
- 첫 실행에서 실제 smoke `τ*`의 WebOS system prompt와 reasoning이 기존 tiny materializer budget보다 길다는 점이 드러났습니다. 테스트는 HPT launcher의 긴 sequence 전제를 반영해 `prompt_length=4096`, `response_length=2048`로 설정합니다.
- 첫 tiny real HPT run에서는 4개 `RolloutSample` 수집 뒤 trainer-side batch assembly에서 SFT route materialization까지 도달했습니다. 여기서 두 가지 fail-closed 이슈를 잡았습니다. 첫째, Qwen generation prompt의 빈 `<think></think>` scaffold와 tau assistant의 `reasoning_content + tool_calls` serialization이 단순 prefix 관계가 아니었습니다. 이 문제는 `HptTauToAgentLoopOutputAdapter`에서 safe assistant target split을 찾고, `prompt_ids + response_ids == full chat template token ids`를 강제하는 방식으로 수정했습니다.
- 둘째, tokenizer-only placeholder tokenization으로는 processor가 실제 이미지 token을 확장한 뒤 기대하는 `position_ids` shape와 맞지 않았습니다. 이 문제는 trainer-side `HptBatchAssembler`가 processor를 adapter에 넘기고, adapter가 processor `apply_chat_template(..., tokenize=False)`와 processor call을 통해 image-expanded `input_ids`를 기준으로 split하도록 수정했습니다.
- 수정 후 `data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet`의 대표 covered tau row 두 개는 실제 Qwen3.5 processor 기준으로 materialize됩니다. Missing tau rows는 `HptTauStore`에서 등록되지 않으며, 기존 합의대로 warning/metric과 함께 RL fallback 대상입니다.
- 초기 1-step smoke에서는 per-trajectory 테스트 시간을 줄이기 위해 `actor_rollout_ref.rollout.multi_turn.max_user_turns=5`, `actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5`를 사용했습니다. 이후 expanded smoke에서는 실제 trajectory 여유를 보기 위해 smoke 전용 launcher를 `max_user_turns=30`, `max_assistant_turns=30`으로 되돌렸습니다. 두 변경 모두 smoke 전용이며, 일반 RL/HPT launcher에는 적용하지 않습니다.

17단계 real smoke 재실행 결과:

```text
log:
  logs/nohup/smoke_hpt.log

rollout dump:
  logs/rollout_data/smoke_qwen35_webgym_fully_async_hpt_tool_veomni_20260614_015834/1.jsonl

route summary:
  hpt/num_sft_routed = 2
  hpt/num_rl_routed = 2
  hpt/missing_tau_count = 2

assembled batch:
  RolloutSample objects = 4
  rows = 18
  composition = 2 SFT singleton rows + 2 RL rollout groups * 8 rows
  multi_modal_image_count = 98
  multi_modal_tensor_mib = 4685.63
```

확인된 내용:

- `Traceback`, `RuntimeError`, `ValueError`, `shape mismatch`, `CUDA out of memory`는 발생하지 않았습니다.
- SFT row는 `uid=sft_uid_*`, `score=1.0`, `web_osgym_env_reward_score=None` 형태로 dump됩니다. 두 SFT row의 `index`는 각각 `tau_smoke_spreadsheet_bold_header_1_2`, `tau_smoke_spreadsheet_calculate_product_prices_1_2`입니다.
- SFT row output에는 teacher reasoning, structured tool call, screenshot context image placeholders, final `DONE`이 포함됩니다. 즉 단순 dummy row가 아니라 `τ*` transcript가 Qwen chat template과 processor를 거쳐 learner batch에 들어갔습니다.
- RL fallback row는 `uid_sample_*` group으로 8개씩 묶이고, `web_osgym_env_reward_score=0.0`, `web_osgym_termination_reason`이 기록됩니다. missing tau row는 설계대로 warning/metric을 남기고 RL route로 들어갔습니다.
- `global_steps: 1`은 `fit_step()`에서 `_fit_update_actor()` 이후 `_fit_update_local_step()`이 호출되며 출력됩니다. 따라서 이번 smoke는 단순 batch assembly가 아니라 actor update 1 step까지 통과한 것으로 봅니다.

18단계 expanded mixed smoke 결과:

```text
dataset:
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/val.parquet

log:
  /NHNHOME/OSWorld/logs/nohup/smoke_hpt.log

rollout dump:
  /NHNHOME/OSWorld/logs/rollout_data/smoke_qwen35_webgym_fully_async_hpt_tool_veomni_20260614_051106

wandb:
  https://wandb.ai/eoeldroal-sogang-university/HPT_smoke/runs/963aw0o2

checkpoint:
  /NHNHOME/OSWorld/checkpoints/HPT_smoke/smoke_qwen35_0_8b_hpt_webgym_qwen37_tau_mixed_50_c12_missing/global_step_6
```

실행 설정은 smoke 전용으로 `max_user_turns=30`, `max_assistant_turns=30`, `rollout.total_rollout_steps=50`, `trainer.total_training_steps=50`, `actor_rollout_ref.actor.optim.total_training_steps=50`까지 늘렸습니다. 데이터셋은 18개 strict accepted `τ*` row와 32개 complexity 1-2 missing-tau fallback row로 구성했습니다.

최종 rollouter route count는 데이터셋 coverage와 정확히 맞았습니다.

```text
count/total_generated_samples = 50
hpt/num_sft_routed = 18
hpt/num_rl_routed = 32
hpt/missing_tau_count = 32
```

trainer는 `ppo_mini_batch_size=4`, `require_batches=1`이므로 `required_samples=4` 단위로 소비합니다. 이번 설정은 `50 % 4 != 0`이라 50개 중 48개 `RolloutSample`이 학습에 들어갔고, 마지막 2개는 queue 종료 시점에 `Collected 2/4 samples` 상태로 남았습니다. 이는 crash가 아니라 sample budget mismatch입니다. dump line count 기준으로 18개 SFT singleton row와 30개 RL rollout group이 실제 actor update에 들어갔습니다. 남은 2개는 missing-tau RL fallback group입니다.

확인된 HPT 핵심 동작:

- SFT route, `τ*` materialization, mixed `DataProto` assembly, actor loss, backward, checkpoint save가 모두 통과했습니다.
- `hpt/old_logprob_from_rollout=1.0`으로 RL old logprob anchor는 rollout logprob을 사용했습니다.
- `rollout_corr/hpt_sft_excluded_rows`와 `rollout_corr/hpt_rl_rows`가 batch composition과 맞게 찍혀 SFT row가 rollout correction/staleness filter에서 제외되는 경로를 확인했습니다.
- `actor/hpt/sft_loss_component`, `actor/hpt/rl_loss_component`, `actor/hpt/sft_response_token_count`, `actor/hpt/sft_nll`이 wandb/log에 실제 노출되었습니다. `sft_loss_component`가 음수인 것은 PPO-style objective가 `-advantage * ratio` 형태이기 때문이고, positive NLL은 `actor/hpt/sft_nll`에서 별도로 관찰합니다.
- RL row의 runtime `uid` grouping은 유지되었습니다. dump 검수 기준 RL group은 `uid_sample_*` 하나당 8 row씩 묶였습니다.

주의할 점:

- RL-only batch에서 `actor/hpt/rl_loss_component=0`, `actor/loss=0`, `grad_norm=0`이 자주 나타났습니다. dump를 보면 같은 prompt의 8개 rollout reward가 모두 0 또는 모두 1인 경우가 많아 GRPO group-relative advantage가 0이 된 결과입니다. uid grouping bug로 보지는 않습니다. RL branch gradient smoke를 보려면 같은 prompt group 안에서 success/failure가 섞이는 task를 별도로 잡아야 합니다.
- `response_length/max=66990`이 관찰되어 일부 SFT `τ*` response가 현재 `data.max_response_length=51200`보다 깁니다. run은 통과했지만, 이 상태를 장기 run에 그대로 두면 memory/contract 리스크가 큽니다. 다음 단계에서는 accepted `τ*`에 대한 processor 기준 length preflight를 추가하고, max length를 명시적으로 늘리거나 overlong `τ*`를 제외해야 합니다.
- `score/env:nan`은 SFT row에 env reward가 없어서 생기는 metric hygiene 문제입니다. 학습 실패는 아니지만 분석 로그에서는 RL-only env score와 HPT mixed score를 분리해 보는 편이 낫습니다.
- Qwen3.5-0.8B rollout에서 malformed tool call, unknown tool name warning이 많이 발생했습니다. 이는 HPT path보다는 작은 smoke 모델의 rollout 품질 문제에 가깝지만, RL reward 품질과 로그 해석에는 영향을 줍니다.
- clean-stop smoke는 `rollout.total_rollout_steps`를 `required_samples=4`의 배수인 48 또는 52로 맞춰야 합니다.

현재 1차 HPT 임시 실행 프로파일:

```text
dataset:
  /NHNHOME/OSWorld/data/webgym_hpt_tau_pr451_457_rows_444_tau/train.parquet

dataset rows:
  457 prompt-level rows
  tau-backed rows 444
  train split only

launcher:
  WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh

current launcher settings as of 2026-06-26:
  async_training.staleness_threshold=1.0
  async_training.max_inflight_prompt_groups=12
  async_training.max_completed_prompt_groups=24

current HPT shape:
  data.gen_batch_size=1
  actor_rollout_ref.rollout.n=6
  async_training.partial_rollout=True
  async_training.trigger_parameter_sync_step=4
  async_training.require_batches=1
  actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens=4096
```

2-knob rollout supply control을 도입했습니다. `async_training.max_inflight_prompt_groups=12`는 rollouter가 동시에 실행할 수 있는 global prompt group 수이고, `async_training.max_completed_prompt_groups=24`는 trainer를 기다리는 완료 prompt group budget입니다. 두 값이 명시되어 있으면 `actor_rollout_ref.rollout.agent.max_concurrent_samples_per_gpu=16`은 legacy fallback으로만 남습니다. 따라서 현재 HPT 런처는 4차 recovery profile로, 완료 backlog는 24 prompt group까지 허용하되 실행 중인 prompt group은 최대 12개로 제한해 SurfGym allocator timeout을 피하는 쪽에 둡니다.

호환성 규칙은 보수적으로 두었습니다. 새 키가 없으면 기존처럼 `max_concurrent_samples_per_gpu / rollout.n * rollout_gpu_count`로 active prompt group cap을 계산하고, completed cap은 기존 `max_required_samples`를 그대로 씁니다. 새 키가 있을 때만 in-flight cap과 completed/backlog cap이 분리됩니다.

중요: Web/OSGym prompt/image `windowing`은 현재 HPT 장기 실행 안정화 수단으로 사용하지 않습니다. `actor_rollout_ref.rollout.multi_turn.web_osgym_window_enable=True` 경로에는 치명적인 오류가 있는 것으로 판단하므로, 이 문제의 완화책에서 제외합니다. 따라서 입력/메모리 안정화는 기존 windowing path가 아니라 episode 길이 제한, 안전한 이미지 입력 상한, 잔여 browser/process 정리, active trajectory 수 조정으로 다룹니다. SGLang capacity 축소는 RAM/VRAM 방어용 보조 수단일 수 있지만, 아래 GPU util 병목의 핵심 해결책은 아닙니다.

**tau_star_457 live run에서 발견한 rollout throughput 병목**

2026-06-18 live run의 최종 결론은 명확합니다. GPU util이 낮은 것은 SGLang capacity가 부족해서가 아니라, **rollouter가 SGLang에 generation request를 지속적으로 공급하지 못하는 구조** 때문입니다. VRAM은 대부분 점유되어 있어도 SM util은 긴 시간 0%에 가깝고, 일부 GPU에서만 짧은 generation burst가 관찰되었습니다. 즉 model server가 계속 꽉 차 있는 상태가 아니라, upstream에서 요청 공급이 끊기는 상태입니다.

최종 원인 체인은 아래입니다.

```text
max_concurrent_samples_per_gpu=16
/ rollout.n=8
=> rollout GPU당 prompt group 2개
=> 4 rollout GPU 전체 active prompt group 8개
=> active trajectory 64개

prompt group 내부 8개 trajectory가 모두 끝나야 RolloutSample 반환
+ completed_samples 24 >= max_completed_prompt_groups 24 시 pause
+ WebOSGym full_accumulated_prompt가 screenshot 15-22장을 후반 generation에 계속 포함
+ 긴 multi-turn / invalid tool-call / straggler trajectory
=> SGLang generation request 공급이 burst성으로 끊김
=> GPU util이 낮음
```

현재 설정의 실제 동시성은 다음처럼 계산됩니다.

```text
rollout.n = 8
max_concurrent_samples_per_gpu = 16
resolved prompt groups per GPU = 16 / 8 = 2
rollout server/GPU count = 4
active prompt groups = 2 * 4 = 8
active trajectories = 8 * 8 = 64
```

여기서 `max_concurrent_samples_per_gpu`라는 이름은 오해하기 쉽습니다. 현재 구현상 이 값은 prompt group budget이 아니라 trajectory budget에 가깝고, [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:46)의 `resolve_max_concurrent_rollout_samples_per_gpu()`에서 `rollout.n`으로 나누어 prompt group 수로 환산됩니다. 따라서 `16`은 GPU당 prompt group 16개가 아니라 `16 / 8 = 2`개입니다.

동시에 `required_samples=4`, `async_training.staleness_threshold=1.0`, `async_training.trigger_parameter_sync_step=2`이면 rollouter 내부 cap은 아래처럼 잡힙니다.

```text
max_required_samples
  = required_samples * (staleness_threshold + 1) * trigger_parameter_sync_step
  = 4 * 2 * 2
  = 16 prompt groups
```

이전 구현에서는 `max_required_samples`가 queue cap, active cap, staleness pause 기준을 동시에 맡았습니다. 그래서 `staleness_samples 16 >= max_required_samples 16`에 도달하면 rollouter가 `Received pause signal, waiting for remaining tasks to return...` 상태로 들어갔고, 이미 끝난 trajectory가 많더라도 같은 prompt group의 straggler가 남아 있으면 slot이 회수되지 않았습니다.

현재 구현은 이 부분을 두 개의 knob으로 분리합니다.

```text
max_inflight_prompt_groups
  동시에 실행 중인 prompt group 수 제한
  목적: SGLang request 공급 유지

max_completed_prompt_groups
  완료되어 trainer를 기다리는 prompt group 수 제한
  목적: queue/backlog/RAM 폭주 방지
```

started/in-flight prompt group은 더 이상 completed/staleness budget을 소모하지 않습니다. generation이 끝난 뒤, HPT gate와 queue put 직전에 completed slot을 예약합니다. completed budget이 이미 꽉 찼으면 해당 prompt group은 이어서 생성하거나 queue에 넣지 않고, console log를 남긴 뒤 drop합니다. 이렇게 하면 in-flight를 넉넉히 유지하면서도 learner가 소비하지 못한 완료 sample이 무한히 쌓이지 않습니다.

관측된 병목 구조:

- [detach_utils.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/detach_utils.py:105)의 `prepare_single_generation_data()`가 prompt 하나를 `rollout.n=8`개 row로 repeat합니다.
- [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:594)의 `active_tasks`는 trajectory가 아니라 prompt group task를 셉니다. 현재 `max_concurrent_samples=8`은 8개 prompt group이라는 뜻입니다.
- [agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/agent_loop.py:1206)의 `_collect_raw_outputs()`는 group 내부 8개 trajectory를 `asyncio.gather(*tasks)`로 실행하고, 8개가 전부 끝날 때까지 반환하지 않습니다.
- [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:618)의 `_process_single_sample_streaming()`은 `generate_sequences_single(...)` 전체 반환을 기다린 뒤에야 HPT gate와 queue put을 수행합니다.
- [hpt_gate.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_gate.py:79)의 HPT gate는 정확히 `rollout.n`개 score를 요구합니다. 따라서 7/8 trajectory가 끝나도 나머지 1개가 끝나기 전까지 prompt-level sample은 learner queue로 들어갈 수 없습니다.
- [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:858)의 pause 조건은 이제 `completed_samples >= max_completed_samples`입니다. started/in-flight group 수는 별도의 `max_inflight_prompt_groups`로 제어합니다.
- [web_tool_agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/web_tool_agent_loop.py:349)의 WebOSGym generation input은 windowing off일 때 `agent_data.messages`와 `agent_data.image_data` 전체를 그대로 사용합니다. 따라서 후반 trajectory는 텍스트 token 수가 작아 보여도 실제 VLM call에는 누적 screenshot이 계속 들어갑니다.

이번 trace의 정량 결과:

```text
completed groups: 17
incomplete groups: 7
incomplete group 안에서 이미 끝났지만 묶여 있는 trajectory: 24

completed group의 first-to-last 완료 gap:
  p50 1074s
  p90 1620s
  max 2396s

image_span_count:
  p50 15
  p90 22
  max 23

correlation:
  elapsed vs image_count  = 0.755
  elapsed vs turns        = 0.749
  elapsed vs response_sum = 0.682
```

이 수치는 두 가지를 보여줍니다. 첫째, prompt group 내부 straggler가 실제로 매우 큽니다. 일부 trajectory가 끝났더라도 같은 group의 마지막 trajectory가 10-40분 가까이 늦으면 prompt-level sample 전체가 learner queue로 넘어가지 못합니다. 둘째, text prompt token count만 보고 입력이 작다고 판단하면 안 됩니다. `prompt_max`는 대략 2.3k-2.8k 수준으로 작아 보여도, VLM 입력에는 screenshot 15-22장이 붙고 이것이 지연과 강하게 상관됩니다.

20초 dmon sample에서도 rollout GPU 전체 평균 SM util은 약 22.9%였고, GPU4/GPU7만 주로 뜨고 GPU5/GPU6은 거의 쉬었습니다. 이후 짧은 재관측에서도 특정 GPU만 burst를 찍었습니다. 이는 SGLang이 capacity 한계로 꽉 찼다는 증거가 아니라, generation request가 sparse하게 들어오고 일부 replica/GPU에만 burst로 몰린다는 증거입니다. load balancer/sticky session은 이런 burst skew를 만들 수 있는 부차 원인이지만, 전체 GPU가 길게 쉬는 주원인은 아닙니다.

추가 실측 결과:

- running HPT load를 유지한 채 별도 SurfGym session을 하나 열어 model 없이 `start -> action -> reward`를 직접 측정했습니다.
- 단일 action call은 12회 기준 `http_ms` median 1208.8ms, mean 1213.8ms, p90 1257.2ms였습니다. JSON parse는 0.2ms 미만, client-side image decode는 median 25.6ms였습니다.
- 4개 primitive action을 하나의 bundled action call로 보내면 bundle 전체가 1323-1354ms였고, action당 amortized cost는 약 331-339ms였습니다.
- tool parsing/normalization 자체는 20,000회 microbench 기준 median 0.008ms였습니다. 따라서 model 제외 병목은 parser가 아니라 action HTTP, Playwright execute, screenshot/observation 생성 쪽입니다.
- 원인은 [service.py](/NHNHOME/OSWorld/surfgym/packages/surfgym-runtime/src/surfgym_runtime/wavepool/instance/service.py:239)의 `_screenshot_state()`가 모든 screenshot 전에 `await asyncio.sleep(1)`을 무조건 수행하기 때문입니다. action response는 항상 screenshot을 포함하므로, 현재 agent loop는 observation 1회마다 최소 1초 floor를 갖습니다.
- 현재 64개 trajectory trace는 trajectory당 assistant turn median 19, executed action median 18입니다. 완료된 19개 summary 기준으로도 executed action median은 13, max는 29입니다. 따라서 한 trajectory마다 최소 13-18초 수준의 screenshot sleep floor가 들어가며, 이는 model generate 밖 wall time의 확실한 병목입니다.
- 30초 동시 관측에서는 action log 증가가 없는 구간에도 GPU가 대부분 0%였고, GPU 5만 짧게 100% burst를 찍었습니다. 즉 병목은 screenshot sleep 하나만은 아니고, 긴 model generation burst, prompt group barrier, invalid action long-tail이 함께 작동합니다. 다만 screenshot floor는 코드상 확정된 고정 비용이므로 가장 먼저 줄일 수 있는 대상입니다.
- 추가 180초 live monitor에서는 10초 window 단위로 action/log/file update가 0인 구간이 여러 번 나왔고, GPU util도 0%였습니다. 반면 generation burst가 생길 때도 모든 rollout GPU가 지속적으로 차는 것이 아니라 특정 GPU 1-3개만 짧게 96-100%를 찍었습니다. 이 결과는 긴 idle이 단순히 1초 screenshot delay의 반복만으로 생기는 것이 아니라, active generation request 자체가 충분히 촘촘하지 않다는 점을 보여줍니다.

정리하면, 이전 trace에서 확인된 큰 구조 원인은 **prompt group을 scheduling/queue 단위로 쓰면서 group 내부 trajectory 완료를 즉시 재충전하지 못하는 구조**입니다. 현재 구조에서는 nominal 64-96 trajectory가 떠 있어도, 먼저 끝난 trajectory slot이 같은 group의 long-tail trajectory 뒤에 묶입니다. 그 결과 시간이 지날수록 실제로 SGLang에 generation request를 공급하는 live trajectory 수가 줄고, GPU는 짧은 burst 후 긴 idle에 빠집니다.

다만 2026-06-19 `max_inflight_prompt_groups=12`, `max_completed_prompt_groups=24` live run을 다시 본 결과, group barrier 하나만으로는 현재 효율 저하를 충분히 설명하지 못합니다. 추가로 확인된 강한 원인은 아래입니다.

```text
loop collection waits:
  3879.97s, 143.43s, 2240.69s, 492.66s

trainer state:
  16:06 이후 다음 batch를 기다림
  trainer dump는 4.jsonl에서 멈춤

rollouter trace:
  step_1..54 trajectory 파일과 screenshot은 계속 갱신
  432 trajectory dirs 중 377 summary.json 생성
  complete prompt group 42개, incomplete prompt group 12개

current monitor tail:
  completed_samples=6
  staleness_samples=6
  total_generated_samples=22
  hpt/num_rl_routed=6
  hpt/num_sft_routed=16
  mq_queue_size=0
  active_tasks_size=12
  pending_queue_size=128
```

핵심은 `trajectory.jsonl`과 `summary.json`만 보면 많은 trajectory가 계속 진행 또는 완료되고 있지만, learner queue로 들어가는 prompt group은 부족하다는 점입니다. 특히 현재 run에서는 `Dropped infra-aborted sample group ... before HPT gate and queue put`가 23회 확인되었습니다. 전체 trajectory 기준으로는 456개 중 summary 390개, complete prompt group 45개, incomplete prompt group 12개이고, `stop_reason="abort"` trajectory file 119개, `response_token_count=0` file 87개였습니다.

```text
dropped infra-aborted prompt groups:
  sample_0_4, sample_0_13, sample_0_14, sample_0_15, sample_0_16,
  sample_0_17, sample_0_18, sample_0_20, sample_0_21, sample_0_22,
  sample_0_23, sample_0_19, sample_0_28, sample_0_29, sample_0_30,
  sample_0_31, sample_0_32, sample_0_33, sample_0_34, sample_0_36,
  sample_0_37, sample_0_39, sample_0_40
```

이 group들은 일부 또는 전체 trajectory가 `summary.json`까지 생성되어 있어도, 내부 generation turn 중 하나라도 `stop_reason="abort"`가 찍히면 HPT rollouter가 group 전체를 HPT gate와 queue put 전에 버립니다. 예를 들어 `step_23`은 8/8 summary가 모두 있고 summary상 termination은 `system_stop`이지만, 실제 `trajectory.jsonl` 첫 assistant turn에 `response_token_count=0`, `stop_reason="abort"`가 섞여 있어 group 전체가 drop되었습니다.

당시 WebTool loop와 rollouter의 의미는 다음이었습니다.

```text
SGLang returns stop_reason in {"abort", "aborted"}
  -> WebTool loop sets agent_data.extra_fields["infra_abort"] = True
  -> partial_rollout=False 이므로 해당 turn을 재시도하지 않음
  -> HPT rollouter sees infra_abort marker
  -> prompt group 전체를 queue put 전에 drop
```

2026-06-19 추가 코드 추적 결과, 이 abort의 가장 강한 발생 경로는 parameter sync였습니다. `async_training.partial_rollout=False`일 때 README는 "sync 시 active task 완료를 기다리고 새 task를 넣지 않는다"고 설명하지만, 실제 `CheckpointEngineManager.update_weights()`는 backend가 `naive`가 아니면 설정과 무관하게 모든 rollout replica에 `abort_all_requests()`를 먼저 호출합니다. SGLang 쪽 구현은 이를 `pause_generation(mode="abort")`로 전달하고, 그 결과 in-flight generation이 `stop_reason="abort"`로 반환됩니다. 당시 WebTool loop는 abort 출력을 별도 재시도하지 않고 tool call 없는 assistant turn으로 기록한 뒤 `system_stop` 종료처럼 summary를 남길 수 있었습니다. 그래서 `summary.json`만 보면 정상 종료처럼 보이지만, `trajectory.jsonl` 내부 assistant turn에는 abort marker가 남고 HPT rollouter가 group 전체를 drop했습니다.

로그 시간순서도 이 경로와 맞습니다.

```text
15:17:43  trainer global_steps=2 local_trigger_step=2
15:17:43  infra-abort drop sample_0_4, sample_0_20
          이후 sync 중/직후 sample_0_18, sample_0_13 등 추가 drop
15:18:41  _fit_update_weights finished, param_sync=58.0s
15:18:41  reset_staleness, then next queue request
```

따라서 당시 병목은 "straggler가 느리다"보다 더 앞단에 있었습니다. sync 한 번이 active generation을 끊고, 끊긴 group을 HPT가 학습 queue 밖으로 버리며, 남은 long-tail group만 계속 active slot을 잡았습니다. 이후 `partial_rollout=True` recovery를 구현해 sync abort로 인한 group drop은 줄였지만, recovered trajectory가 끝까지 살아남으면서 장문/반복 tail을 더 오래 물고 가는 새로운 throughput tradeoff가 드러났습니다.

따라서 현재 효율 병목은 단순히 "느린 straggler"만이 아닙니다. 실제로는 아래 세 가지가 겹칩니다.

```text
1. parameter sync -> SGLang abort 발생
2. HPT infra-abort group 전체 drop
3. 남은 active group의 long-tail straggler
=> trainer가 required_samples=4를 채우지 못해 장시간 대기
=> rollout GPU에는 sparse burst만 들어감
```

또 하나의 관측은 SGLang CPU-side 비용입니다. 60초 `nvidia-smi dmon`에서는 rollout GPU 4-7 중 대부분 시간이 0% SM이고, GPU 5/6/7만 짧게 93-100% burst를 찍었습니다. 최신 snapshot에서도 GPU7만 95%를 찍고 GPU4-6은 0%였습니다. 같은 시각 `sglang::scheduler`는 각 프로세스가 약 124-125% CPU를 쓰고 RSS도 약 49GB-172GB까지 올라갔으며, `ray::SGLangHttpServer.generate`도 각 80-90% CPU와 수십 GB RSS를 사용했습니다. 시작 로그에는 `Triton is not supported on current platform, roll back to CPU.` 경고도 있습니다. 이 경고가 attention hot path 전체를 CPU로 내린다는 뜻으로 단정할 수는 없지만, 현재는 더 이상 "보조 관측"으로 버리면 안 됩니다. full accumulated multimodal prompt, image preprocessing, scheduler/waiting queue, HTTP serialization 중 어느 경계에서 GPU 공급이 끊기는지 별도 계측해야 합니다.

따라서 `max_num_seqs`나 `max_num_batched_tokens`를 줄이는 식의 SGLang capacity 조정은 여전히 1차 해결책으로 보지 않습니다. 다만 현재 root-cause 후보는 아래처럼 갱신합니다.

```text
강함:
  parameter sync -> SGLang abort -> HPT infra-abort group drop -> learner queue starvation
  prompt group 8/8 barrier와 long-tail trajectory
  full_accumulated_prompt로 인한 후반 VLM image span 15-22장

중간:
  SGLang scheduler/HTTP/image preprocessing CPU-side 병목
  rollout GPU replica별 burst skew
  action마다 screenshot 1초 floor

약함 또는 보조:
  max_num_seqs / max_num_batched_tokens capacity 부족
  host RAM OOM. 현재 관측 시점에는 2.2TiB 중 available 약 1.1TiB
```

다음 분석은 trajectory-level scheduling 구현으로 바로 뛰지 않고, 먼저 sync/abort 계약과 SGLang CPU 경계 계측을 추가해 실제 공급 손실을 닫는 순서로 진행합니다. 현재 live run은 계측 추가 전 코드로 시작했기 때문에 `server_id`, `image_count`, `remote_generate_ms` 같은 새 abort 진단 필드는 다음 재시작 run에서 확인해야 합니다.

2026-06-19 16:55-16:57에 같은 시간축으로 live run을 125초 관측했습니다.

```text
rollout GPU util, 5초 sample 평균:
  GPU4 ~= 31%
  GPU5 ~=  8%
  GPU6 ~= 16%
  GPU7 ~= 12%
  전체 평균 ~= 17%

같은 125초 window:
  trajectory files: 456 -> 456
  summary files:    392 -> 397
  trainer dumps:      5 -> 5
  action log delta:  약 30
  UnitTrace delta:    5
  SGLang scheduler CPU: 약 497% / 5 processes
  SGLang HTTP CPU:      약 339% / 5 processes
```

이 결과는 현재 util 저하가 "GPU가 하나도 일을 못 한다"가 아니라, **일부 rollout GPU에만 짧은 generation burst가 들어오고 나머지 시간에는 SGLang에 지속적인 request 공급이 없는 상태**임을 보여줍니다. 더 중요한 점은 125초 동안 새 trajectory가 하나도 시작되지 않았다는 것입니다. `summary.json`만 5개 늘었으므로, rollouter는 새 prompt group을 공급하는 것이 아니라 이미 떠 있는 12개 group 내부의 남은 trajectory가 끝나기만 기다리고 있었습니다.

같은 시점 incomplete group은 아래처럼 남아 있었습니다.

```text
step_45  7/8
step_47  7/8
step_48  6/8
step_49  6/8
step_50  1/8
step_51  2/8
step_52  3/8
step_53  2/8
step_54  1/8
step_55  2/8
step_56  0/8
step_57  0/8
```

코드상 이유는 명확합니다. `FullyAsyncRollouter._processor_worker()`는 `len(active_tasks) >= max_concurrent_samples`이면 새 sample을 넣지 않고 active task 하나가 끝날 때까지 기다립니다. 그런데 active task 하나는 개별 trajectory가 아니라 prompt group입니다. `_process_single_sample_streaming()`은 `generate_sequences_single(source_batch)`를 기다리고, 그 아래 `AgentLoopWorker._collect_raw_outputs()`는 batch 안의 `rollout.n=8` trajectory를 `asyncio.gather(*tasks)`로 모두 기다립니다. 따라서 7/8이 완료된 prompt group도 실행 slot 하나를 계속 붙잡고, 새 prompt group은 시작되지 않습니다.

현재 관측된 낮은 util의 직접 원인은 아래입니다.

```text
active prompt group cap = 12
각 group은 내부 8개 trajectory가 모두 끝나야 반환
125초 동안 새 trajectory 0개 시작
남은 trajectory들은 generate/action/observation을 번갈아 수행
generate request는 일부 replica/GPU에만 burst로 도착
=> rollout GPU 평균 util 약 17%
```

따라서 현재 util 문제의 1차 원인은 SGLang capacity 부족도, Surfgym 서버 정지/느림도 아닙니다. **prompt-group 단위 active scheduling이 실제 실행 slot을 묶어 두고, 그 위에 sync abort/drop과 긴 multimodal/action trajectory가 겹쳐 learner queue와 SGLang request 공급을 동시에 말리는 구조**입니다.

추가로, "몇 개 trajectory가 살아 있다면 그래도 몇 개 GPU가 계속 살아 있어야 하는 것 아닌가?"라는 의문을 현재 trace로 다시 분해했습니다. 답은 **alive trajectory와 active GPU generation은 같은 상태가 아니다**입니다. WebOSGym trajectory는 아래 상태를 반복합니다.

```text
model generate
  -> tool parsing
  -> SurfGym action HTTP
  -> Playwright action
  -> screenshot/observation
  -> prompt/image 재구성
  -> 다음 model generate
```

`trajectory.jsonl`에는 `generate_enter`/`generate_done` 경계가 없고, 현재 live run은 새 진단 코드가 반영되기 전이라 동시 generation 수를 직접 카운트할 수는 없습니다. 하지만 2026-06-19 17:00 이후 open trajectory 88개를 보면 age bucket은 `<5s=20`, `5-30s=40`, `30-120s=25`, `120s+=3`이었고, 마지막 기록은 대부분 `last_stop=stop`인 assistant turn입니다. 즉 많은 trajectory가 "다음 generate 요청을 이미 GPU에서 돌리는 중"이라기보다, 방금 generate/action/observation 한 턴을 끝내고 다음 turn 준비 또는 tool/action 경계에 흩어져 있습니다. 이 상태에서는 88개 trajectory가 살아 있어도 실제 SGLang generate request는 1-3개 replica에만 burst로 들어갈 수 있습니다.

비동기 학습 overlap도 현재는 거의 얻지 못하고 있습니다. 현재까지 metric이 완전히 찍힌 trainer step 기준:

```text
step 1:
  timing_s/gen              3891.1s
  fully_async/total_wait    3880.0s
  timing_s/update_actor       96.0s
  timing_s/step             3987.5s
  trainer idle ratio           97.6%
  update_actor fraction         2.4%

step 2:
  timing_s/gen              2399.2s
  fully_async/total_wait    2384.1s
  timing_s/update_actor      102.4s
  timing_s/step             2560.1s
  trainer idle ratio           93.7%
  update_actor fraction         4.0%
```

따라서 trainer GPU와 rollout GPU가 거의 동시에 일하지 않는다는 관측은 맞습니다. 이유는 trainer update가 불가능해서가 아니라, trainer가 4개 prompt group batch를 받을 때까지 수십 분 기다리는 시간이 압도적으로 길기 때문입니다. 비동기 구조의 이점은 "rollout이 계속 queue를 채우는 동안 trainer가 짧게 자주 update"할 때 생기는데, 현재는 queue가 비고 active group이 long-tail에 묶여 있어 trainer가 대부분 대기합니다.

현재 util 저하를 phase로 나누면 더 명확합니다.

```text
Phase A: reset 직후 / 새 group 시작
  새 trajectory가 대량 시작되고 prompt image count가 작음
  rollout GPU 4-6이 60-98%까지 올라감
  => 하드웨어나 SGLang capacity 자체가 원인은 아님

Phase B: group aging / long-tail
  active_tasks_size=12로 cap이 꽉 참
  새 trajectory 시작이 멈춤
  group 내부 일부 trajectory만 action/generate를 오가며 진행
  rollout GPU는 1-2개만 짧게 burst, 평균 util 10-20%대로 하락

Phase C: trainer batch가 간신히 모임
  trainer update_actor는 약 100초만 수행
  전체 step에서 2-4% duty cycle

Phase D: parameter sync
  CheckpointEngineManager가 in-flight SGLang request를 abort
  HPT rollouter가 abort marker가 있는 group을 queue 전에 drop
  이후 reset_staleness, 다시 Phase A로 돌아감
```

즉 본질은 단일 병목이 아니라 **queue starvation cycle**입니다.

```text
prompt-group active cap
  + group 내부 n=8 gather barrier
  + WebOSGym action/observation/prompt-build gap
  + full accumulated multimodal prompt
  + parameter-sync abort/drop
=> trainer queue가 비고
=> trainer GPU duty cycle 2-4%
=> rollout GPU도 sparse burst만 수행
=> 전체 async overlap 거의 없음
```

다음 실험은 이 cycle 중 어느 고리를 끊는지 명확히 분리해야 합니다.

1. 계측 우선:
   - `generate_enter/generate_done`, `tool_enter/tool_done`, `prompt_build_enter/done`을 live log로 남겨 실제 동시 SGLang generation 수를 직접 카운트합니다.
   - rollouter monitor에 active group의 `0/8 ... 8/8` 분포, stranded completed trajectory 수, active group age p50/p90/max를 추가합니다.
   - trainer의 `update_actor_start/end`, `param_sync_start/end`를 로그로 남겨 rollout GPU util과 같은 시간축에서 overlap을 봅니다.

2. sync/abort 우선 실험:
   - `partial_rollout=True` recovery는 구현해 현재 launcher에서 사용합니다. 의도는 parameter sync abort가 최종 `stop_reason=abort`로 HPT drop까지 전파되는 일을 줄이는 것입니다.
   - 이제 남은 실험은 recovered trajectory가 장문/반복 tail을 끝까지 물고 가면서 throughput을 악화시키는지 보는 것입니다.
   - `trigger_parameter_sync_step`을 더 키우는 실험은 off-policy/staleness tradeoff가 있으므로 성능 실험이 아니라 throughput 원인 분리 실험으로 먼저 봅니다.
   - 장기적으로는 checkpoint sync가 active request를 어떻게 pause/drain/abort해야 하는지 README 계약과 실제 구현을 맞춰야 합니다.

3. scheduling 실험:
   - `trajectory-level scheduling + prompt-level accumulator`는 여전히 핵심 구조 개선 후보입니다.
   - 다만 이것만 먼저 구현하면 sync abort/drop과 trainer queue starvation을 완전히 해결했다는 보장이 없습니다. 위 계측으로 active generation 수와 drop 원인을 같이 봐야 합니다.

4. input/action 비용 실험:
   - known-bad windowing은 쓰지 않습니다.
   - 대신 안전한 image cap/sampling, screenshot settle delay 축소, action bundling을 각각 독립 실험합니다.
   - 이들은 root scheduling을 대체하는 해결책이 아니라, long-tail과 group aging을 줄이는 보조 축입니다.

**rollout throughput 개선 방향**

우선 계측 기준을 고정합니다. 설정을 바꿀 때마다 아래 값을 같은 window에서 비교합니다.

```text
time_to_first_loop_collection_completed
completed prompt groups per minute
trajectory summaries per minute
per-group completion distribution, e.g. 0/8 ... 8/8
stranded completed trajectories in incomplete groups
first-to-last completion gap per prompt group
image_span_count per generation
invalid tool-call rate
mean/max assistant turns per trajectory
SGLang per-GPU dmon util burst density
host RAM and Chrome/Playwright process count
```

1차 개선은 네 축으로 분리합니다. 첫째는 scheduling 단위를 trajectory 수준으로 바꾸어 slot leakage를 제거하는 구조 개선입니다. 둘째는 prompt/image 입력 누적을 안전하게 줄여 VLM call 자체를 가볍게 만드는 것입니다. 셋째는 action/observation 1회 비용을 줄여 trajectory long-tail을 완화하는 것입니다. 넷째는 임시 완화로 active prompt group 수를 늘려 GPU idle 구간을 줄이는 것입니다.

Scheduling 구조 축:

- 올바른 방향은 rollouter의 active capacity를 prompt group이 아니라 개별 trajectory attempt 기준으로 관리하는 것입니다.
- prompt 하나의 `n=8` 결과가 HPT/GRPO에 필요하다는 계약은 유지하되, group 내부 trajectory를 독립 future로 띄우고 완료되는 즉시 trajectory slot을 반환해야 합니다.
- 완료된 trajectory는 `group_uid`/`prompt_uid`별 accumulator에 모읍니다. accumulator가 8개 완료 결과를 모았을 때만 기존처럼 HPT gate를 호출하고 prompt-level `RolloutSample`을 queue에 넣습니다.
- 이렇게 하면 HPT gate의 `rollout.n`개 score 요구는 유지하면서도, 7/8 완료 group 하나가 rollouter 전체 capacity를 잠그지 않습니다.
- 중요한 점은 queue와 trainer 계약을 곧바로 trajectory 단위로 바꾸지 않는 것입니다. queue에는 계속 prompt-level `RolloutSample`을 넣고, accumulator는 queue 앞 rollouter 내부에 둡니다. 이러면 HPT/GRPO의 prompt-level `n`개 score 계약은 유지하면서 실행 slot만 trajectory 단위로 회수할 수 있습니다.
- long-tail trajectory에는 별도 timeout/drop/retry policy가 필요합니다. 이 정책은 training semantics를 바꾸므로, silent fallback이 아니라 명시적 metric과 route metadata를 남겨야 합니다.

Prompt/image 입력 축:

- 현재 known-bad `web_osgym_window_enable=True` path는 사용하지 않습니다. 이 경로는 windowing correctness 문제가 있어 장기 실행 안정화 수단에서 제외합니다.
- 대신 generation input boundary에서 안전한 screenshot 상한을 별도 설계합니다. 예를 들면 최근 K장, 시작/중간/마지막 샘플링, 또는 action summary와 결합한 이미지 샘플링처럼 `AgentLoopOutput`/materialization 계약을 깨지 않는 방식이어야 합니다.
- 이 개선은 단순 메모리 최적화가 아니라 throughput 최적화입니다. 후반 VLM call이 screenshot 15-22장을 포함하면 generation latency와 straggler 확률이 커지고, 이는 group barrier를 통해 GPU idle로 증폭됩니다.
- 적용 전후에는 `image_span_count`, generation elapsed, response token count, reward/success를 함께 비교합니다. 이미지 상한이 정책 품질을 크게 해치면 throughput은 좋아져도 학습 signal이 망가질 수 있습니다.

Action/observation cost 축:

- `_screenshot_state()`의 hard-coded 1초 sleep을 training profile에서 줄이거나, config/env로 조정 가능하게 만듭니다.
- 바로 0으로 없애기 전에 spreadsheet/WebOSGym task에서 `0ms`, `100ms`, `200ms`, `500ms`, `1000ms`를 비교합니다. 측정 기준은 action HTTP latency, screenshot correctness, reward stability, flaky action 여부입니다.
- action 후 UI 안정화가 필요한 task가 있을 수 있으므로 전역 삭제보다는 configurable settle delay가 안전합니다.
- 별도 코드 변경 없이 당장 가능한 완화는 action bundling입니다. 현재 protocol은 bundled action을 지원하고, 실측상 4개 action bundle은 action당 비용을 약 1.21초에서 약 0.33초로 줄였습니다. 다만 관측 없이 여러 동작을 묶으면 정책 품질이 떨어질 수 있으므로, `MOVE_TO+CLICK`, `CLICK+TYPING+PRESS`처럼 local certainty가 높은 조합부터 프롬프트/스키마로 유도합니다.

Active generation/group completion 축:

- 현재 64개 trajectory trace 기준 screenshot이 붙는 action payload turn은 trajectory당 median 18.5회이고, primitive action은 median 20회입니다. multi-action turn은 median 1회뿐입니다. 따라서 bundling은 보조 개선이며, 전체 long idle의 주 원인으로 보면 안 됩니다.
- 완료 trajectory 35개 기준 executed action median은 16, `num_turns` median은 34입니다. 각 trajectory가 길고, group 안의 일부 trajectory가 늦게 끝나면 8/8 barrier 때문에 trainer에 아무 것도 못 들어갑니다.
- 따라서 concurrency sweep은 observation delay 축소와 별개로 필요합니다. 목표는 GPU에 더 많은 independent generation request를 공급하고, 한 group의 long-tail이 전체 learner를 굶기지 않게 만드는 것입니다.

설정 sweep은 이제 `max_concurrent_samples_per_gpu`를 직접 키우는 방식이 아니라, in-flight prompt group cap과 completed backlog cap을 분리해서 봅니다. 현재 런처는 4차 recovery profile인 `12/24`를 사용합니다.

```text
1차 baseline:
  legacy max_concurrent_samples_per_gpu = 16
  resolved active prompt groups = 8
  max_completed_prompt_groups = max_required_samples = 16

2차:
  max_inflight_prompt_groups = 32
  max_completed_prompt_groups = 16
  staleness_threshold = 1.0
  active prompt groups <= 32
  completed prompt groups <= 16
  active trajectories <= 32 * rollout.n = 256

3차 failed:
  max_inflight_prompt_groups = 32
  max_completed_prompt_groups = 24
  staleness_threshold = 1.0
  active prompt groups <= 32
  completed prompt groups <= 24
  active trajectories <= 32 * rollout.n = 256

4차 recovery current:
  max_inflight_prompt_groups = 12
  max_completed_prompt_groups = 24
  staleness_threshold = 1.0
  active prompt groups <= 12
  completed prompt groups <= 24
  active trajectories <= 12 * rollout.n = 96

다음 후보:
  max_inflight_prompt_groups = 16
  max_completed_prompt_groups = 24
  staleness_threshold = 1.0
  active prompt groups <= 16
  completed prompt groups <= 24
```

3차 `32/24` run은 32 prompt group, 즉 최대 256 trajectory를 동시에 열도록 동작했고, SurfGym의 현재 wavepool capacity를 초과해 `Web/OSGym start failed ... Deadline exceeded in allocate`가 반복되었습니다. 해당 run에서 rollouter 내부 설정은 `max_concurrent_samples=32`, `max_concurrent_trajectories=256`, `max_completed_samples=24`로 정상 반영되었으므로, 실패 원인은 HPT loss나 SGLang이 아니라 Web/OSGym allocator capacity 초과로 봅니다.

4차 `12/24`는 active supply를 96 trajectory 수준으로 낮춰 allocator timeout을 먼저 피하는 recovery profile입니다. completed backlog는 24로 유지해 trainer가 조금 늦게 소비하는 동안 완료된 prompt group을 보존합니다. 이 설정이 안정적이면 다음 후보는 `16/24`입니다. `16/24`는 최대 128 trajectory로 현재 SurfGym의 이론상 context 수와 맞닿기 때문에, 12/24에서 allocate timeout이 사라지는 것을 먼저 확인한 뒤에만 올립니다.

두 번째 후보는 `rollout.n` 축소입니다. `n=8`은 group-relative advantage와 HPT routing 판단에는 유리하지만, web task에서는 8개 trajectory 중 늦은 몇 개가 prompt-level sample 전체를 막는 barrier가 됩니다. Stage A/B에서도 첫 learner update가 지나치게 늦으면 `rollout.n=4` profile을 별도로 검토합니다. 이는 GRPO/HPT 통계 자체를 바꾸므로 launcher에서 조용히 바꾸지 말고, 별도 실험 profile로 비교해야 합니다.

세 번째 후보는 invalid tool-call long-tail 제거입니다. `TYPE`, malformed `TYPING` 같은 출력은 reward 품질 문제이자 throughput 문제입니다. tool schema/prompt mismatch인지, 모델이 도구 포맷을 제대로 따르지 못하는지, 또는 alias를 허용해야 하는지 별도 dump로 확인합니다. 단순히 warning을 무시하면 episode length와 group barrier가 계속 악화됩니다.

구조적 개선이 최종 해결책입니다. 단, partial group을 queue에 넣는 방식은 HPT/GRPO 계약을 바꾸므로 v1 기본 해결책으로 두지 않습니다. v1에서 더 타당한 구조는 **trajectory-level scheduling + prompt-level accumulator**입니다. config sweep, screenshot delay 축소, image input capping은 현 run을 살리는 완화책이며, root fix를 대체하지 못합니다.

실행은 사용자가 이미 맞춘 shell 환경에서 아래처럼 합니다. 환경 변수 주입은 기본적으로 쓰지 않습니다.

```bash
mkdir -p logs/nohup

nohup bash WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh \
  > logs/nohup/hpt_tau_star_457.log 2>&1 &

tail -f logs/nohup/hpt_tau_star_457.log
```

최근 `tau_star_457` HPT run 점검 결과:

```text
main log:
  /NHNHOME/OSWorld/logs/nohup/hpt_tau_star_457.log

rollout dump (first empty-padding crash):
  /NHNHOME/OSWorld/logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260617_222909/{1..8}.jsonl

rollout dump (post-empty-padding retry):
  /NHNHOME/OSWorld/logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260618_031233/

WebOSGym trajectory trace:
  /NHNHOME/OSWorld/logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260617_222909/step_32/

checkpoint:
  /NHNHOME/OSWorld/checkpoints/HPT_main/qwen35_9b_hpt_tau_star_457_v1/global_step_4
```

이 run은 RAM/OOM으로 죽은 정황은 아니었습니다. 확인 시점에 system RAM과 `/dev/shm` 여유가 충분했고, log에 `Killed`, `OOM`, `SIGKILL` 계열 흔적은 없었습니다. 실제 crash는 `sample_0_32` materialization 단계에서 발생했습니다.

```text
error:
  AttributeError: 'list' object has no attribute 'dim'

direct location:
  verl/experimental/agent_loop/agent_loop.py
  _agent_loop_postprocess(...)
  tokenizer.pad({"input_ids": output.response_ids}, return_tensors="pt")
```

원인은 WebTool rollout 중 일부 trajectory가 빈 assistant output을 만든 뒤, 이를 정상 `system_stop`처럼 통과시킨 것입니다. `step_32/spreadsheet_name_split_1_2___index_454_*` trace 8개 중 5개는 첫 assistant turn이 아래와 같은 형태였습니다.

```json
{
  "model_output_text": "",
  "tool_call_count": 0,
  "actions": [],
  "result": {
    "termination_reason": "system_stop"
  }
}
```

trainer의 `{1..8}.jsonl` rollout dump는 학습 batch로 materialize된 샘플만 저장하므로, crash 샘플 `sample_0_32` 자체는 그 안에 없습니다. 반면 WebOSGym `trajectory.jsonl`은 환경 실행 중 바로 저장되므로 빈 output 증상은 여기에서 확인됩니다. 따라서 이런 문제의 1차 분석 source는 trainer rollout dump가 아니라 WebOSGym trajectory trace입니다.

현재 보강 사항:

- [web_tool_agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/web_tool_agent_loop.py:154): WebOSGym `trajectory.jsonl`의 assistant event에 `generation` metadata를 추가했습니다. 다음 실행부터 `prompt_token_count`, `response_token_count`, `response_start`, `response_end`, `max_new_tokens`, `stop_reason`, `num_preempted`가 함께 남습니다.
- [agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/agent_loop.py:542): `AgentLoopOutputMaterializerMixin`에 empty sequence padding helper와 raw response length validation을 추가했습니다. `response_ids=[]`, `response_mask=[]`가 들어와도 `(1, response_length)` tensor와 all-zero attention/response mask로 materialize하여 같은 `.dim()` crash를 막습니다. 반대로 `response_ids`, `response_mask`, `response_logprobs` 길이가 서로 맞지 않으면 padding 전에 fail closed합니다.
- [agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/agent_loop.py:1695): `_postprocess()`의 `rollout_log_probs` 조립을 `inputs[0]` 기준에서 전체 row 기준으로 바꿨습니다. 일부 row만 `response_logprobs=None`인 mixed batch에서는 해당 row를 `zeros_like(response_ids, dtype=float32)`로 채워 `torch.cat()`이 `NoneType` 때문에 터지지 않게 합니다.
- 같은 위치에서 `rollout.calculate_log_probs=True`이거나 batch 일부 row에 `response_logprobs`가 존재하는데 실제 generated token이 있는 row의 `response_logprobs`가 빠지면 즉시 `ValueError`로 fail closed합니다. 단순히 첫 row만 보고 optional tensor schema를 결정하지 않습니다.
- [hpt_assembler.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/hpt_assembler.py:51): `τ*` SFT materialization은 원래 rollout logprob가 없고 `HptBatchAssembler`가 dummy `rollout_log_probs=0`을 만드는 구조입니다. 이 HPT 전용 예외는 generic `AgentLoopWorker`가 `extra_info.hpt_route`를 직접 읽는 방식으로 두지 않고, trainer-side `_HptAgentLoopMaterializer._should_require_response_logprobs()` override에만 둡니다. 이렇게 해야 일반 agent loop는 HPT route 의미를 몰라도 되고, HPT schema normalization 책임은 assembler 쪽에 남습니다.
- [gpu_use_agent_loop_materialization_test.py](/NHNHOME/OSWorld/tests/experimental/agent_loop/gpu_use_agent_loop_materialization_test.py:1): 실제 local Ray GPU actor와 CUDA tensor를 사용해 materialization 회귀 테스트를 추가했습니다. 이 테스트는 normal/abort row 혼합, 첫 row가 abort인 경우, all-abort group, generated token이 있는데 logprob가 빠진 fail-closed case를 직접 검증합니다.
- [test_agent_loop_extra_fields_schema_on_cpu.py](/NHNHOME/OSWorld/tests/experimental/agent_loop/test_agent_loop_extra_fields_schema_on_cpu.py:350): CPU-side postprocess 테스트도 강화했습니다. empty `response_ids`가 실제 `_agent_loop_postprocess()`에서 zero mask로 materialize되는지, `response_mask`/`response_logprobs` 길이 불일치가 padding 전에 막히는지, generic `AgentLoopWorker._postprocess()`가 `extra_info.hpt_route == "sft"`만으로 logprob 검사를 우회하지 않는지를 검증합니다.

이 방어는 빈 generation을 성공으로 간주한다는 뜻이 아닙니다. 빈 response의 response attention mask와 response mask는 모두 0이므로 학습 대상 토큰은 생기지 않습니다. 목적은 rollouter 전체가 `AttributeError`로 중단되는 것을 막고, 다음 실행의 `trajectory.jsonl`에 원인 분석용 generation metadata를 남기는 것입니다.

empty padding 방어 이후 재실행에서는 같은 `.dim()` crash는 지나갔지만, 다음 문제가 드러났습니다.

```text
error:
  TypeError: expected Tensor as element 1 in argument 0, but got NoneType

direct location:
  verl/experimental/agent_loop/agent_loop.py
  _postprocess(...)
  optional_outputs["rollout_log_probs"] = torch.cat([input.response_logprobs for input in inputs], dim=0)
```

이 에러는 SGLang abort/empty completion row가 `response_logprobs=None`으로 들어왔는데, 같은 materialized batch 안에는 정상 generated row의 `response_logprobs` tensor도 함께 있었기 때문에 발생했습니다. 따라서 문제는 "모든 generation이 비었다"가 아니라 "동일 prompt group 안에서 정상 row와 abort row가 섞였을 때 optional tensor schema가 깨졌다"는 쪽입니다. lower-level materializer는 여전히 mixed `response_logprobs` shape corruption을 fail-closed로 막습니다.

추가 원인 분석 결과, 이번 빈 generation의 직접 원인은 SGLang `stop_reason="abort"`였습니다. 이 abort는 fully async parameter sync가 rollout replica의 in-flight request를 `abort_all_requests()`로 끊으면서 발생하는 infra interruption입니다. 따라서 HPT 경로에서는 이를 policy 실패나 SFT/RL 학습 row로 취급하지 않습니다.

현재 합의한 결정은 다음입니다.

```text
Decision: SGLang abort handling in HPT v1

1. SGLang stop_reason=abort/aborted는 model failure, env failure, reward=0 sample이 아니라 infra interruption으로 본다.
2. WebTool agent loop는 해당 row에 infra_abort=True marker만 남긴다.
3. HPT가 켜진 rollouter는 prompt group 안에 infra_abort=True가 하나라도 있으면 prompt group 전체를 drop한다.
4. drop 시점은 HptRolloutGate 호출 전, MessageQueue put 전이다.
5. drop된 group은 이어서 생성하지 않는다. partial group을 재개하거나, 남은 rollout만 추가 생성하거나, 완료된 일부 trajectory를 재사용하지 않는다.
6. drop된 group은 SFT/RL 학습 row가 아니며, synthetic reward, zero-response neutral row, dummy supervised token으로 보정하지 않는다.
7. 현재 v1에서는 retry queue를 만들지 않는다. 다음 scheduling loop가 새 sample을 뽑을 수는 있지만, 그것은 같은 group의 continuation이 아니다.
8. HPT disabled path에는 이 drop policy를 적용하지 않는다.
9. v1에서는 학습 semantics를 바꾸지 않는 진단 metadata만 남긴다. `TokenOutput.extra_fields`, WebOSGym assistant turn trace, `infra_abort_details/events`, rollouter drop log에 server/request/input-size/timing 정보를 기록한다.
```

구현상 `AsyncLLMServerManager.generate()`는 반환 `TokenOutput.extra_fields`에 `rollout_server_id`, `rollout_request_id`, `rollout_request_instance_id`, `rollout_prompt_token_count`, `rollout_image_count`, `rollout_video_count`, `rollout_remote_generate_ms`를 붙입니다. WebTool agent loop는 SGLang `stop_reason`이 `abort` 또는 `aborted`이면 `infra_abort=True`와 함께 `infra_abort_details/events`를 남기고, assistant turn의 `generation` trace에도 같은 진단 필드를 기록합니다. `FullyAsyncRollouter._process_single_sample_streaming()`은 HPT가 켜져 있고 generated prompt group 안에 `infra_abort=True` row가 하나라도 있으면 `HptRolloutGate` 호출 전에 prompt group 전체를 drop합니다. 이 drop은 `MessageQueue`에 들어가지 않으므로 `HptBatchAssembler`, trainer, actor loss는 abort 의미를 알 필요가 없습니다. console에는 `[FullyAsyncRollouter] Dropped infra-aborted sample group ... before HPT gate and queue put` 로그와 함께 `abort_rows`, 첫 abort의 server/image/timing 정보를 남깁니다.

이전의 "zero-response RL row를 neutral training row로 허용"하는 방식은 쓰지 않습니다. HPT assembler와 rollout sample validation은 supervised response token이 없는 row를 계속 fail-closed로 봅니다.

다음 run에서 확인할 항목:

- 빈 assistant output이 다시 나오는 경우 `generation.response_token_count=0`인지 확인합니다.
- `generation.stop_reason`이 즉시 EOS/stop인지, abort류인지, 또는 `None`인지 확인합니다.
- abort류이면 `generation.server_id`, `generation.request_instance_id`, `generation.image_count`, `generation.remote_generate_ms`, `infra_abort_details`를 함께 확인합니다.
- 깨진 tool call이면 `model_output_text`, `tool_calls_raw`, `parse_error`에 남아야 합니다. 빈 generation이면 parser 이전 단계 문제로 봅니다.
- `sample_0_32`와 같은 materialize crash가 재발하지 않는지 확인합니다.
- `stop_reason="abort"` row가 HPT gate 전에 group drop으로 빠지고 queue에 들어가지 않는지 확인합니다.
- non-HPT 또는 lower-level materialization 방어선에서는 빈 response row가 들어가도 `rollout_log_probs` shape가 `response_mask`와 동일하게 유지되는지 확인합니다.
- generated token이 있는데 `response_logprobs`만 빠진 row가 생기면 조용히 zero로 처리되지 않고 fail-closed 되는지 확인합니다.

**tau_star_457 HPT 학습 신호 점검 결과**

2026-06-18 `tau_star_457` long run의 W&B log, trainer rollout dump, WebOSGym trajectory trace를 함께 확인한 결과, 현재까지는 **HPT 비동기 학습 파이프라인 자체가 잘못된 방향으로 학습 신호를 만들고 있다는 증거는 없습니다.** SFT/RL route, mixed batch assembly, actor loss, backward/update는 모두 실제로 동작했습니다.

점검 기준 artifact:

```text
main log:
  /NHNHOME/OSWorld/logs/nohup/hpt_tau_star_457.log

wandb output:
  /NHNHOME/OSWorld/wandb/run-20260618_174407-ou48m58i/files/output.log

rollout dump:
  /NHNHOME/OSWorld/logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260618_174331/

hpt dataset:
  /NHNHOME/OSWorld/data/webgym_hpt_tau_star_457/train.parquet
```

확인된 정상 동작:

- `hpt/missing_tau_count=0`으로, 현재 457-row HPT dataset에서는 SFT route가 선택될 때 대응되는 `tau_messages`를 찾지 못해 RL fallback 되는 문제는 없었습니다.
- W&B update row마다 `hpt/num_sft > 0`이 기록되었고, 일부 update에서는 `hpt/num_rl_groups > 0`도 함께 기록되었습니다. 즉 SFT-only로만 흐르거나 RL-only로만 흐르는 상태가 아니라 mixed HPT 경로가 실제로 탔습니다.
- `rollout_corr/hpt_sft_excluded_rows == hpt/num_sft_rows`가 맞아, SFT row는 rollout-correction 대상에서 제외되었습니다.
- `hpt/old_logprob_from_rollout=1.0`으로 RL row는 rollout 당시 old logprob anchor를 사용했습니다.
- `actor/hpt/sft_loss_component`, `actor/hpt/rl_loss_component`, `actor/hpt/sft_nll`이 기록되었고, `actor/grad_norm`은 non-zero였습니다. `current_param_version`도 증가했으므로 actor backward/update가 실제로 일어났습니다.
- 점검한 update row에서 dropped/timeout/aborted 계열 HPT metric은 0이었습니다.

`score/sum` 해석은 주의가 필요합니다. 현재 W&B의 `score/sum`은 순수 환경 성공률이 아니라 HPT mixed training batch의 `reward_tensor.sum(dim=-1).mean()`입니다. SFT row는 `beta=1.0` pseudo reward를 마지막 supervised token에 넣기 때문에, SFT 비중이 높으면 `score/sum`이 1에 가깝게 보이는 것이 정상입니다. 따라서 `score/sum`이 높다는 사실만으로 WebOSGym 환경 성공률이 높다고 해석하면 안 됩니다.

점검 시점 trainer dump의 대략적인 분포는 아래였습니다.

```text
top-level rollout dump rows:
  total 123
  SFT rows 51
  RL rows 72

SFT score:
  51 / 51 = 1.0 pseudo reward

RL env score:
  success 39
  failure 33
  mean 39 / 72 = 0.5417
```

따라서 현재 `score/sum`이 높게 보이는 현상은 HPT/SFT pseudo reward가 섞인 metric 표시 문제에 가깝습니다. 환경 성능을 보려면 별도의 `score/rl_env_only` 또는 RL row만 필터링한 env reward metric을 봐야 합니다. 현재 `score/env`가 mixed batch에서 `nan`으로 보이는 것도 training signal 자체가 `nan`이라는 뜻이 아니라, SFT row의 env extra가 비어 있는 상태에서 metric aggregation이 정리되지 않은 것입니다.

SFT branch 자체는 현재까지 깨끗합니다. `tau_star_457`의 `tau_messages` 안에는 `TYPING`, `PRESS`, `CLICK`, `DONE`, `HOTKEY`, `DRAG_TO`, `MOVE_TO`, `DOUBLE_CLICK`, `KEY_DOWN`, `KEY_UP`, `RIGHT_CLICK`, `MOUSE_DOWN`, `MOUSE_UP` 같은 tool config에 존재하는 action만 보였고, invalid tool name을 SFT가 직접 가르치는 정황은 없었습니다. 모든 `tau_messages` row에는 `DONE`이 포함되어 있었고, `FAIL`은 보이지 않았습니다.

반면 RL branch에는 성공 trajectory 안에 일부 이상 action token이 섞이는 경우가 있었습니다. 예를 들면 `TYPE`, `TYPEING`, `...` 같은 unknown tool name이 포함된 response가 환경 reward 1.0을 받은 경우가 있었고, mixed-success group에서는 이런 row가 양의 GRPO advantage를 받을 수 있습니다. GRPO/PPO 계열 loss가 response 전체 token에 같은 sequence-level advantage를 broadcast하기 때문에, 성공 trajectory 안의 부분적으로 나쁜 token까지 함께 강화될 수 있습니다.

현재 방침은 이 현상을 **즉시 hard gate로 막지 않고, RL credit assignment의 불가피한 noise로 두고 진행**하는 것입니다. 이유는 다음과 같습니다.

- RL reward는 최종 환경 상태 기준이므로, 중간에 형식상 이상한 tool call이 있더라도 최종 상태가 맞으면 성공 trajectory로 평가될 수 있습니다.
- invalid tool token이 나온 성공 row가 일부 있더라도, 실패 row에서는 같은 종류의 token이 음의 advantage를 받을 수 있습니다.
- `rollout.n=8` group이 all-success인 경우에는 advantage가 0이라 실제 RL gradient가 거의 없습니다. 실제로 `FAIL`이 포함된 env=1 row 하나는 all-success group에 있어 현재 update에서는 강화되지 않았습니다.
- 지금 단계에서 reward를 0으로 강제하거나 row를 drop하면, HPT 파이프라인 검증과 모델 능력/환경 reward의 자연스러운 상호작용을 구분하기 어려워집니다.

따라서 당장 바꾸지 않는 것:

- unknown tool name이 포함된 env-success RL row를 reward 0으로 강제하지 않습니다.
- `model_fail`/`FAIL`이 있는 env-success row를 즉시 drop하지 않습니다.
- `score/sum`이 높다는 이유만으로 reward function을 수정하지 않습니다.
- SFT branch에는 별도 reward shaping을 추가하지 않습니다. SFT는 `tau_messages` target NLL을 학습하는 경로로 유지합니다.

대신 모니터링은 명시적으로 추가해야 합니다. 장기 run에서는 아래 metric이 필요합니다.

```text
score/rl_env_only
hpt/rl_rows
hpt/sft_rows
hpt/rl_mixed_groups
hpt/rl_all_success_groups
hpt/rl_all_failure_groups
hpt/invalid_tool_rows
hpt/invalid_tool_positive_adv_rows
hpt/model_fail_rows
hpt/model_fail_positive_adv_rows
hpt/system_stop_rows
hpt/system_stop_positive_adv_rows
```

이 metric은 현재 학습을 막기 위한 hard filter가 아니라, RL noise가 정상 범위인지 확인하기 위한 관측 장치입니다. 만약 `invalid_tool_positive_adv_rows`나 `model_fail_positive_adv_rows`가 장기적으로 큰 비중을 차지하거나 성능이 그 방향으로 망가지는 증거가 나오면, 그때 reward hard gate나 invalid action penalty를 별도 실험 profile로 검토합니다. 현재 기본 방침은 **파이프라인은 유지하고, 왜곡 가능성은 metric으로 추적**하는 것입니다.

**구현 순서**

1. 완료: `async_hpt.enabled` config와 no-op validation plumbing 추가
2. 완료: WebOSWorld HPT v1 launcher draft 추가. 단, 실제 runnable 검증은 gate/assembler/loss 구현 이후 수행
3. 완료: `τ*` payload/store와 `HptSftPayload -> AgentLoopOutput` adapter 구현
4. 완료: HPT route metadata와 `RolloutSample.hpt_route` optional field 추가
5. 완료: `HptRolloutGate` 구현 및 queue put 전 rollouter hook 추가
6. 완료: `HptBatchAssembler`와 HPT schema normalizer 구현
7. 완료: assembly에서 `HptBatchAssembler`를 호출해 RL/SFT mixed batch schema 통일
8. 완료: SFT singleton GRPO advantage 재사용 검증
9. 완료: `losses.py` field selection 확장
10. 완료: HPT actor-loss wrapper 구현
11. 완료: HPT-aware rollout correction/rejection 분기 추가
12. 완료: branch-aware rollout logprob anchor와 staleness 처리 추가
13. 완료: unified prompt-level HPT parquet 지원
14. 완료: 최소 HPT monitoring 추가
15. 완료: smoke `τ*` JSONL을 JSON string `tau_messages` column을 가진 3-row unified HPT parquet으로 변환
16. 완료: smoke HPT parquet 기반 offline HPT replay 테스트
17. 완료: tiny real HPT run용 smoke launcher 추가 및 1-step learner path 검증. 첫 실행에서 trainer-side SFT materialization fail-closed를 통해 Qwen reasoning/tool-call split 문제와 processor-expanded multimodal tokenization mismatch를 발견했고, adapter safe split, full-template reconstruction validation, processor 기반 tokenization 경로를 추가했습니다. 재실행에서는 2 SFT rows + 16 RL fallback rows mixed batch가 actor update 1 step까지 통과했습니다.
18. 완료: 50-row expanded mixed smoke 검증. 18개 strict accepted `τ*` row와 32개 missing-tau fallback row를 가진 unified HPT parquet으로 real run을 수행했고, route count, mixed assembly, SFT loss metric visibility, rollout-correction SFT exclusion, actor backward/update, checkpoint save를 확인했습니다. 단 `rollout.total_rollout_steps=50`이 `required_samples=4`의 배수가 아니라 48개 sample만 학습되고 마지막 2개 RL fallback sample은 queue 종료 시점에 남았습니다.
19. 완료: 1차 `tau_star_457` run의 crash 원인 1차 분석. trainer dump와 WebOSGym trajectory trace를 분리해 보았고, crash 샘플은 trainer `{step}.jsonl`까지 못 들어갔지만 `step_32` trajectory trace에는 빈 assistant output이 남아 있음을 확인했습니다.
20. 완료: WebOSGym trajectory dump에 generation metadata 추가. 다음 실행부터 `response_token_count`, `stop_reason`, `max_new_tokens`를 함께 남겨 빈 generation과 깨진 tool call을 구분합니다.
21. 완료: `AgentLoopOutputMaterializerMixin`에 empty `response_ids`/`response_mask` 방어와 raw response length validation 추가. 같은 `tokenizer.pad(...).dim()` crash는 all-zero response tensor로 materialize되어 중단되지 않게 했고, `response_ids`와 `response_mask`/`response_logprobs` 길이가 맞지 않는 row는 padding 전에 fail closed합니다.
22. 완료: mixed `response_logprobs` materialization 방어 추가. `calculate_log_probs=True`인 rollout에서 optional `rollout_log_probs` schema가 row별 `None` 때문에 깨지지 않게 하고, generated token이 있는데 logprob가 빠진 row는 fail closed합니다. `τ*` SFT route 예외는 generic `AgentLoopWorker`에 직접 넣지 않고 `_HptAgentLoopMaterializer._should_require_response_logprobs()` override로 분리했습니다.
23. 완료: materialization 회귀 테스트 추가. `gpu_use_agent_loop_materialization_test.py`는 Ray GPU actor 안에서 CUDA tensor로 normal/abort 혼합, abort-first, all-abort, missing generated logprob fail-closed case를 검증합니다. CPU-side postprocess 테스트는 empty response, response length mismatch, generic worker의 HPT metadata 비의존성을 검증합니다.
24. 완료(2026-06-19 당시 정책, 이후 일부 superseded): SGLang `stop_reason="abort"`를 HPT 학습 row가 아닌 infra abort로 분리했습니다. 당시 WebTool loop는 `infra_abort=True` marker만 남기고, HPT rollouter는 marker가 있는 prompt group을 `HptRolloutGate`와 queue put 전에 drop했습니다. 이후 HPT-compatible `partial_rollout=True` recovery를 구현하면서 중간 abort는 이어붙여 복구하고, 최종 abort만 infra abort/drop으로 처리하는 쪽으로 현재 정책이 바뀌었습니다. 이전처럼 zero-response RL row를 neutral training row로 허용하지 않으며, assembler와 rollout sample validation은 supervised token 없는 row를 계속 fail-closed로 처리합니다.
25. 다음: smoke clean-stop과 budget guard 정리. `rollout.total_rollout_steps`를 48 또는 52처럼 `required_samples`의 배수로 맞추고, accepted `τ*`의 processor 기준 response length/image budget preflight를 추가합니다. 현재 일부 SFT row가 `data.max_response_length=51200`보다 길어 장기 run 전에 명시적인 accept/reject 또는 max length 조정 기준이 필요합니다.
26. 다음: RL branch gradient smoke와 장기 RL run 안정성 검증. 현재 RL-only batch의 zero loss는 같은 prompt group 내 reward가 모두 같아 GRPO advantage가 0이 된 결과로 보입니다. RL branch까지 non-zero gradient를 확인하려면 같은 `rollout.n=8` group 안에 success/failure가 섞이는 prompt를 smoke set에 포함해야 합니다.
27. 다음: `tau_star_457` 재실행 후 `trajectory.jsonl`의 `generation` field와 trainer dump를 함께 검수합니다. 빈 response가 다시 발생하면 SGLang stop reason과 effective `max_new_tokens`를 기준으로 즉시 EOS, infra abort, budget 문제를 분리합니다.
28. 진행 중: `tau_star_457` long run의 낮은 rollout GPU util 원인을 재분석했습니다. SGLang capacity 부족이 아니라 upstream request 공급 부족이라는 큰 방향은 유지하되, 2026-06-19 추가 추적에서 더 직접적인 원인으로 `parameter sync -> SGLang abort -> HPT infra-abort group drop -> learner queue starvation` 경로를 확인했습니다. 기존의 `rollout.n=8` prompt-group barrier, 누적 screenshot 15-22장 VLM 입력, 긴 multi-turn/straggler trajectory는 이 손실을 증폭하는 요인입니다. `max_num_seqs`/`max_num_batched_tokens` 축소는 root fix가 아니라 안정화용 보조 knob로만 봅니다.
   2026-06-19 17:05:17-17:06:23에 live run을 2초 간격으로 샘플링한 결과, trainer GPU 0-3은 전체 window에서 0%였고 rollout GPU 4-7만 짧은 burst로 90-100%까지 튀었다가 대부분 0%로 떨어졌습니다. 같은 66초 동안 nohup log delta는 `ServerPayload=39`, `UnitTrace=1`, `Loop collection completed=0`, `global_steps=0`, `Dumped generations=0`이었습니다. 즉 이 구간은 새 학습 batch가 도착하지 않았고, 대부분은 이미 나온 action을 WebOSGym에 적용하는 중간 구간이며, 다음 VLM generate가 발생할 때만 rollout GPU가 순간적으로 켜진 상태입니다.
   따라서 당시의 `active_tasks_size=12`는 GPU generate가 12개 살아 있다는 뜻이 아니었습니다. 당시 코드에서 active task는 `rollout.n=8` trajectory 전체를 `asyncio.gather`로 끝까지 기다리는 prompt group이었습니다. group 내부 trajectory가 WebOSGym action, screenshot/observation, prompt rebuild, tool parsing, 또는 straggler wait 상태에 있어도 active slot을 점유했습니다. 그래서 `monitor/active_tasks_size=12`, `mq_queue_size=0`, `pending_queue_size=128`이 동시에 찍히면서도 GPU util이 0%에 가까울 수 있었습니다.
   Trainer/rollouter overlap도 해당 run에서는 거의 실현되지 않았습니다. step metric 기준 `timing_s/update_actor`는 step 1에서 96.0초, step 2에서 102.4초였지만 `timing_s/gen`은 각각 3891.1초, 2399.2초였습니다. 여기서 trainer의 `gen`은 실제 trainer GPU generation이 아니라 `_get_samples_from_queue()` 대기 시간입니다. 따라서 trainer GPU duty cycle은 대략 2-4%였고, 대부분의 시간은 rollouter queue starvation을 기다렸습니다. 해당 구조의 fully async 이점은 이 run에서는 사실상 거의 살아나지 못했습니다.
29. 부분 완료: GPU util 개선을 위한 abort/drop 계측을 먼저 고정했습니다. `AsyncLLMServerManager.generate()`는 `TokenOutput.extra_fields`에 `rollout_server_id`, `rollout_request_id`, `rollout_request_instance_id`, prompt/image/video count, remote generate latency를 붙입니다. WebTool agent loop는 assistant turn `generation` trace와 `infra_abort_details/events`에 같은 정보를 남깁니다. HPT rollouter의 infra-abort drop log는 `abort_rows`, `zero_response_abort_rows`, 첫 abort의 server/image/timing 정보를 출력합니다. 아직 남은 계측은 `generate_enter/done`, `tool_enter/done`, `prompt_build_enter/done`, per-group first-to-last completion gap, stranded completed trajectory 수를 같은 window에서 비교하는 부분입니다.
30. 부분 완료: 구조 개선은 `trajectory-level scheduling + prompt-level accumulator`와 HPT-compatible `partial_rollout=True` recovery까지 들어갔습니다. queue/trainer에는 계속 prompt-level `RolloutSample`만 넣고, group 내부 trajectory 완료 시 실행 slot을 즉시 반환하는 구조를 유지합니다. 현재 남은 문제는 sync abort drop 자체보다, recovered trajectory가 장문/반복 tail을 끝까지 물고 가면서 request lifetime과 trainer step/hour를 악화시키는 현상입니다.
31. 다음: known-bad `web_osgym_window_enable=True` path를 쓰지 않고, generation input boundary에서 안전한 screenshot 상한 또는 샘플링을 설계합니다. 목표는 `AgentLoopOutput`/materialization 계약을 깨지 않으면서 후반 VLM call의 image span을 줄이는 것입니다.
32. 완료: `tau_star_457` long run의 학습 신호를 점검했습니다. SFT/RL route, mixed assembly, old-logprob anchor, rollout-correction exclusion, actor backward/update는 의도대로 동작했습니다. `score/sum`은 SFT pseudo reward가 섞인 training metric이므로 환경 성공률로 해석하지 않습니다.
33. 현재 유지: 성공 RL trajectory 안의 invalid tool token이나 `FAIL` token이 양의 advantage를 받을 수 있는 현상은 RL sequence-level credit assignment의 noise로 보고 당장 hard gate를 넣지 않습니다. 대신 `score/rl_env_only`, `hpt/invalid_tool_positive_adv_rows`, `hpt/model_fail_positive_adv_rows` 같은 metric으로 장기 run에서 비중을 추적합니다.
34. 완료: rollout supply control을 2-knob 구조로 분리했습니다. `async_training.max_inflight_prompt_groups`는 started/in-flight prompt group cap이고, `async_training.max_completed_prompt_groups`는 trainer를 기다리는 완료 prompt group cap입니다. 새 키가 없으면 legacy behavior를 유지합니다. `32/24` run은 `max_concurrent_trajectories=256`으로 SurfGym allocator capacity를 초과해 `Deadline exceeded in allocate`로 종료되었습니다. 새 HPT 런처는 4차 recovery profile로 `12/24`를 사용하며, completed budget을 넘은 prompt group은 HPT gate와 queue put 전에 console log를 남기고 drop합니다.
35. 완료: abort/drop 진단 계측 테스트를 보강했습니다. targeted 테스트는 `test_web_tool_agent_loop_on_cpu.py::test_generation_marks_sglang_abort_as_infra_abort_for_rollouter_drop`, `test_fully_async_rollouter_on_cpu.py::test_process_single_sample_streaming_drops_infra_aborted_hpt_group_before_gate_and_queue`, `tests/skd/test_async_skd_replica_events.py`가 통과했습니다. `/usr/bin/python`은 `omegaconf`가 없어 pytest collection 전에 실패했으므로, 검증은 기존 실험 환경인 `/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python`으로 수행했습니다.
36. 진행 중: 2026-06-19 17:10 기준으로 live run의 병목 우선순위를 다시 정리했습니다. 당시 `FullyAsyncRollouter` monitor는 `active_tasks_size=12`, `completed_samples=3`, `required_samples=4`, `mq_queue_size=0`, `pending_queue_size=128` 상태를 반복했습니다. 동시에 trainer GPU 0-3은 0%이고 rollout GPU 4-7만 burst성으로 사용됐습니다. 즉 trainer가 "다음 학습 batch를 만들기 위한 마지막 1개 prompt group"을 기다리는 동안 rollout은 남은 active group들만 부분적으로 진행하고 있었습니다.
37. 진행 중: `trajectory-level scheduling`만이 아니라, **group barrier가 이미 완료된 trajectory를 대량으로 묶어 두는 현상**이 직접 확인됐습니다. 당시 열린 12개 group 안에는 이미 끝났지만 trainer로 못 넘어가는 trajectory가 `27개` 있었습니다. 이는 `3개 이상 prompt group`에 해당하는 완료분이 straggler 때문에 회수되지 못하고 있다는 뜻입니다. 대표적으로 `step_64`, `step_67`은 `7/8`이 끝났는데 마지막 1개 open trajectory 때문에 수분째 slot을 점유하고 있었습니다.
38. 진행 중: 일부 straggler는 단순히 "느린 환경 action"이 아니라 **다음 turn generate로 못 넘어간 채 장시간 정지**해 있습니다. summary가 없는 open trajectory 중 `70개`는 마지막 기록이 모두 정상 `assistant_turn`이며 `generation.stop_reason='stop'`입니다. 이 open-stop trajectory들의 파일 업데이트 age는 평균 `93.9s`, p90 `305s`입니다. 더 오래된 사례는 `500~600s` 이상 업데이트가 없습니다. 즉 한 turn은 끝났지만 그 다음 turn로 이어지지 못하고 group completion을 막는 trajectory가 실제로 존재합니다.
39. 진행 중: **trajectory inflation**은 util 저하의 실질적 증폭 요인입니다. 완료 trajectory 514개 기준으로 `invalid_action_count > 0`인 row가 `254개`로 약 `49%`입니다. 이 중 대부분은 완전히 엉뚱한 행동이 아니라 parser가 쉽게 복구 가능한 두 패턴입니다: `TYPE` alias 사용 `209회`, `TYPING`에서 `<parameter=text>` 없이 본문만 출력 `237회`. 이런 패턴이 한 번이라도 있는 row는 평균 turn 수가 `15.4`, 없는 row는 `7.71`로 거의 두 배입니다. open row에서도 invalid row 평균 turn은 `11.73`, clean row는 `9.81`입니다. 즉 invalid-action recovery loop가 group 완료 시간을 눈에 띄게 늘립니다.
40. 진행 중: **장문 reasoning/tool-call generation**도 straggler를 만드는 별도 축입니다. 해당 분석 구간의 전체 assistant turn 6806개에서 `response_token_count` p50은 `286`, p95는 `845`지만 p99는 `6320`, max는 `8192`였습니다. open trajectory 중에도 `6330`, `5891`, `4280` token 같은 단일 assistant turn이 확인됐습니다. 현재 prompt는 action-only를 요구하지만 실제 output에는 장문의 `<think>` reasoning이 그대로 포함됩니다. 당시 `max_assistant_response_tokens=8192`와 결합되면서 소수 trajectory가 한 turn에서 수천 토큰을 소비해 group 전체를 오래 붙잡았습니다. 현재 launcher는 이 tail만 줄이기 위해 `max_assistant_response_tokens=4096`으로 낮췄습니다.
41. 진행 중(과거 run 원인, 현재는 완화됨): **parameter sync abort/drop 손실도 구조적으로 컸습니다.** 해당 log 기준 trainer가 실제로 소비한 prompt group은 `Loop collection completed` 6회 × 4개 = `24개`인데, `Dropped infra-aborted sample group`은 `25개`였습니다. 즉 sync 시점에 거의 trainer가 먹은 양과 비슷한 수의 group이 통째로 버려졌습니다. 현재는 `partial_rollout=True` recovery로 중간 abort를 이어붙여 이 손실을 줄였지만, 그 대신 recovered long-tail trajectory가 slot을 오래 점유하는 문제가 새로 관찰됩니다.
42. 진행 중: **CPU 자체는 현재 본 병목이 아닙니다.** 17:13 시점 시스템 CPU idle은 약 `78%`였고, agent loop worker 4개는 거의 sleeping 상태였습니다. 반면 SGLang scheduler 프로세스는 CPU를 사용하고 있었고 rollout GPU는 burst성으로만 켜졌습니다. 따라서 지금은 "CPU 부족"보다는 "학습 batch 단위와 trajectory 진행 방식이 queue를 굶기는 구조"가 상위 원인입니다.
43. 다음: 해결 우선순위는 세 축으로 나눕니다.
   - A. queue starvation 구조 완화: prompt-group barrier를 깨지 않더라도, 최소한 trainer가 `3/4 completed`에서 장시간 놀지 않게 prompt-level accumulator 또는 partial-ready batching 규약을 재설계해야 합니다.
   - B. trajectory inflation 억제: action-named schema 대신 bundled `computer` schema + structured decoding(`reasoning=False`, stop=`</tool_call>`)로 옮겨 장문 reasoning과 malformed tool call을 동시에 줄입니다. repo에는 이미 [webgym_rl_tool_config_bundled.yaml](/NHNHOME/OSWorld/WebOSWorld/config/tool_config/webgym_rl_tool_config_bundled.yaml:1)과 `build_qwen_coder_structured_tag_json(..., reasoning=False)` 경로가 있습니다.
   - C. request lifetime 제어: sync abort 낭비는 `partial_rollout=True` recovery로 완화했지만, recovery가 장문/반복 trajectory를 끝까지 살려 throughput을 악화시킬 수 있습니다. 우선 단일 assistant turn runaway tail을 `max_assistant_response_tokens=4096`으로 제한하고, 필요하면 sync-safe drain은 별도 구조 개선으로 봅니다.
44. 진행 중: `Util=0` 구간이 왜 길게 유지되는지를 설명하는 **timeout 부재 + hung request propagation** 경로를 static analysis로 확인했습니다.

```text
FullyAsyncRollouter._process_single_sample_streaming()
  await async_rollout_manager.generate_sequences_single(source_batch)
    -> FullyAsyncAgentLoopManager.generate_sequences_single()
       await worker.generate_sequences_for_queue.remote(prompts)
         -> AsyncLLMServerManager.generate()
            await server.generate.remote(...)
              -> SGLangHttpServer.generate()
                 output = await generate_iterator.__anext__()
```

핵심은 이 체인 어디에도 실제 deadline이 없다는 점입니다.

- [fully_async_rollouter.py](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py:703)에서 `generate_sequences_single(...)`를 기다릴 뿐이고, timeout handling은 `httpx.ReadTimeout` unwrap뿐입니다.
- 하지만 현재 rollout path는 HTTP client timeout이 아니라 actor 내부 direct await 경로입니다. 즉 `timeout_dropped_samples` 경로가 사실상 발동하지 않습니다.
- [agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/agent_loop.py:350)에서 `await server.generate.remote(...)`에도 timeout이 없습니다.
- [async_sglang_server.py](/NHNHOME/OSWorld/verl/workers/rollout/sglang_rollout/async_sglang_server.py:892)에서 `generate_iterator.__anext__()`는 `_ASYNC_SKD_TRACE >= 2`일 때만 5초 heartbeat loop를 돌고, 기본 경로에서는 그냥 `await awaitable`입니다. heartbeat mode도 로그만 남길 뿐 deadline/cancel은 없습니다.

따라서 어떤 요청이 SGLang tokenizer/scheduler 경계에서 stranded 되면:

```text
assistant_turn 마지막 event는 이미 trajectory.jsonl에 기록됨
-> 다음 generate는 로그 없이 무기한 대기 가능
-> 해당 trajectory가 속한 prompt group은 끝나지 않음
-> active_tasks_size는 줄지 않음
-> 새 prompt group 투입이 막힘
-> 특정 시점에는 실제 GPU generation request가 0개
-> rollout GPU util = 0, trainer GPU util = 0
```

이건 현재 live run과도 맞습니다.

- 60초 샘플링에서 `all_rollout_zero_ratio = 0.467`, `all_trainer_zero_ratio = 1.0`, `all_zero_ratio = 0.467`이었습니다.
- 같은 60초 동안 `Loop collection completed = 0`, `global_steps = 0`, `Dumped generations = 0`이었습니다.
- 동시에 오래 열린 open trajectory 다수의 마지막 기록은 정상 `assistant_turn` + `generation.stop_reason='stop'`이며, 파일 update age가 `500~600s`까지 벌어진 사례가 있습니다.

즉 `Util=0` 다수 구간은 "GPU가 느리게 일하는 중"이 아니라, **active slot은 찬 상태인데 in-flight generation request가 실제로는 0개가 되어 버리는 구조**로 설명됩니다. 이걸 가능하게 하는 핵심 static bug/contract hole은 `generate` 경로 전반의 deadline 부재입니다.

추가로, 현재 coverage 불균형도 이 가설을 강하게 뒷받침합니다.

- [test_vllm_abort.py](/NHNHOME/OSWorld/tests/workers/rollout/rollout_vllm/test_vllm_abort.py:1)는 abort 후 `timeout_count == 0`과 `aborted_count + completed_count == NUM_PROMPTS`를 명시적으로 검증합니다. 즉 vLLM abort 경로는 "모든 generate future가 반드시 종료된다"는 계약을 테스트로 보장합니다.
- 반면 SGLang 쪽에는 같은 수준의 abort-completion 보장이 없습니다. [test_special_server_adapter.py](/NHNHOME/OSWorld/tests/checkpoint_engine/test_special_server_adapter.py:1)는 partial rollout resume 여부와 `stop_reason in ('abort', 'aborted')` 같은 semantics만 검증하지, abort 후 모든 in-flight request가 bounded time 안에 반드시 resolve되는지까지는 잡지 않습니다.

현재 live run 증상은 precisely 이 gap과 맞습니다.

```text
parameter sync
-> sglang abort_all_requests()
-> 일부 request는 abort row로 반환되어 group drop
-> 일부 request는 response 없이 hang
-> upper layer에는 deadline이 없어 active task로 영구 잔류
-> active_tasks_size는 높게 유지
-> 새 group 보충 불가
-> generation request가 완전히 끊긴 구간에서는 rollout util = 0
-> trainer는 completed_samples < required_samples 라서 util = 0
```

따라서 현재 0 util majority를 가장 정확히 설명하는 원인은 단순한 "straggler가 느리다"가 아니라, **SGLang abort/return 계약이 upper-layer timeout 없이 fully async group scheduler에 연결되어 있어 hung future 하나가 active slot을 무기한 점유할 수 있는 구조**입니다.

45. 진행 중: `rollout.n=8` group 내부 trajectory가 실제로는 거의 독립적으로 퍼지지 않고 **phase-synchronized clone wave**처럼 움직인다는 정황도 강합니다. 현재 fully async rollout은 같은 prompt/task를 8개 복제한 뒤 [agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/agent_loop.py:1217)에서 한꺼번에 `asyncio.gather()`로 시작합니다. 이 구조 자체에 그룹 내부 stagger/jitter가 없습니다. open group의 latest trace를 보면 turn 분산이 매우 작습니다.

```text
step_66 open turns = [18, 18, 18]         std = 0.00
step_70 open turns = [16, 16, 17, 16]     std = 0.43
step_63 open turns = [19, 18, 18, 20, 20] std = 0.89
step_76 open turns = [2, 2, 3, 2, 2, 2, 2, 2] std = 0.33
```

즉 같은 prompt group 안 8개 rollout이 대체로 비슷한 assistant turn 수와 비슷한 단계에 머뭅니다. 이 말은 generate phase도 비슷한 시점에 몰리고, 그 다음 tool/action/screenshot phase도 비슷한 시점에 몰린다는 뜻입니다. active prompt group 수가 12개 수준이면, 여러 group이 동시에 non-GPU phase에 들어가는 순간 전체 rollout GPU util이 0으로 떨어질 수 있습니다.

이건 단순한 action latency 문제보다 더 구조적입니다.

```text
same prompt x8 clone group
-> same initial screenshot / same instruction / similar model policy
-> similar response length and similar tool/action sequence
-> group 내부 trajectories가 거의 같은 phase로 진행
-> generate burst와 tool/action trough가 파동처럼 발생
-> active group 수가 적으면 trough 구간에서 rollout util이 0%
```

따라서 현재 `0 util majority`는 아래 두 축이 함께 설명합니다.

```text
A. sync 시점:
   global pause + abort + reader-lock drain 문제
   => 완전 blackout 가능

B. sync가 아닌 평시:
   clone group phase synchronization + group barrier + small active group count
   => generate burst 사이의 trough에서 rollout util 0
```

이 관점에서는 단순히 "trajectory가 많으니 몇 개는 항상 generate 중일 것"이라는 직관이 성립하지 않습니다. 현재는 `trajectory 수`보다 `독립 phase 수`가 훨씬 작고, 실제 독립 단위는 개별 trajectory가 아니라 거의 prompt group wave에 가깝습니다.

이 순서가 좋은 이유는 앞 단계가 뒤 단계의 입력 계약을 고정하기 때문입니다. 특히 `τ*` materialized row와 mixed batch schema가 먼저 안정되어야 loss를 제대로 만들 수 있습니다.

현재 HPT CPU-side 통합 검증 명령은 아래입니다.

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  tests/experimental/fully_async_policy/test_async_hpt_tau_adapter.py \
  tests/experimental/fully_async_policy/test_async_hpt_gate.py \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py \
  tests/experimental/fully_async_policy/test_async_hpt_integration.py \
  tests/experimental/fully_async_policy/test_async_hpt_real_processor_materialization.py \
  tests/experimental/fully_async_policy/test_async_hpt_advantage.py \
  tests/experimental/fully_async_policy/test_async_hpt_loss.py \
  tests/experimental/fully_async_policy/test_async_hpt_monitoring.py \
  tests/experimental/fully_async_policy/test_async_hpt_training.py \
  -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m py_compile \
  verl/experimental/agent_loop/agent_loop.py \
  verl/experimental/agent_loop/web_tool_agent_loop.py \
  verl/experimental/fully_async_policy/hpt_config.py \
  verl/experimental/fully_async_policy/hpt_payload.py \
  verl/experimental/fully_async_policy/hpt_gate.py \
  verl/experimental/fully_async_policy/hpt_assembler.py \
  verl/experimental/fully_async_policy/hpt_training.py \
  verl/experimental/fully_async_policy/detach_utils.py \
  verl/experimental/fully_async_policy/fully_async_rollouter.py \
  verl/experimental/fully_async_policy/fully_async_trainer.py \
  verl/experimental/separation/ray_trainer.py \
  verl/trainer/ppo/core_algos.py \
  verl/trainer/ppo/rollout_corr_helper.py \
  verl/workers/utils/losses.py

bash -n WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh
bash -n WebOSWorld/run_smoke_qwen35_webgym_fully_async_hpt_tool_veomni.sh
```

`test_async_hpt_gpu_ray_smoke.py`는 실제 local Ray를 띄우고 CUDA device 위의 Ray actor 안에서 `DataProto -> ppo_loss -> backward -> torch.cuda.synchronize()`를 수행합니다. 전체 모델을 올리는 긴 RL run은 아니지만, HPT loss-visible tensor, Ray worker boundary, CUDA tensor/device, backward gradient까지 한 번에 검증하는 비싼 RL run 전 smoke gate입니다.

현재 materialization 안정성 검증에는 아래 GPU 테스트도 포함합니다.

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/agent_loop/gpu_use_agent_loop_materialization_test.py \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py \
  tests/experimental/fully_async_policy/test_async_hpt_integration.py \
  -q -s
```

이 테스트 묶음은 `13 passed`로 확인했습니다. 별도로 `test_agent_loop_extra_fields_schema_on_cpu.py`와 `test_web_tool_agent_loop_on_cpu.py` 묶음도 `42 passed`를 확인했습니다. HPT training/config/tau/real-processor 묶음은 `36 passed`로 확인했습니다. 테스트 후 Ray 잔여 프로세스는 없었고 B200 GPU 메모리는 다시 0MiB 상태였습니다.

가장 중요한 설계 선택은 **SFT를 별도 trainer로 보내지 않는 것**, **queue를 바꾸지 않는 것**, **기존 `DataProto`/`response_mask`/`AgentLoopOutput` 재료를 재사용하는 것**입니다. 이 방향이면 코드베이스의 fully async 기조를 유지하면서 HPT만 필요한 곳에 들어갑니다.

구현 중 가장 먼저 고정해야 할 계약은 “actor에 도달하는 RL row와 SFT row가 완전히 같은 `DataProto` schema를 가진다”입니다. 이 계약이 안정되면 gate, advantage, loss는 상대적으로 좁은 변경으로 얹을 수 있습니다.

41. 2026-06-19 추가 정량화 결과, `WebOSGym action -> screenshot -> await asyncio.sleep(1)`는 분명한 고정 비용이지만 **현재 수준의 낮은 rollout util을 단독으로 설명하지는 못합니다.** 완료 dump 563개 기준 `executed_action_count`는 sample당 mean `11.5`, p90 `22`, p95 `24`였습니다. 즉 screenshot hard floor는 sample당 최소 `11.5초`, 8-clone prompt group당 평균 최소 `92초`를 강제합니다. 하지만 현재 run에서 본 prompt-group walltime은 이미 수백~수천 초대이므로, 이 1초 floor만으로 지금의 긴 idle window를 설명하기에는 부족합니다. 결론적으로 screenshot sleep은 **확정된 손실**이지만, 지금 util 문제의 **단독 root cause**는 아닙니다.

42. 같은 날 30초 live 샘플링에서 rollout GPU 4개는 대부분의 초에 **1개만 90~100% 근처로 돌고 나머지 3개는 0%**였습니다. 같은 window에서 `ServerPayload` 증가량은 총 `10개`, 평균 `0.33/s`였고, `26/30초`는 payload 증가가 아예 없었습니다. 즉 이 구간은 “모든 trajectory가 action 후 screenshot 1초 sleep을 반복해서 GPU가 쉰다”기보다, **동시에 generate 중인 요청 수 자체가 너무 적어서 한 시점에 1개 replica만 바쁜 상태**에 더 가깝습니다. 더 중요한 점은 active GPU가 한 서버에 고정되지 않고 `GPU5/7 -> GPU7 -> GPU6`처럼 옮겨 다녔다는 것입니다. 따라서 현재 증거는 “특정 replica에 영구적으로 핀된 skew”보다는 **global request 공급이 희소해서 그때그때 1개 replica만 잡히는 상태**를 지지합니다.

43. 현재 run에서 더 직접적인 원인은 **장문 assistant generation + 적은 동시 generation 수**입니다. WebOSGym trajectory dump 7301 assistant turn 기준:
   - `prompt_token_count`: mean `2349.8`, p95 `2507`, max `2794`
   - `response_token_count`: mean `467.7`, p95 `892`, max `8192`
   - sample 총 generated tokens: mean `5503`, p90 `12357`, p95 `14076`, max `20329`

   즉 입력 텍스트 길이 자체보다, **각 turn에서 모델이 길게 reasoning/tool-call 출력을 뱉는 현상**이 더 큽니다. 현재 30초 live 샘플에서 action payload가 거의 없는데도 특정 rollout GPU 하나가 90~100%로 오래 살아 있던 것은, 바로 이런 **long generation turn 하나가 server 하나를 길게 점유**하는 그림과 맞습니다.

44. 따라서 현재 util 저하의 더 정확한 원인 순서는 아래입니다.

```text
prompt-group active slot 12개
-> clone phase coupling 때문에 실제로 동시에 generate에 들어가는 trajectory 수는 매우 적음
-> 그 소수 trajectory는 turn당 수백~수천 token까지 길게 생성함
-> 그 순간 rollout GPU는 1개 replica만 강하게 바쁘고 나머지는 0%
-> action 이후 screenshot 1초 floor는 다음 generate 재진입을 늦춰 이 희소성을 더 악화시킴
```

즉 screenshot sleep은 **amplifier**이고, 현재 더 직접적인 병목은 **trajectory-level 독립 generation 공급이 부족한 상태에서 장문 generation이 한 replica를 오래 붙잡는 구조**입니다.

45. 2026-06-20 기준으로 fully async inflight cap 설정은 정리되었습니다. `actor_rollout_ref.rollout.agent.max_concurrent_samples_per_gpu` legacy fallback은 제거했고, inflight source of truth는 `async_training.max_inflight_prompt_groups` 하나만 남겼습니다. 따라서 현재 cap 단위는 prompt-group 전역 상한으로만 해석합니다. `max_completed_prompt_groups`는 completed backlog cap으로 계속 별도 유지합니다. 과거 문서/로그에 나오는 `max_concurrent_samples_per_gpu` 설명은 역사적 상태로 읽어야 합니다.

46. 2026-06-23 next `hpt_tool_veomni` profile update: the active HPT launcher for the next run now uses `actor_rollout_ref.rollout.n=6`, `actor_rollout_ref.rollout.val_kwargs.n=6`, and `max_user_turns/max_assistant_turns=36/36`. This is a launcher/profile change only; the currently running no-tau run was not stopped or restarted. The intent is to reduce prompt-group barrier cost and long-horizon budget pressure while keeping enough per-prompt samples for GRPO/HPT group statistics.

46a. 2026-06-26 local launcher mitigation: changed only `actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens` from `8192` to `4096`. Keep `data.max_response_length=51200` and `max_user_turns/max_assistant_turns=36/36` unchanged. The goal is not to shorten the whole exploration horizon, but to trim one-turn runaway generations that create stragglers. Latest partial-run distribution showed total response cap would be too blunt: `response_end_total` was already near `49k` at p50, so lowering `data.max_response_length` would terminate many normal trajectories rather than only the tail.

47. 2026-06-24 `hpt_tool_veomni` 457-row/444-tau run failure triage: the latest failure was an infra/runtime trajectory failure, not a Tau* schema failure and not a PR451 harness mismatch. The stopped run used `/NHNHOME/OSWorld/data/webgym_hpt_tau_pr451_457_rows_444_tau/train.parquet`, reached `global_step_11`, and then the rollouter terminated because one trajectory failed during final Web/OSGym reward collection.

The problematic sample was:

```text
task_id   = spreadsheet_create_demographic_proportion_summary_tables_3_5
index     = index_343
session   = 1807972803
dump path = /NHNHOME/OSWorld/logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260624_051202/step_287/spreadsheet_create_demographic_proportion_summary_tables_3_5___index_343___1807972803/
```

The important timing is two-stage:

```text
turn 7:
  model produced a very large TYPING payload after a length-stop response
  text_len ~= 15771
  Web/OSGym action path began returning instance.execute timeout / RETRYABLE errors

turn 8..21:
  the trajectory kept receiving retryable environment errors instead of fresh observations

turn 22:
  trajectory terminated with system_stop
  _finalize_with_web_osgym_reward() requested final reward
  reward observe timed out after retries
  WebOsGymRemoteError(op=reward, error_type=TIMEOUT, message="Deadline exceeded in observe") propagated
```

Therefore the exact fatal boundary was not "the model received reward 0". It was "the environment could not produce a reward at all". In the dump this is `reward_score=null` / `has_reward=false`, not a valid `reward_score=0.0`. This distinction matters for training correctness:

```text
valid env reward 0.0:
  keep it
  it is a legitimate RL signal

infra failure with missing reward:
  drop before trainer queue
  it is not a legitimate trajectory sample
```

The sample had not entered the trainer message queue when it failed. It was still inside `FullyAsyncRollouter._process_single_sample_streaming()` while awaiting `generate_sequences_single()`. So the right correction point is before `HptRolloutGate`, before `MessageQueue.put_sample()`, and before the trainer can consume the sample.

This matches the existing design. The rollouter already dropped `httpx.ReadTimeout` sample groups before queue put, and it already dropped explicit `infra_abort` outputs before HPT gate / queue put. The missing case was Web/OSGym infra exceptions, especially reward-timeout errors that Ray may wrap as `Failed to deserialize exception`.

Applied narrow patch:

- `/NHNHOME/OSWorld/verl/experimental/fully_async_policy/fully_async_rollouter.py`
  - classify direct `WebOsGymRemoteError` with droppable infra error types such as `TIMEOUT`, `RETRYABLE`, `UPSTREAM`, and `gateway_busy`;
  - classify `as_instanceof_cause()` wrapped Web/OSGym errors;
  - classify Ray string-wrapped errors containing `Web/OSGym ... failed`, `error_type=TIMEOUT`, or deadline/upstream timeout markers;
  - increment `timeout_dropped_samples` and `processed_sample_count`;
  - log sample context plus Web/OSGym failure context;
  - return before HPT gate and queue put;
  - continue to re-raise non-infra exceptions.

- `/NHNHOME/OSWorld/tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py`
  - regression test for direct Web/OSGym reward `TIMEOUT`;
  - regression test for wrapped Web/OSGym reward `TIMEOUT`;
  - regression test for Ray string-wrapped Web/OSGym reward `TIMEOUT`;
  - existing timeout, infra-abort, over-budget, and non-timeout behavior remains covered.

Verification:

```bash
cd /NHNHOME/OSWorld
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py -q
```

Result:

```text
12 passed
```

Current policy after this patch:

```text
normal model failure / wrong action / env reward 0:
  train on it

missing reward caused by Web/OSGym infra timeout:
  drop before queue

Ray-wrapped Web/OSGym reward timeout:
  drop before queue

non-infra programming/config/schema exception:
  still fail fast
```

This is intentionally a local robustness patch, not a change to the HPT objective. If many samples are dropped by this path, that should be treated as a SurfGym/runtime stability problem or trajectory payload pathology, not as a reason to feed broken `reward_score=null` samples to the trainer. A cleaner later improvement is to mark repeated Web/OSGym `RETRYABLE` action failures as `infra_abort` inside the agent loop earlier, so the trajectory stops wasting turns and does not request final reward on a poisoned session. That is a second-stage cleanup; the immediate correctness issue is already handled at the rollouter queue boundary.

48. 2026-06-24 HPT rollout scheduling / utilization plan moved to
`/NHNHOME/OSWorld/WebOSWorld/document/Util_improvement.md`. The key correction is that trajectory execution is already async inside `AgentLoopWorker`; the remaining target is to move only the rollouter-internal completion/slot-release boundary from prompt group to trajectory attempt while keeping HPT/GRPO/trainer prompt-level contracts unchanged.
