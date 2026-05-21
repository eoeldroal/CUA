좋습니다. 논문에는 너무 구현 디테일을 늘어놓기보다, **최종 answer 태그를 기준으로 deterministic normalization을 한다**는 점만 명확히 쓰는 게 좋습니다. 아래처럼 쓰면 됩니다.

**한글 설명**
본 연구에서는 tool-using 모델의 중간 trajectory 자체를 직접 채점하지 않고, 모델이 최종적으로 출력한 `<answer>...</answer>` 태그 내부의 내용만을 사용해 정답을 판정한다. 구체적으로는 `<answer>` 태그 내부 문자열을 추출한 뒤, 그 앞부분에 나타나는 선택지 문자(`A/B/C/D`)를 최종 답으로 사용한다. 따라서 `<answer>B</answer>`, `<answer>B. cotton</answer>`, `<answer>C. 27B</answer>`는 각각 `B`, `B`, `C`로 정규화된다. 이후 이 정규화된 선택지 문자를 정답 라벨과 exact matching하여 채점한다. 이 방식은 LLM-as-a-judge가 자유서술 답변을 사후적으로 해석하는 절차를 제거하고, 포맷 준수와 최종 선택지 명시 자체를 모델 능력의 일부로 평가한다는 점에서 더 결정적이고 재현 가능하다.

논문에 함께 넣을 수 있는 핵심 코드는 이 정도면 충분합니다.

```python
import re

def normalize_answer_tag(text: str) -> str | None:
    # 1. <answer>...</answer> 내부 추출
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    content = m.group(1).strip()

    # 2. 맨 앞의 선택지 문자 추출
    m = re.match(r"^\s*([A-D])\b", content, flags=re.IGNORECASE)
    if not m:
        return None

    return m.group(1).upper()


def score_mcq(prediction: str, gold: str) -> int:
    pred = normalize_answer_tag(prediction)
    if pred is None:
        return 0
    return int(pred == gold)
```

예시는 아래처럼 쓰면 됩니다.

```text
<answer>B</answer>          -> B
<answer>B. cotton</answer>  -> B
<answer>C. 27B</answer>     -> C
```

보충 설명을 한 줄 더 붙인다면 이렇게 쓰면 자연스럽습니다.

- 중간 tool call, crop image, reasoning text는 분석용으로만 저장하며, 최종 점수 계산에는 사용하지 않는다.
- 최종 점수 계산은 `<answer>` 태그 기반의 deterministic normalization과 exact matching으로만 수행한다.

즉 논문에는 **“trajectory를 채점하지 않고, `<answer>` 태그를 deterministic하게 정규화해 exact match한다”**는 메시지만 남기면 됩니다.