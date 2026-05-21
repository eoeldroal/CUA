좋습니다.  
그럼 **`K ∈ {64, 256, 1024}` ablation을 실제로 했고**, 그 결과를 논문에 반영한다는 전제로, **본문 이전 단계의 한글 정리**를 아래처럼 잡는 게 가장 좋습니다.

핵심은 이 실험을 단순한 “하이퍼파라미터 튜닝”으로 쓰지 않고,  
**teacher support 크기와 trajectory correction의 상호작용을 밝히는 분석 실험**으로 위치시키는 것입니다.

---

## 1. 이 실험의 문제의식

이 실험의 질문은 “top-k를 몇으로 해야 성능이 가장 좋은가?”가 아닙니다.  
더 정확한 질문은 다음입니다.

- **teacher 분포의 일부만 사용하는 top-k distillation에서, teacher support의 크기가 학습 안정성에 어떤 영향을 주는가?**
- **그 영향은 OPKD와 SKD에서 동일한가, 아니면 trajectory correction의 유무에 따라 달라지는가?**

즉 이 ablation은 **support size**를 바꾸는 실험이자,  
동시에 **trajectory correction이 support size에 대한 민감도를 얼마나 줄여 주는지**를 보는 실험입니다.

---

## 2. 실험을 어떻게 위치시키면 좋은가

논문에서는 이 실험을 이렇게 정의하는 것이 좋습니다.

- `K=64`:
  - **aggressive low-support regime**
  - teacher 분포를 매우 작은 support로 잘라서 쓰는 경우
- `K=256`:
  - **current operating point**
  - 현재 실제 시스템에서 사용한 기본 설정
- `K=1024`:
  - **high-support but still practical regime**
  - dense distribution까지는 아니지만, teacher support를 충분히 넓힌 경우

즉 `64 / 256 / 1024`는 임의의 세 숫자가 아니라,
- 작은 support
- 현재 운영점
- 충분히 넓은 support  
라는 **서로 다른 regime**를 대표한다고 서술해야 합니다.

---

## 3. 이 실험에서 논문이 보여주고 싶은 핵심 그림

가장 좋은 서사는 아래와 같습니다.

### (1) OPKD에서는 K가 작아질수록 더 쉽게 불안정해진다
이유는 OPKD가 학생이 이미 만든 trajectory를 **사후적으로** distill할 뿐,  
trajectory 자체를 교정하지 않기 때문입니다.

학생이 긴 multi-turn tool trajectory를 따라가며 teacher support 밖으로 조금씩 벗어나기 시작하면,
작은 K는 그 이탈을 다시 붙잡아 둘 정보가 부족합니다.  
그 결과:

- `teacher_mass` 감소
- `student_mass` 감소
- `entropy` 상승
- 학습 불안정성 조기 발생

이라는 형태로 나타날 수 있습니다.

### (2) SKD에서는 같은 K에서도 훨씬 안정적이다
SKD는 학생 chunk를 teacher top-k로 즉시 검증하고,
첫 rejection에서 teacher top-1으로 교체한 뒤 그 수정된 prefix만 커밋합니다.

따라서 teacher support 밖으로 벗어난 suffix가 길게 누적되지 못합니다.  
그 결과, 같은 `K=256`이라도:

- `teacher_mass` 유지
- `student_mass` 유지
- `entropy` 낮고 안정적
- trajectory drift 억제

가 가능합니다.

### (3) 따라서 안정성은 K 자체보다 “trajectory correction과의 상호작용”에 의해 결정된다
이게 가장 중요한 결론입니다.

즉,
- **K는 중요하다**
- 하지만 **K만으로 설명되지는 않는다**
- 작은 K가 문제를 만드는 것이 아니라,
  **trajectory correction이 없는 OPKD에서 작은 K가 support drift를 증폭**시키는 것이 핵심입니다.

---

## 4. 논문에서 직접 주장할 수 있는 메시지

이 ablation을 했다는 전제로, 논문에서는 다음 세 가지를 중심 주장으로 세우는 것이 좋습니다.

### 주장 1
**Teacher support size는 단순한 메모리/효율 하이퍼파라미터가 아니라, 학생이 관측하는 teacher supervision의 유효 범위를 결정하는 핵심 변수다.**

즉 K는 단순한 시스템 knob가 아니라,  
**student가 매 토큰에서 teacher distribution의 얼마만큼을 보느냐**를 결정합니다.

### 주장 2
**OPKD의 안정성은 teacher support size에 민감하며, 특히 긴 multi-turn tool trajectory에서 그 민감도가 커진다.**

tool trajectory가 길어질수록 학생은 support 밖으로 퍼지기 쉬워지고,  
teacher top-k support가 작을수록 그 이탈을 제어하기 어려워집니다.

### 주장 3
**SKD는 online trajectory correction을 통해 teacher support size에 대한 민감도를 크게 낮춘다.**

즉 SKD의 이득은 단순히 “teacher를 더 자주 호출한다”가 아니라,
**committed trajectory를 teacher-supported region 근처에 유지한다**는 데 있습니다.

---

## 5. 결과 해석을 어떤 순서로 쓰면 좋은가

논문에서는 결과를 아래 순서로 푸는 것이 가장 자연스럽습니다.

### 1단계: K가 작아질수록 support coverage가 줄어든다는 사실
먼저 `teacher_mass`와 `student_mass`를 보여줍니다.

- `teacher_mass`
  - teacher 분포에서 top-k가 차지하는 질량
- `student_mass`
  - student가 teacher top-k support 위에 올린 질량

이 값들이 K가 줄어들수록 감소한다는 건,
teacher support truncation이 실제로 supervision 범위를 줄인다는 직접 증거입니다.

### 2단계: OPKD에서는 그 감소가 entropy 증가와 함께 나타난다
다음으로 OPKD에서:
- mass 감소
- entropy 상승
- instability onset 앞당겨짐  
이 함께 나타난다는 점을 보여줍니다.

여기서 중요한 포인트는:

- **loss 값만 보면 멀쩡해 보일 수 있다**
- 하지만 support 밖으로 새는 질량이 늘어나면 entropy는 급등할 수 있다

즉 **distillation loss alone is not enough**라는 메시지를 줄 수 있습니다.

### 3단계: SKD에서는 같은 K에서도 이 현상이 약해진다
마지막으로 SKD 결과를 붙입니다.

이때 핵심은:
- 같은 K
- 비슷한 teacher
- 비슷한 tool task  
인데도,
- SKD에서는 mass 유지
- entropy 안정
- instability 감소  
가 나타난다는 점입니다.

그래서 결론이:
**difference-maker는 K alone이 아니라, K와 trajectory correction의 결합**  
이라는 방향으로 수렴합니다.

---

## 6. 논문에서 가장 세련되게 쓸 수 있는 해석

이건 문장 수준이 아니라, 논문 전체의 해석 프레임입니다.

### 좋은 프레임
- OPKD는 **post hoc token-level supervision**
- SKD는 **online trajectory-constrained supervision**

이 구분이 중요합니다.

즉 OPKD는:
- 학생이 먼저 길을 가고
- teacher는 그 경로 위에 점수를 붙입니다

반면 SKD는:
- 학생이 가려는 길을 teacher가 chunk마다 확인하고
- 벗어나면 즉시 수정합니다

따라서 같은 K라도,
- OPKD에서는 support drift가 누적될 수 있고
- SKD에서는 drift accumulation이 차단됩니다

이렇게 써야 “왜 같은 256인데도 하나는 흔들리고 하나는 안 흔들리냐”가 깔끔하게 설명됩니다.

---

## 7. 이 실험을 논문에서 어떻게 이름 붙이면 좋은가

이건 단순한 hyperparameter ablation이라고 부르기보다 다음처럼 부르는 게 더 좋습니다.

- **Teacher support size ablation**
- **Support truncation ablation**
- **Teacher retrieval support ablation**

개인적으로는  
**Teacher support size ablation**  
이 가장 무난하고 좋습니다.

---

## 8. “1024 이상은 왜 안 했나”를 어떻게 쓰면 좋은가

여기는 조심해서 써야 합니다.

### 피해야 할 표현
- “그 이상은 의미가 없다”
- “1024면 충분하다”
- “full distribution은 불필요하다”

이건 과합니다.

### 좋은 표현
- `K=1024`는 이미 **high-support regime**를 대표한다
- storage/communication cost는 K에 선형 비례한다
- full dense teacher distribution 저장은 현재 long-response multimodal setting에서 비용이 크다
- 따라서 본문에서는 64/256/1024를 사용해 **low / medium / high support**를 대표시켰다

이렇게 쓰면 됩니다.

즉 논문에서는:
**“1024 이상은 무의미해서 안 했다”**가 아니라,  
**“1024면 이미 충분히 넓은 practical support regime를 대표하므로, 본 가설 검증에는 충분했다”**  
가 맞습니다.

---

## 9. 이 실험을 바탕으로 논문에 실을 수 있는 가장 좋은 주장 문장들

한글로 먼저 정리하면:

### 주장 문장 1
툴이 개입된 on-policy distillation에서는 teacher support의 크기가 단순한 효율 하이퍼파라미터가 아니라, 학생 분포를 teacher-supported region 안에 유지할 수 있는지를 결정하는 핵심 변수로 작용한다.

### 주장 문장 2
OPKD에서는 teacher가 학생 trajectory를 사후적으로만 감독하기 때문에, 긴 multi-turn tool trajectory에서 발생하는 support drift가 작은 top-k support 하에서 쉽게 누적된다.

### 주장 문장 3
반면 SKD는 first-rejection correction을 통해 committed prefix를 teacher support 근처로 지속적으로 투영하므로, 같은 top-k 설정에서도 support coverage와 entropy 안정성을 훨씬 잘 유지한다.

### 주장 문장 4
따라서 top-k distillation의 안정성은 nominal K 값만으로 설명되지 않으며, teacher support size와 trajectory correction의 상호작용을 함께 고려해야 한다.

이 네 문장이 거의 Discussion/Analysis section의 뼈대가 될 수 있습니다.

---

## 10. 논문 본문으로 쓰기 전, 지금 단계에서의 가장 좋은 한글 요약

가장 짧고 강한 정리는 이겁니다.

**이번 ablation은 top-k가 단순한 메모리 절감 장치가 아니라, teacher support를 얼마나 학생에게 노출할 것인지 결정하는 변수임을 보여준다. OPKD에서는 작은 K가 긴 tool trajectory에서 발생하는 support drift를 충분히 제어하지 못해 entropy instability로 이어질 수 있는 반면, SKD는 online trajectory correction을 통해 같은 K에서도 committed trajectory를 teacher-supported region 근처에 유지함으로써 훨씬 안정적인 학습을 가능하게 한다.**

---

원하시면 다음 답변에서는 이걸 바탕으로  
**논문 본문에 바로 넣을 수 있는 “실험 설정 + 결과 해석” 초안 문단**을 한국어로 써드리겠습니다.