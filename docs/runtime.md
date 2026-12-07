# BAT 추론 환경

저장된 86.25% 결과는 기존 BAT 체크포인트를 동결해 추론한 결과다. BAT의
SpatialAST, Q-Former, LoRA와 Llama-2-7B를 사용했으며 추가 학습하지 않았다.

## 소스와 최소 패치

- 기반 소스: [ddlBoJack/SLAM-LLM](https://github.com/ddlBoJack/SLAM-LLM)
- 고정 커밋: `a68e78f93a12a678438c8b43974fd987abb66927`
- 패치: [`../patches/bat-inference-runtime.patch`](../patches/bat-inference-runtime.patch)
- 소스 파일 해시: [`../patches/runtime-manifest.json`](../patches/runtime-manifest.json)

실험 당시 로컬 런타임의 변경 중 추론에 필요한 부분만 옮겼다. 패치는
Llama의 FP16 로딩, LoRA·Q-Former의 FP32 유지, 부분 체크포인트의 키·shape·SHA256
검증을 적용한다. 청취 오디오를 처리하는 SpatialAST, Q-Former의 계산, 프롬프트
형식과 `generate()` 구현은 upstream 코드를 유지한다. 학습 루프·체크포인트 재개·
다른 후속 실험용 코드는 포함하지 않는다.

원본 작업공간을 수정하지 않는 새 checkout을 만든다.

```bash
python3 tools/setup_runtime.py
python3 tools/setup_runtime.py --verify-only
```

네트워크 없이 기존 SLAM-LLM clone의 Git 객체를 사용할 수도 있다. 기존 clone의
작업 파일은 복사하거나 수정하지 않으며, 고정 커밋을 새 디렉터리에 checkout한다.

```bash
python3 tools/setup_runtime.py --source /path/to/existing/SLAM-LLM
```

기본 목적지는 `vendor/SLAM-LLM`이다. 다른 위치를 쓰려면 `--destination`을 지정한다.
이미 있는 목적지는 덮어쓰지 않는다. 저장소 결과 재집계에는 이 런타임이 필요 없다.

## 검증된 추론 버전

실제 추론 환경은 Linux x86_64, CPython 3.10.12, RTX 4090 24GB,
PyTorch 2.3.0/CUDA 12.1이었다. [`requirements-inference.txt`](../requirements-inference.txt)는
그 환경에서 확인한 관련 패키지 버전을 기록한다. 새 환경에 대한 전체 설치를
이번 공유 작업에서 다시 실행한 것은 아니다.

```bash
python3.10 -m venv .venv-inference
. .venv-inference/bin/activate
python -m pip install setuptools==69.5.1 wheel
python -m pip install torch==2.3.0 torchaudio==2.3.0 torchvision==0.18.0 \
  --index-url https://download.pytorch.org/whl/cu121
DS_BUILD_OPS=0 python -m pip install -r requirements-inference.txt
export TRITON_CACHE_DIR="$PWD/work/cache/triton"
```

`deepspeed`와 `wandb`는 upstream 유틸리티의 import 때문에 필요하다. 이 실험에서는
분산 실행이나 W&B 전송을 사용하지 않는다. 파이프라인은 런타임의 `src`와
`examples/seld_spatialsoundqa`를 직접 import하므로 upstream 전체 extras 설치는
필요 없다. 오디오 렌더링 환경은 별도로 안내한 렌더링 의존성을 사용한다.

## 별도로 준비할 모델 파일

실제 평가 음원은 [데이터 릴리스](dataset.md)에서 내려받을 수 있다. 모델 가중치는
별도로 다음 원래 파일을 준비한 뒤 추론 CLI의 경로 인자로 전달한다.

| 구성 | 원래 배포 위치 | 실험 식별값 |
|---|---|---|
| BAT Q-Former·LoRA | [SpatialAudio/BAT/model.pt](https://huggingface.co/datasets/zhisheng01/SpatialAudio/blob/main/BAT/model.pt) | SHA256 `4575b865fd9852d0268df424145cab8254d974db5bba1106f3ef3c9def343eb1` |
| SpatialAST | [SpatialAudio/SpatialAST/finetuned.pth](https://huggingface.co/datasets/zhisheng01/SpatialAudio/blob/main/SpatialAST/finetuned.pth) | SHA256 `b19bd06bb8961e2e6b9a716f198a0ec13d24ef23d8350ebb148772f2ba59645b` |
| Llama-2-7B-HF | [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) | snapshot `01c7f73d771dfac7d292323805ebc428287df4f9` |

체크포인트 링크는 고정 upstream의 BAT README에 기록된 배포 위치를 따른다.
Llama 파일은 해당 계정으로 접근 가능한 원본 snapshot을 사용한다.

## 추론 계약

- 청취마다 독립 입력, 이전 답변이나 실제 각도는 모델 입력에 포함하지 않는다.
- 오디오: 32kHz, 10초, `[left, right]`, float32. 각도별 추가 정규화 없음.
- 프롬프트 앞의 음향 슬롯: 64개.
- `do_sample=False`, `num_beams=1`, `max_new_tokens=96`, seed 42.
- `temperature=1.0`, `top_p=1.0`, `repetition_penalty=1.0`, `length_penalty=1.0`.
- frozen encoder/LLM, FP16 Llama와 FP32 adapter/projector, `eval()`과 inference mode.

86.25%가 나온 고개 회전 추론은 배치 4를 사용했다. 초기 단일 자세 추론 코드의
CLI 기본값은 배치 1이지만, 그 실행에서 실제 사용한 배치 값은 별도 기록으로
확인하지 못했다. 모델·라이브러리·GPU·배치 구성이 달라질 때 재생성 원문이 달라질
수 있으므로, 결과 재집계와 새 오디오 추론 결과를 구분한다.

## 라이선스와 검증 범위

SLAM-LLM의 최상위 MIT 고지는 [`SLAM-LLM-LICENSE.txt`](SLAM-LLM-LICENSE.txt)에 보존했다.
upstream의 일부 Meta/Llama 관련 파일은 자체 Llama 2 라이선스 고지를 갖고 있으며,
checkout에 그 고지가 그대로 남는다. 모델 가중치와 원본 AudioSet/SOFA 자료는
별도 배포물이다.

공유 준비 과정에서 새 임시 checkout에 대한 패치 적용, 파일 해시, Python 문법,
CPU import, 작은 모형의 체크포인트 정상·오류 로딩을 검증했다. 실제 실험 런타임과
`forward()`·`generate()`·`format_prompt()`·`load_partial()`의 AST도 일치했다.
저장된 결과를 바꾸는 새 BAT 추론은 실행하지 않았다. 새 환경에 패키지를 처음부터
설치하고 GPU로 전체 재추론하는 단계는 이번 검증에 포함되지 않았다.
