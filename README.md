# BAT head-turn heuristic

기존 BAT 모델을 추가 학습 없이 사용해, **단일 가상 음원이 정면 기준 오른쪽 30°~60° 안에 있는지** 판정한 실험입니다. 청취자는 위치를 고정한 채 오른쪽 30°와 70°를 차례로 바라봅니다. 각 자세에서 BAT에 음원 방향을 독립적으로 묻고, **30°에서 `right`이면서 70°에서 `left`일 때만 ‘범위 안’**으로 판정합니다. 두 청취 방향과 결합 규칙은 사람이 정했습니다.

같은 160장면에 대한 결과입니다.

| 방법 | 범위 안 정답률 | 범위 밖 정답률 | 균형 정확도 |
|---|---:|---:|---:|
| 정면에서 직접 질문 B | 24/80 · 30.00% | 56/80 · 70.00% | 50.00% |
| 30°·70° 청취 + 좌우 휴리스틱 | 64/80 · 80.00% | 74/80 · 92.50% | **86.25%** |

시험한 음원 각도는 **20°·40°·60°·80°**, 각 40장면입니다. 20종 × 2클립을 각도마다 재사용했고, 무향·거리 1.7m·높이 0°·원본 음량을 고정했습니다. 한 장면의 음원은 하나이며, 두 청취 방향은 모두 **처음 정면 기준 절대 각도**입니다.

> **범위 해석:** 좌우 결합 규칙의 기하학적 경계는 30°와 70°입니다. 이 네 시험 각도에서는 30°~60° 정답과 일치하지만, 60° 초과~70° 구간을 정확히 구별한다고 주장할 수는 없습니다. 86.25%는 이 160장면에서의 균형 정확도입니다.

## 저장된 결과 확인 — GPU 불필요

저장소 루트에서 실행합니다. Python 표준 라이브러리만 사용하며 모델이나 음원 다운로드가 필요 없습니다.

```bash
python3 src/analyze_results.py --check-reference
python3 -m unittest discover -s tests -p test_analysis.py -v
```

원문을 다시 해석해 결과를 계산하고, 장면 연결·저장된 판정·원본 CSV 해시를 확인합니다. Windows에서는 `python3` 대신 `python`을 사용하면 됩니다.

## 실제 평가 오디오 다운로드

[평가 데이터 릴리스](https://github.com/kimdongyoon100/bat-headturn-heuristic/releases/tag/evaluation-audio-v1)에 **평가에 실제 입력한 WAV 720개**와 원본 40클립을 공개했습니다. 새로 생성한 음원이 아니라 기존 파일을 그대로 묶었습니다.

| 묶음 | 장면 수 | WAV 수 | 내용 |
|---|---:|---:|---|
| `headturn` | 160 | 320 | 86.25% 평가의 30°·70° 청취 오디오 |
| `baseline` | 400 | 400 | 초기 정면 청취 A/B 평가 오디오 |
| `sources` | — | 40 | 공간 렌더링 전 원본 클립과 선택된 메타데이터 |

Python 표준 라이브러리만으로 다운로드·압축 해제·SHA256 검증을 수행합니다. **86.25% 실험에 필요한 오디오만** 받으려면:

```bash
python3 tools/download_evaluation_audio.py --mode headturn
```

초기 정면 평가까지 포함한 전체 720개를 받거나, 이미 받은 파일을 다시 검사하려면:

```bash
python3 tools/download_evaluation_audio.py --mode both
python3 tools/download_evaluation_audio.py --mode both --verify-only
```

파일은 `work/audio/headturn/` 및 `work/audio/baseline/`에 저장됩니다. 각 `manifest.json`은 실제 각도, 클립 ID, 오디오 상대 경로와 파일별 SHA256을 담고 있으며 아래 추론 명령에 바로 사용할 수 있습니다. 모델 가중치는 별도로 준비합니다.

원본 40클립 다운로드와 장면 연결 방법은 [데이터 안내](docs/dataset.md)에 있습니다. 데이터는 원본 배포처가 표시한 **CC BY-NC 4.0(비상업적 사용)** 조건과 FABIAN HRIR의 출처 고지를 함께 보존합니다. 자세한 조건은 [DATA_LICENSE.md](docs/DATA_LICENSE.md)를 확인해 주세요.

## 구성

```text
results/                    원본 400장면 A/B 및 160장면 회전 결과
data/clips.csv              고정된 40클립 ID·종류·원본 SHA256
data/*manifest.json         평가 오디오 경로·장면 정보·파일별 SHA256
data/evaluation_audio.json  릴리스 다운로드 주소·압축 파일 SHA256
src/analyze_results.py      원문 기반 재채점
src/render_audio.py         정확한 HRIR 각도로 바이노럴 오디오 생성
src/infer_bat.py            동결 BAT 추론
tools/setup_runtime.py      고정 upstream + 추론에 필요한 최소 패치 적용
tools/download_evaluation_audio.py  실제 평가 오디오 다운로드·검증
patches/                   런타임 패치와 소스 해시
tests/                     채점·공간 렌더링 검증
docs/experiment.md         질문, 데이터, 휴리스틱, 결과 및 해석 범위
docs/runtime.md            모델·의존성·실행 환경
```

대용량 WAV는 Git 이력 대신 위 릴리스에서 제공합니다. 체크포인트와 HRIR 파일은 별도로 준비합니다. 내려받은 데이터와 새 실행의 오디오·결과·캐시는 Git에서 제외되는 `work/`에 저장합니다. 보관 결과인 `results/`는 덮어쓰지 않습니다.

## 오디오부터 다시 실행하기

아래는 선택 사항입니다. **저장 결과 재집계**와 **새 BAT 추론**을 구분합니다.

### 1. 오디오 준비

위 다운로드 명령으로 실제 평가 오디오를 받았다면 렌더링을 생략하고 **2. 기존 BAT로 추론**으로 이동합니다. 원본 클립에서 직접 렌더링하려는 경우에만 다음 절차를 실행합니다.

AudioSet의 `metadata/eval.json` 및 해당 40개 WAV, 원래 FABIAN `head_related_impulse_responses.sofa`를 준비합니다. 클립과 SOFA의 해시가 다르면 중단하며, 가까운 각도로 반올림하거나 보간하지 않습니다.

렌더링에 사용한 환경은 **Python 3.13.12**입니다. BAT 추론용 Python 3.10 환경과 분리합니다.

```bash
python3.13 -m venv .venv-render
. .venv-render/bin/activate
python -m pip install -r requirements-render.txt
python src/render_audio.py \
  --audioset-root /path/to/AudioSet \
  --sofa /path/to/head_related_impulse_responses.sofa \
  --mode both --output-dir work/audio
deactivate
```

이 명령은 초기 정면 400개와 회전 320개의 WAV 및 두 manifest를 만듭니다. CSV의 음원 각도는 오른쪽이 양수이고, SOFA 방위각은 왼쪽이 양수이므로 `SOFA azimuth = head heading − source angle`로 변환합니다. 좌우 채널은 `[left, right]`입니다.

### 2. 기존 BAT로 추론

[실행 환경 문서](docs/runtime.md)에 따라 Python 3.10 환경과 원래 BAT·SpatialAST·Llama-2-7B 파일을 준비합니다. 런타임 소스는 고정 커밋으로 설치합니다.

```bash
python3 tools/setup_runtime.py
python3 tools/setup_runtime.py --verify-only

. .venv-inference/bin/activate
python src/infer_bat.py \
  --mode headturn --manifest work/audio/headturn/manifest.json \
  --code-root vendor/SLAM-LLM \
  --checkpoint /path/to/BAT/model.pt \
  --encoder /path/to/SpatialAST/finetuned.pth \
  --llm /path/to/Llama-2-7b-hf \
  --output work/results/bat_headturn_results.csv
```

초기 A/B를 재실행하려면 같은 명령의 `--mode`를 `baseline`, manifest를 `work/audio/baseline/manifest.json`, output을 별도 `work/results/bat_angle_results.csv`로 바꿉니다. 두 질문이나 두 자세 사이에 이전 답변·정답 각도를 전달하지 않습니다.

```bash
python src/analyze_results.py \
  --baseline results/bat_angle_results.csv \
  --headturn work/results/bat_headturn_results.csv
```

환경이 달라지면 새 추론 원문이 달라질 수 있습니다. 기준 86.25%는 보관된 원문 CSV에서 검증할 수 있습니다.

## 공유본 검증

공유 준비 중 추가 모델 추론은 수행하지 않았습니다. 원본 CSV 두 개의 바이트 동일성, 86.25% 재집계, 렌더링된 기존 **720개 WAV의 모든 샘플 일치**, 고정 런타임에 대한 패치 적용·CPU import·체크포인트 로더 동작을 확인했습니다.

전체 단위 검증은 렌더링 의존성이 설치된 환경에서 실행할 수 있습니다.

```bash
python -m unittest discover -s tests -v
```

모델 소스와 배포 파일의 출처·고지는 [runtime.md](docs/runtime.md)에 정리했습니다.
