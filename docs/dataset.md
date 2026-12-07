# 실제 평가에 사용한 데이터

[evaluation-audio-v1 릴리스](https://github.com/kimdongyoon100/bat-headturn-heuristic/releases/tag/evaluation-audio-v1)에서 기존 평가 WAV와 원본 클립을 내려받을 수 있습니다. 모델 추론이나 렌더링을 새로 실행하지 않고, 평가 당시 파일의 바이트를 그대로 묶었습니다.

## 어떤 파일을 받으면 되나요?

| 릴리스 파일 | 내용 | 압축 해제 후 경로 |
|---|---|---|
| `bat-evaluation-headturn-v1.tar.gz` | 160장면 × 30°·70° 청취 = 320 WAV | `headturn/` |
| `bat-evaluation-baseline-v1.tar.gz` | 400장면 × 정면 청취 = 400 WAV | `baseline/` |
| `bat-evaluation-sources-v1.tar.gz` | 공간 렌더링 전 원본 40클립, 메타데이터, 클립 목록 | `sources/` |
| `SHA256SUMS` | 세 압축 파일의 SHA256 | — |

**86.25% 휴리스틱 평가에 필요한 파일은 `headturn`입니다.** `baseline`은 최초 400장면 A/B 평가용입니다. 회전 실험의 160장면은 최초 400장면 중 20°·40°·60°·80° 부분집합이며, 별도의 새 음원을 사용하지 않았습니다. 모든 장면은 동일한 원본 40개 클립을 재사용합니다.

## 다운로드 및 검증

저장소 루트에서 실행합니다. Python 표준 라이브러리만 필요합니다.

```bash
python3 tools/download_evaluation_audio.py --mode headturn
```

전체 평가 오디오를 받으려면 `--mode both`를 사용합니다. 이미 정상적으로 내려받은 묶음은 검증한 뒤 재사용하고, 내용이 다른 기존 폴더를 덮어쓰지 않습니다.

```bash
python3 tools/download_evaluation_audio.py --mode both
python3 tools/download_evaluation_audio.py --mode both --verify-only
```

압축 파일을 웹에서 직접 받았다면 로컬 파일을 이용해 같은 검증·압축 해제 절차를 실행할 수 있습니다.

```bash
python3 tools/download_evaluation_audio.py --mode both --archive-dir /path/to/downloads
```

다운로드 도구는 [`evaluation_audio.json`](../data/evaluation_audio.json)의 압축 파일 해시·크기를 확인하고, 압축 해제 후 manifest·각 WAV·출처 고지의 해시와 파일 수를 검사합니다. 경로 이탈, 심볼릭 링크, 예상하지 않은 파일은 거부합니다. `--verify-only`는 네트워크나 모델을 사용하지 않습니다. 압축 파일은 `work/audio/.downloads/`에 보관합니다.

원본 40클립은 릴리스에서 `bat-evaluation-sources-v1.tar.gz`와 `SHA256SUMS`를 직접 받습니다. Linux에서는 다운로드한 폴더에서 다음과 같이 검사한 뒤 저장소의 `work/audio/`에 압축을 풀 수 있습니다.

```bash
sha256sum --check --ignore-missing SHA256SUMS
mkdir -p /path/to/bat-headturn-heuristic/work/audio
tar -xzf bat-evaluation-sources-v1.tar.gz -C /path/to/bat-headturn-heuristic/work/audio
```

원본 파일별 SHA256은 [`clips.csv`](../data/clips.csv), 원본 묶음의 해시·용량은 [`source_audio.json`](../data/source_audio.json)에도 있습니다. 다시 렌더링할 때는 `--audioset-root work/audio/sources/AudioSet`을 사용합니다. FABIAN SOFA는 [원본 배포처](https://doi.org/10.14279/depositonce-5718.5)에서 별도로 준비하며, 실험에 사용한 SOFA 해시는 렌더러가 확인합니다.

## 장면과 결과 연결

평가용 오디오의 형식은 **32kHz · 2채널 `[left, right]` · 10초 · float32 WAV**입니다. 무향 자유음장, 거리 1.7m, 고도각 0°, 하나의 가상 음원을 사용했습니다. 원본 녹음에 배경 소리가 전혀 없다는 의미는 아닙니다.

각 폴더의 `manifest.json`을 해당 결과 CSV와 `(sound_type, clip_id, actual_angle_deg)`로 연결합니다.

| manifest | 연결할 결과 CSV | 오디오 경로 필드 |
|---|---|---|
| `baseline/manifest.json` | `results/bat_angle_results.csv` | `audio_path` |
| `headturn/manifest.json` | `results/bat_headturn_results.csv` | `audio_path_30`, `audio_path_70` |

경로는 **manifest가 있는 폴더 기준 상대 경로**입니다. 저장소 `data/baseline_manifest.json`, `data/headturn_manifest.json`은 같은 내용의 열람용 사본이며, 실제 추론에는 WAV와 함께 내려받은 `work/audio/.../manifest.json`을 지정합니다. `actual_angle_deg`는 처음 정면 기준 음원 각도입니다. 청취 방향 30°와 70°는 누적 회전이 아닌 절대 방향이고, 상대 각도는 `음원 각도 − 청취 방향`입니다.

BAT 입력에는 오디오와 질문만 전달됩니다. manifest의 정답 각도는 구성 검증 및 채점에만 사용합니다. 추론 명령은 [README](../README.md#2-기존-bat로-추론), 평가 범위와 해석은 [실험 설명](experiment.md)을 참고하세요.

## 출처와 이용 조건

원본은 SpatialAudio가 배포한 AudioSet evaluation의 40개 클립이며, 파생 오디오는 FABIAN HRIR로 렌더링했습니다. SpatialAudio의 **CC BY-NC 4.0** 표시와 FABIAN의 **CC BY 4.0** 출처 고지를 각 압축 파일에도 포함했습니다. 비상업적 사용 조건 및 변경 내용은 [DATA_LICENSE.md](DATA_LICENSE.md)에 보존합니다. 모델 가중치의 조건은 이 데이터 고지와 별개입니다.
