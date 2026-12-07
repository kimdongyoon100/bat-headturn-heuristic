# 평가 데이터의 출처와 이용 조건

이 문서는 `evaluation-audio-v1` 릴리스의 평가용 바이노럴 WAV와 선택 사항인
원본 40클립 묶음에 적용되는 출처·변경 내역을 기록한다. 모델 가중치는 이
데이터 배포에 포함하지 않는다. 코드의 라이선스와 데이터의 이용 조건은 구분한다.

## AudioSet 원본과 SpatialAudio 배포

40개 원본 WAV는 `zhisheng01/SpatialAudio`가 제공한 AudioSet evaluation 자료에서
선택했다. 원본 파일을 수정하지 않고 보존하며, 클립 ID·음원 종류·SHA256은
저장소의 [`data/clips.csv`](../data/clips.csv)와 원본 묶음의 `sources/clips.csv`에 있다.
클립마다 하나의 가상 음원을 렌더링했으며, 원본 녹음에 여러 사건이나 배경 소리가
포함되지 않았다는 의미는 아니다.

- 실제 다운로드 기록의 고정 upstream commit:
  `c531a88b8334182d463ab013db420c02eb907036`.
- [원본 eval.zip 고정 URL](https://huggingface.co/datasets/zhisheng01/SpatialAudio/resolve/c531a88b8334182d463ab013db420c02eb907036/SpatialSoundQA/AudioSet/eval.zip)
- [원본 eval.json 고정 URL](https://huggingface.co/datasets/zhisheng01/SpatialAudio/resolve/c531a88b8334182d463ab013db420c02eb907036/SpatialSoundQA/AudioSet/metadata/eval.json)
- [upstream의 현재 데이터 카드](https://huggingface.co/datasets/zhisheng01/SpatialAudio)
  및 [README 원문](https://huggingface.co/datasets/zhisheng01/SpatialAudio/raw/main/README.md).

2026-12-07 확인한 **현재 README**는 AudioSet evaluation WAV 제공을 설명하고
`license: cc-by-nc-4.0`을 명시한다. 이 확인은 현재 README에 대한 것이며,
위 고정 commit 당시 README의 문구까지 확인했다는 뜻은 아니다.
이 배포는 해당 upstream의 **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**
표시를 보존한다. 비상업적 공유·변형에 사용하고, 출처·라이선스 링크와 변경 사실을
함께 표시한다. 원본 40클립과 그로부터 만든 평가 WAV를 코드 라이선스로 재허가하지 않는다.

[Google AudioSet 공식 다운로드 페이지](https://research.google.com/audioset/download.html)는
제공하는 자료를 구간·라벨 CSV와 128차원 음향 특징으로 설명하고 CC BY 4.0을 표시한다.
이는 AudioSet에 연결된 YouTube 원음을 일괄적으로 CC BY 4.0이라고 설명할 근거가 아니다.
공식 ontology에는 별도로 CC BY-SA 4.0이 표시되어 있다. 이 묶음의 WAV 출처와
라이선스 표시는 위 SpatialAudio 배포에 근거하며, 녹음별 권리허락을 새로 확인한 것은 아니다.
upstream의 `eval.json`에는 ID, 시작·종료 시각, 라벨, 폴더가 있고 개별 원음 저자나
라이선스 필드는 없다.

**Attribution — source recordings and dataset distribution**

AudioSet evaluation excerpts, distributed by **zhisheng01/SpatialAudio** for
*BAT: Learning to Reason about Spatial Sounds with Large Language Models*
(Zhisheng Zheng, Puyuan Peng, Ziyang Ma, Xie Chen, Eunsol Choi, and David Harwath;
[paper](https://arxiv.org/abs/2402.01591)). The upstream dataset README declares
CC BY-NC 4.0. Original selected recording bytes are preserved in the optional
source archive; processed binaural evaluation recordings are modifications described below.
AudioSet metadata source: Google AudioSet, linked above. Clip IDs preserve the
original recording identifiers (the leading `Y` is the dataset filename prefix).

## FABIAN HRIR

렌더링에 사용한 `head_related_impulse_responses.sofa`의 자체 `GLOBAL_License`는
**[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**를 명시한다.
파일의 SHA256은
`5f265789490af25a7cca6c64a8e6c3c7ae35f7bd94b3a97cbe3df72b6128d888`이다.
데이터베이스 이름은 *FABIAN head-related transfer function database*,
중립 head-above-torso orientation(HATO 0°) 자료이며, 무향실 측정 자유음장 HRIR이다.

**Attribution — FABIAN HRTF database**

Fabian Brinkmann, Alexander Lindau, Stefan Weinzierl, Gunnar Geissler,
Steven van de Par, Markus Müller-Trapet, Rob Opdam, and Michael Vorländer.
Original data: *The FABIAN head-related transfer function data base*.
[DOI: 10.14279/depositonce-5718.5](https://doi.org/10.14279/depositonce-5718.5).
Licensed under CC BY 4.0. The local SOFA history identifies version
[10.14279/depositonce-5718.4](https://doi.org/10.14279/depositonce-5718.4);
its accompanying attribution notice points to version `.5`.

[TU Berlin의 공식 버전 기록](https://depositonce.tu-berlin.de/items/bff6568a-5735-4ebc-b3fa-ac10707b7beb)은
2020-01-22에 라이선스를 CC-BY로 변경했다고 명시한다. 이전 버전 문서의
BY-NC-SA 표시를 이 파일의 현재 조건으로 사용하지 않는다. 관련 논문:
F. Brinkmann et al. (2017), *A High Resolution and Full-Spherical Head-Related
Transfer Function Database for Different Head-Above-Torso Orientations*,
J. Audio Eng. Soc. 65(10):841–848,
[DOI: 10.17743/jaes.2017.0033](https://doi.org/10.17743/jaes.2017.0033).

## 평가 WAV에 적용한 변경

변경은 [`src/render_audio.py`](../src/render_audio.py)에 구현되어 있다.

1. 원본 녹음의 **첫 채널만** 모노 음원으로 사용했다. 채널 평균을 사용하지 않았다.
2. 필요한 경우 32,000 Hz로 resample하고, 앞 10초를 사용하거나 부족한 길이를
   0으로 채워 320,000샘플로 맞췄다. HRIR도 필요한 경우 32,000 Hz로 resample했다.
3. 고도각 0°, 거리 1.7m의 정확히 일치하는 FABIAN HRIR과 각 귀별로 convolution한 뒤
   앞 10초를 취했다. 보간이나 가까운 각도로의 반올림은 하지 않았다.
4. 결과는 32 kHz, 10초, **float32 stereo WAV**, 채널 순서 `[left, right]`다.
   각도별 정규화·귀별 임의 이득 조정·클리핑을 추가하지 않았다.
5. 초기 정면 0°에서 소스를 0°부터 180°까지 20° 간격으로 배치한 400개 WAV,
   소스가 20°·40°·60°·80°이고 청취 방향이 30°·70°인 320개 WAV를 공유한다.
   같은 클립·소스 위치에서 청취 방향만 바뀌며 위치·거리·높이·원본 음량은 고정이다.
   양수는 처음 정면 기준 오른쪽이고, SOFA 조회에는
   `SOFA azimuth = head heading − source angle`을 사용했다.

이 변경 기록은 고정 160장면의 86.25% 휴리스틱 평가와 초기 정면 비교에 관한 것이다.
새 학습이나 새 모델 추론을 위해 원문 결과를 바꾸지 않았다. 저장된 평가 결과와
실험 해석 범위는 [`experiment.md`](experiment.md)를 참고한다.

## 선택 사항인 원본 묶음

`bat-evaluation-sources-v1.tar.gz`에는 원본 40 WAV, 선택된 40개의 원본 metadata 항목
(`eval.json`, 기존 list 형식), upstream `class_labels_indices.csv`, `clips.csv`,
이 문서가 들어 있다. HRIR이나 모델 가중치는 포함하지 않는다.
저장소 루트에서 `work/audio` 아래에 풀었다면 렌더러에는
`--audioset-root work/audio/sources/AudioSet`을 전달한다.
