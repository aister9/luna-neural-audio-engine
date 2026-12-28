# Luna Neural Audio Engine (LNAE)

악보를 받아 **직접 학습한 신경망 악기**로 연주하는 로컬 음악 엔진입니다. 최종 목표는 LLM에게 장면을 설명하면
게임에 바로 넣을 수 있는 인스트 음악이 내 컴퓨터에서 나오는 것입니다.

- **가볍습니다.** 악기 하나가 약 2 MB이고, 70초대 곡을 CPU만으로 최대 RAM 약 750 MB에 만듭니다.
  녹음을 재생하지 않고 매번 새로 합성합니다. [측정값](#얼마나-가벼운가)
- **악기 22종**과 드럼, 팀파니: 현, 목관, 금관, 아코디언, 모음으로 노래하는 합창. 모두 합쳐 33 MB이고, 배운 녹음이
  상업적 사용을 허용합니다.
- **무료입니다.** 코드는 MIT 라이선스이고, 악기는 출처를 밝히면 됩니다. [자세히](#라이선스)
- **게임용 출력.** 이음매 없는 반복, 층별 파일, 마디 위치(`cues.json`), 출처 표기(`CREDITS.txt`).
- **LLM이 작곡.** 구독 중인 LLM 앱을 MCP로 연결합니다. 유료 API가 필요 없습니다.

아직 연구 단계입니다. 독주 현악기와 합창은 신시사이저처럼 들릴 때가 있고, 가사 있는 보컬은 없습니다.

**개인이 자비로 하는 연구입니다.** 학교, 회사, 연구 과제와 관련이 없습니다.

## 들어 보기

그림을 누르고, 열린 페이지에서 재생하세요. 악기 소리는 모두 LNAE가 합성했고, 녹음을 재생한 곳은 없습니다. 악보도 저장소에 있습니다.

| [![괴도](demos/velvet_gloves.jpg)](demos/velvet_gloves.mp4) | [![해적선](demos/blackwater_gambit.jpg)](demos/blackwater_gambit.mp4) | [![항구](demos/honeybell_quay.jpg)](demos/honeybell_quay.mp4) |
|---|---|---|
| **Velvet Gloves at Midnight** · 한밤의 박물관, 재즈 누아르 · [악보](examples/velvet_gloves.yaml) | **Blackwater Gambit** · 폭풍 속 해적선 추격 · [악보](examples/blackwater_gambit.yaml) | **Honeybell Quay** · 종이 울리는 항구 마을 · [악보](examples/honeybell_quay.yaml) |

작곡: 앞의 두 곡 Gemini, 마지막 곡 Claude. 그림: Codex. 악기가 배운 녹음: TinySOL(CC BY 4.0), VSCO 2 CE(CC0). 합창은 녹음 없이 성악가의 MRI(CC0)로 계산했습니다.

## 설치

Windows와 [uv](https://docs.astral.sh/uv/)가 필요합니다. NVIDIA GPU를 권합니다. GPU가 없어도 연주는 되지만 느리고,
환경 검사는 실패로 나옵니다. `uv sync`가 Python 3.11과 CUDA 12.6용 PyTorch를 설치합니다(약 4 GB). 학습된 악기는
저장소의 [weights/](weights/README.md)에 들어 있어 따로 받을 것이 없습니다.

```powershell
uv sync
```

```powershell
uv run python scripts/check_environment.py
```

## 사용법

### 곡 만들기

```powershell
uv run python scripts/render_song.py examples/string_drive.yaml
```

`runs/songs/`에 WAV가 생깁니다. 덮어쓰지 않고 번호를 올립니다. [examples/](examples)에 다른 악보도 있습니다.
악보는 이런 YAML 파일입니다.

```yaml
title: Small Example
tempo: 100
beats_per_bar: 4
parts:
  melody: {instrument: flute44, volume: 0.9}
  bass: {instrument: contrabass44, volume: 0.8}
sections:
  A:
    bars: 2
    melody: "E5:1@80 G5:1@85 C6:2@95 | B5:1.5@85 A5:0.5@75 G5:2@80"  # 음:박자@세기
    bass: "C2:4@75 | G2:4@75"
form: [A]
```

### LLM에게 작곡 맡기기

Claude, Codex 같은 앱에 `scripts/mcp_server.py`를 MCP 서버로 등록하고 곡을 부탁합니다. LLM이 악보 형식을 읽고,
쓰고, 검사하고, 렌더링합니다. 연결 방법은 [docs/LLM.md](docs/LLM.md)에 있습니다.

### 게임용으로 내보내기

```powershell
uv run python scripts/export_game.py examples/ashen_king.yaml
```

반복 지점이 든 WAV, 층별 파일, 마디 위치, 출처 표기를 한 폴더에 씁니다. OGG도 받으려면 환경 변수 `LNAE_FFMPEG`에
ffmpeg의 경로를 넣습니다. 게임을 배포할 때는 `CREDITS.txt`의 출처를 함께 표기하세요.

### 연구용 악기

피아노, 기타, 오르간, 신시사이저 등 21종은 NSynth로 배웠습니다. 원본 음원의 권리가 분명하지 않아 **가중치를 배포하지
않습니다.** 필요하면 [research/weights/README.md](research/weights/README.md)대로 직접 학습하고, 악보에 `purpose: research`를
쓰세요. 그 곡은 판매하지 마세요. `research/` 폴더를 지워도 나머지는 그대로 작동합니다.

### MIDI 연주

```powershell
uv run python scripts/play_midi.py examples/ode_to_joy.mid
```

기본 악기는 아코디언입니다. `--instrument weights/horn44.pt`처럼 바꿀 수 있고, 음역을 벗어나는 음이 있으면 알려 줍니다.

### 새 악기 학습

데이터는 저장소에 없습니다. [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md)의 출처에서 직접 받아 `data/`에 풀고, 예를 들어:

```powershell
uv run python scripts/train_wideband.py cello44
```

```powershell
uv run python scripts/publish_weights.py cello44
```

첫 명령은 `runs/`에서 학습하고(기본값은 GPU 시간의 60%, VRAM 1.2 GB까지), 둘째 명령은 연주에 필요한 가중치만
`weights/`로 옮깁니다. 상업용으로 허용되지 않은 데이터로 배웠으면 `research/weights/`로 갑니다. 그다음 [instruments.yaml](instruments.yaml)에 등록합니다.

## 원리

```
악보 -> 연주(레가토, 비브라토, 숨) -> 악기 신경망 -> 배음과 잡음의 크기 -> DSP 합성 -> 믹싱 -> WAV
```

신경망은 파형을 만들지 않습니다. 음높이, 세기, 시간을 받아 배음 128개와 잡음 대역의 크기를 초당 약 250번 정하고, 소리는
DSP 엔진이 만듭니다. 타악기는 신경망 없이, 규칙이나 녹음에서 잰 값으로 합성합니다.
자세한 구조는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)에 있습니다.

## 얼마나 가벼운가

파트를 하나씩 만들어 합에 더하고 버립니다. 음도 짧게 나누어(CPU 0.25초, GPU 4초) 합성하므로 길이나 연주자 수가 메모리를 거의 늘리지 않습니다.

| 곡 | 장치 | 최대 RAM | 최대 VRAM(텐서) |
|---|---|---|---|
| 78초, 음 1,425개 | CPU | 680 MB | – |
| 72초, 12명 합창 포함 | CPU | 750 MB | – |
| 78초, 음 1,425개 | GPU | 1,174 MB | 152 MB |
| 72초, 12명 합창 포함 | GPU | 1,263 MB | 435 MB |

- 이 RAM 중 약 490 MB는 PyTorch(CUDA판)를 불러오기만 해도 쓰는 양입니다. GPU를 쓰면 CUDA 라이브러리가 더해집니다.
- 합창이 든 곡의 GPU 값은 2026-12-28, 가중치를 쓰던 이전 합창으로 잰 것입니다.
- VRAM 값은 텐서만 센 것입니다. PyTorch가 미리 잡아 두는 양은 합창 곡에서 562 MB였고, 드라이버 몫이 더 붙습니다.
- 직접 재기: `uv run python scripts/measure_memory.py examples/ashen_king.yaml --device cpu`

## 연구 질문과 지금까지의 답

> FourierKAN은 같은 크기의 MLP, SIREN보다 악기 음색을 효율적으로 표현하는가?

- **전체적으로는 아직 아닙니다.** 합성 악기 실험(E4)에서는 평범한 MLP가 가장 좋았습니다.
- **배운 음을 재현하는 데는 유리했습니다.** 녹음된 리드(E5)에서 배음 오차가 FourierKAN 1.1 dB, SIREN 2.0 dB, MLP 3.9 dB였습니다.
- 배우지 않은 음에서는 세 모델 모두 배음이 4~5 dB 틀렸습니다.

실제 악기의 비교는 리드 하나뿐입니다. 조건과 불리한 결과까지 모두 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)에 있습니다.

## 저장소 구성

| 위치 | 내용 |
|---|---|
| `src/lnae` | 엔진: `dsp`, `models`, `performance`, `composition`, `datasets`, `training` |
| `weights/` | 학습된 악기 (연주 전용) |
| `demos/` | LNAE로 만든 데모 곡 |
| `research/` | 연구용 악기의 설정과 예제 (가중치 없음) |
| `instruments.yaml` | 악기마다 음량, 잔향, 연주 습관 |
| `scripts/`, `configs/`, `examples/` | 실행 파일, 학습 설정, 예제 악보 |
| `docs/` | 구조, 실험, 데이터 출처, [게임 음악까지 남은 일](docs/GAME_MUSIC.md) |
| `data/`, `runs/` | 녹음과 결과물. Git에 올리지 않습니다. |

테스트: `uv run pytest -q`

## 라이선스

- **코드:** [MIT](LICENSE). 상업적으로도 자유롭게 쓰고 고치고 배포할 수 있습니다.
- **가중치:** 코드와 달리 배운 녹음의 조건을 따릅니다. `weights/`는 TinySOL(CC BY 4.0)과 VSCO 2 CE(CC0)로 배워
  출처를 밝히면 상업적으로 쓸 수 있습니다. 합창은 가중치도 녹음도 없이 목 안 모양(MRI, CC0)으로 계산합니다.
  표기할 내용은 [weights/README.md](weights/README.md)에 있습니다.
- **`research/`:** NSynth로 배우는 21종의 설정입니다. 직접 학습하더라도 연구용으로만 쓰세요.
- 녹음 데이터셋은 이 저장소에 없습니다.
