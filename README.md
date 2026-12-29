# Luna Neural Audio Engine (LNAE)

**한국어** | [English](README.en.md) | [日本語](README.ja.md) | [简体中文](README.zh.md)

악보를 받아 **직접 학습한 신경망 악기**로 연주하는 로컬 음악 엔진입니다. 최종 목표는 LLM에게 장면을 설명하면
게임에 바로 넣을 수 있는 인스트 음악이 내 컴퓨터에서 나오는 것입니다.

- **가볍습니다.** 악기 하나가 약 2 MB이고, 70초대 곡을 CPU만으로 최대 RAM 약 750 MB에 만듭니다.
  녹음을 재생하지 않고 매번 새로 합성합니다. [측정값](#얼마나-가벼운가)
- **악기 33종**과 드럼, 팀파니: 피아노, 기타, 베이스, 하프, 말렛, 현, 목관, 금관, 아코디언, 모음으로 노래하는 합창. 모두 합쳐 32 MB이고, 배운 녹음이
  상업적 사용을 허용합니다.
- **신스 14종**, 라디오·LP·전기 스파크·글리치 같은 **잡음 효과음 5종**과 댄스 드럼, 믹싱 이펙트(EQ, 컴프레서, 드라이브, 딜레이, 사이드체인, 자동화)도 있습니다. 신스는 녹음이나
  신경망 없이 계산하므로 출처를 밝힐 필요가 없습니다.
- **무료입니다.** 코드는 MIT 라이선스이고, 악기는 출처를 밝히면 됩니다. [자세히](#라이선스)
- **게임용 출력.** 이음매 없는 반복, 층별 파일, 마디 위치(`cues.json`), 출처 표기(`CREDITS.txt`).
- **LLM이 작곡.** 구독 중인 LLM 앱을 [MCP로 연결](#에이전트로-설치하고-mcp-연결하기)합니다. 유료 API가 필요 없습니다.

아직 연구 단계입니다. 독주 현악기와 합창은 신시사이저처럼 들릴 때가 있고, 가사 있는 보컬은 없습니다.

**개인이 자비로 하는 연구입니다.** 학교, 회사, 연구 과제와 관련이 없습니다.

## 들어 보기

이 페이지에서 재생 버튼을 누르면 바로 들을 수 있습니다. 영상은 그림 한 장에 곡을 붙인 것입니다. 악기 소리는 모두 LNAE가 합성했고, 녹음을 재생한 곳은 없습니다. 악보도 저장소에 있습니다.

소리가 안 나면 플레이어의 음소거를 해제하고, 재생이 안 되면 페이지를 새로고침하세요. 플레이어가 보이지 않으면 곡마다 있는 원본 MP4를 내려받아 들을 수 있습니다.

**Velvet Gloves at Midnight** · 한밤의 박물관, 재즈 누아르 · [악보](examples/velvet_gloves.yaml) · [원본 MP4](demos/velvet_gloves.mp4)

https://github.com/user-attachments/assets/97c2d9a4-edc4-4422-82c2-38b182115027

**Blackwater Gambit** · 폭풍 속 해적선 추격 · [악보](examples/blackwater_gambit.yaml) · [원본 MP4](demos/blackwater_gambit.mp4)

https://github.com/user-attachments/assets/1b850f1e-892b-4935-b7f9-83941ff0fefa

**Honeybell Quay** · 종이 울리는 항구 마을 · [악보](examples/honeybell_quay.yaml) · [원본 MP4](demos/honeybell_quay.mp4)

https://github.com/user-attachments/assets/7df5a899-46db-4343-95ba-276e1988a9da

작곡: 앞의 두 곡 Gemini, 마지막 곡 Claude. 그림: Codex. 악기가 배운 녹음: TinySOL(CC BY 4.0), VSCO 2 CE(CC0). 합창은 녹음 없이 성악가의 MRI(CC0)로 계산했습니다.

## 에이전트로 설치하고 MCP 연결하기

Codex, Claude Code처럼 내 컴퓨터에서 명령을 실행할 수 있는 에이전트에 아래 한 줄을 보내세요.

> https://github.com/aister9/luna-neural-audio-engine 이 Git을 설치하고 지금 쓰는 에이전트에 MCP를 연결해줘. 저장소의 docs/install-mcp.md를 따라 기존 설정을 보존하고, `score_guide` 호출까지 확인해줘.

연결되면 새 대화에서 곡을 부탁합니다. 악보를 쓰고, 검사하고, 연주하는 일은 에이전트가 합니다.

> lnae로 비 오는 밤의 마을 곡을 1분쯤 만들어줘. 아코디언이 주제를 연주하고, 게임에서 반복할 수 있게 해줘.

곡은 저장소의 `runs/songs/`에 WAV로 생깁니다. LLM은 소리를 듣지 못하니, 들어 보고 "합창을 더 크게", "중간을 더 조용하게"처럼
고칠 점을 말해 주세요.

### 직접 설치하기

Windows, [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/)와 빈 디스크 약 5 GB가 필요합니다. Python은 uv가 설치합니다.
GPU가 없어도 연주할 수 있지만 느립니다. 학습된 악기는 저장소에 들어 있어 따로 받을 것이 없습니다.

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

PyTorch까지 설치하면 디스크를 약 4 GB 씁니다.

```powershell
uv sync --no-dev --no-editable
```

쓰는 앱에 맞는 명령 하나를 실행합니다. 서버가 작동하는지 검사한 뒤 연결하고, 이미 있는 설정은 덮어쓰지 않습니다.

| 앱 | 명령 |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop, ChatGPT 데스크톱, Antigravity | `.venv\Scripts\python scripts/setup_mcp.py json`이 출력한 내용을 [앱 설정에 추가](docs/install-mcp.md#3-앱에-연결) |
| 연결하지 않고 검사만 | `.venv\Scripts\python scripts/setup_mcp.py check` |

앱을 다시 열면 `lnae` 도구 5개가 보입니다.

| 도구 | 하는 일 |
|---|---|
| `score_guide` | 악보 형식과 악기 목록 |
| `style_guide` | 보스전, 마을, 던전 등 게임 음악 쓰는 법 |
| `check_score` | 연주하기 전에 악보의 오류 검사 |
| `render_song` | 곡을 연주해 WAV로 저장 |
| `export_for_game` | 반복 구간과 층별 파일로 내보내기 |

## 사용법

### 악보로 곡 만들기

```powershell
.venv\Scripts\python scripts/render_song.py examples/string_drive.yaml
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

### 게임용으로 내보내기

```powershell
.venv\Scripts\python scripts/export_game.py examples/ashen_king.yaml
```

반복 지점이 든 WAV, 층별 파일, 마디 위치, 출처 표기를 한 폴더에 씁니다. OGG도 받으려면 환경 변수 `LNAE_FFMPEG`에
ffmpeg의 경로를 넣습니다. 게임을 배포할 때는 `CREDITS.txt`의 출처를 함께 표기하세요.

### 연구용 악기

피아노, 기타, 오르간, 신시사이저 등 21종은 NSynth로 배웠습니다. 원본 음원의 권리가 분명하지 않아 **가중치를 배포하지
않습니다.** 필요하면 [research/weights/README.md](research/weights/README.md)대로 직접 학습하고, 악보에 `purpose: research`를
쓰세요. 그 곡은 판매하지 마세요. `research/` 폴더를 지워도 나머지는 그대로 작동합니다.

### MIDI 연주

```powershell
.venv\Scripts\python scripts/play_midi.py examples/ode_to_joy.mid
```

기본 악기는 아코디언입니다. `--instrument weights/horn44.pt`처럼 바꿀 수 있고, 음역을 벗어나는 음이 있으면 알려 줍니다.

### 새 악기 학습

데이터는 저장소에 없습니다. [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md)의 출처에서 직접 받아 `data/`에 풀고, 예를 들어:

```powershell
.venv\Scripts\python scripts/train_wideband.py cello44
```

```powershell
.venv\Scripts\python scripts/publish_weights.py cello44
```

첫 명령은 `runs/`에서 학습하고(기본값은 GPU 시간의 60%, VRAM 1.2 GB까지), 둘째 명령은 연주에 필요한 가중치만
`weights/`로 옮깁니다. 상업용으로 허용되지 않은 데이터로 배웠으면 `research/weights/`로 갑니다. 그다음 [instruments.yaml](instruments.yaml)에 등록합니다.

## 원리

![악보에서 FourierKAN, 음의 크기, 연주, DSP 엔진, 믹서를 거쳐 WAV가 되는 과정](docs/figures/overview-pipeline.svg)

신경망은 파형을 만들지 않습니다. 배음 128개와 잡음 대역 65개의 크기를 초당 252번 정하고, 소리는 DSP 엔진이 만듭니다.
합창은 신경망 대신 성악가의 목 안 모양(MRI)으로 크기를 계산하고, 타악기는 규칙이나 녹음에서 잰 값으로 합성합니다.

### 악기 하나의 안쪽: FourierKAN

![입력 4개, 노드 135개씩 세 층, 출력 194개인 FourierKAN과 연결 하나의 학습된 곡선](docs/figures/fourier-kan.svg)

신경망으로 만든 악기 16종은 모두 FourierKAN입니다. 보통의 신경망은 연결마다 숫자 하나를 배우지만, FourierKAN은 연결마다 **사인파와 코사인파를 더한 곡선**을 배웁니다.
그림의 곡선과 막대는 첼로 가중치에서 그대로 뽑았습니다. 이 방식이 다른 신경망보다 나은지는 [아래](#연구-질문과-지금까지의-답)에 적었습니다.

자세한 구조는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)에 있습니다.

## 얼마나 가벼운가

파트를 하나씩 만들어 합에 더하고 버립니다. 음도 짧게 나누어(CPU 0.25초, GPU 4초) 합성하므로 길이나 연주자 수가 메모리를 거의 늘리지 않습니다.

| 곡 | 장치 | 최대 RAM | 최대 VRAM(텐서) |
|---|---|---|---|
| 78초, 음 1,425개 | CPU | 680 MB | – |
| 72초, 12명 합창 포함 | CPU | 750 MB | – |
| 78초, 음 1,425개 | GPU | 1,174 MB | 152 MB |
| 72초, 12명 합창 포함 | GPU | 1,263 MB | 432 MB |

- 이 RAM 중 약 490 MB는 PyTorch(CUDA판)를 불러오기만 해도 쓰는 양입니다. GPU를 쓰면 CUDA 라이브러리가 더해집니다.
- 합창이 든 곡의 GPU 값은 2026-12-28, 가중치를 쓰던 이전 합창으로 잰 것입니다.
- VRAM 값은 텐서만 센 것입니다. PyTorch가 미리 잡아 두는 양은 합창 곡에서 562 MB였고, 드라이버 몫이 더 붙습니다.
- 직접 재기: `.venv\Scripts\python scripts/measure_memory.py examples/ashen_king.yaml --device cpu`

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

개발 환경은 `uv sync`로 설치합니다. 학습에 필요한 GPU까지 검사하려면 `uv run python scripts/check_environment.py`, 테스트는 `uv run pytest -q`.

## 라이선스

- **코드:** [MIT](LICENSE). 상업적으로도 자유롭게 쓰고 고치고 배포할 수 있습니다.
- **가중치:** 코드와 달리 배운 녹음의 조건을 따릅니다. `weights/`는 TinySOL(CC BY 4.0)과 VSCO 2 CE(CC0)로 배워
  출처를 밝히면 상업적으로 쓸 수 있습니다. 합창은 가중치도 녹음도 없이 목 안 모양(MRI, CC0)으로 계산합니다.
  표기할 내용은 [weights/README.md](weights/README.md)에 있습니다.
- **`research/`:** NSynth로 배우는 21종의 설정입니다. 직접 학습하더라도 연구용으로만 쓰세요.
- 녹음 데이터셋은 이 저장소에 없습니다.
