# 에이전트용 LNAE 설치와 MCP 연결

**한국어** | [English](install-mcp.en.md) | [日本語](install-mcp.ja.md) | [简体中文](install-mcp.zh.md)

사용자가 설치를 부탁했을 때 에이전트가 따르는 절차입니다. 사람이 직접 따라 해도 됩니다. **사용자가 쓰는 앱 하나만** 연결하고,
이 문서를 읽었다는 이유만으로 설정을 바꾸지 마세요.

## 1. 준비

- Windows, 빈 디스크 약 5 GB, [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/)가 필요합니다. Python은 uv가 설치합니다.
- 지우지 않을 폴더에 받습니다. 임시 폴더에 받으면 나중에 연결이 끊어집니다. 이미 받은 폴더가 있으면 그것을 씁니다.
- PyTorch까지 설치하면 디스크를 약 4 GB 쓰고 내려받는 데 시간이 걸리므로, 시작하기 전에 사용자에게 알리세요.

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

```powershell
uv sync --no-dev --no-editable
```

`--no-editable`을 빼지 마세요. 빼면 폴더 경로에 한글이 있을 때 Python이 켜지지 않습니다. 같은 이유로 이후 명령은 `uv run` 대신
`.venv\Scripts\python`을 씁니다.

## 2. 검사

```powershell
.venv\Scripts\python scripts/setup_mcp.py check
```

`MCP OK:`와 도구 5개의 이름이 나오면 서버가 작동합니다. 설정은 바꾸지 않습니다. `scripts/check_environment.py`는 학습용 검사라
NVIDIA GPU가 없으면 실패로 나오지만, 연주는 CPU로도 됩니다.

## 3. 앱에 연결

| 앱 | 방법 |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop | 아래 JSON을 `설정 > 개발자 > 구성 편집`에서 여는 파일에 넣고, 앱을 완전히 껐다 켭니다. |
| ChatGPT 데스크톱 앱 | `설정 > MCP 서버 > 서버 추가 > STDIO`에 아래 JSON의 `command`와 `args`를 넣습니다. |
| Antigravity | 아래 JSON을 `~/.gemini/config/mcp_config.json`에 넣습니다. |

```powershell
.venv\Scripts\python scripts/setup_mcp.py json
```

이 명령은 이 컴퓨터의 경로가 채워진 JSON을 출력합니다. **기존 파일을 덮어쓰지 말고** `mcpServers` 안에 `lnae` 항목만 더하세요.
`codex`와 `claude` 모드는 다른 `lnae` 항목이 이미 있으면 바꾸지 않고 멈춥니다. 그때는 사용자에게 물어보세요.

**기다리는 시간.** 곡 하나에 몇 분이 걸릴 수 있는데, Codex는 도구를 기본 60초만 기다립니다. `codex` 모드는 이 시간을 30분으로
늘려 둡니다. 직접 등록했다면 `~/.codex/config.toml`의 `[mcp_servers.lnae]` 아래에 다음 두 줄을 넣으세요.

```toml
startup_timeout_sec = 60
tool_timeout_sec = 1800
```

다른 앱에서도 연주 중에 시간 초과가 나면 도구 제한 시간을 늘리거나, 먼저 짧은 곡을 부탁하세요.

웹 브라우저의 ChatGPT, Claude, Gemini는 내 컴퓨터의 서버를 실행하지 못합니다.

## 4. 확인

1. 앱에서 새 대화를 열고 도구 목록에 `lnae`가 있는지 봅니다.
2. `score_guide`를 호출해 악기 목록이 나오는지 봅니다.
3. "lnae로 8마디짜리 짧은 곡을 만들어 줘"라고 부탁합니다. WAV는 저장소의 `runs/songs/`에 생깁니다.

지금 대화에서 새 도구를 불러올 수 없으면, 서버 검사와 등록까지 끝났고 새 대화에서 확인할 일이 남았다고 사용자에게 알리세요.

## 문제가 생기면

- **`UnicodeDecodeError`와 함께 Python이 켜지지 않음:** `--no-editable` 없이 설치한 것입니다. 저장소 안의 `.venv` 폴더를 지우고 1번의 설치 명령을 다시 실행합니다.
- **`uv` 명령을 찾을 수 없음:** uv를 설치한 뒤 터미널을 새로 엽니다.

## 업데이트와 제거

- 업데이트: 같은 폴더에서 `git pull`, `uv sync --no-dev --no-editable`, 2번 검사를 차례로 실행합니다.
- 폴더를 옮겼으면 `lnae` 항목을 지우고 다시 연결합니다. 경로가 절대 경로이기 때문입니다.
- 제거: `codex mcp remove lnae` 또는 `claude mcp remove --scope user lnae`를 실행하고(다른 앱은 `lnae` 항목 삭제) 폴더를 지웁니다.
