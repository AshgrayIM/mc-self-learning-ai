# Minecraft 64x64 Self-Learning AI Prototype

로컬 Windows PC(RTX 4080 Super / CUDA 12.4)에서 **64×64 RGB 마인크래프트 화면**을 실시간으로 보고, **외부 보상 없이 내재적 호기심(ICM)으로 스스로 탐색**하며, **이중 기억 리플레이와 주기적 수면(오프라인 통합) 단계로 파괴적 망각을 완화**하는 자가 학습 AI 프로토타입입니다.

---

## 핵심 아키텍처

| 모듈 | 구현 경로 | 역할 |
| --- | --- | --- |
| **마인크래프트 64×64 환경** | `src/mc_ai/env_spec.py` | MineRL 1.0.2 (MC 1.16.5) 기반 `MineRLProgress64-v0` (256×256 렌더링 → 64×64×3 RGB + **4프레임 스택** + 채굴/획득/제작/처치 통계) |
| **병렬 환경 러너** | `src/mc_ai/vec_env.py` | `MINERL_TMP_INSTANCES=1` 격리 기반 N개(기본 4개) 마인크래프트 동시 실행으로 CPU/RAM/GPU 적극 활용 |
| **이산 탐색·채굴 행동 래퍼** | `src/mc_ai/action_space.py` | 14개 행동(부드러운 카메라 분할 회전 + **소프트 피치 가드 `[-35°, +45°]`** + **12틱 지속 채굴 `mine_hold`** + `use`) |
| **계층적 진행/발견 보상** | `src/mc_ai/progression.py` | 공간 탐색(4m 그리드) + 최초 블록 채굴/아이템 획득/제작/처치 발견 보상 + 향후 엔더드래곤/테크트리 마일스톤 확장 훅 |
| **시각 인코더 (IMPALA CNN)** | `src/mc_ai/models/encoder.py` | 4프레임 스택(`12×64×64`)을 IMPALA 스타일 Residual CNN으로 512차원 특징 벡터로 압축 |
| **내재적 동기 (ICM)** | `src/mc_ai/models/icm.py` | Inverse + Forward Dynamics 예측 오차 기반 시각 호기심 보상 + RMS 정규화 |
| **정책 네트워크 (Dueling Double DQN)** | `src/mc_ai/models/q_network.py` | Value/Advantage 분리형 Dueling Q-Network + `bfloat16` AMP + 배치 추론/업데이트(`batch_size=256`) |
| **기억 유지 (Dual-Memory + Sleep)** | `src/mc_ai/memory/replay_buffer.py`<br>`src/mc_ai/memory/consolidation.py` | 단기 링 버퍼 + 장기 Reservoir/Salience 버퍼(높은 호기심/발견 기억 우선 보존) 및 주기적 오프라인 수면 통합(Self-Distillation) |
| **실시간 2×2 뷰어 & FHD 60fps 클립** | `src/mc_ai/live_viewer.py`<br>`src/mc_ai/highlight_recorder.py` | 4개 월드 2×2 실시간 멀티뷰 창 + 브라우저 중계(`http://127.0.0.1:8080`) + **Worker 0 최초 업적 시 무-HUD 네이티브 FHD(1920×1080) 60fps `.mp4` 비동기 저장** |

---

## 검증된 실행 환경

- **OS**: Windows 11 Pro (x64)
- **GPU**: NVIDIA GeForce RTX 4080 SUPER (CUDA 12.4 wheel)
- **환경 관리자**: Miniforge3 (Conda)
- **격리 가상환경 (`mc-ai`)**:
  - Python `3.9.23`
  - OpenJDK `8` (`conda-forge::openjdk=8` — 시스템 JDK 17 등 다른 Java 버전과 충돌 없이 격리)
  - PyTorch `2.5.1+cu124`, `torchvision==0.20.1+cu124`
  - `minerl==1.0.2` (Minecraft 1.16.5 / MCP-Reborn), `gym==0.19.0`, `numpy==1.23.5`
  - `opencv-python==4.9.0.80`, `imageio`, `imageio-ffmpeg`, `tensorboard`

---

## 1. 환경 설치 (재현 방법)

Windows에서는 `minerl` 빌드 시 `bash.exe`가 필요하므로 **Git for Windows**(`C:\Program Files\Git\bin`)가 설치되어 있어야 합니다.

```powershell
# 1) Conda 가상환경 생성 (Python 3.9 + OpenJDK 8 + 기본 바이너리 패키지)
conda create -y -n mc-ai -c conda-forge python=3.9 openjdk=8 numpy=1.23.5 lxml pillow pyyaml tqdm psutil pip=24.0 setuptools=65.5.0 wheel=0.38.4

# 2) PyTorch CUDA 12.4 설치
conda run --no-capture-output -n mc-ai python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# 3) Gym / 영상 / TensorBoard 설치
conda run --no-capture-output -n mc-ai python -m pip install numpy==1.23.5 gym==0.19.0 opencv-python==4.9.0.80 "imageio>=2.31,<3" "imageio-ffmpeg>=0.4.9" "tensorboard>=2.14,<2.19"

# 4) Git Bash를 PATH에 추가하고 공식 MineRL 1.0.2 설치
$env:PATH = "C:\Program Files\Git\bin;$env:PATH"
conda run --no-capture-output -n mc-ai python -m pip install git+https://github.com/minerllabs/minerl.git@cdeae668c2f334e3c9117adf651b5a94436b45f8
```

*(참고: `environment.yml`과 `requirements.txt`에도 전체 고정 버전이 기록되어 있습니다.)*

---

## 2. 사전 검증 테스트

### 마인크래프트 스모크 테스트 (무작위 행동 + 64×64 수신 + `.mp4` 저장)
```powershell
$env:PATH = "C:\Program Files\Git\bin;$env:PATH"
conda run --no-capture-output -n mc-ai python scripts/smoke_test_minerl.py --steps 150 --output videos/smoke_test.mp4
```

### AI 모듈 단위 및 End-to-End 연동 테스트
```powershell
$env:PATH = "C:\Program Files\Git\bin;$env:PATH"
# CUDA 단위 테스트만 실행 (약 3초)
conda run --no-capture-output -n mc-ai python tests/test_ai_modules.py

# 실제 마인크래프트 연동 포함 테스트 (약 40초)
conda run --no-capture-output -n mc-ai python tests/test_ai_modules.py --with-minerl --steps 32
```

---

## 3. 자가 학습 실행 및 재개 (단일 명령어)

기본 설정(`configs/default.yaml`)으로 학습을 시작합니다. **같은 명령어를 다시 실행하면 `checkpoints/<run_name>/latest.pt`를 자동으로 감지해 이어서 학습(Resume)** 합니다.

```powershell
# [추천] 4개 병렬 환경 + 실시간 플레이 화면 창 + 웹 스트림(http://127.0.0.1:8080)으로 학습 시작 / 자동 재개
.\run_train_live.bat

# 4개 병렬 환경 고속 학습 (뷰어 창 없이 최고 속도, 기본 50,000 에이전트 스텝)
.\run_train.bat

# 더 많은 병렬 환경(예: 6개) 또는 더 높은 GPU 활용(스텝당 4회 업데이트)으로 실행
.\run_train_live.bat --num-envs 6 --updates-per-step 4

# 단일 환경으로 가볍게 실시간 시청
.\run_train_live.bat --num-envs 1

# 기존 체크포인트를 무시하고 처음부터 새로 시작
.\run_train_live.bat --run-name main --no-resume
```

- **지속 월드(Continuous World)**: 짧은 에피소드 타이머로 월드를 초기화하지 않고, 살아있는 한 **하나의 월드에서 끊김 없이 계속 게임 진행**합니다. 수면 통합(`1,000스텝`마다)과 체크포인트 저장(`1,000스텝`마다)도 월드 리셋 없이 스텝 주기로 동작합니다.
- **실시간 2×2 4분할 화면 보기 (`.\run_train_live.bat`)**:
  - 4개 지속 월드 부팅 완료(~45초) 직후 4분할 실시간 창(`768×512`)과 브라우저 중계(`http://127.0.0.1:8080`)가 열려 4개 월드를 동시에 시청할 수 있습니다.
  - 뷰어 창에서 `Q`를 누르거나 창을 닫아도 학습은 중단되지 않고 계속 진행됩니다.
- **영상 편집용 FHD 60fps 유튜브각 자동 하이라이트 클립 (`Worker 0`)**:
  - `Worker 0`만 네이티브 `1920×1080` (`GuiScale=3.0`)으로 렌더링하며, 평소엔 직전 **30초(600틱)** 프레임을 고화질 JPEG(Q=95) 메모리 링 버퍼(~120 MB)에만 유지합니다(클립에 안 쓰이는 장면은 디스크에 절대 저장하지 않음).
  - 아래 유튜브각 이벤트 발생 시에만 **이전 30초 + 이후 30초(총 60초)** 의 HUD 없는 순수 풀화면 영상을 **정확한 `1920×1080`, `60fps` (H.264 `yuv420p`, CRF 18)** 로 `videos/<run_name>/achievements/`에 비동기 저장하고, 편집 인덱스 파일(`clip_manifest.jsonl`)을 함께 기록합니다:
    - **초반 인트로**: 첫 스폰(`intro_01_first_spawn`, Step 60) + 초반 방황(`intro_02_early_wandering`, Step 360)
    - **생존·위기·사망**: 체력 감소(`damage_hurt`), 빈사 위기(`danger_low_hp`), 사망(`death`)
    - **전투**: 몹/동물 첫 타격(`combat_first_hit`), 처치(`kill_*`)
    - **자원·제작**: 풀/꽃류는 대표 1회만 저장해 스팸 방지, 원목·흙·돌·광물·아이템 첫 채굴/획득 및 모든 첫 제작 개별 저장
    - **탐험·성장 비교**: 새 바이옴 첫 진입(`explore_new_biome_*`), 장거리 돌파(`50m / 150m / 300m`), 성장 스냅샷(`5k / 15k / 30k / 50k 스텝`)
- **중단 및 자동 재개**: 실행 중 `Ctrl + C`를 누르면 가중치·옵티마이저·스텝·달성 업적 목록을 `checkpoints/<run_name>/latest.pt`에 안전하게 저장합니다.

---

## 3-B. 지능형 백지 탐험가 모드 (로컬 VLM + 자가 기억 일지 + 한글 실시간 속마음)

마인크래프트 공략 없이 **관찰·가설·실험·장기 기억** 능력을 가진 로컬 멀티모달 VLM(`Ollama + qwen2.5vl:7b`, RTX 4080 Super GPU 실행)으로 지속 월드를 탐험합니다.

```powershell
# 로컬 VLM + 한글 실시간 속마음 자막 창 + 브라우저(http://127.0.0.1:8080) + 60초 FHD 클립
.\run_vlm_live.bat

# 기억 일지를 초기화하고 완전히 백지 상태에서 새로 시작
.\run_vlm_live.bat --no-resume
```

- **자가 생존 일지 및 대본 로그**:
  - `memory/vlm_main/journal.md` — AI가 직접 실험해 깨달은 세계의 법칙(장기 기억)과 수면 복습 정리본
  - `memory/vlm_main/thoughts.jsonl` — 매 턴의 관찰·속마음·목표·행동·결과 전체 타임스탬프 로그
  - `videos/vlm_main/achievements/clip_manifest.jsonl` — 1080p 60fps(30초+30초) 클립과 그 순간 AI의 속마음이 1:1로 기록됨

---

## 4. 체크포인트 관전 / 쇼케이스 모드 (1배속 FHD)

학습된 체크포인트(`latest.pt` 또는 특정 시점 `step_XXXXXXX.pt`)를 불러와 **학습 없이 AI가 1배속 실시간으로 플레이하는 모습**을 구경하거나 OBS / MP4로 녹화할 수 있습니다.

```powershell
# 최신 체크포인트(checkpoints/main/latest.pt)로 1배속 FHD 관전
.\run_watch.bat

# 특정 시점 체크포인트로 Before & After 비교 관전
.\run_watch.bat --checkpoint checkpoints\main\step_0010000.pt

# 관전하면서 1080p 60fps MP4로 직접 저장
.\run_watch.bat --record videos\showcase_10k.mp4
```

---

## 5. TensorBoard 실시간 모니터링

새 터미널에서 아래 명령어를 실행한 뒤 브라우저에서 `http://localhost:6006`으로 접속하세요.

```powershell
.\run_tensorboard.bat
```

확인 가능한 주요 지표:
- **호기심 보상**: `curiosity/raw_step`, `curiosity/norm_step`, `episode/mean_curiosity_raw`, `episode/total_curiosity_norm`
- **학습 손실**: `loss/td_loss`, `loss/icm_total`, `loss/icm_inverse`, `loss/icm_forward`, `q/mean_q`
- **수면 / 기억 통합**: `sleep/td_loss`, `sleep/distill_loss`, `sleep/icm_loss`, `memory/short_term_size`, `memory/long_term_size`
- **탐색 / 생존**: `episode/survival_steps`, `episode/max_displacement`, `episode/epsilon`, `perf/decision_steps_per_sec`

---

## 프로젝트 구조

```text
mc-self-learning-ai/
├── configs/
│   └── default.yaml              # 학습 하이퍼파라미터 기본 설정
├── scripts/
│   └── smoke_test_minerl.py      # 2단계 마인크래프트 구동·64x64·MP4 스모크 테스트
├── src/mc_ai/
│   ├── env_spec.py               # MineRL 1.0.2 64x64 탐색 환경 스펙 및 리사이즈 래퍼
│   ├── action_space.py           # 12개 이산 탐색 행동 및 action_repeat 래퍼
│   ├── agent.py                  # Dueling Double DQN + ICM + 수면 통합 에이전트
│   ├── models/
│   │   ├── encoder.py            # 64x64 RGB 경량 CNN 시각 인코더
│   │   ├── icm.py                # Intrinsic Curiosity Module + RMS 보상 정규화
│   │   └── q_network.py          # Dueling Q-Network
│   └── memory/
│       ├── replay_buffer.py      # 단기(Ring) + 장기(Reservoir/Salience) 이중 리플레이 버퍼
│       └── consolidation.py      # 주기적 오프라인 수면/통합 재학습(Self-Distillation)
├── tests/
│   └── test_ai_modules.py        # AI 모듈 CUDA 단위 및 마인크래프트 연동 테스트
├── train.py                      # 학습 시작/자동 재개, TensorBoard, MP4 저장 메인 러너
├── run_train.bat                 # Windows 단일 명령어 학습 실행기
├── run_tensorboard.bat           # TensorBoard 실행기
├── environment.yml               # Conda 환경 재현 파일
├── requirements.txt              # Python 고정 의존성 목록
└── .gitignore                    # 가상환경·캐시·가중치(.pt/.pth)·영상(.mp4)·로그 차단
```
