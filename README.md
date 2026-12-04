# Minecraft 64x64 Self-Learning AI Prototype

로컬 Windows PC(RTX 4080 Super / CUDA 12.4)에서 **64×64 RGB 마인크래프트 화면**을 실시간으로 보고, **외부 보상 없이 내재적 호기심(ICM)으로 스스로 탐색**하며, **이중 기억 리플레이와 주기적 수면(오프라인 통합) 단계로 파괴적 망각을 완화**하는 자가 학습 AI 프로토타입입니다.

---

## 핵심 아키텍처

| 모듈 | 구현 경로 | 역할 |
| --- | --- | --- |
| **마인크래프트 64×64 환경** | `src/mc_ai/env_spec.py` | MineRL 1.0.2 (MC 1.16.5) 기반 `MineRLExplore64-v0` (Windows GLFW 안정성을 위해 256×256 렌더링 후 왜곡 없이 64×64×3 RGB로 다운샘플링) |
| **이산 탐색 행동 래퍼** | `src/mc_ai/action_space.py` | 12개 3D 탐색 이산 행동(전진·점프·달리기·좌/우회전·시선 상/하·공격·후진 등) + `action_repeat=4` |
| **시각 인코더 (CNN)** | `src/mc_ai/models/encoder.py` | 64×64×3 RGB 프레임을 `GroupNorm + LayerNorm` 기반 4층 경량 CNN으로 256차원 특징 벡터로 압축 |
| **내재적 동기 (ICM)** | `src/mc_ai/models/icm.py` | Inverse + Forward Dynamics 모델 기반 예측 오차를 호기심 보상으로 산출하고 RMS 정규화로 스케일 안정화 |
| **정책 네트워크 (Dueling Double DQN)** | `src/mc_ai/models/q_network.py` | Value/Advantage 분리형 Dueling Q-Network + Soft Target Update |
| **기억 유지 (Dual-Memory + Sleep)** | `src/mc_ai/memory/replay_buffer.py`<br>`src/mc_ai/memory/consolidation.py` | 단기 링 버퍼 + 장기 Reservoir/Salience 버퍼 혼합 샘플링 및 주기적 오프라인 수면(Self-Distillation + 혼합 리플레이) 재학습 |
| **통합 에이전트** | `src/mc_ai/agent.py` | Wake(온라인 업데이트) / Sleep(오프라인 통합) / 체크포인트 저장·복원 관리 |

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
# 실시간 플레이 화면 창 + 웹 스트림(http://127.0.0.1:8080)과 함께 학습 시작 / 자동 재개
.\run_train_live.bat

# 기본 실행 / 자동 재개 (뷰어 창 없이 고속 학습, 20,000 에이전트 의사결정 스텝)
.\run_train.bat

# 짧은 테스트 학습 (예: 1,000 스텝, 2 에피소드마다 영상 저장)
.\run_train.bat --run-name quick_test --total-steps 1000 --episode-steps 200 --video-every 2

# 기존 체크포인트를 무시하고 처음부터 새로 시작
.\run_train.bat --run-name mc_curiosity_v1 --no-resume
```

- **실시간 플레이 화면 보기 (`.\run_train_live.bat`)**:
  - OpenCV 실시간 창(`Minecraft 64x64 Self-Learning AI (Live)`)이 자동으로 열려 **[원본 3D 화면 | AI 입력 64×64 화면 | 실시간 호기심 게이지·행동·이동거리·수면 단계 HUD]** 를 실시간으로 확인할 수 있습니다.
  - 동시에 브라우저에서 `http://127.0.0.1:8080`으로도 실시간 중계를 볼 수 있습니다.
  - 뷰어 창에서 `Q`를 누르거나 창을 닫아도 학습은 중단되지 않고 계속 진행됩니다.
- **중단 및 저장**: 실행 중 `Ctrl + C`를 누르면 현재 가중치와 옵티마이저·스텝 카운터를 `checkpoints/<run_name>/latest.pt`에 안전하게 저장한 뒤 마인크래프트를 정상 종료합니다.
- **플레이 영상 확인**: `videos/<run_name>/ep_XXXX_step_YYYYYYY.mp4`에 **[왼쪽: 원본 256×256 화면 | 오른쪽: AI 입력 64×64 화면]** 비교 영상이 자동 저장됩니다.

---

## 4. TensorBoard 실시간 모니터링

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
