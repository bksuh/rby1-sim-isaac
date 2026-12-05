# Course Astra

동료 `course-hw`의 조립·양손 인계 코드를 바탕으로 만든 독립 작업 폴더입니다.
Turbo/기존 Astra 코드는 수정하지 않습니다. 현재는 **포팅 및 비교 검증 단계**이며,
동료 영상의 성공률을 재현했다고 주장하지 않습니다.


## 연속 개선 검증 (2026-12-05)

현재 코드는 13차 후보이며 12개 시드 검증 중입니다. 소켓 5개를 목표로 실행하려면:

```bash
python3 tools/session.py start
python3 tools/session.py run --seed 6 --box 0 --side 0 --no-pegs
# 깊이 반복 횟수만 이전 설정과 비교
python3 tools/session.py run --seed 6 --box 0 --side 0 --no-pegs --head-fs-iters 32
```

`runs/socket_improvement_20261205/round_history.json`에 누적 결과가 있습니다.
`python3 tools/socket_round_history.py runs/socket_improvement_20261205`로 표를 다시 생성할 수 있습니다.
각 `round_XX/`에는 소스 ZIP·해시, 시드별 로그/ROS bag, 4×3 영상과 변경 내용이 있습니다.
실험은 직렬로 수행하며 시뮬레이터를 중지한 후 영상을 렌더합니다.
GT는 결과 평가·진단에만 사용하고 시드별 경로 조회표는 사용하지 않습니다.

## 현재 기본값

- Depth: **FoundationStereo 1280×960 head / 640×480 wrist**. 소켓 단계 헤드는 기본 8회 반복, 손목·페그 단계는 32회입니다. `--head-fs-iters 32`로 이전 헤드 설정을 비교할 수 있습니다.
- Mask: **SAM3 text**가 현재 기본값이며 HSV / EfficientViT 비교 백엔드도 선택할 수 있습니다.
- 종류·삽입축 추정: 기존 **`fa_multiview.pt` ResNet34** + 보정된 카메라 기하를 사용한 112×112 crop.
- 보정: ArUco 6개 카메라·여러 자세의 관절 영점 모델 fitting + 검증 영상 재투영 검사. 보정 RGB를 첫 인식 때 CNN에 재사용합니다.
- `session.py run`의 기본 환경은 공식 관절 영점 오프셋 **켜짐 + 보정 켜짐**입니다.
- FoundationPose: 높은 분류 신뢰도에서 초기 pose 보정, 15 mm / 20° 초과·비정상 회전은 거부.
- 소거법: 역할별 5종 한 개씩이라는 조건의 정확한 순열 posterior. 15° 이상 다른 시점만 누적하고, 이동 시 종류 근거는 유지·방향 근거는 초기화합니다.
- Isaac Sim headless + **RViz2 표시**. ROS domain 78, 폴더별 소켓·로그 분리.
- 이동·그리퍼: 아래 Turbo 프로파일. `final/motion_profile.py`에서 한 곳에 관리합니다.

배치와 RViz/HUD는 `final/bin_slots.py`의 같은 7개 후보를 사용합니다.
Top-left / Top-right는 제거했으며 가운데 Top 후보 3개는 유지합니다.
`Part confidence HUD`는 실제 fa_multiview의 R/S/D/K/2 확률 행렬, HELD, U/D/S, 시점 수를 표시합니다.
기존 part_net HUD 값은 표시하지 않습니다. RViz 창을 유지하고 발행기만 새로 읽으려면 `python3 tools/session.py refresh-rviz`를 사용합니다.
파랑·노랑 CAD 메시는 GT 시각화이며, HUD/초록 추정 메시는 인식 결과입니다.

## Turbo 속도·그리퍼 프로파일 (2026-12-04 적용)

`rby1_astra_turbo/sim/fast_assembly/config.py`, `controller.py`, `sim/_2_scene.py`의
값을 이 폴더로 옮겼습니다. 실행 시 Turbo 폴더를 import하지 않습니다.

| 구간 | 목표 최대 속도 rad/s | 목표 최대 가속도 rad/s² |
|---|---:|---:|
| 빈손 이동 | 4.5 | 14.0 |
| 소켓 처리 전체: 파지·인계·운반·바구니 하강·복귀 | 4.5 | 14.0 |
| 페그 운반 | 2.55 | 6.8 |
| 삽입 중 정밀 이동 | 0.72 | 2.4 |
| 몸통 | 1.8 | 5.0 |

일반 구간은 PCHIP 경로에 minimum-jerk 시간 함수를 적용하고 60 Hz 목표값의 속도·가속도를 검사해 필요하면 시간을 늘립니다.
소켓 단계는 HOLD/held 여부와 관계없이 정상 팔 상한을 사용하며, 바구니 후보의 예상시간도 같은 상한으로 계산합니다.
바구니 위 도착 확인에서는 `arrive(..., learn=0)`을 사용합니다. 빠른 이동 직후의
일시적인 지연을 관절 보상값(`kit.comp`)으로 학습하면 하강 목표가 위로 틀어지는 문제가
있었습니다. 파지 단계의 기존 보상과 ArUco 인코더 영점 보정은 유지합니다.
페그 단계의 오차 보상도 기존대로입니다.
페그 단계부터 HOLD/held 상태로 운반 프로파일을 선택하고, 삽입의 `soft_arm` 구간에는 정밀 프로파일을 적용합니다.
몸통·그리퍼 제한과 측정에 필요한 정착 대기는 유지합니다. 소켓과 페그 팔 이동에는 호출부의
고정 최소시간(`tmin`)이나 고정 tick 하한을 적용하지 않으며, 유한 속도·가속도와
제어 주기에 맞춰 시간을 계산합니다. 손가락 개폐와 움직임 없는 정착 대기는 별도입니다.
소켓 접근·운반·하강·복귀의 경로 시간은 같은 방식으로 계산합니다. 원래 PCHIP 경로에서
직접 재계산한 균등 시간/관절 이동거리 기반 시간 중 같은 상한을 만족하는 짧은 쪽을
선택합니다. 이미 샘플링한 경로를 선형 보간하며 반복해서 늘리던 방식은 소켓 경로
생성에 사용하지 않습니다. 최종 경로는 여전히 매 샘플 충돌 검사와 재생 전 상한 검사를
거칩니다. `SOCKET PLAY` 로그에 팔 상한, 계획 시간, 실제 재생 시간, wall time을 기록합니다.
저장된 seed 8의 10 cm 하강 경로는 오프라인 재생에서 9.05초 → 1.53초로 줄었고,
경로의 종점·기하학적 곡선·속도·가속도 제한을 유지했습니다. 회귀 테스트는
`tests/test_socket_clock.py`입니다. 페그도 호출부의 최소시간 하한을 제거했으며,
페그 경로의 보간 방식과 운반·삽입 속도/가속도 상한은 유지합니다.
cuRobo 결과도 재생 직전에 현재 운반/삽입 제한을 확인합니다. 실제 도달 속도는 이동 거리,
정착 대기, 물리 관절 한계에 따라 달라집니다.

그리퍼는 손가락별 **120 N**, 정지/운동 마찰 **2.2 / 1.8**(Turbo 값)이며, 기존 강성·감쇠 **Kp 12000 / Kd 220**을 유지합니다.
friction combine `max`, restitution 0 및 combine `min`입니다. `turbo_dynamics.apply()`가
USD 재질·drive와 실행 중 articulation tensor를 함께 설정하고 네 손가락의 실제 설정을 읽어 검증합니다.
힘과 마찰은 동료 course-hw 설정으로 되돌렸습니다(Turbo 값: 120 N, 2.2 / 1.8). Kp/Kd는 Turbo 값입니다.

손가락 목표 궤적 상한은 0.26 m/s이며, 로봇 자산의 물리 속도 한계는 한쪽당 **0.05 m/s**입니다.
Turbo의 개폐 시간식(전체 gap 변화 / 0.105 m/s, 닫기 최소 0.22초·열기 최소 0.15초)과 측정 gap 정착 확인을 사용합니다.
완전 열림 목표는 98 mm입니다. 물리적으로 아직 열리는 중인 손을 바로 후퇴시키지 않도록 합니다.

새 서버는 준비 시 적용값을 `runs/live/ready.json`의 `dynamics`에 기록합니다.
이 설정의 조립 성공률 검증은 아직 수행하지 않았습니다.

양 집게의 강제 대칭(mimic) 제약은 접촉 실행 중 물리 발산이 관찰되어 사용자 요청으로 원복했습니다.
현재는 Turbo와 같은 **독립 손가락 구동**이며, 목표값만 중심 기준 대칭입니다.
실제 접촉 시 양쪽 위치가 달라질 수 있습니다. Turbo 속도·힘·게인·마찰 프로파일은 유지합니다.

### 비대칭 파지와 인계 보정

파지/인계 판정은 두 손가락 이동량의 절댓값 합이 부품 폭 −6 mm부터 +8 mm까지인지
확인합니다. 한 손가락이 48 mm 이상이라는 이유만으로 실패시키지 않습니다.
50/34 mm와 48.6/34.5 mm는 84 mm 소켓의 폭 조건을 만족하지만, 27/27 mm는 만족하지 않습니다.
이 값은 접촉의 간접 근거이며 실제 물체를 들었는지는 별도 결과 진단으로 확인해야 합니다.

소켓을 닫은 직후와 들어 올린 뒤, 인계 전후에 손가락 중심으로 손 안의 소켓 위치를
보정합니다. 손 x축 위치만 바꾸고 회전·나머지 두 축은 유지합니다. 소켓 원점이 뒷면에
있다는 점을 고려해 몸체 중앙을 맞춥니다. 같은 held 변환을 배치·인계·충돌 상자가 사용합니다.
받는 손은 보정된 소켓 좌표계에서 주는 손이 잡지 않은 쌍을 잡으며, 끝면의 법선 방향으로
접근합니다. 기존 22 cm 대기 거리를 유지하고 접근 중 98 mm 열림 목표를 사용하며,
접근 경로에도 주는 손의 소켓 충돌 상자를 전달합니다. 추가 경유점·정착 대기는 넣지 않습니다.

실제 실행마다 trial 폴더의 `finger_trace.jsonl`에 손가락 목표가 바뀌는 기존 동작 동안
**120 Hz 매 물리 tick의 네 손가락 위치**를 기록합니다. raw/corrected 인코더, 실제 전송한
target, 요청 목표, 차분 속도, 단계명이 함께 저장됩니다. 진단은 명령값·스텝 수를 바꾸지
않으며 메시지마다 디스크에 전달합니다. `FINGER TRACE` 로그의 총 기록 비용으로 오버헤드를
확인할 수 있습니다. 이 파일은 접촉력 센서 기록이 아니므로 비대칭의 원인을 위치만으로
확정하지 않습니다. 별도 bench 작업에서는 `--arg finger_trace=0`으로 기록을 끌 수 있습니다.

## 출처와 가중치

- 동료 코드: `JooHyoSeok/rby1-sim-isaac`, `course-hw`, commit
  `ac61040fbdfb1f94a74c0820c2a9848a80a97113`.
- 원래 stereo는 Fast가 아닌 **FoundationStereo**:
  `pretrained_models/23-51-11/model_best_bp2.pth` + 옆의 `cfg.yaml`.
  `vit_size` 누락 시 `vitl`, 기본 32 iterations.
- 원래 segmentation: Transformers `Sam3Model/Sam3Processor`, **`facebook/sam3`**.
  업스트림은 Hugging Face revision을 고정하지 않았습니다.
- 동료의 기존 CNN 3종(활성 제어 경로에서는 비활성화): ResNet18, 순서 `round/square/d_flat/keyed/dual` peg 5개 + socket 5개.
  이 가중치는 오프라인 기준 비교용으로 보관합니다.
- 활성 CNN: `models/fa_multiview.pt`, 기존 Astra와 동일한 가중치·crop·다중 시점 fusion 구현입니다.
  출력은 mating +Z입니다. 동료 held/bin 모델의 key-side +X와 다르므로 +X 투표를 끄고 삽입의 불확실 방향 처리에 맡깁니다.
- `yolo_shape.pt`: 10종 검출 모델. head 영상에서 충분한 검출이 되지 않아 기본 박스 공급원으로 강제하지 않습니다.
- 선택 가능한 경량 SAM: 공식 `mit-han-lab/efficientvit-sam/efficientvit_sam_l0.pt`.
  현재는 PyTorch 실행이며 TensorRT 성능 수치를 주장하지 않습니다.
- FFS: 기존 C-FFS ONNX 및 TRT 엔진의 독립 복사본. `docs/assets.json`에 해시를 기록합니다.
  640 엔진을 1280 입력에 사용하는 경로는 축소·확대하고 disparity 픽셀 배율을 보정합니다.
  확대가 작은 형상 정보를 복구하지는 않습니다.

## 로컬 준비

아래 명령은 이 폴더에서 실행합니다. Python/Isaac/Conda 경로는 환경변수로 변경할 수 있습니다.

```bash
python3 tools/prepare_local.py \
  --course ../..//RT758-RBY1-Assembly --astra ../rby1_fast_astra
```

`models/fa_multiview.pt`에 기존 Astra CNN을 복사합니다. `prepare_local.py`가 이를 준비합니다.
`final/models/`의 동료 `.pt`는 기준 비교/선택 YOLO용입니다. 모델·가상환경·시뮬레이터
자산·실험 결과는 Git에서 제외되어 있으므로 코드 clone만으로 가중치가 생기지 않습니다.

현재 호스트의 인식 환경은 기존 `foundation_stereo` Conda 환경을 읽어 사용하는
`.venv_perception`입니다. 추가 패키지는 이 폴더에만 설치합니다.

```bash
~/anaconda3/envs/foundation_stereo/bin/python -m venv --system-site-packages .venv_perception
.venv_perception/bin/pip install segment-anything ultralytics torchprofile omegaconf onnxsim torchmetrics
git clone https://github.com/mit-han-lab/efficientvit.git third_party/efficientvit
# models/efficientvit/l0.pt 에 공식 L0 checkpoint 저장
/usr/bin/python3 -m venv --system-site-packages .venv_motion
.venv_motion/bin/pip install pin 'numpy<2.3' scipy opencv-contrib-python-headless
```

TensorRT 엔진은 빌드한 GPU/TensorRT 버전에 종속됩니다. 기존 C-FFS 엔진은 TRT 11.5,
FoundationPose refiner/scorer는 기존 `.venv_ffs` TRT 환경을 사용합니다.
FoundationPose의 독립 Conda 환경도 필요합니다.

## 실행

```bash
python3 tools/session.py start              # RViz 표시 + headless simulator
python3 tools/session.py start-rviz         # RViz만 시작/복구; 시뮬레이터·작업 유지
python3 tools/session.py restart-rviz       # 새 패널 구성을 읽어 RViz만 재시작; sim/작업 유지
python3 tools/session.py status             # ready 확인
python3 tools/session.py start-sim          # 기존 RViz 창/배치를 보존하며 sim만 재시작
python3 tools/session.py smoke --seed 8     # 움직임 없이 영상/인식 확인
python3 tools/session.py run --seed 8       # 초기 배치부터 소켓 + 페그: 공식 오프셋 + 보정 + CNN 영상 재사용
python3 tools/session.py stop               # 이 폴더 세션만 종료
```

로그·작업 결과: `runs/live/`. 프로세스 상태 확인/GUI/GPU 실행은 데스크톱 호스트 권한이
필요합니다. 프로세스 네임스페이스가 격리된 sandbox 안의 `/proc`에는 호스트 프로세스가 보이지 않을 수 있습니다.

### Ctrl+C 중단과 로그 보존

`python3 tools/session.py run --seed 8` 실행 터미널에서 **Ctrl+C를 한 번 누르면
그 명령이 제출한 작업만 취소**합니다. 시뮬레이터 서버와 RViz는 유지합니다.
다른 작업을 기다리던 제출이라면 그 대기 작업만 취소하고, 먼저 실행 중인 작업은 건드리지 않습니다.
이 동작은 새로 제출하는 작업부터 적용되며 서버를 재시작할 필요가 없습니다.

실행 중에는 제어 루프의 다음 취소 확인 지점에서 진행을 멈춥니다. 이미 진행 중인
추론/계획 요청은 정리한 후 `CANCELLED`로 종료하므로 계산 중에는 확인 메시지가 늦을 수 있습니다.
30초 안에 정리가 끝나지 않거나 Ctrl+C를 다시 누르면 클라이언트는 종료하지만
해당 작업의 취소 요청은 남습니다. `--timeout`도 같은 작업별 취소를 사용합니다.

제출 시 출력되는 `Live log:` 경로에서 실행 중의 내용을 확인할 수 있습니다.

- `runs/live/jobs/<작업ID>/request.json`: seed와 실행 옵션.
- 같은 폴더의 `progress.log`: 단계·보정·인식·조립 메시지를 발생 즉시 추가 기록.
- `events.jsonl`: 같은 메시지의 시간 및 단계 전환 시 시뮬레이션 tick.
- `status.json`: queued/running/completed/cancelled/failed 상태와 연결된 trial 경로.
- `runs/live/trials/seed*/job.log`: 실제 조립 로그도 종료 시 덮어쓰지 않고 계속 추가 기록.
- `runs/live/jobs/<작업ID>.txt`: 완료 또는 취소 결과.

로그는 메시지마다 flush/close하므로 프로세스 강제 종료(SIGKILL) 전까지 기록된 내용이
남습니다. 강제 종료 후 아직 계산하지 못한 최종 성공률·요약은 생성할 수 없습니다.
서버가 강제 종료됐다면 다음 서버 시작 시 미완료 `.running` 작업을 `interrupted`로
표시하고 기존 로그를 보존합니다. 이 파일들은 영상 녹화나 매 프레임 전체 상태 기록은 아닙니다.

### 노이즈와 보정 선택

여기서 노이즈는 영상 잡음이 아니라 **실행마다 고정된 관절 인코더 영점 오프셋**입니다.
공식 환경은 회전 관절에 최대 ±1°, 그리퍼 축에 최대 ±0.3mm를 부여합니다.
예를 들어 실제 30°인 관절을 30.7°로 읽고, 같은 인코더 좌표계로 목표값을 받습니다.
보정은 ArUco 영상에서 그 차이를 추정합니다. 정답 오프셋은 진단 파일에만 기록합니다.

동료의 bench 조립 코드는 공식 `observe()/command()`를 거치지 않고 물리 관절을 직접
읽고 써서, 이전 기본 실행에서는 이 오프셋이 빠져 있었습니다. `final/encoder_job.py`는
다른 에이전트의 `runs/calib_noise/noise_job.py`와 같은 read +bias / command -bias 경계를
정식 실행 경로로 옮긴 것입니다. `benchkit`은 **추정한** 보정값을 읽기에서 빼고 명령에 더합니다.
카메라 보정·CNN 재사용·비동기 관측은 원시 인코더값에서 카메라 보정을 한 번 적용합니다.

```bash
# 기본 실험: 오프셋을 보정하고 소켓 배치 + 페그 삽입까지 진행
python3 tools/session.py run --seed 8 --noise on --calibration on
# 보정 효과 대조군: 같은 오프셋을 남겨 둔 채 조립
python3 tools/session.py run --seed 8 --noise on --calibration off
# 이상적인 무오프셋 기준선
python3 tools/session.py run --seed 8 --noise off --calibration off
# 조립 없이 보정 + 머리/손목 인식 + CNN 재사용만 확인 (보정 팔 이동은 수행)
python3 tools/session.py run --seed 8 --noise on --calibration on --scan-only
```

`--calibration`을 생략하면 `--noise`와 같은 on/off를 사용합니다. 보정을 끄면 보정 중
수집한 CNN 영상도 없으므로 이 대조군은 전체 보정·영상 재사용 단계의 효과를 비교합니다.
`run`의 기본값은 소켓 배치 + 페그 삽입입니다. 명시적으로 `--no-pegs`를 붙인 실행만 소켓에서 종료합니다.
실행마다 `runs/live/trials/seed*/`에 선택한 설정, 코드 해시, 진단용 정답 오프셋,
결과 로그를 보관합니다. 노이즈와 보정은 작업별 옵션이라 서버를 다시 시작할 필요가 없습니다.
Isaac의 파일 정보 캐시는 작업 로딩 전에 명시적으로 초기화합니다.

다른 에이전트의 최신 `runs/calib_noise/fast_s{1,2,4,5,8}` 기록에서 보정은
4.99–5.37초, CNN 재사용은 30장, 누적 새 시점은 40–50입니다. 이는 보정/인식 검사이며
조립 성공률 보장은 아닙니다. 계산을 복귀 이동과 겹치고 중복 검증 촬영을 줄인 버전입니다.

### 머리 전용 패널과 느린 이동 수정

카메라 미리보기는 **기본 꺼짐**입니다. `python3 tools/session.py run --seed 8 --cam`으로
실행할 때만 헤드·손목 모자이크와 `Head camera (live)` 영상을 송출합니다. 옵션 없이
다음 작업을 실행하면 시뮬레이터의 미리보기 콜백을 제거하고 두 영상 토픽의 반복 전송을
중단합니다. 패널에는 한 번 `CAMERAS OFF`를 표시하며 영상 파일을 반복 읽지 않습니다.
3D RViz, Part Confidence HUD, wall time 표시는 계속 동작합니다.

보정·CNN·스테레오 깊이·비동기 재관측에 필요한 센서 촬영과 렌더는 계속 수행합니다.
끄는 대상은 미리보기용 RGB 복사·리사이즈·파일 쓰기와 RViz 영상 전송이며, 인식용
렌더를 전부 끄는 옵션은 아닙니다. `--cam`을 켜면 머리 RGB를 기존 렌더 이벤트에서
최대 4Hz로 복사합니다. 추가 렌더·깊이 추론은 하지 않으며 오래된 프레임은 `STALE`로 표시합니다.

cuRobo는 계획하지 않은 고정 관절까지 WORK 값으로 반환합니다. 이를 그대로 재생하면
현재 머리 각도가 갑자기 바뀌는 경로가 되어 가속도 제한이 경로 전체를 과도하게 늘렸습니다.
`benchkit.Kit.traj`는 이제 계획 대상 팔과 torso_1/2/3만 가져오며 나머지는 현재 값을 유지합니다.
정지 상태의 플래너 재현 검사에서 0.27초 경로의 재생 길이가 수정 전 63.25초,
수정 후 0.45초였습니다. 실제 전체 미션 소요 시간은 아직 재검증하지 않았습니다.

소켓 인계 직후의 별도 느림은 인계 후퇴/회전과 운반을 하나의 시간 곡선으로 묶는 데서
왔습니다. 한 손이 잠시 기다리고 다른 손이 멈추는 인계 구간의 가속도 제한 때문에
운반 구간까지 함께 길어졌고, 이미 뽑은 샘플을 선형으로 늘리는 과정이 이를 악화시켰습니다.
이 구간은 두 팔의 경로점 대응을 유지하면서 인계/운반 시간 곡선을 따로 계산하고,
시간을 늘릴 때 원래의 부드러운 곡선을 다시 평가합니다. 공통 경계에는 한 제어 tick
(1/60초)의 정지 샘플만 있으며 별도 정착 대기는 없습니다. 전체 경로를 충돌 검사한 뒤
한 번에 재생합니다. 다른 이동 구간의 기존 시간 계산은 유지합니다.

`runs/handover_speed/comparison.json`의 저장 경로 + 재구성한 인계 경로 오프라인 비교:
41.55→8.32초, 31.52→7.88초, 40.60→7.90초. 속도·가속도 상한과 충돌 검사 전달을
회귀 테스트로 확인했습니다. 이는 실제 로봇/시뮬레이터 재실행 결과가 아니며, 사용자 요청으로
실험은 중단한 상태입니다. 이 수정 전 한 번의 seed 8에서는 소켓 GT 배치 4/4,
소켓 단계 189초(sim)/283초(wall), 손가락 기록 비용 0.47초를 확인했습니다.

RViz 로봇은 표시 전용 물리 관절값으로 그려 파랑/노랑 GT 부품과 좌표를 맞춥니다.

인계는 **평상시 빈손 이동과 같은 유한 속도·가속도**를 사용합니다. 팔은 4.5 rad/s 및
14 rad/s², 몸통은 1.8 rad/s 및 5 rad/s²입니다. `normal_handover()` 범위와 배치 경로의
첫 인계 후퇴/회전 phase(`normal_phases=(0,)`)에 적용합니다. 소켓 단계는 인계가 끝나도
같은 팔 상한을 유지하며, 페그 단계에서는 인계 종료 후 기존 운반 설정으로 복귀합니다.
계획, 재생, 직접 관절 보정 이동에서 모두 한계를 검사합니다.
cuRobo 경로도 원래 타임스탬프를 보존합니다. 무제한 시간 우회와 경로점을 무조건
60 Hz로 압축하던 코드는 제거했습니다. 충돌 검사와 그리퍼 설정은 유지합니다.
위 7.9–8.3초 비교는 운반 속도 설정을 적용했던 이전 버전의 오프라인 결과입니다.
현재 설정의 실제 파지 안정성은 재실험하지 않았습니다. 로그에는 `HANDOVER NORMAL SPEED`가 기록됩니다.
초록 held prediction은 여전히 추정입니다. 부품이 떨어져도 HOLD가 늦게 해제되는 문제가
관찰됐으며, 이번 표시·실행 명령·경로 시간 수정만으로 낙하 감지가 해결된 것은 아닙니다.

백엔드 설정은 **start 전에** 지정합니다. 실행 중 환경을 바꾸려면 stop/start합니다.

```bash
RT758_SEGMENTER=efficientvit python3 tools/session.py start
RT758_YOLO_BOXES=1 RT758_SEGMENTER=efficientvit python3 tools/session.py start
RT758_DEPTH=ffs python3 tools/session.py start
RT758_POSE=off python3 tools/session.py start
```

원래 SAM3 경로는 `RT758_SEGMENTER=sam3`이며 SAM3 지원 Transformers 및 공식 가중치 접근 권한이
별도로 필요합니다. 현재 경량 환경에는 SAM3 가중치를 설치하지 않았습니다.

## 공정한 비교 및 제한

외부 동료 시뮬레이터 전체가 제공되지 않았으므로 공개 RT758 원본과 동료의
`final/rviz/stereo.json`에서 head 12 cm / wrist 5 cm stereo 및 장착 자세를 복원했습니다.
정확히 같은 원본 시뮬레이터임은 아직 확인되지 않았습니다.

`socketflow.py`를 직접 제출하는 과거 명령은 무오프셋 경로입니다. 현재 기본 명령은
`encoder_job.py`를 통해 공식 오프셋을 적용합니다. arm/torso gain과 finger friction은
위 프로파일이므로 공식 기본 물리 설정과 동일한 비교는 아닙니다.
`session.py`의 시간 제한 기본값은 0(무제한)입니다. 제한하려면 `--timeout 초`를 명시합니다.

GT depth/pose는 오류 진단과 RViz에만 사용합니다. CNN·소거법·FoundationPose에는 GT를 전달하지 않습니다.
실제 파지 실패는 depth 외에도 frame, collision geometry, finger contact, gain 차이를 확인해야 합니다.

## 검증

```bash
.venv_perception/bin/python -m unittest discover -s tests -v
.venv_perception/bin/python tools/compare_depth.py
.venv_perception/bin/python tools/bench_components.py
.venv_ffs/bin/python tools/build_ffs_highres.py
```

`compare_depth.py`는 같은 저장 영상·마스크에서 FS 640, FS 1280, FFS 640을 비교합니다.
`build_ffs_highres.py`는 기존 ONNX의 새 960×1280 프로파일 엔진을 별도 파일에 빌드합니다.
새 엔진은 검증 전 기본값으로 전환하지 않습니다.

## 보정 영상 재사용과 진단

`final/calibration_mv.py`가 원래 Astra 보정 수식과 sweep 후보를 현재 rig에 맞춰 적용합니다.
각 동작은 현재 충돌 검사·경로 계획을 거치며, RGB/K/관절값/마커 코너를 같은 정지 시점에 저장합니다.
보정 후 첫 measured stereo scan으로 track 중심을 만들고, 저장한 보정 영상을 같은 track에 투영해 CNN 증거를 누적합니다.
`runs/live/calibration/seed*/view*.npz`와 `report.json`에 촬영/보정 결과가 남습니다.
부품을 이동한 뒤에는 이 초기 영상들을 재사용하지 않습니다. 부품 GT는 이 경로에 없습니다.

현재 bench API의 관절값은 물리 좌표이고 injected bias도 0입니다. 따라서 fitting 결과는 카메라 모델과 PnP fallback에 적용하며,
이미 물리 좌표인 arm command에 영점 오차를 이중 적용하지 않습니다. 실제 encoder API에 옮기면 입출력 경계에서 별도 offset 변환이 필요합니다.

## 1280×960 FFS 결과

TRT 10.16.1.11에서 FP16 허용으로 고해상도 엔진을 빌드했습니다. TRT 11의 기존 640 엔진과 파일·런타임을 구분합니다.
같은 seed8 저장 영상에서 warm 추론 70–73ms, 부품 내부 median depth error 1.376mm, p90 3.059mm였습니다.
동일 영상 FS1280의 median 0.612mm보다 커서 기본은 FS입니다. 이 수치는 조립 성공률 검증이 아닙니다.

```bash
RT758_DEPTH=ffs \
RT758_FFS_ENGINE="$PWD/models/fast_foundationstereo/c_fast_foundationstereo_960x1280.engine" \
python3 tools/session.py start
```

TRT10 엔진은 기본적으로 `.venv_ffs/bin/python`으로 실행하며 `RT758_FFS_PYTHON`으로 변경할 수 있습니다.
현재 1280 엔진은 고정 profile이므로 wrist 영상은 1280으로 확대해 추론합니다. native wrist FS가 기본입니다.

## 포즈 표시 회귀 검증

head scan에서도 peg의 up/down/side를 측정 깊이와 CNN mating axis로 추정합니다.
이전 업스트림 head 경로는 peg를 장애물용 정방향 박스로만 만들었으므로 pin-down peg가 180° 뒤집혀 보였습니다.
RViz pose는 각 snapshot에서 현재 EST/HOLD로 다시 만들며, 놓거나 유실된 부품의 이전 손안 포즈를 유지하지 않습니다.
held prediction/last estimate 라벨은 추정의 출처이며, 높은 종류 신뢰도가 정확한 포즈를 보장하지 않습니다.

파지 없이 초기 인식만 확인하려면 실행 중인 simulator에 다음 job을 제출합니다.
```bash
python3 final/dev_job.py final/socketflow.py --bench --arg seed=8 --arg scan_only=1 --out runs/live
```

## GT 라벨 색상 (진단 전용)

RViz 라벨은 부품의 물리 중심을 역할별로 1:1 공간 대응한 뒤 이름을 비교합니다.
종류가 맞으면 초록색, 틀리거나 60mm 이내 대응이 없으면 빨간색, GT 데이터가 없으면 회색입니다.
초록색은 **종류 일치**를 뜻하며 포즈 정확도를 보장하지 않습니다.
둘째 줄의 `d`는 중심 거리(mm), `axis`는 삽입축 각도 차이(deg)입니다. 축 주위 yaw 오차는 이 값에 포함하지 않습니다.
GT 비교는 `final/rviz/gt_labels.py`와 RViz 발행기에서만 수행하며 인식·제어에 전달하지 않습니다.

## 마스크 비교 및 영상 기록

마스크만 바꾸는 비교 도구는 `tools/compare_masks.py`, `tools/run_mask_trials.py`입니다.
FS 깊이·fa_multiview CNN+정확한 소거법·FoundationPose·물성·속도는 유지합니다.
`final/dev_job.py --timeout 0`은 작업의 벽시계 제한을 없앱니다. `tools/session.py run`도 기본 무제한입니다.
서비스 시작 실패 감지는 무한 대기하지 않도록 별도 유지합니다.

- `color`: 기존 HSV 연결요소/분할 마스크.
- `sam3`: 동료와 같은 `facebook/sam3`, `yellow block` / `blue block` 텍스트.
- `efficientvit_amg`: L0 자동 마스크, 균일 32×32 점. HSV는 출력 마스크의 peg/socket 역할 필터에만 사용.
- `hsv_efficientvit`: HSV 박스 → L0. 과도한 확장/누락 시 HSV 마스크로 복귀.
- `hsv_efficientvit_points`: HSV 내부 양성점 3개 + 이웃 부품 음성점 최대 4개 → L0.
- `hsv_efficientvit_box_points`: 위 점들과 HSV 박스를 함께 사용.
- `hsv_sam3`: SAM3 텍스트 출력과 HSV 제안을 일대일 매칭해 보정.
- `hsv_sam3_boxes`: HSV 박스를 SAM3의 visual exemplar로 한 번에 입력. 출력과 제안을 일대일 매칭.

SAM3 박스는 각 박스별 결과를 보장하는 강제 crop이 아니라 시각적 예시입니다.
하이브리드는 HSV 제안에 의존하므로 HSV 자체가 누락한 부품을 복구하지 못합니다.
L0 AMG는 공식 demo의 IoU/stability 임계값 0.8/0.85를 사용합니다.
SAM-H에서 상속된 0.88/0.95를 그대로 쓰면 이 장면에서 L0 마스크가 전부 제거되었습니다.

SAM3 준비: `.venv_perception/bin/python -m pip install transformers==5.2.0` 후,
Hugging Face에서 허가된 계정으로 `facebook/sam3`를 `models/sam3`에 다운로드합니다.
측정 revision은 `3c879f39826c281e95690f02c7821c4de09afae7`이며 실제 파일 해시는 결과 폴더의
`provenance.json`에 기록합니다. 과거 동료 영상의 정확한 checkpoint revision은 알 수 없습니다.

```bash
# 열린 시뮬레이터에서 평가용 RGB/stereo/GT visible instance 데이터 수집
python3 final/dev_job.py final/mask_dataset.py --bench --out runs/live --timeout 0 \
  --arg dataset="$PWD/runs/mask_comparison/dataset" --arg seeds=8,21,42
# GPU 타이밍 비교 중에는 시뮬레이터만 정지; RViz 창은 보존
python3 tools/session.py stop-sim
.venv_perception/bin/python tools/compare_masks.py --backend sam3
# 각 실제 조립 실행마다 새 시뮬레이터 + 동일한 초기 경로 캐시 사용
# window 값은 xwininfo로 실제 RViz 창 ID 확인. 화면을 가리거나 최소화하지 말 것.
python3 tools/run_mask_trials.py --seeds 8,21,42 --window 0x6400106
```

결과는 `runs/mask_comparison/` 아래 저장합니다. GT는 평가 JSON/영상에만 쓰며 제어에 주지 않습니다.
오프라인 시간은 모델 로딩/첫 warmup을 제외하고 RGB 640×480의 마스크 및 공통 후처리 3회 중앙값입니다.
IoU는 역할별 일대일 매칭, 누락 객체 0점 포함; TP는 IoU≥0.5이고 visible GT 면적≥150px입니다.
실제 조립은 4슬롯 목표이며, 올바른 형상 peg/socket 쌍의 위치·축 정렬로 성공을 따로 판정합니다.
`poses.jsonl`, `grasps.jsonl`은 파지 직전/후 GT와 추정의 차이를 진단하는 출력 전용 기록입니다.
외부 동료 시뮬레이터 전체가 없으므로 그의 영상 환경과 완전히 같다고 보장하는 실험은 아닙니다.

## 머리·양손목 독립 재관측 (FS + StereoPose, 비동기 공급·소비)

`socketflow.py` 기본 실행에서 머리·왼손목·오른손목의 스테레오 RGB를 기존 렌더에서 복사하고,
별도 작업 스레드가 FS 깊이 → 현재 마스크 → 독립 fa_multiview CNN → StereoPose를 계속 계산합니다.
제어는 다음 동작을 계획할 때 **이미 완료된 결과만 즉시 소비**합니다.
관측 대기 루프와 파지 승인 단계는 없습니다. 새 결과가 없거나 가려서 검출하지 못하면
마지막 유효 추정을 유지하고 진행합니다. 따라서 방금 밀린 부품이 다음 관측 완료 전에
선택되는 경우까지 방지하는 구조는 아닙니다.

- 세 카메라는 프레임 시각·관측 기록·오류 상태를 각각 관리합니다. 한 카메라의 사각지대가
  다른 카메라의 관측 기록을 지우지 않습니다. 손목도 페그와 소켓을 모두 관측합니다.
- GPU 계산은 한 번에 하나만 실행하고, 준비된 카메라를 순환하며 그 시점의 최신 영상만
  가져옵니다. 대기 프레임을 쌓지 않으며 빈 마스크는 깊이 계산을 건너뜁니다.
  카메라별 최소 촬영 간격은 1초이고 실제 갱신 주기는 GPU 속도와 가시성에 따라 달라집니다.
- 영상에 기록된 시각의 관절값으로 해당 카메라의 보정된 위치를 계산합니다.
  머리와 손목의 서로 다른 해상도·스테레오 간격·CNN 카메라 식별자를 사용합니다.
- 중심 5mm 또는 자세 15° 이상 차이가 있고, 새 관측 2회가 4mm / 8° 이내로 일치하면 갱신합니다.
- 같은 카메라의 반복 관측 또는 서로 다른 두 카메라의 일치를 사용합니다.
  세 카메라 순환을 고려해 이전 확인 근거는 최대 15초까지 유지하되, 적용할 최신 pose는
  여전히 5초 이내여야 합니다. 최근 5초 내 카메라 간 충돌이 있으면 갱신만 보류합니다.
- 5초 초과 결과, 낮은 가시성, 화면 경계, 불량 형상 적합, 모호한 대응은 제외합니다.
  보통 60mm 이내로 대응하며, 나머지 부품이 유일하게 대응하고 하나만 남으면 최대 200mm 이동까지 소거법으로 대응합니다.
- 손에 들었거나 조작 중이거나 배치한 부품은 제외합니다. 촬영 후 해당 부품을 조작했거나
  다른 경로가 추정을 바꿨으면 그 결과는 폐기합니다. 주변 부품의 캐시는 계속 유지합니다.
- 이미 실행 중인 경로는 바꾸지 않습니다. 새 위치는 다음 파지·경로 계획에 사용합니다.
- 기존 pose는 추론 입력으로 주지 않고, 독립 CNN은 누적 소거법/HUD를 바꾸지 않습니다.
  GT는 추론·대응·갱신에 사용하지 않습니다.
- 박스의 180° yaw는 외형만으로 구분할 수 없으므로 기존 표현과 가까운 동등 방향을 씁니다.
  D/keyed의 세부 방향과 손 안에서의 미끄러짐 추적은 별도 작업입니다.

기존 FS 서버의 가중치를 공유하며, 주 경로가 FFS이면 별도 full-FS 서버를 사용합니다.
SAM/CNN 공유 소켓은 요청 단위 잠금으로 보호합니다. GPU 자원 경쟁이나 명시적인 전경 인식의
서비스 대기는 있을 수 있지만, 파지마다 15초씩 기다리던 단계는 제거했습니다.

```bash
python3 tools/session.py run --seed 5
# 비교 시 독립 관측 끄기
python3 final/dev_job.py final/encoder_job.py --bench --seed 5 --out runs/live --timeout 0 --arg head_recheck=0
# 관측 간격 / 갱신 임계값
python3 final/dev_job.py final/encoder_job.py --bench --seed 5 --out runs/live --timeout 0 \
  --arg head_recheck_interval=1 --arg head_recheck_mm=5 --arg head_recheck_deg=15
# 머리만 사용하는 이전 방식과 비교
python3 final/dev_job.py final/encoder_job.py --bench --seed 5 --out runs/live --timeout 0 \
  --arg recheck_cameras=head
```

`head_verify_timeout`은 더 이상 사용하지 않습니다.
`runs/live/head_recheck_seed*.jsonl`에 관측과 적용 전후 pose가 기록되며,
`HEAD RECHECK updated`가 실제 반영을 뜻합니다. `live.json`의 `head_observer.mode`는
`async_latest`, `consumer.waiting`은 `false`입니다.
호환성을 위해 상태 키와 로그 접두어는 `head_observer` / `HEAD RECHECK`를 유지합니다.
`head_observer.cameras.head/left/right`에 각 카메라의 프레임 수·지연·오류가,
`inference_camera`에 현재 추론 중인 카메라가 기록됩니다. 갱신 로그의 `camera`는
채택한 pose의 출처, `sources`는 일치한 근거 카메라입니다.

관측 전용 검사(로봇 명령·장면 초기화 없음, probe 전용 추정값만 변경):

```bash
python3 final/dev_job.py final/head_observer_probe.py --bench --arg seconds=25 --out runs/live --timeout 0
.venv_motion/bin/python -m unittest discover -s tests -p 'test_head_observer.py' -v
```

머리 단독 관측 검사에서는 약 3.5초/회였고, probe 추정값에 넣은 20mm 오차를 약 0.2mm까지 복구했습니다.
2026-12-04 세 카메라 관측 검사는 12.4초 동안 카메라별 2회, 총 6회를 오류 없이 완료했습니다.
마지막 완료 추론 지연은 머리 3.15초, 왼손목 1.11초, 오른손목 1.87초였으며,
완료 결과 소비는 최대 1.06ms였습니다. 이 수치는 해당 정지 장면의 결과이며,
GPU 경쟁이 있는 조립 실행의 속도나 GT 정확도·실제 파지 성공률 검증은 아닙니다.
카메라 출력의 1~2 렌더 프레임 지연은 해당 시각의 관절 기록으로 보정합니다.

비동기 관측은 원시 인코더 관절값을 기록하고 `calibration_mv.observed_camera`에서 보정합니다.
`Kit.q_now()`는 이미 보정된 값이므로 여기에 넘기면 보정이 두 번 적용됩니다.
별도 공급자를 지정할 때도 원시 인코더 좌표계를 유지해야 합니다. 이 재관측 기능은
보정 BIAS 자체나 그리퍼 판정을 바꾸지 않습니다.

### 바구니 위치 선택과 소켓 단계 종료

배치 후보는 앞줄 4개와 뒤쪽 Top 3개, 총 7개입니다. 뒤쪽은 소켓을 90도 돌려
놓습니다. Top-left/Top-right는 후보·시각화에서 제외했습니다.
Top-right-middle/Top-middle/Top-left-middle은 겹치는 대체 후보이며, 7개를 동시에
채울 수 있다는 의미가 아닙니다. 이미 놓인 소켓의 추정 위치, 그리퍼가 열릴 공간,
바구니 벽을 기준으로 후보를 제외합니다. 목표 소켓 수는 기본 4개입니다.

현재 관절 자세와 속도·가속도 한계로 계산한 예상 이동 시간 순으로 후보를 시도합니다.
모든 후보의 전체 경로를 GPU로 탐색하지 않으므로 전역 최단 시간 보장은 아닙니다.
선택 후보의 이동·하강 경로는 들고 있는 소켓을 포함해 충돌 검사합니다.
인계 자세가 정해지면 별도 CPU 작업에서 배치 IK 초기값을 미리 공급합니다.
소비 시 결과가 없으면 기다리지 않으며, 실제 인계 후 파지 자세로 다시 검증합니다.
미리 계산한 관절 초기값 43개는 `final/canned/slot_ik.json`에 있고,
`.venv_motion/bin/python tools/build_bin_slot_ik.py`로 시뮬레이터 없이 보충할 수 있습니다.

Part confidence HUD의 바구니 그림은 노란색이 이번 선택 위치, 청록색이 이미 놓은
위치입니다. 이 표시는 정책이 결정한 정보를 받아 그리며 추가 경로 계산은 하지 않습니다.
로그의 `SLOT PREFETCH`, `SLOT RANK`, `SLOT SELECT`에서 선택 근거를 확인할 수 있습니다.

Top 목표의 저장 IK는 빈팔 자세까지 현재 장면에 안전하다는 뜻이 아닙니다. 몸통을
기울일 때 빈팔은 현재의 월드 위치를 유지하거나 공중 대기 위치로 재계산합니다.
배치 위치와 10 cm 위 위치를 CPU 및 GPU에서 일괄 충돌 검사한 뒤 통과한 후보만
경로 탐색합니다. 목표 자체가 충돌하면 홈 경유 재시도도 하지 않습니다. 홈으로 가는
공통 경로는 한 번만 계산하고, 실제 이동 후 재시도할 때는 측정 관절값에서 새 경로를
시작합니다. 최종 운반·하강 경로의 소켓 포함 충돌 검사는 유지합니다.
`SLOT TARGETS`는 후보 순위·목표 검사의 시간과 통과 수를, `SLOT READY`는 목표 선택부터
경로 검증까지의 누적 계산 시간을 기록합니다. 후자는 이미 수행한 이동·회수 시간은
제외합니다. 구현은 `final/placement_targets.py`, 회귀 검증은
`tests/test_placement_targets.py`입니다.

소켓을 내려놓기 직전에는 보정된 측정 관절값과 손 안의 부품 변환으로 도달 여부를
확인합니다. 한 손/양손 배치 모두 같은 20 mm 기준을 사용합니다. 이미 도달했으면
추가 대기 없이 놓으며, 벗어나 있으면 기존 목표를 최대 0.2초 유지하며 재확인합니다.
그래도 오차가 남으면 목표로부터 60 mm / 15° 안에서만 측정 자세를 시작점으로
짧은 직선 보정을 한 번 계획합니다. 양손에 든 소켓을 포함해 경로 충돌을 검사하고
기존 속도·가속도 상한으로 이동한 뒤 다시 확인합니다. 보정 후 정착도 최대 0.2초이며,
실제 충돌·큰 오차·파지 상실이면 놓지 않습니다. 한 손만 도달한 경우 그 손만 놓습니다.
`SLOT RELEASE READY / REJECT / LOST`에 보정 전후 xyz 오차(mm), 정착 시간,
보정 결과, 계획 목표(`command_xyz_mm`)와 관절 보상 적용 목표(`applied_xyz_mm`)의
오차를 기록하며, `grasps.jsonl`의 `socket_release_check`에는 GT 진단도 남깁니다.
GT는 도달 판정과 보정 경로에 사용하지 않습니다. 구현은 `final/placement_release.py`,
회귀 검증은 `tests/test_placement_release.py`입니다.
2026-12-05 seed 6 / noise on / calibration on / `--box 2 --side 0 --no-pegs`
실행 `20261205-005245-924863534`에서 첫 round/keyed 양손 배치 2/2를 확인했습니다.
GT 중심 오차 1.7/2.7 mm, 추가 정착 대기 0 ms, wall 28초입니다. 이는 첫 두 소켓의
회귀 검증이며 소켓 5개 전체 또는 여러 시드 성공률 검증 결과는 아닙니다.

소켓 → 페그 전환은 `--box`와 `--side`로 조절합니다. 둘 중 먼저 충족한 조건으로
전환하며, 실제로 바구니에 배치한 소켓만 페그 조립 대상으로 사용합니다.

| 옵션 | 기본값 | 의미 |
|---|---:|---|
| `--box N` | 4 | 바구니에 N개 배치하면 전환. `0`은 전체 5개를 목표로 함 |
| `--side N` | 2 | 미처리 소켓 **전체가 N개 이하이며 모두 `side`**이면 뒤집기를 생략하고 전환. `0`은 이 건너뛰기 조건을 끔 |

두 값 모두 0~5 범위입니다. `side`는 뒤집기 시도 횟수가 아니라 남겨 두어도 되는
옆으로 누운 소켓 개수입니다. `standing`, `up`, `down`, 미관측 소켓이 함께 남으면
이 조건으로 건너뛰지 않습니다. 바구니에 아직 소켓이 없거나 남은 소켓을 손에 들고
있어도 건너뛰지 않습니다. 두 소켓을 동시에 집는 동작도 `box` 목표를 넘기지 않습니다.
`--no-pegs`는 계속 유효합니다. 도달 불가·충돌 등으로 목표 달성이 불가능한 경우까지
배치 성공을 보장하는 옵션은 아닙니다.

실제 소켓 파지에 실패하면 즉시 같은 부품을 다시 집지 않고, 다른 소켓을 먼저 처리한
뒤 해당 부품을 한 번 더 시도합니다. 실패 후 손을 열고 물러난 시점보다 **나중에 촬영된**
관측이 기존 품질 검사를 통과해야 재시도할 수 있습니다. 그동안 헤드에서 얻은 새 자세를
우선 재사용하고, 없으면 재시도 차례에 헤드 스캔을 한 번 수행합니다. 새 관측이 없거나
두 번째 파지도 실패하면 이번 실행에서는 더 반복하지 않습니다. 기존 `--box` / `--side`
종료 조건은 그대로 우선합니다. `SOCKET RETRY DEFER / READY / SKIP / EXHAUSTED` 로그로
대기·재시도·생략 상태를 확인할 수 있습니다.

```bash
python3 tools/session.py run --seed 8 --box 1             # 1개 배치 직후 페그로
python3 tools/session.py run --seed 8 --box 2 --side 0    # 2개 배치 목표, side 건너뛰기 끔
python3 tools/session.py run --seed 8 --box 0 --side 0    # 5개 모두 배치 목표
python3 tools/session.py run --seed 8 --box 0 --side 2    # 5개 목표지만 마지막 1~2개가 모두 side면 건너뜀
```

소켓 인계에서 받는 손의 접근을 시작할 때, 한 번 측정한 보정 관절값을 양팔 시작
자세·소켓 충돌 모델·받는 손 목표에 함께 사용합니다. 주는 손의 손목 회전이 명령값을
덜 따라간 경우에도 서로 다른 자세를 섞지 않습니다. 추가 촬영·고정 대기를 넣지 않으며
충돌 검사와 유한 속도·가속도 제한을 유지합니다. 진단용
`runs/live/trials/<실행>/handover_approach.jsonl`에 시작 관절값, 측정값, held 변환,
받는 손 목표와 경로 검사 결과가 저장됩니다. 재현 회귀 테스트는
`tests/test_handover_frame.py`이며 실제 seed 8 실패 입력을 오프라인으로 재생합니다.

### z축 반전 진단

소켓 구멍 방향은 기본적으로 `--socket-axis cnn`을 사용합니다. 깊이의 구멍/막힌 면 판정과
어두운 면 규칙은 방향 선택에 개입하지 않고, CNN 방향과 가까운 부호를 고릅니다.
깊이 기반 중심·높이·상자 자세 피팅과 FP 미세 보정은 계속 사용합니다.
전경 스캔은 여러 시점의 CNN 통합 방향을, 비동기 재확인은 기존 단일 영상 CNN 방향을
사용합니다. 유효한 CNN 축이 없으면 새 소켓 자세를 만들지 않습니다.
이전 규칙과 비교할 때만 `--socket-axis depth`를 지정합니다. 페그의 방향 로직은 바뀌지 않습니다.

CNN crop 중심은 마스크 안에서 유효한 깊이와 작업대 위 높이 범위를 통과한
3D 점이 30개 이상일 때만 계산합니다. 부족한 마스크는 해당 관측에서 제외하고,
나머지 마스크의 CNN 결과와 원래 순서를 유지합니다. 전경 소켓 재관측에서 깊이
부족이 발생하면 보이지 않은 기존 부품 추정을 삭제하지 않습니다. 추가 촬영이나
재시도 대기는 없으며, `MV DEPTH REJECT` 로그에 카메라, 촬영 번호, 마스크 면적,
유효 깊이 픽셀 수와 높이 필터 통과 점 수를 기록합니다.

일반 `run`과 `--scan-only` 모두 `AXIS AUDIT: ...`에 출력된
`runs/live/trials/<실행>/axis_audit.jsonl`에 단계별 부품 +Z를 저장합니다.
같은 파일을 `runs/live/jobs/<job-id>/axis_audit.jsonl`에서도 볼 수 있습니다.
`progress.log`에는 전경 스캔별 `AXIS GT` 요약이 남습니다.

- `cnn_raw`: 이번 영상에서 CNN이 낸 원본 방향. 시점 통합에 채택되지 않은 결과도 기록합니다.
- `cnn_input`: 여러 시점 통합 후 깊이 규칙에 실제로 전달된 CNN 방향.
- `depth`: 구멍 깊이·밀도·어두운 면 등의 규칙을 적용한 방향. `depth_rule`에 선택 근거를 저장합니다.
- `fp_candidate`: FP가 반환한 후보 방향. 거부된 후보도 보존합니다.
- `fp_final`: FP 허용 검사 후 실제로 사용한 방향. FP 미실행·오류·거부이면 초기 자세가 유지됩니다.

모든 축은 월드 좌표입니다. `angle_deg`는 GT와의 **부호 있는 방향 비교를 0~180° 각도로** 나타내며,
`opposite`는 내적이 음수인지 표시합니다. 0°는 같은 방향, 180°는 정반대입니다.
`transitions[].introduced_gt_opposite`로 반대 방향을 처음 도입한 단계를 구분합니다.
FP의 `status`는 `accepted`, `rejected_gate`, `low_shape_confidence`, `disabled`,
`insufficient_depth`, `error`, `not_configured`를 구분합니다.
비동기 관측도 FP 미세 보정을 호출합니다. CNN 형상 신뢰도가 0.85 미만이면 잘못된 CAD로
보정하지 않도록 `low_shape_confidence`로 남기며, 이 경우 CNN+StereoPose 결과를 사용합니다.

GT는 촬영 때 별도 보관하고 추정 완료 후 로그에만 사용합니다. 클래스 이름 대신 같은 역할의
물리적 중심으로 일대일 대응하며 60 mm 밖이거나 다른 후보와의 거리 차가 10 mm 미만이면
`unmatched_or_ambiguous`로 남겨 오판 원인을 단정하지 않습니다. 비동기 영상은 렌더 시각과
맞는 GT 이력이 없으면 비교하지 않습니다. 추가 촬영·추론·대기는 없습니다.
로그는 각 완료 프레임마다 닫아 중단되어도 이미 기록한 결과를 보존합니다.

각 실행의 `runs/live/trials/<실행>/perception_frames/frames.jsonl`에는 **검출 여부와 무관한
전체 부품 GT**(`gt_parts`), 그때의 추정(`estimates`), 카메라 내부 파라미터 `K`, 추정 카메라 자세,
촬영 시각에 맞춘 물리 관절값과 GT 카메라 자세가 저장됩니다. GT 카메라 자세는 물리 관절값의
FK이며, GT와 추정 모두 base/world 좌표계의 4×4 행렬입니다. `gt_projection`의 픽셀 좌표와
`in_frame`은 화면 범위만 확인하며, 팔이나 다른 부품에 가려졌는지는 판단하지 않습니다.
촬영 시각에 맞는 GT가 없으면 `gt_parts`가 비어 있으며 현재 GT로 대신 채우지 않습니다.

머리 영상은 같은 폴더의 `<capture_id>_head_left.png`, `<capture_id>_head_right.png`에
저장합니다. 기존 추론용 영상을 재사용하므로 추가 촬영·렌더링은 없습니다. PNG 압축·쓰기는
별도 스레드에서 최대 2쌍만 대기시키며, 밀리면 영상만 생략하고 `image_status=writer_busy`로
남깁니다. 작업 정리 시 이미 제출한 저장을 마칩니다. 강제 프로세스 종료 시 대기 중 영상은
없을 수 있지만, 기록이 끝난 영상·JSONL은 유지됩니다. `--cam` 라이브 표시와는 별개입니다.

비동기 `head_recheck_seed*.jsonl`의 `capture_id`로 같은 촬영 기록을 찾습니다.
`decisions`는 부품별 `quality_rejected`, `protected`, `revision_or_estimate_changed`,
`stale`, `not_associated`, `waiting_confirmation`, `confirmed`를 구분합니다.
관측 일치 뒤에도 시점 간 충돌 여부와 최종 반영은 `conflicts`, `ready`, 후속 update 이벤트를
함께 봅니다. GT는 이 판정이나 시선·파지 제어에 전달되지 않습니다.

실행이 끝난 정지 장면만 기록하려면 다음 명령을 사용합니다. 로봇 명령·초기화·물리 스텝 없이
머리 영상을 갱신하고 `runs/live/diagnostics/head_<job-id>/perception_frames/`에 저장합니다.
이 기록의 `T_camera_estimated`는 비어 있고, GT 카메라 자세만 제공합니다.

```bash
python3 final/dev_job.py final/head_snapshot.py --bench --out runs/live
```

```bash
python3 tools/session.py run --seed 40 --scan-only
python3 tools/session.py run --seed 40 --scan-only --socket-axis depth  # 이전 방향 규칙과 비교
python3 tools/session.py run --seed 40 --box 0 --side 0
```

CNN 서비스까지 변경한 코드를 처음 적용할 때는 실행을 마친 뒤 `stop-sim`, `start-sim`으로
서비스를 새로 올립니다. 메모리의 구버전 서비스가 연결된 경우 `cnn_raw`가 없고
`cnn_source=legacy_service`로 표시됩니다. 일반 후속 실행은 같은 명령으로 가능합니다.

RViz의 `/cam_markers`는 `frame_locked=True`로 머리·손목 TF를 계속 따라갑니다.
`python3 tools/session.py refresh-rviz`는 창·관찰 시점·시뮬레이터를 유지한 채
일반 표시와 카메라 FOV 발행부를 갱신합니다. RGB 라이브 렌더링을 켜지는 않습니다.

### 소켓 단계의 머리 시선 추적

`--head-gaze`는 기본으로 켜져 있습니다. 보정·초기 스캔을 마친 뒤, 아직 책상에 남아 있는
소켓 추정 중심들의 영역을 머리 카메라로 바라봅니다. 손에 든 소켓과 바구니에 넣은 소켓은
시선 목표에서 제외합니다. GT는 시선 목표·제어·관측 채택에 사용하지 않습니다.
몸통 자세에 따라 머리 두 관절의 목표를 다시 풀고, 속도 1.5 rad/s·가속도 5 rad/s²와
머리 관절 범위 안에서만 따라갑니다. 팔/몸통 경로에 추가 이동 시간이나 대기를 넣지 않습니다.
전경 재스캔은 잠시 기존 촬영 자세를 사용하고, 끝나면 측정 머리 각도에서 추적을 재개합니다.
소켓 단계가 끝나면 추적을 종료하여 페그 단계의 촬영 제어를 유지합니다.

소켓 단계의 기본 비동기 공급은 머리 카메라의 **FS + SAM3 + fa_multiview CNN + FoundationPose**입니다.
FS/SAM3/FP가 한 프레임을 마치면 새 촬영 간격 없이 그때의 최신 프레임을 처리합니다.
오래된 영상 대기열을 쌓지 않으며, 두 번 일치할 때까지 기다리지 않고 각 유효 결과를 즉시 갱신합니다.
머리 처리 주기를 최대한 확보하기 위해 기본 공급 카메라는 `head`입니다. 고급 job 인자
`recheck_cameras=head,left,right`를 지정하면 기존 카메라 순환 모드도 사용할 수 있습니다.
SAM3는 추론 서비스 안에서 한 번만 로드하며, 전경의 별도 마스크 설정은 유지합니다.
`head_recheck_seed*.jsonl`의 `latency_s`와 `detections[].quality.pipeline`에 실제 지연 및
마스크·깊이·전체 처리 시간이 남습니다. 잘못된 피팅·너무 오래된 관측·시점 간 충돌은 계속 거릅니다.
가림 때문에 기존 좋은 자세가 덮이지 않도록, 중심 6 mm 또는 회전 10°를 넘는 변화에는 추가
근거가 필요합니다. FP가 후보를 확인했거나, 형상 신뢰도 ≥0.5·가시성 ≥0.85·피팅 RMS ≤2 mm·
CNN 축과 결과 축 차이 ≤25°를 모두 만족해야 합니다. 실패하면 `uncertain_pose_change`로
기록하고 마지막 자세를 유지합니다. 추가 촬영 대기나 고정 두 프레임 확인은 하지 않습니다.
FP의 `accepted`만으로 정답이라고 판단하지는 않습니다. 기존 추정 상자를 향한 광선 중
15% 넘게 더 가까운 비소켓 표면이 관측되면 `occluded_reference`로 거부합니다. 현재 추정
상자의 투영과 SAM 마스크 IoU가 0.85 미만이면 `incomplete_silhouette`로 거부합니다.
이는 기존 깊이·마스크와 이전 추정만 사용하는 영상 검증이며 GT를 사용하지 않습니다.
많이 밀려 기존 근접 대응이 끊겨도, 200 mm 안의 유일한 고신뢰 CNN 이름과 FP 확인이 있으면
해당 부품을 다시 연결할 수 있습니다. 잡았거나 배치한 부품에는 이 복구를 적용하지 않습니다.

접근 중인 소켓은 계속 갱신하며, 보호 상태는 **손가락을 닫기 직전부터** 적용합니다.
계획 직후·접근 완료 후·하강 완료 후에 최신 추정을 확인하고, 계획에 쓴 자세보다 중심이
3 mm 넘게 또는 회전이 5° 넘게 바뀌면 이전 목표를 버립니다. 내려간 뒤 바뀐 경우에는 닫지 않고
후퇴한 다음 다시 계획합니다. 이 확인은 준비된 결과를 읽으며 추가 촬영/추론을 기다리지 않습니다.
`grasps.jsonl`에 계획 입력 `plan_estimate`, 실행 시 추정 `estimate`, 목표 `target`, GT와 재계획 이유를 저장합니다.
시선을 돌려도 가려진 소켓이나 CNN의 반복 오판까지 해결된다는 뜻은 아닙니다.
넘어져 `up/down`으로 바뀐 소켓은 다음 처리 순회에서 바로 파지 대상으로 들어갑니다.

```bash
python3 tools/session.py run --seed 0 --box 0 --side 0
python3 tools/session.py run --seed 0 --box 0 --side 0 --no-head-gaze  # 비교용
```

실행별 `head_gaze.jsonl`에 목표 소켓, 측정/목표 시선 오차, 제한 여부, 계산 시간이 저장됩니다.
`axis_updates.jsonl`은 **실제 채택된** 비동기 갱신의 이전/이후 추정과 그때의 GT 오차를
기록하므로, 넘어지거나 밀린 부품이 다음 파지 전에 보정되었는지 확인할 수 있습니다.

### 12시드 비교 영상과 최초 3개 성공 시간

`tools/rviz_suite.py capture --out <새 회차 폴더> --warmup`은 시드 0–11을
`--box 0 --side 0 --no-pegs`로 **순차 실행**하고 ROS 메시지만 MCAP에 기록합니다.
소스와 실행별 로드된 코드의 해시를 저장하며, 측정 중 코드를 변경하지 않습니다.
`tools/rviz_bag_render.py <회차 폴더>`는 시뮬레이터/추론 서비스를 종료한 뒤
기록을 재생하여 원래 실제 경과시간의 1배속 4×3 영상을 만듭니다.
실험 중에는 화면 녹화·영상 인코딩을 겹치지 않습니다.

`tools/compare_socket_rounds.py <이전 회차> <현재 회차>`는 성공 수·시간·계산 대기와
노이즈 일치 여부를 비교하고, 현재 회차의 최초 3개 성공 시간을 자동으로 집계합니다.
회차 폴더의 `change.json`에 `summary_ko`를 기록하면 누적 표에 직전 변경 내용이 표시됩니다.
`tools/socket_round_history.py <회차들의 상위 폴더>`로 누적 표를 다시 만들 수 있습니다.
같은 명령에 `--first-three`를 붙이면 시드별·회차별 최초 3개 성공 시간 표를 출력합니다.

```bash
python3 tools/socket_round_history.py runs/socket_improvement_20261205 --first-three
```

- 최초 3개 시간: 작업 시작부터 **3개 이상이 정상 배치된 첫 배치 완료 이벤트**까지의 실제 시간입니다.
  보정·스캔·계산·이동을 포함하며, 손을 놓고 기존 후퇴 동작을 마친 시각을 사용합니다.
- 성공 여부는 저장된 GT로 사후 평가합니다. 목표 슬롯과 XY/높이 오차 각각 15 mm 이내,
  위쪽 방향·슬롯 방향 정렬, 슬롯 중복 배제 기준을 최종 평가와 동일하게 적용합니다.
  GT는 제어에 전달하지 않습니다. 이후 다시 밀려나는지는 최종 성공 수에서 별도로 드러납니다.
- 3개 미달은 `null`/`미달`로 기록하며 시간 평균에서 제외합니다. 도달 시드 수를 함께 표시하고,
  공통 도달 시드끼리의 시간 비교도 `comparison.json`에 저장합니다. GT 기록이 부족하면 미집계로 남깁니다.
- 개별 기록은 `seed_XX/milestones.json` 및 `result.json`의 `milestones`, 전체 누적 표와
  시드별 회차 비교는 상위 폴더의 `round_history.json`에 저장됩니다.
  새 비교 영상의 마지막 카드에도 `First 3` 시간이 표시됩니다.
