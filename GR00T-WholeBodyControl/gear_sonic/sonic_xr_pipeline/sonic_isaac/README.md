# PICO → SONIC → Isaac Sim 데이터 수집

기존 `start_pico_demo.sh`와 Demo 환경은 수정하지 않는다. 새 실행기는 동일한
`DemoG1EnvCfg`에서 부엌·책상·돌·Part3 본체·뚜껑을 가져오고, 기존 상체 IK / 하체
Agile 제어만 비활성화한다. 공식 SONIC C++ ONNX 실행기가 제공한 G1 관절 명령을
Isaac Sim에 적용한다. MuJoCo 및 실제 로봇 실행기가 아니다.

## 실행 구조

```text
start_pico_sonic_isaac.sh                 # 호스트/컨테이너 공용, 전경 실행
└── gear_sonic/sonic_xr_pipeline/sonic_isaac/
    ├── cli.py / preflight.py            # 명령행, 실행 전 의존성 검사
    ├── runner.py                       # XR 입력·정책·물리·기록 순서
    ├── xr_source.py                    # 기존 Kit XR 세션에 raw 24관절·컨트롤러 수집 추가
    ├── smpl_stream.py                  # SMPL 변환, 공식 ZMQ pose/command 형식
    ├── policy_process.py               # 공식 C++ SONIC 자식 프로세스 관리
    ├── dds_bridge.py                   # lo 전용 LowState / LowCmd / Dex3 통신
    ├── environment.py                  # Demo 환경, 관절 이름 매핑, PD+토크, 센서
    ├── recording.py                    # 에피소드별 HDF5 저장
    └── control.py                      # 전경 터미널 또는 별도 터미널 제어
```

정책은 `gear_sonic_deploy/target/release/g1_deploy_onnx_ref`를 사용한다.
정책 파일은 공식 release encoder/decoder 및 planner ONNX를 사용한다. DDS 도메인
0, 네트워크 인터페이스 `lo`로 고정되어 있으며 로봇 Ethernet으로 바꾸는 옵션은 없다.
기존 DDS 프로그램과 이 경로를 동시에 실행하지 않는다.

## 준비 및 실행

호스트의 `GR00T-WholeBodyControl` 폴더에서:

```bash
bash start_pico_sonic_isaac.sh --check
```

의존성이 없으면 별도의 명시적인 설치 단계가 필요하다. 기존 Docker를 다시 만들지
않고 해당 컨테이너에 추가 설치한다. 호스트 드라이버나 Python 환경을 재생성하지 않는다.
CUDA 12.8 컴파일러·헤더 및 개발 의존성을 추가하며, 의존성에 필요한 패치 버전
업데이트는 생길 수 있다.
다운로드는 5 GB를 초과할 수 있으며 컨테이너 15 GB, 저장소 3 GB 여유공간을 요구한다.

```bash
docker exec --user root -it teleop bash /workspace/wbc/scripts/setup_sonic_isaac.sh --install
bash start_pico_sonic_isaac.sh --check
bash start_pico_sonic_isaac.sh --task-prompt 'Part3 본체를 집어 원하는 위치에 놓는다'
```

설치 스크립트는 TensorRT 10.13.3.9, ONNX Runtime C++ 1.16.3, 로컬 Unitree DDS SDK,
공식 SONIC 모델과 사람 FK 메타데이터를 준비한다. 설치된 다른 TensorRT 버전은
자동 교체하지 않는다. 모델 다운로드 revision과 checksum은
`isaac-teleop-share/sonic-deps/`에 기록한다. 컨테이너를 **재생성**하면 컨테이너 내부
시스템/Python 의존성 설치는 다시 필요하며, 마운트된 코드·모델·데이터는 남는다.

장면만 검사하려면 다음 명령을 사용한다. XR·SONIC·실제 DDS 통신 없이 Part3와
센서 로드 및 현재 자세 유지 토크로 4 physics step을 검사한 후 종료한다.

```bash
docker exec -it teleop bash -lc 'cd /workspace/wbc && python3 -m gear_sonic.sonic_xr_pipeline.sonic_isaac.scene_smoke'
```

`docker exec -d`는 사용하지 않는다. 로그가 현재 터미널에 계속 출력된다.
이미 실행 중인 CloudXR는 재사용하고 종료하지 않는다. 새 실행기가 CloudXR를
직접 시작한 경우에는 Isaac Teleop 수명주기로 관리한다.

### 인증서 페이지가 열리지 않을 때

`--check`의 `cloudxr` 항목은 내부 runtime TCP 49100과 보안 프록시 TCP/TLS
48322를 각각 검사한다. dependency `ready`와 별도로 `ready_for_browser`를 확인한다.
기존 runtime이 있는데 프록시가 없으면 새 시뮬레이션 실행은 오류로 중단하며,
실행 중인 runtime이나 인증서를 자동 삭제하지 않는다.

49100은 살아 있고 48322만 꺼진 경우, **별도 전경 터미널**에서 복구한다:

```bash
bash start_pico_sonic_isaac.sh --repair-cloudxr-proxy
```

이 터미널은 접속 중 계속 열어 둔다. Ctrl+C는 이 프록시만 종료한다. 기존 인증서
쌍을 그대로 사용하고, 없으면 새 인증서를 자동 생성하지 않는다. PICO 브라우저의
서버 IP도 현재 `hostname -I`에 나오는 해당 Wi-Fi 대역 주소인지 확인한다.
`https://<현재 서버 IP>:48322/`에서 기존 인증서를 확인한 뒤 WebXR에서 재접속한다.
로컬 포트/TLS 정상 및 SDK의 24관절 초기화만으로 헤드셋 실접속을 확정할 수는 없다.

## 조작

PICO에서 기존 CloudXR 접속 후 **PICO 화면의 기존 PLAY / STOP / RESET**을 사용한다.
SONIC은 앱 시작 때 **제어 비활성 상태로 미리 준비**한다. START는 준비·입력 검사
완료 후 제어·기록 시작, STOP은 앱을 닫지 않고 일시정지,
RESET은 에피소드를 결과 미지정으로 끝내고 장면을 초기화한다.
PC 터미널에 start를 입력할 필요가 없다. 연결만으로 자동 제어를 시작하지는 않는다.
추적 오류로 일시정지되면 PICO에서 STOP 후 PLAY로 다시 시작한다.
준비 중 누른 START도 대기 요청으로 유지한다. PICO 화면에 준비·입력 대기·정지 이유를
표시한다. SDK `valid=24/24`여도 모든 위치가 골반 주변 1mm 안에 겹치면
`degenerate_body_positions`로 거부한다. 이는 장비 고장 판정이 아니라 입력 이상 검사다.
SMPL/FK 최초 연산은 SONIC 자식 실행 전에 미리 준비한다. 준비에 사용한 수학 연산
결과는 버리며, PICO 측정값으로 기록하거나 네트워크로 송신하지 않는다.

아래 터미널 명령은 보조 수단이다. 실행 터미널에 입력하고 Enter:

| 명령 | 동작 |
|---|---|
| `status` | tracking·정책·기록·데이터 경로 확인 |
| `start` | 시작 요청 유지; 유효한 신체 입력·정책 준비·상태 대응 명령 확인 후 물리와 기록 시작 |
| `pause` | 물리 일시정지, 현재 정책 종료, 데이터 flush |
| `record` | 물리 실행 상태를 바꾸지 않고 에피소드 기록 켜기/끄기 |
| `success` / `failure` | 현재 에피소드에 수동 결과 기록 후 일시정지 |
| `reset` | 현재 에피소드 결과 미지정으로 종료, 장면 초기화 |
| `stop` / Ctrl+C | flush 후 새 실행기가 소유한 리소스 종료 |

별도 호스트 터미널에서도 가능:

```bash
bash start_pico_sonic_isaac.sh --send status
bash start_pico_sonic_isaac.sh --send start
bash start_pico_sonic_isaac.sh --send success
bash start_pico_sonic_isaac.sh --send stop
```

성공/실패 판정 로직은 아직 없으므로 **작업자 라벨**이다. 추적 손실이나 오래된 DDS
명령은 자동 제어 재시작 없이 일시정지한다. 중지 후 새 정책을 비활성 상태로
미리 준비하더라도 PICO STOP → PLAY 전에는 움직이지 않는다.
최초 TensorRT 엔진 준비가 오래 걸리면 `--startup-timeout`을 조정할 수 있다.
`start` 이전 및 준비 중에는 물리가 동결된다. 이 동안 데이터 행은 기록하지 않는다.

## 데이터와 의미

기본 저장 위치: `datasets/sonic_isaac_<UTC 시간>.hdf5`. 기존 파일은 덮어쓰지 않는다.

```text
root attrs: schema_version, metadata_json (모델 hash·프레임·단위·작업설명)
episodes/episode_000000/
├── attrs: outcome, reason, status, committed_frames, metadata_json
└── frames/
    ├── time/               # host wall/monotonic, sim time/dt, 실제 기록 FPS
    ├── pico/               # raw (24,7), valid (24), 좌우 controller, 원본 frame ID
    ├── smpl/               # body_pose (69), global_orient (3), transl (3)
    │                       # joints (24,3), pelvis-local joints, root quat
    ├── sonic/              # 송신 pose index·시각·heading; 정책입력 대응 불명 표시
    ├── command_substeps/   # 각 물리 substep의 DDS 목표·gain·feedforward·수신시각
    │                       # watchdog hold, 요청 토크·클리핑 후 토크
    ├── pre/ & post/
    │   ├── robot/          # joint q/dq/ddq/torque, root pose/velocity, heading
    │   ├── objects/        # Part3 등 rigid object pose·velocity
    │   └── contacts/       # 좌우 손·발 net contact force와 threshold 접촉 여부
    └── quality/            # 추적 유효성·입력 나이·제어 상태
```

- SMPL `body_pose`는 pelvis를 제외한 23관절 local axis-angle 69값, `global_orient`는
  root axis-angle, `transl`은 raw pelvis 위치다. 모두 동일한 pelvis-relative 위치
  데이터라는 뜻이 아니다. 축 보정과 joint 명칭은 metadata에 명시한다.
- `joint_positions`는 공식 FK의 Z-up 결과이고 translation을 더하지 않은 값이다.
  `joint_positions_local`은 공식 root 회전을 제거한 SONIC 입력이다. 공식 FK는
  body 22관절 + thumb-tip 2점을 사용하므로 raw PICO의 24개 이름과 정확히 같지 않다.
- raw `(24,7)`은 `[x,y,z,qx,qy,qz,qw]`다. raw OpenXR 기준 위치와 변환된 SMPL은
  별도로 남긴다. 실기기에서 정면·좌우·지면 축 보정 검증이 필요하다.
- `host_poll_ns`는 호스트 측 샘플 시간이지 PICO 하드웨어 촬영 시간이 아니다.
  확인되지 않는 XR 촬영 시간은 `-1`과 availability=false로 표시한다.
- nominal 기록 50 Hz / 물리 200 Hz. 실제 FPS, 입력 나이, 각 physics 명령을 기록한다.
  최신 XR snapshot을 제어 주기별 샘플링하므로 모든 headset frame 저장을 보장하지 않는다.
- C++ `--sim-lockstep`은 `lo`와 CRC 검사 비활성일 때만 허용된다. SON1 예약 필드로
  로봇 상태 요청 번호와 완료 명령을 연결하고, **시뮬레이션 20ms당 정책 추론 1회**만
  진행한다. 동일한 body 명령으로 4 physics substep의 PD 토크를 재계산한다.
  ACK가 0.25초 안에 없으면 물리를 진행하지 않는다. 기존 비동기 실행은 기본값 그대로다.
  이 변경이 실제 렌더링을 50 FPS로 만들어 주지는 않는다. `measured_fps`와
  `sim_to_wall_ratio`를 따로 확인한다. 손·secondary IMU·원본 PICO 정책 입력 프레임은
  이 요청 번호로 정확하게 동기화되지 않으며, 동기화됐다고 기록하지 않는다.
- DDS에는 원래 정책 입력 frame ID가 없으므로 해당 ID는 `-1`로 기록한다.
  raw ONNX action을 기록했다고 주장하지 않는다. 기록되는 것은 물리 단위 DDS 명령이다.
- contact force 단위 N, joint torque 단위 N·m. 둘은 다른 물리량이다. 센서 접촉은
  net force 기준이며 물체별 contact wrench/마찰/접촉점 토크는 이 버전에서 제공하지 않는다.
- 조이스틱 heading 명령과 실제 root heading·이동 방향을 분리한다. 정지 시 이동 방향은
  영벡터다. 로봇 상태는 시뮬레이션 truth이며 사람의 실제 접촉·토크가 아니다.
- 공식 hand helper에 맞춰 trigger>0.5의 집기 preset을 사용한다. 연속 trigger와
  squeeze 등 원본 버튼 값도 저장하지만 모두가 로봇 동작에 연결된 것은 아니다.
- 비정상 종료 파일은 `committed_frames`까지만 완전한 행이다. HDF5 flush는 전원 차단에
  대한 원자적 저장을 보장하지 않는다.

## 검증 범위

회귀 테스트는 기록 무손실 round-trip, 관절 이름 매핑, PD 클리핑/watchdog,
SMPL local/global 회전, 원본 SDK 그래프 연결, 정책 프로세스 수명주기를 검사한다.
이는 헤드셋 실시간 캘리브레이션이나 SONIC의 Isaac 물성에 대한 안정성을 보장하지 않는다.
공식 MuJoCo 모델과 Isaac G1 USD의 질량·관성·접촉·actuator 특성이 다를 수 있으므로
첫 라이브 실행은 중립 자세와 발 접촉부터 확인하고 짧은 에피소드로 검증한다.

2026-09-21 중단 작업 재개 검증:

- Python 회귀/SDK 그래프 테스트 73개 통과. 기존 Demo 컨트롤러와 SDK 버튼용
  컨트롤러 2개는 정상 구성이고, 수집용 컨트롤러를 추가 생성하지 않는다.
- 실제 SONIC C++ 실행기에 합성 입력으로 SON1 요청 2개를 보내 추론 2회와 정확한
  상태 응답을 확인했다. 반복 heartbeat는 추론을 늘리지 않았다. 이 검사는 Isaac
  물리를 실행하지 않고, 실제 로봇에도 명령을 적용하지 않았다.
- 실제 Kit/OpenXR 세션 생성·종료 및 상태 표시 경로를 확인했다. 15초 입력 검사에서
  613개 샘플은 모두 관절 위치가 겹친 값으로 거부되었고 컨트롤러 입력도 없었다.
  따라서 이 결과는 정상적인 실착용 PICO 입력이나 사람 동작 추종을 확인한 것이 아니다.
- 기존 CloudXR runtime/인증서를 보존했다. Docker 이미지 재빌드는 필요하지 않았다.

`tests/probe_sonic_lockstep_runtime.py`는 실제 정책을 **합성 상태에만** 연결하는
명시적 진단이며 자동 unit test에 포함되지 않는다. `sonic_isaac.xr_smoke`는 기존
CloudXR를 재사용해 원본 입력만 검사하고 SONIC 실행·로봇 물리 진행은 하지 않는다.

현재 원본 장면에는 일부 MDL/돌 텍스처 누락 및 `table_control.py`의 구형
`omni.kit.scripting` import 경고가 남아 있다. 장면과 센서의 로드는 확인했지만,
그 에셋 자체를 이 구현에서 수정하지는 않는다.

## 단계별 실제 I/O 진단 (옵션)

`--no-xr-status-overlay`는 이 실행기가 추가한 준비/활성/일시정지 안내 위젯만
생성하지 않는다. PICO Play/Stop 제어, 원본 입력, 정책, 기록과 터미널 상태 출력은
유지한다. CUDA 오류 직전 반복되는 XR UI/Fabric prim 재생성 경로의 비교용이며,
이 옵션만으로 원인이 확정되거나 해결되었다고 간주하지 않는다.

CUDA 오류가 RTX의 두 번째 GPU에서 먼저 기록되면 `--single-gpu`로
멀티 GPU 렌더링만 끈 비교 실행이 가능하다. 기본 설정을 바꾸지는 않으며,
이를 오류 해결로 간주하려면 실제 헤드셋 입력으로 재검증해야 한다.
예: `bash start_pico_sonic_isaac.sh --trace-io --single-gpu`.
2026-09-21 단일 GPU 진단 실행은 XR 공유 텍스처 생성 중
`VK_ERROR_OUT_OF_DEVICE_MEMORY`로 실패했다. 검증된 해결책이 아니므로
일반 실행에는 이 옵션을 권장하지 않는다. 기본 멀티 GPU 설정은 유지했다.

시작 준비 조건에는 `[SIM-SMPL] ready mode=2 joints=24 poses=21`이 포함된다.
이는 모드 전환 요청 로그가 아니라 C++가 현재 선택한 `streamed` 참조의
SMPL 모드·관절/포즈 개수·재생 상태·프레임 범위를 확인한 신호다.
Python은 이 신호와 유효 입력 및 PICO Play 요청을 모두 확인한 뒤 제어를 시작한다.
C++도 실제 관측 수집 전후 재검사하여 임시 자세나 다른 encoder 모드로 바뀌면
명령/ACK를 보내지 않는다. 시뮬레이션은 진행하지 않고 참조 소실 신호 또는 기존
명령 타임아웃으로 일시정지한다.
이 변경은 `--sim-lockstep`에만 적용되며, 기존 데모와 실물 로봇 실행 경로는 유지된다.
오래된 정책 바이너리는 사전 검사에서 거부되므로 기본 정책을 재빌드해야 한다.

2026-09-21 검증: 기본 바이너리 재빌드, Python 테스트 74개 및 subtest 3개,
C++ 참조 준비 조건 테스트 통과. 격리 합성 입력 테스트는 추가 settle delay 없이
8회 요청/8회 응답을 확인했고, 첫 추론의 실제 SMPL 읽기와 mode=2를 검증했다.
기록: `datasets/io_smpl_ready_fix_20260921_b/`. 이는 실착용 PICO 추종이나
앞선 CUDA 오류 해결을 검증한 결과는 아니다. CloudXR 서비스는 유지했다.

`--trace-io`는 검사를 우회하거나 합성 포즈를 제어에 넣지 않는다. START 전이나
입력이 거부된 상태도 별도 `<dataset-stem>.io/python.jsonl`에 남긴다.
훈련용 HDF5와 구분하고, 없는 단계는 `not_produced`/`unavailable`로 표시한다.

```bash
bash start_pico_sonic_isaac.sh --trace-io
```

- `xr_to_smpl`: **서버 DeviceIO 원본** → SDK 위치/회전 텐서 → `(24,7)` → SMPL.
  동일 반환 프레임의 GraphTime으로 연결하며, 배열 전체·valid·단계 간 오차·시간 변화 기록.
  PICO 브라우저 내부 XRFrame/전송 패킷 자체는 이 진단에서 관측하지 않는다.
- `zmq_publish`: 실제 송신 바이트를 다시 해석한 SMPL 패킷과 직렬화 전 값 비교.
  각 재샘플링 참조에 원본 프레임 양끝·보간 alpha·대상 시각을 함께 기록한다.
- `policy-NNN.jsonl`: 실제 C++ ZMQ 디코딩 입력, encoder/decoder 텐서,
  raw ONNX action, action→motor 변환 및 DDS 송신 값. 현재 재빌드된 기본 정책에
  진단 기능이 포함되며 `--trace-io`를 지정했을 때만 활성화된다.
- `dds_received` / `dds_to_simulation`: 동일 SON1 요청 번호로 수신한 명령,
  관절 이름 매핑·PD·토크 제한·실제 float32 setter 값과 물리 스텝 전후 측정값.

Python 입력은 1초 간격 최대 300건, C++ 수신은 1초 간격 최대 60건이다.
정책/DDS/시뮬레이션 비교는 각 정책 세대의 첫 요청과 이후 요청번호가 50의 배수인
경우를 기록한다(C++ 최대 60건). 요청 번호가 같은 기록만 서로 비교한다.
ZMQ 수신 패킷과 정책의 실제 선택 프레임은 스트리밍 병합 과정에서 원본 ID를
보존하지 않으므로, 최근 송신 프레임을 사용한 것으로 임의 연결하지 않는다.
`reference.selected_frame_index`는 정책 내부 window 인덱스이며 송신 frame_index와 다르다.
합성 probe 출력은 실제 PICO 실측과 구분된 별도 폴더에 저장한다.

단계 간 전송 오차와 시간에 따른 값의 변화를 구분한다. SMPL 변환 전후는 표현과
좌표계가 다르므로 배열이 같아야 정상인 것은 아니다. 마찬가지로 정책 목표 관절각과
물리 스텝 후 측정 관절각이 즉시 같아야 하는 것도 아니다.

`policy_ready` 또는 `STREAMED MOTION` 로그만으로 SMPL 사용을 확정하지 않는다.
2026-09-21 합성 probe의 첫 추론은 `temporary_motion`, encoder mode 0이었고 SMPL
입력 구간은 0이었다. 이 샘플에서 정책→DDS 값은 일치했지만 SMPL 기반 추론은
검증되지 않았다. 실제 `encoder_mode_used`, `reference`, `smpl_reference_reads`를
함께 확인해야 하며, 초기 전환의 문제인지 지속되는 문제인지는 별도 관측이 필요하다.

```bash
docker exec teleop bash -lc 'cd /workspace/wbc && python3 -m unittest discover -s tests -p "test_sonic*.py" -v'
docker exec teleop bash -lc 'cd /workspace/wbc && python3 -m unittest discover -s gear_sonic/sonic_xr_pipeline/sonic_isaac/tests -v'
```
